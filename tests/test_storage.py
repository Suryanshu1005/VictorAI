from __future__ import annotations

from pathlib import Path

from assistant.tools import storage


def test_analyze_disk_usage_ranks_largest_first(tmp_path: Path) -> None:
    small_dir = tmp_path / "small"
    big_dir = tmp_path / "big"
    small_dir.mkdir()
    big_dir.mkdir()

    (small_dir / "tiny.bin").write_bytes(b"a" * 1024)
    (big_dir / "huge.bin").write_bytes(b"b" * (2 * 1024 * 1024))
    (tmp_path / "root.bin").write_bytes(b"c" * (512 * 1024))

    result = storage.analyze_disk_usage(str(tmp_path), top_n=10, timeout_seconds=5)
    assert result["ok"] is True
    names = [item["name"] for item in result["largest_items"]]
    assert names == ["big", "root.bin", "small"]
    assert result["largest_items"][0]["size_mb"] == 2.0
    assert result["any_truncated"] is False


def test_find_large_files_filters_and_sorts(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "small.bin").write_bytes(b"x" * 100)
    (tmp_path / "one_mb.bin").write_bytes(b"y" * (1024 * 1024 + 10))
    (nested / "three_mb.bin").write_bytes(b"z" * (3 * 1024 * 1024 + 10))

    result = storage.find_large_files(str(tmp_path), min_mb=1, top_n=10, max_depth=4)
    assert result["ok"] is True
    assert result["matches_found"] == 2
    assert result["files"][0]["path"].endswith("three_mb.bin")
    assert result["files"][1]["path"].endswith("one_mb.bin")
    assert "last_modified" in result["files"][0]
    assert "age_days" in result["files"][0]


def test_preview_and_clean_cache_uses_allowlist(tmp_path: Path, monkeypatch) -> None:
    fake_cache = tmp_path / "fake_cache"
    nested = fake_cache / "sub"
    nested.mkdir(parents=True)
    (fake_cache / "a.tmp").write_bytes(b"a" * (1024 * 512))
    (nested / "b.tmp").write_bytes(b"b" * (1024 * 512))

    monkeypatch.setattr(
        storage,
        "_build_cache_targets",
        lambda: {
            "test_cache": {
                "label": "Test Cache",
                "paths": [fake_cache],
                "safety": "safe_cache",
                "note": "Unit test cache",
            }
        },
    )

    refused = storage.clean_cache("downloads")
    assert refused["ok"] is False
    assert "not an allowlisted" in refused["error"]

    preview = storage.preview_cleanup("test_cache")
    assert preview["ok"] is True
    assert preview["file_count"] == 2
    assert preview["size_mb"] == 1.0
    assert (fake_cache / "a.tmp").exists()  # dry-run must not delete

    cleaned = storage.clean_cache("test_cache")
    assert cleaned["ok"] is True
    assert cleaned["deleted_files"] == 2
    assert cleaned["freed_mb"] == 1.0
    assert fake_cache.exists()  # root cache dir kept
    assert not nested.exists()  # empty subdir removed


def test_move_to_recycle_bin_refuses_protected_and_missing(tmp_path: Path) -> None:
    result = storage.move_to_recycle_bin([str(Path.home()), str(tmp_path / "missing.txt")])
    assert result["ok"] is False
    assert len(result["moved"]) == 0
    assert len(result["failed"]) == 2
