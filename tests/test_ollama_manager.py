from __future__ import annotations

from unittest.mock import MagicMock

from assistant import ollama_manager


def test_ollama_manager_reuses_running_server(monkeypatch) -> None:
    monkeypatch.setattr(ollama_manager, "is_server_up", lambda url, timeout=0.6: True)
    popen_called = False

    def _fail_popen(*args, **kwargs):
        nonlocal popen_called
        popen_called = True
        raise AssertionError("Should not spawn Ollama when already running")

    monkeypatch.setattr(ollama_manager.subprocess, "Popen", _fail_popen)

    mgr = ollama_manager.OllamaServerManager(warmup=False)
    assert mgr.ensure_running() is True
    assert popen_called is False
    assert mgr.started_by_us is False


def test_ollama_manager_autostarts_with_vulkan_and_stops(monkeypatch) -> None:
    states = iter([False, True])
    monkeypatch.setattr(ollama_manager, "is_server_up", lambda url, timeout=0.6: next(states))
    monkeypatch.setattr(ollama_manager, "_find_ollama_exe", lambda: r"D:\Ollama\ollama.exe")

    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    captured_env: dict[str, str] = {}

    def _fake_popen(cmd, **kwargs):
        captured_env.update(kwargs.get("env", {}))
        return fake_proc

    monkeypatch.setattr(ollama_manager.subprocess, "Popen", _fake_popen)

    mgr = ollama_manager.OllamaServerManager(llm_library="vulkan", warmup=False)
    assert mgr.ensure_running(wait_seconds=2.0) is True
    assert captured_env["OLLAMA_LLM_LIBRARY"] == "vulkan"
    assert mgr.started_by_us is True

    mgr.stop()
    fake_proc.terminate.assert_called_once()
    assert mgr.started_by_us is False
