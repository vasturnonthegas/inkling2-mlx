"""Pure-CPU unit tests for the unified mutual-exclusion `scripts/serve-fast` CLI."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_FAST_PATH = REPO_ROOT / "scripts" / "serve-fast"


def _load_serve_fast():
    loader = importlib.machinery.SourceFileLoader(
        "serve_fast_mod", str(SERVE_FAST_PATH)
    )
    spec = importlib.util.spec_from_loader("serve_fast_mod", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["serve_fast_mod"] = mod
    loader.exec_module(mod)
    return mod


def test_symlink_resolves_repo_root(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    link = bin_dir / "serve-fast"
    link.symlink_to(SERVE_FAST_PATH)
    proc = subprocess.run(
        [str(link), "inkling", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["backend"] == "inkling"
    assert str(REPO_ROOT) in data["cmd"][0]


def test_dry_run_commands():
    for sub_args, expected in (
        (["qwen4", "--mode", "turbo", "--dry-run"], "qwen4"),
        (["inkling", "--quant", "6bit", "--dry-run"], "inkling"),
        (["ollama", "inkling-2-mini:latest", "--dry-run"], "ollama"),
    ):
        proc = subprocess.run(
            [sys.executable, str(SERVE_FAST_PATH), *sub_args],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        assert payload["backend"] == expected
        if expected == "qwen4":
            assert payload["cmd"][-2:] == ["--", "--no-update-check"]

    stop_proc = subprocess.run(
        [sys.executable, str(SERVE_FAST_PATH), "stop", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(stop_proc.stdout) == {"action": "stop_all"}


def test_health_readiness_parsers():
    sf = _load_serve_fast()
    assert sf.is_health_ready("qwen4", 503, {}) == (False, "http_503")
    assert sf.is_health_ready("qwen4", 200, {"status": "ok", "warming": True}) == (
        False,
        "warming",
    )
    assert sf.is_health_ready("qwen4", 200, {"status": "ok", "warming": False}) == (
        True,
        "ready",
    )

    assert sf.is_health_ready(
        "inkling",
        200,
        {
            "status": "healthy",
            "preload_in_progress": True,
            "model_load_progress": {
                "stage": "evaluating_layers",
                "stage_percent": 50.0,
            },
        },
    ) == (False, "evaluating_layers (50.0%)")
    assert sf.is_health_ready(
        "inkling",
        200,
        {"status": "healthy", "preload_in_progress": False, "model_ready": True},
    ) == (True, "ready")
    with pytest.raises(RuntimeError, match="preload failed"):
        sf.is_health_ready("inkling", 200, {"preload_failures": ["OOM"]})


def test_ollama_unload_and_status_contention(monkeypatch):
    sf = _load_serve_fast()
    stopped = []
    generated = []
    ps_state = [
        [
            {"name": "qwen3.8:27b", "size": 18e9, "size_vram": 18e9},
            {"name": "inkling-2-mini:latest", "size": 20e9, "size_vram": 20e9},
        ]
    ]

    def fake_ollama_ps(url="http://127.0.0.1:11434"):
        return True, list(ps_state[0])

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["ollama", "stop"]:
            stopped.append(cmd[2])
            ps_state[0] = [m for m in ps_state[0] if m["name"] != cmd[2]]
        return subprocess.CompletedProcess(cmd, 0)

    def fake_http_json(url, payload=None, timeout=3.0):
        if url.endswith("/api/generate"):
            generated.append((payload["model"], payload.get("keep_alive")))
        return 200, {}

    monkeypatch.setattr(sf, "ollama_ps", fake_ollama_ps)
    monkeypatch.setattr(sf.subprocess, "run", fake_run)
    monkeypatch.setattr(sf, "http_json", fake_http_json)

    unloaded = sf.unload_ollama_models(keep_model="inkling-2-mini:latest")
    assert unloaded == ["qwen3.8:27b"]
    assert stopped == ["qwen3.8:27b"]
    assert generated == [("qwen3.8:27b", 0)]
    assert [m["name"] for m in ps_state[0]] == ["inkling-2-mini:latest"]

    # Contention check when both inkling and ollama appear resident
    monkeypatch.setattr(
        sf,
        "_probe_http_backend",
        lambda name, port: {
            "backend": name,
            "running": name == "inkling",
            "ready": name == "inkling",
            "reason": "ready" if name == "inkling" else "stopped",
            "port": port,
            "url": f"http://127.0.0.1:{port}",
            "pids": [12345] if name == "inkling" else [],
            "rss_gib": 16.0 if name == "inkling" else 0.0,
            "health": None,
        },
    )
    status = sf.collect_status()
    assert status["resident_backends"] == ["inkling", "ollama"]
    assert status["contention"] is True

    # Unload all remaining models -> contention clears
    sf.unload_ollama_models()
    status2 = sf.collect_status()
    assert status2["resident_backends"] == ["inkling"]
    assert status2["contention"] is False


def test_resolve_inkling_model_discovery_and_fallback(tmp_path, monkeypatch, capsys):
    sf = _load_serve_fast()
    monkeypatch.delenv("INKLING_MODEL", raising=False)
    monkeypatch.setenv("INKLING_EXPORT_DIR", str(tmp_path))

    # Empty export dir -> falls back to cached HF snapshot and prints 6-bit note on stderr
    fallback = sf.resolve_inkling_model("6bit", None)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no 6-bit mixed export found" in captured.err
    assert "Inkling-2-Mini-4bit" in fallback

    # Populated export dir -> returns local 6-bit mixed directory silently
    export_dir = tmp_path / "inkling2-6bit-mixed"
    export_dir.mkdir()
    (export_dir / "config.json").write_text("{}", encoding="utf-8")
    resolved = sf.resolve_inkling_model("6bit", None)
    captured2 = capsys.readouterr()
    assert resolved == str(export_dir)
    assert captured2.err == ""


def test_qwen4_48gb_headroom_env(monkeypatch):
    sf = _load_serve_fast()
    monkeypatch.delenv("R19_PREFILL_STEP", raising=False)
    monkeypatch.delenv("TF_PROCESS_RESERVE_GB", raising=False)
    args = sf.build_parser().parse_args(["qwen4", "--mode", "sweet-spot", "--dry-run"])
    _, env, _ = sf._build_qwen4_cmd(args)
    assert env["R19_PREFILL_STEP"] == "2048"
    assert env["TF_PROCESS_RESERVE_GB"] == "2.0"

    monkeypatch.setenv("R19_PREFILL_STEP", "4096")
    _, env2, _ = sf._build_qwen4_cmd(args)
    assert env2["R19_PREFILL_STEP"] == "4096"


def test_stream_openai_chat_payload_per_backend(monkeypatch):
    sf = _load_serve_fast()
    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter(
                [
                    b'data: {"choices":[{"delta":{"content":"ok"}}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n',
                    b"data: [DONE]\n",
                ]
            )

    def fake_urlopen(req, timeout=180.0):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResp()

    monkeypatch.setattr(sf.urllib.request, "urlopen", fake_urlopen)
    sf._stream_openai_chat(
        "http://127.0.0.1:11434", "inkling-2-mini:latest", "hi", 16, backend="ollama"
    )
    assert "reasoning_effort" not in captured["payload"]
    sf._stream_openai_chat(
        "http://127.0.0.1:8080", "inkling2", "hi", 16, backend="inkling"
    )
    assert captured["payload"]["reasoning_effort"] == "none"


def test_pick_served_model_id_per_backend(monkeypatch):
    sf = _load_serve_fast()

    def fake_http_json(url, payload=None, timeout=3.0):
        if "11434" in url:
            return 200, {
                "data": [
                    {"id": "nomic-embed-text:latest"},
                    {"id": "inkling-2-mini:latest"},
                ]
            }
        if "18080" in url:
            return 200, {"data": [{"id": "ba5acde"}, {"id": "qwen4"}]}
        return 200, {"data": [{"id": "/tmp/inkling2-4bit-mixed"}]}

    monkeypatch.setattr(sf, "http_json", fake_http_json)
    assert (
        sf._pick_served_model_id(
            "http://127.0.0.1:11434", "inkling-2-mini:latest", backend="ollama"
        )
        == "inkling-2-mini:latest"
    )
    assert (
        sf._pick_served_model_id("http://127.0.0.1:18080", "qwen4", backend="qwen4")
        == "qwen4"
    )
    assert (
        sf._pick_served_model_id(
            "http://127.0.0.1:8080", "Inkling-2-Mini", backend="inkling"
        )
        == "/tmp/inkling2-4bit-mixed"
    )
