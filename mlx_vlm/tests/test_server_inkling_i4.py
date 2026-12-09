"""Unit tests for Track I4 Inkling-2-Mini high-TPS loopback server features."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

import mlx_vlm.server as server
import mlx_vlm.server.cli as server_cli
import mlx_vlm.server.generation as server_gen
from mlx_vlm.server.runtime_config import RuntimeConfig

server_app = server._app_module


def test_loopback_host_default_and_cli_flags(monkeypatch):
    assert server_cli.DEFAULT_SERVER_HOST == "127.0.0.1"
    assert server_app.DEFAULT_SERVER_HOST == "127.0.0.1"

    uvicorn_calls = []
    monkeypatch.setattr(
        "uvicorn.run",
        lambda app_str, **kwargs: uvicorn_calls.append((app_str, kwargs)),
    )
    saved_env = dict(server_cli.os.environ)
    monkeypatch.setattr(server_cli.os, "environ", dict(server_cli.os.environ))
    for k in list(server_cli.os.environ):
        if k.startswith(("MLX_VLM_", "APC_")):
            server_cli.os.environ.pop(k, None)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlx_vlm.server",
            "--model",
            "demo-inkling",
            "--streams",
            "4",
            "--sessions",
            "4",
            "--cache-gb",
            "6",
            "--no-apc-disk",
            "--dspark",
        ],
    )
    server_cli.main()
    assert server_cli.os.environ["MLX_VLM_MAX_NUM_SEQS"] == "4"
    assert server_cli.os.environ["MLX_VLM_MAX_SESSIONS"] == "4"
    assert server_cli.os.environ["APC_CHECKPOINT_ENTRIES"] == "16"
    assert server_cli.os.environ["APC_MEMORY_MAX_GB"] == "6.0"
    assert server_cli.os.environ["APC_ENABLED"] == "1"
    assert server_cli.os.environ["APC_DISK_ENABLED"] == "0"
    assert server_cli.os.environ["MLX_VLM_DSPARK_ENABLED"] == "1"
    assert server_cli.os.environ["MLX_VLM_DRAFT_MODEL"] == "demo-inkling"
    assert uvicorn_calls[-1][1]["host"] == "127.0.0.1"
    assert uvicorn_calls[-1][1]["port"] == 8080

    monkeypatch.setattr(
        sys,
        "argv",
        ["mlx_vlm.server", "--model", "demo-inkling", "--no-dspark"],
    )
    server_cli.main()
    assert server_cli.os.environ["MLX_VLM_DSPARK_ENABLED"] == "0"
    assert saved_env is not None


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: FileNotFoundError("missing mtp.safetensors"),
        lambda: ValueError("incompatible mtp config"),
    ],
)
def test_load_local_drafter_graceful_fallback(monkeypatch, exc_factory):
    import mlx_vlm.speculative.drafters as drafters

    def fail_load(path, kind=None):
        raise exc_factory()

    monkeypatch.setattr(drafters, "load_drafter", fail_load)
    draft, kind = server_gen.load_local_drafter(object(), "demo-inkling", None, None)
    assert draft is None and kind is None


def test_live_dspark_toggle_and_auto_routing(monkeypatch):
    monkeypatch.delenv("MLX_VLM_DSPARK_ENABLED", raising=False)
    monkeypatch.delenv("MLX_VLM_DRAFT_MODEL", raising=False)
    monkeypatch.delenv("MLX_VLM_DRAFT_KIND", raising=False)
    cfg = RuntimeConfig.from_env()
    monkeypatch.setattr(server.runtime, "config", cfg)
    fake_gen = server_gen.ResponseGenerator.__new__(server_gen.ResponseGenerator)
    fake_gen.draft_model = object()
    fake_gen.draft_kind = "dflash"
    monkeypatch.setattr(server.runtime, "response_generator", fake_gen)
    monkeypatch.setattr(server.runtime, "preload_in_progress", False)
    registry = server.ModelCacheRegistry()
    registry.set(
        "text_generation",
        {"model_path": "demo-inkling", "model_kind": "text_generation"},
    )
    monkeypatch.setattr(server.runtime, "model_cache", registry)

    client = TestClient(server.app)
    before = client.get("/v1/settings").json()
    health_before = client.get("/health").json()
    assert health_before["dspark"] == {
        "enabled": True,
        "active": True,
        "draft_kind": "dflash",
        "configured_draft_model": None,
    }

    assert fake_gen._request_uses_drafter(server.GenerationArguments()) is True
    assert (
        fake_gen._request_uses_drafter(server.GenerationArguments(logprobs=True))
        is False
    )
    assert (
        fake_gen._request_uses_drafter(
            server.GenerationArguments(logit_bias={200008: -100.0})
        )
        is False
    )
    assert (
        fake_gen._request_uses_drafter(
            server.GenerationArguments(logits_processors=[lambda *_: None])
        )
        is False
    )

    patch_resp = client.patch("/v1/settings", json={"dspark_enabled": False}).json()
    assert patch_resp["reload_kinds"] == []
    assert patch_resp["fingerprint"] == before["fingerprint"]
    assert patch_resp["current"]["dspark_enabled"] is False
    assert client.get("/health").json()["dspark"]["active"] is False

    assert fake_gen._request_uses_drafter(server.GenerationArguments()) is False
    assert (
        fake_gen._request_uses_drafter(server.GenerationArguments(dspark=True)) is True
    )


def test_inkling_reasoning_effort_and_anthropic_thinking_replay(monkeypatch):
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.server.responses_state import _split_thinking

    class _InklingTok:
        eos_token = "<|content_model_end_sampling|>"
        eos_token_id = 200006
        chat_template = "inkling"

        def get_vocab(self):
            return {
                "<|message_model|>": 200001,
                "<|content_model_end_sampling|>": 200006,
                "<|content_text|>": 200004,
                "<|content_thinking|>": 200008,
                "<|end_message|>": 200010,
            }

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, **kwargs
        ):
            eff = kwargs.get("reasoning_effort", "high")
            return (
                f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
                "<|message_user|><|content_text|>hi<|end_message|>"
            )

    tok = _InklingTok()
    req_off = server.ChatRequest(
        model="demo",
        messages=[{"role": "user", "content": "hi"}],
        enable_thinking=False,
    )
    args_off = server._build_gen_args(req_off, processor=tok)
    assert args_off.enable_thinking is False
    assert args_off.reasoning is False
    assert args_off.reasoning_effort == "none"
    assert args_off.logit_bias is None

    prompt_off = apply_chat_template(
        tok,
        {"model_type": "inkling2_loop"},
        [{"role": "user", "content": "hi"}],
        **args_off.to_template_kwargs(),
    )
    assert prompt_off.endswith("<|end_message|><|message_model|><|content_text|>")
    assert _split_thinking(
        "391<|end_message|><|content_model_end_sampling|>",
        processor=tok,
        prompt=prompt_off,
    ) == (None, "391")

    req_off_tools = server.ChatRequest(
        model="demo",
        messages=[{"role": "user", "content": "hi"}],
        enable_thinking=False,
        tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
    )
    args_off_tools = server._build_gen_args(req_off_tools, processor=tok)
    assert args_off_tools.logit_bias == {200008: -100.0}
    prompt_off_tools = apply_chat_template(
        tok,
        {"model_type": "inkling2_loop"},
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
        **args_off_tools.to_template_kwargs(),
    )
    assert prompt_off_tools.endswith("<|end_message|>")

    req_raw = server.CompletionRequest(model="demo", prompt=[200001, 200008, 10])
    args_raw = server._build_gen_args(req_raw, processor=tok)
    assert args_raw.logit_bias is None

    req_float = server.ChatRequest(
        model="demo",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort=0.25,
    )
    args_float = server._build_gen_args(req_float, processor=tok)
    assert args_float.enable_thinking is True
    assert args_float.reasoning_effort == 0.25
    assert args_float.logit_bias is None

    ant_req = server.AnthropicRequest(
        model="demo",
        max_tokens=64,
        output_config={"effort": "low"},
        messages=[
            {"role": "user", "content": "check x"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Plan tool call"},
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "read_file",
                        "input": {"path": "a.py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": "ok",
                    }
                ],
            },
        ],
    )
    derived = server._anthropic_request_with_derived_fields(ant_req)
    assert derived.reasoning_effort == "low"
    assert "reasoning_effort" in derived.model_fields_set
    internal_msgs, _, _, _ = server._anthropic_messages_to_internal(derived)
    assert internal_msgs[1]["reasoning_content"] == "Plan tool call"
    assert internal_msgs[1]["tool_calls"][0]["function"]["name"] == "read_file"

    from mlx_vlm.server.anthropic import _anthropic_emit_thinking

    ant_default = server.AnthropicRequest(
        model="demo", max_tokens=32, messages=[{"role": "user", "content": "hi"}]
    )
    assert (
        _anthropic_emit_thinking(
            server._build_gen_args(ant_default, processor=tok), tok
        )
        is True
    )
    ant_disabled = server._anthropic_request_with_derived_fields(
        server.AnthropicRequest(
            model="demo",
            max_tokens=32,
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": "hi"}],
        )
    )
    assert (
        _anthropic_emit_thinking(
            server._build_gen_args(ant_disabled, processor=tok), tok
        )
        is False
    )


def test_completions_endpoint_raw_ids_and_tb160_two_phase_parity(monkeypatch):
    vocab = {
        10: "first",
        11: " second",
        12: " answer",
        200001: "<|message_model|>",
        200006: "<|content_model_end_sampling|>",
        200008: "<|content_thinking|>",
        200010: "<|end_message|>",
    }

    class _MockTokenizer:
        eos_token_id = 200006
        bos_token_id = 1

        def encode(self, text, add_special_tokens=True):
            return [10, 11]

        def decode(self, ids, skip_special_tokens=True):
            pieces = []
            for tid in ids:
                if skip_special_tokens and int(tid) >= 200000:
                    continue
                pieces.append(vocab.get(int(tid), f"t{tid}"))
            return "".join(pieces)

        def convert_ids_to_tokens(self, ids):
            return [vocab.get(int(tid), f"t{tid}") for tid in ids]

    class _MockGen:
        stop_tokens = {200006}
        tokenizer = _MockTokenizer()

        def __init__(self):
            self.calls = []

        def tokenize_prompt(self, prompt, *, add_special_tokens=None):
            return self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens)

        def generate_from_ids(self, prompt_token_ids, args=None, session=None):
            self.calls.append((list(prompt_token_ids), args))
            stops = set(self.stop_tokens)
            if args.stop_token_ids:
                stops.update(args.stop_token_ids)
            if prompt_token_ids[-2:] == [200010, 200001]:
                seq = [12, 200006]
            elif 200010 in stops and prompt_token_ids == [200001, 200008, 10]:
                seq = [10, 11, 200010]
            else:
                seq = [10, 11, 200006]

            max_t = args.max_tokens
            tokens = []
            for idx, tid in enumerate(seq[:max_t]):
                fr = (
                    "stop" if tid in stops else ("length" if idx + 1 == max_t else None)
                )
                tokens.append(
                    server.StreamingToken(
                        text=vocab[tid],
                        token=tid,
                        logprobs=-0.1 * (idx + 1),
                        finish_reason=fr,
                        top_logprobs=[(tid, -0.1 * (idx + 1)), (12, -1.5)],
                        cached_tokens=(
                            len(prompt_token_ids) - 1 if len(self.calls) > 1 else 0
                        ),
                    )
                )
                if fr is not None:
                    break
            return server.GenerationContext(
                uid=len(self.calls), prompt_tokens=len(prompt_token_ids)
            ), iter(tokens)

    mock_gen = _MockGen()
    monkeypatch.setattr(server.runtime, "response_generator", mock_gen)
    monkeypatch.setattr(server.runtime, "preload_in_progress", False)
    monkeypatch.setattr(
        server_app,
        "_get_cached_model",
        lambda *a, **kw: (NS(), _MockTokenizer(), NS()),
    )
    monkeypatch.setattr(
        server.openai,
        "get_cached_model",
        lambda *a, **kw: (NS(), _MockTokenizer(), NS()),
    )

    client = TestClient(server.app)

    # 1. Batch of raw token-ID prompts + tb160 stop_token_ids & logprobs parity
    resp = client.post(
        "/v1/completions",
        json={
            "model": "demo-inkling",
            "prompt": [[200001, 200008, 10], [200001, 200008, 11]],
            "stop_token_ids": [200010, 200006],
            "logprobs": 2,
            "max_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["choices"]) == 2
    c0, c1 = body["choices"]
    assert c0["token_ids"] == [10, 11, 200010]
    assert c0["finish_reason"] == "stop"
    assert c0["stop_reason"] == 200010
    assert c0["text"] == "first second"
    assert len(c0["logprobs"]["token_logprobs"]) == 3
    assert c0["logprobs"]["tokens"][-1] == "<|end_message|>"
    assert c1["token_ids"] == [10, 11, 200006]
    assert c1["stop_reason"] == 200006

    # 2. Phase 2 after appending [200010, 200001] stops cleanly on 200006 with logprobs=0
    p2 = client.post(
        "/completions",
        json={
            "model": "demo-inkling",
            "prompt": [200001, 200008, 10, 10, 11, 200010, 200001],
            "stop_token_ids": [200006],
            "logprobs": 0,
            "max_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert p2.status_code == 200
    p2_choice = p2.json()["choices"][0]
    assert p2_choice["token_ids"] == [12, 200006]
    assert p2_choice["logprobs"]["top_logprobs"] is None
    assert len(p2_choice["logprobs"]["token_logprobs"]) == 2
    assert p2_choice["text"] == " answer"

    # 3. include_stop_token_in_output=False omits terminal stop token from token_ids & logprobs
    no_stop = client.post(
        "/v1/completions",
        json={
            "model": "demo-inkling",
            "prompt": [200001, 200008, 10],
            "stop_token_ids": [200010],
            "logprobs": 1,
            "max_tokens": 8,
            "include_stop_token_in_output": False,
        },
    )
    assert no_stop.status_code == 200
    nc = no_stop.json()["choices"][0]
    assert nc["token_ids"] == [10, 11]
    assert len(nc["logprobs"]["token_logprobs"]) == 2

    # 4. Streaming /v1/completions SSE parity
    chunks = []
    with client.stream(
        "POST",
        "/v1/completions",
        json={
            "model": "demo-inkling",
            "prompt": [200001, 200008, 10],
            "stop_token_ids": [200010],
            "logprobs": 1,
            "max_tokens": 8,
            "stream": True,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        for line in stream_resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            payload = line.removeprefix("data: ")
            if payload == "[DONE]":
                break
            chunks.append(json.loads(payload))
    streamed_ids = [
        tid for c in chunks for tid in (c["choices"][0].get("token_ids") or [])
    ]
    assert streamed_ids == [10, 11, 200010]
    assert chunks[-1]["choices"][0]["stop_reason"] == 200010


def test_stateless_logit_bias_processor_suppresses_token_in_batches():
    import mlx.core as mx

    from mlx_vlm.generate.ar import GenerationBatch, PromptProcessingBatch
    from mlx_vlm.models.cache import KVCache
    from mlx_vlm.sample_utils import make_logits_processors

    procs = make_logits_processors(logit_bias={3: -100.0})
    assert len(procs) == 1
    assert getattr(procs[0], "stateless", False) is True

    class _PreferThreeModel:
        layers = [object()]

        def make_cache(self):
            return [KVCache()]

        def __call__(self, inputs, cache=None, **kwargs):
            bsz, seqlen = inputs.shape
            row = mx.array([0.0, 0.0, 0.0, 10.0, 5.0, 0.0])
            logits = mx.broadcast_to(row[None, None, :], (bsz, seqlen, 6))
            return NS(logits=logits)

    model = _PreferThreeModel()
    prompt_batch = PromptProcessingBatch(
        model=model,
        uids=[0],
        input_ids=[[1, 2]],
        max_tokens=[3],
        inputs_embeds=None,
        prompt_kwargs={},
        logits_processors=[procs],
        thinking_budget_criteria=[None],
        greedy_sampling=True,
    )
    while prompt_batch.needs_processing():
        prompt_batch.prompt_step()
    gen_batch = prompt_batch.generate(
        sampler=None,
        stop_criteria=lambda toks: toks == 2,
        compute_logprobs=False,
        top_logprobs_k=0,
    )
    assert isinstance(gen_batch, GenerationBatch)
    first = gen_batch.next()
    assert [r.token for r in first] == [4]
    assert gen_batch.token_context == [[1, 2]]

    second = gen_batch.next()
    assert [r.token for r in second] == [4]
    assert gen_batch.token_context == [[1, 2]]
