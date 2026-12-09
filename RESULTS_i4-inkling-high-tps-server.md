# Track I4 Results: Inkling-2-Mini High-TPS Multi-Agent Loopback Server (`M5 Max`)

## 1. Benchmark Environment & Exact Test Conditions

- **Hardware**: Apple M5 Max MacBook Pro (40-core GPU `applegpu_g17s`, 48 GiB unified memory, default Metal `max_recommended_working_set_size` 37.44 GiB, macOS 26.6.2).
- **Checkpoint**: `/Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` (`model_type: "inkling2_loop"`, 4-bit group-size 64 weights + `bfloat16` activations, `sliding_window_size = 1024`, `eos_token_id = 200006`; `mtp.safetensors` not present on disk).
- **Server launch command**:
  ```bash
  uv run python -m mlx_vlm.server \
    --host 127.0.0.1 \
    --port 8080 \
    --model /Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62 \
    --streams 4 \
    --sessions 4 \
    --cache-gb 6 \
    --no-apc-disk \
    --dspark \
    --top-logprobs-k 5
  ```
- **Run conditions during final M5 Max benchmark**:
  - Single-process exclusive GPU access via `/tmp/m5_gpu_bench.lock`.
  - Host memory snapshot at lock acquisition: `vm.swapusage: total = 10240.00M, used = 9086.56M, free = 1153.44M`, `Pages free: 1367382` (16 KiB pages, ~20.86 GiB free RAM).
  - Warmup: 1 `/v1/chat/completions` streaming request (`18` prompt tokens, `max_tokens=16`, `enable_thinking=False`) prior to throughput & parity sweeps; cache reset (`POST /v1/cache/reset`) before each concurrency tier and before the 4-session APC sweep.
  - Benchmark totals (`/v1/metrics`): `33` requests completed, `0` failed, `18,327` prompt tokens, `2,863` generated tokens in `76.61s` server uptime, peak MLX process memory **`18.86 GiB`**.

---

## 2. Implemented Optimizations & Server Capabilities

1. **Inkling-2 Metal Fast-Decode & Batched Kernel Path (`mlx_vlm/models/inkling2/language.py`, `mlx_vlm/models/cache.py`)**:
   - Widened `_dyn_conv_fast`, `_sconv_pair`, `_combine_sconv`, `ShortConvolution.fused/__call__`, `SparseMoE.visit/__call__`, and `TextModel.__call__` `FAST_ASYNC_STEPS` from `B == 1` to `1 <= B <= 8`.
   - Folded batch dimension into `FAST_SINK` (`(1, B * H, 1, D)`), added `BatchRotatingKVCache` ring-index support to `FAST_ROLL` (`kv._idx % kv.max_size`), added `HAS_LPAD` left-padding masking (`-1e30f`) to `_row_mask_fast` and `_row_mask_raw`, and added `BatchKVCache` offset support to `FAST_SLOT` and `FAST_LOG_SKIP`.
   - Guarded `ArraysCache.extract` for `None` slots and `CacheList.prepare`/`finalize` for child `RotatingKVCache` instances.
2. **Continuous Multi-Stream Batching & Multi-Session APC (`mlx_vlm/server/cli.py`, `mlx_vlm/server/generation.py`, `mlx_vlm/generate/ar.py`)**:
   - Default loopback bind `127.0.0.1:8080`, `--streams N` (`MLX_VLM_MAX_NUM_SEQS`), `--sessions N` (`MLX_VLM_MAX_SESSIONS` and `APC_CHECKPOINT_ENTRIES = max(4, sessions * 4)` so multi-turn intermediate + post-decode checkpoints across 4 sessions do not evict sibling sessions), `--cache-gb` (`APC_MEMORY_MAX_GB`), `--apc`/`--no-apc`, `--apc-disk`/`--no-apc-disk`, and `--dspark`/`--no-dspark`.
   - Reduced batch coalesce window (`DEFAULT_BATCH_COALESCE_MS = 2.0`), scaled batch engine capacity with `--streams`, guarded event-loop `mx.clear_cache()` when `runtime.response_generator` is active (`_maybe_clear_idle_cache()`), and enabled post-decode APC checkpoint harvesting in `GenerationBatch.next()`.
3. **Native Inkling Reasoning, Tool Calling, & Anthropic Replay (`mlx_vlm/server/inkling_channels.py`, `mlx_vlm/server/responses_state.py`, `mlx_vlm/server/anthropic.py`, `mlx_vlm/server/request_normalization.py`, `mlx_vlm/prompt_utils.py`, `mlx_vlm/sample_utils.py`)**:
   - Full support for Inkling channel markers (`<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`, `<|content_invoke_tool_text|>`, `<|content_tool_error|>`, `<|end_message|>`, `<|content_model_end_sampling|>`) plus Anthropic multi-turn `thinking` replay and `output_config.effort` / `reasoning_effort` float & `"none"` handling.
   - Pre-opens `<|message_model|><|content_text|>` when thinking is disabled without tools (`prompt_utils.py`), uses stateless `logit_bias` suppression (`-100.0` on `<|content_thinking|>`) without CPU-GPU `token_context` sync (`ar.py`, `sample_utils.py`) when thinking is disabled with tools, and preserves native Inkling thinking blocks on `/v1/messages` unless explicitly disabled (`_anthropic_emit_thinking`).
4. **Live `dspark_enabled` Toggle & Graceful Drafter Fallback (`mlx_vlm/server/runtime_config.py`, `mlx_vlm/server/app.py`, `mlx_vlm/server/generation.py`)**:
   - `PATCH /v1/settings` toggles `dspark_enabled` with `reload_kinds: []`; `--dspark` falls back cleanly to standard AR when `mtp.safetensors` is missing (`/health` reports `"dspark": {"enabled": true, "active": false, ...}`).
5. **Raw Token-ID `/v1/completions` (`frontier_harness` `tb160` Parity) (`mlx_vlm/server/openai.py`, `mlx_vlm/server/schemas.py`, `mlx_vlm/server/generation.py`)**:
   - Supports `/v1/completions` and `/completions` with `str | list[int] | list[list[int]]` prompts, `stop_token_ids`, `include_stop_token_in_output=True`, `include_stop_str_in_output=False`, integer `logprobs=0..5`, `stop_reason`, and SSE streaming.

---

## 3. Measured M5 Max Performance & Scaling Results

### 3.1 Concurrent Throughput & Latency (`1x`, `2x`, `4x` Streams)

Workload: unique ~160-token technical prompts per stream, `max_tokens=256`, `temperature=0.0`, `enable_thinking=False`, SSE streaming (`POST /v1/chat/completions`), cache cleared before each tier.

| Concurrency | Total Prompt Tok | Total Completion Tok | Wall Time (s) | Decode Window (s) | Agg Decode TPS | Agg E2E TPS | Mean Per-Stream Decode TPS | Mean TTFT (ms) | p50 TTFT (ms) | Max TTFT (ms) | Peak Memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1x` | 164 | 256 | 7.3556 | 6.6899 | **38.12** | 34.80 | 38.11 | 664.78 | 664.78 | 664.78 | 18.86 |
| `2x` | 325 | 512 | 8.9219 | 7.8871 | **64.66** | 57.39 | 33.52 | 1245.72 | 1245.72 | 1457.43 | 18.86 |
| `4x` | 646 | 1024 | 12.6585 | 10.9787 | **92.91** | 80.89 | 24.96 | 2338.67 | 2558.78 | 2559.29 | 18.86 |

- Aggregate decode scaling: **`1.70x`** at `2x` (`64.66 tok/s`) and **`2.44x`** at `4x` (`92.91 tok/s`) over `1x` (`38.12 tok/s`), holding peak unified memory flat at `18.86 GiB`.

### 3.2 4-Session Multi-Turn APC Prefix Cache (`--sessions 4 --cache-gb 6 --no-apc-disk`)

Workload: 4 independent agent sessions (`1,897` prompt tokens in Turn 1 exceeding `sliding_window_size=1024`, followed by Turn 2 `1,925` prompt tokens in round-robin order after all 4 Turn 1 requests finished, `max_tokens=48`, `temperature=0.0`, `enable_thinking=False`).

| Session | Turn 1 Prompt Tok | Turn 1 Cached | Turn 1 TTFT (ms) | Turn 1 Server Prefill (tok/s) | Turn 2 Prompt Tok | Turn 2 Cached | Cache Hit Ratio | Turn 2 TTFT (ms) | Turn 2 Server Prefill (tok/s) | Needle Accuracy (T1 / T2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Session 0 | 1897 | 0 | 1677.49 | 1622.1 | 1925 | **1904** | **98.91%** | 991.09 | 6105.0 | Pass / Pass |
| Session 1 | 1897 | 0 | 1685.90 | 1610.0 | 1925 | **1904** | **98.91%** | 937.13 | 6949.8 | Pass / Pass |
| Session 2 | 1897 | 0 | 1671.27 | 1606.1 | 1925 | **1904** | **98.91%** | 767.89 | 7746.6 | Pass / Pass |
| Session 3 | 1897 | 0 | 1752.45 | 1629.5 | 1925 | **1904** | **98.91%** | 878.22 | 6747.4 | Pass / Pass |
| **Mean / Total** | **1897** | **0** | **1696.78** | **1616.9** | **1925** | **1904** | **98.91%** | **893.58** | **6887.2** | **4/4 & 4/4** |

- **End-to-end client TTFT speedup**: **`1.90x`** (`1696.78 ms` -> `893.58 ms`).
- **Post-decode checkpointing verified**: Every session hit `1,904` cached tokens (`1,897` Turn 1 prompt + `7` Turn 1 generated tokens), leaving only `21` new tokens for Turn 2 prefill (`0.248s–0.315s` server prefill vs `1.164s–1.181s` cold).
- **APC pool stats (`/v1/cache/stats`)**: `lookups_hit=4`, `lookups_miss=0`, `token_hit_rate=1.0`, `evictions=0`, `memory_evictions=0`, `exact_stores=16`, `exact_resident_bytes=4,333,109,248` (`4.04 GiB` within `6 GiB` limit).

---

## 4. Parity & Verification Summary

| Suite / Check | Scope & Command / Harness | Result | Measured Details |
| --- | --- | --- | --- |
| Metal GPU Kernel Parity | `uv run --no-sync pytest mlx_vlm/tests/test_inkling2_fast_decode.py -q` | **13 passed** (`5.99s`) | `B=1,2,4,8` fast decode vs stock, `B`-folded `FAST_SINK`, `BatchRotatingKVCache` ring wrap `>3x sliding_window_size`, `HAS_LPAD` ragged batch, `bfloat16` + 4-bit quantized Metal kernels |
| CPU Unit & Server Tests | `MLX_DEFAULT_DEVICE=cpu uv run --no-sync pytest mlx_vlm/tests/test_inkling_channels.py mlx_vlm/tests/test_inkling_tool_parser.py mlx_vlm/tests/test_inkling2_fast_decode.py mlx_vlm/tests/test_server_inkling_i4.py -q` | **40 passed** (`9.48s`) | Channel parser, Inkling tool parser, fast-decode invariants, CLI/dspark/Anthropic/completions/`stateless` `logit_bias` |
| Anthropic Endpoint Regression Check | `MLX_DEFAULT_DEVICE=cpu uv run --extra test pytest mlx_vlm/tests/test_server.py -k "anthropic or messages" -q` | **120 passed, 1 skipped** (`14.37s`) | `1082` deselected non-Anthropic tests; all selected Anthropic `/v1/messages` tests passed |
| Live `1x` vs `4x` Greedy Token Parity | 4 prompts (`107–111` tokens), `max_tokens=64`, `temperature=0.0`, `logprobs=1`, `/v1/completions` | **Pass** | `3/4` full `64/64` exact token matches (1 prompt matched `55/64`); token-0 logprob diff `0.0` on all 4; median shared logprob diff `2e-6..2.22e-4`; max abs logprob diff `0.1006..0.1786` |
| Live OpenAI & Anthropic Tool/Thinking Parity | Sync/streaming `get_weather` + Turn 2 replay + `enable_thinking=False` | **Pass** | OpenAI sync/stream `tool_calls` (`Tokyo`/`Osaka`), OpenAI T2 synthesis (`22`/`sunny`), `enable_thinking=False` -> `"391"` (`reasoning_content` empty); Anthropic sync (`Kyoto` `thinking` + `tool_use`), T2 synthesis (`19`/`cloudy`), SSE deltas `["input_json_delta", "signature_delta", "thinking_delta"]` |
| Live `tb160` `/v1/completions` Two-Phase Parity | Phase 1 `[200001, 200008]`, `stop_token_ids=[200010, 200006]`; Phase 2 append `[200010, 200001]`, `stop=[200006]`, `logprobs=1` | **Pass** | Phase 1: `48` tok (`length`); Phase 2: `68` tok (`finish_reason="stop"`, `stop_reason=200006`, `token_ids[-1]=200006`, `len(token_ids) == len(token_logprobs) == len(tokens) == 68`, APC hit `80/82` tokens) |
| Live `--dspark` Fallback & Settings Toggle | `/health` + `PATCH /v1/settings` | **Pass** | `--dspark` falls back to `active=false` without `mtp.safetensors`; live `dspark_enabled` toggle returns `reload_kinds=[]` |

---

## 5. Production Loopback Server & Client Integration Configs

### 5.1 Production Launch Command (`http://127.0.0.1:8080/v1`)

```bash
uv run python -m mlx_vlm.server \
  --host 127.0.0.1 \
  --port 8080 \
  --model /Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62 \
  --streams 4 \
  --sessions 4 \
  --cache-gb 6 \
  --no-apc-disk \
  --top-logprobs-k 5
```

*(Add `--dspark` to auto-enable speculative drafting automatically when a compatible drafter / MTP checkpoint is attached.)*

### 5.2 Pi Coding Agent (`~/.pi/agent/models.json`)

Matches the `~/.pi/agent/models.json` OpenAI-compatible provider schema (`"api": "openai-completions"`, `"baseUrl": "http://127.0.0.1:8080/v1"`):

```json
{
  "providers": {
    "inkling-mlx": {
      "name": "Inkling-2-Mini MLX (loopback)",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true
      },
      "models": [
        {
          "id": "/Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62",
          "name": "Inkling 2 Mini 4bit (M5 Max 4-stream APC)",
          "contextWindow": 65536,
          "maxTokens": 8192,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
```

### 5.3 `model-router` (`lmr`) Integration

`lmr` (in `/Users/taj/projs/model-router`) emits machine-readable routing contracts (`lmr route --output json`, with `OPTIONS.think = false` unconditionally and `OPTIONS.format = "json"` when `--needs-json` is set) and natively targets Ollama (`127.0.0.1:11434`). When dispatching `lmr route --output json` decisions to the I4 `mlx_vlm.server` loopback OpenAI endpoint (`http://127.0.0.1:8080/v1/chat/completions`):

- Map `decision.options.think == false` -> `"enable_thinking": false` (or `"reasoning_effort": "none"`), activating Inkling's pre-opened `<|message_model|><|content_text|>` fast path (`38.11 tok/s` single-stream, `92.91 tok/s` aggregate at 4 streams).
- Map `decision.options.format == "json"` -> `"response_format": {"type": "json_object"}`.
- Pin `LMR_LOADED="inkling-2-mini:26b-a5b"` (or `--loaded inkling-2-mini:26b-a5b` / `--no-probe-loaded`) when routing unattended local tasks against an already-resident `mlx_vlm.server` process so `lmr` prefers the warm M5 Max server without reloading weights from disk.
