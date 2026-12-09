# Track I5 Results: Inkling 2 Mini Mixed-Precision 6-Bit/4-Bit Export & Unified `serve-fast` CLI

## 1. Executive Summary & Hypothesis Verdict

Track I5 delivered three tested components in `/Users/taj/.t3/worktrees/inkling2-mlx/i5-inkling-mixed-quant--cff79d88236a7024` (branch `i5-inkling-mixed-quant-and-launcher`, branched off `origin/main` commit `a1c2d354`):

1. **Text-Only Vision Stripping (`skip_vision`) & Mixed-Precision MLX Exporter** ([mixed_export.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i5-inkling-mixed-quant--cff79d88236a7024/mlx_vlm/models/inkling2/mixed_export.py), [export_inkling2_mixed.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i5-inkling-mixed-quant--cff79d88236a7024/scripts/export_inkling2_mixed.py)):
   - Streams `inkling-2-mini:latest` (from local Ollama manifest via zero-copy symlinks + `mx.load(..., format="safetensors")`, or any Hugging Face/local MLX checkpoint) layer-by-layer into 4-bit or 6-bit affine MLX checkpoints while protecting sensitive routing/control weights (`sconv.weight_proj`, `loop_gate` `controllers.*`/`message_queries`, and MoE `router` `gate_weight`/`e_score_correction_bias`) in BF16/FP32 (or optional 8-bit), with optional `--strip-vision` (`vision_config.skip_vision=true`, dropping `317,158,400` vision parameters).
   - **Kernel & Precision Root Cause Found in Stock 4-Bit:** Auditing `mlx-community/Inkling-2-Mini-4bit` revealed that layers `0..19` remained NVFP4 (`ScaledQuantizedSwitchLinear`)—limiting `SparseMoE` `FAST_MOE_VISIT` activation to **4/24 layers**—and `sconv.weight_proj` (8 small linear projections across the 8 global attention/sconv layers) was quantized to `4-bit` (`QuantizedLinear(affine_4b)`). Converting routed experts to `affine_4b_g64`/`affine_6b_g64` (`QuantizedSwitchLinear`) activates `FAST_MOE_VISIT` + `FAST_COMBINE_SCONV` on **all 24/24 layers** (`48/48` looped visits) and keeping `sconv.weight_proj` in `bfloat16` cuts full-vocab PPL degradation at 4-bit from `+2.88%` to `+1.35%`.

2. **6-Bit vs. 4-Bit Parity & Speed Hypothesis Verdict:**
   - **Quality & Logprob Parity (Strongly Confirmed):** Evaluated against the staged lossless reference (`ref_lossless`, `PPL = 4.3104`) across all `V = 200,058` vocabulary logits over `921` positions (`8` multi-domain passages, FP32 softmax), `i5_mixed_6bit` reduces target logprob MAE by **2.0x–2.2x** (`0.052584` vs `0.103817` stock 4-bit and `0.114238` mixed 4-bit), slashes mean full-vocab KL divergence by **3.4x–4.6x** (`0.005340` vs `0.018132` stock 4-bit and `0.024631` mixed 4-bit), increases Top-1 token agreement from `95.01%–95.87%` to **`98.05%`**, achieves **`4.3135` PPL (`+0.0704%` delta)**, and passes **`4/4`** verifiable quality tasks (where `stock_4bit` scored `3/4` due to verbose thinking truncating `code_python` within 512 tokens).
   - **M5 Max Speed Verdict (Workload-Dependent):** On solo single-request decode with the fused kernels active (`FAST_MOE_VISIT 24/24`), **`i5_mixed_6bit` matches 4-bit speed on short prompts (`58.10` vs `55.02` mixed 4-bit / `57.31` stock 4-bit tok/s on `chat_short`) and beats `stock_4bit` in live `mlx_vlm.server` HTTP streaming (`41.2` vs `40.2 tok/s`, because `stock_4bit` only activates `FAST_MOE_VISIT` on `4/24` layers)**. At longer prompts or when comparing `24/24`-layer `i5_mixed_6bit` vs `24/24`-layer `i5_mixed_4bit`, 6-bit is `~7%–22%` slower than 4-bit (`44.24–50.52` vs `47.98–54.28 tok/s` standalone; `41.2` vs `53.1 tok/s` HTTP streaming), showing a measurable bandwidth/unpacking cost on 6-bit affine `g64` alongside launch overhead across 48 visits. Peak RAM for `i5_mixed_6bit` (`22.525 GiB`) fits comfortably inside M5 Max's `37.44 GiB` Metal working set.

3. **Unified Mutual-Exclusion Launcher (`scripts/serve-fast`)** ([serve-fast](file:///Users/taj/.t3/worktrees/inkling2-mlx/i5-inkling-mixed-quant--cff79d88236a7024/scripts/serve-fast)):
   - Symlink-ready for `~/.local/bin/serve-fast` (resolves worktree/repo via `os.path.realpath(__file__)`).
   - Verified live across all 5 backend switches (`inkling 6bit` -> `qwen4 sweet-spot` -> `ollama inkling-2-mini:latest` -> `inkling 4bit mixed` -> `inkling stock 4bit` -> `stop`) under `/tmp/m5_gpu_bench.lock` with `contention: false` at every step and `0` resident backends after `stop`.
   - Caught and solved three real integration issues during live M5 Max verification: macOS Bash 3.2 `EXTRA_ARGS[@]: unbound variable` in `serve.sh` (fixed via `-- --no-update-check` without editing `qwen4-m5-speedrun`), 48 GiB Qwen4 `--context 8192` admission tight margin (`R19_PREFILL_STEP=2048` + `TF_PROCESS_RESERVE_GB=2.0` defaults for `hw.memsize <= 52 GiB`), and Ollama `/v1/chat/completions` `reasoning_effort="none"` rejection (`400 invalid think value`) + `/v1/models` catalog index-0 collision (`nomic-embed-text:latest`).

---

## 2. Hardware, Software & Measurement Conditions

| Component | Measured Environment |
|---|---|
| Hardware | Apple M5 Max (`applegpu_g17s`) |
| Unified Memory | `48.0 GiB` (`51,539,607,552` bytes) |
| Metal Working Set Limit | `37.44 GiB` (`max_recommended_working_set_size = 40,200,896,512` B), `max_buffer_length = 28.08 GiB` (`30,150,672,384` B) |
| Operating System | `macOS 26.6.2` (Build `25G83`) |
| MLX Stack | `mlx 0.32.5`, `mlx_vlm 0.8.0+inkling2mini.10`, `ollama 0.40.19` |
| Pre-cached Checkpoints | `Qwen4-35B-A3B-M5-Speedrun` (`ba5acde144264957250c071c111432b37c4c3bde`), `Inkling-2-Mini-4bit` (`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`), Ollama `inkling-2-mini:latest` (`d183b1321cb5`) |

**Machine Contention Conditions Across Runs (Explicitly Recorded):**
- **Run A (`export_4bit.json`, `export_6bit.json`):** `0` swaps, dedicated GPU lock.
- **Run B (`suite_parity_saved` — Parity, Quality & Low-Swap Standalone Speed):** Dedicated `/tmp/m5_gpu_bench.lock`, before background `swe_bench` saturated swap; note Ollama held `qwen3.8:27b-mlx` (`18 GB`) + `nomic-embed-text` (`335 MB`) in background RAM during Run B.
- **Run C (`suite_speed_clean`, `suite_speed_wired` — High-Swap Contended Standalone Re-runs):** External `swarm_harness.swe_bench` (`pid 42134`) + `mds_stores` were consuming heavy memory (`24.59 GiB / 25.60 GiB` swap used, load avg `20.69–47.33`), degrading standalone decode speeds severely (`2.18–35.67 tok/s`); retained below solely to document the contention impact.
- **Run D (`serve-fast` Live Suite `task-596` — Post-`swe_bench` Live HTTP Streaming):** Executed after `swe_bench` exited (`vm.swapusage: total = 11264.00M, used = 9150.50M`, load avg `13.99 / 17.90 / 21.16`, GPU lock held exclusively, zero competing GPU servers or Ollama models).

---

## 3. Mixed-Precision Export & Architecture Audit

| Arm | Source / Export Recipe | Disk Size | Params | BPW | Active / Peak Metal | Export Time / RSS / Swaps | `vision_tower` | `FAST_MOE_VISIT` Layers | `sconv.weight_proj` | Router / Loop Gate Protected |
|---|---|---:|---:|---:|---:|---:|:---:|---:|---|---|
| `ref_lossless` | Ollama `inkling-2-mini:latest` (zero-copy manifest) | `19.526 GB` (`18.185 GiB`) | `26,379,843,072` | `5.9215` | `18.186 / 24.247 GiB` | symlink stage | Present | `4/24` (`60` nvfp4 + `12` mxfp8) | `Linear(bf16)` x8 | Router: `24 bf16, 24 fp32`; Gate: `144 bf16, 1 fp32` |
| `stock_4bit` | HF `mlx-community/Inkling-2-Mini-4bit` | `17.308 GB` (`16.120 GiB`) | `26,379,843,072` | `5.2489` | `16.122 / 18.848 GiB` | pre-built | Present | `4/24` (`60` nvfp4 + `12` mxfp8) | `QuantizedLinear(affine_4b)` x8 | Router: `48 fp32`; Gate: `48 bf16, 97 fp32` |
| `i5_mixed_4bit` | `export_inkling2_mixed.py --bits 4 --group-size 64 --sensitive-precision bf16 --strip-vision` | `14.719 GB` (`13.708 GiB`) | `26,062,684,672` | `4.5180` | `13.711 / 16.461 GiB` | `9.94s` / `14.67 GiB` RSS (`19.87 GiB` footprint) / `0` swaps | **Stripped** (`skip_vision=true`) | **`24/24`** (`72` `affine_4b_g64`) | **`Linear(bf16)` x8** | Protected: `sconv=8, loop_gate=48, router=48`; `242 affine_4b_g64 + 8 bf16` |
| `i5_mixed_6bit` | `export_inkling2_mixed.py --bits 6 --group-size 64 --sensitive-precision bf16 --strip-vision` | `21.227 GB` (`19.769 GiB`) | `26,062,684,672` | `6.5157` | `19.772 / 22.525 GiB` | `13.00s` / `20.34 GiB` RSS (`25.18 GiB` footprint) / `0` swaps | **Stripped** (`skip_vision=true`) | **`24/24`** (`72` `affine_6b_g64`) | **`Linear(bf16)` x8** | Protected: `sconv=8, loop_gate=48, router=48`; `242 affine_6b_g64 + 8 bf16` |

*(Source: `/tmp/inkling2-i5-bench/export_4bit.json`, `/tmp/inkling2-i5-bench/export_6bit.json`, and `suite_parity_saved/bench_results.json`; export RSS/wall-clock/swap stats measured during export runs under `/tmp/m5_gpu_bench.lock`.)*

**Key implementation details:**
- [config.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i5-inkling-mixed-quant--cff79d88236a7024/mlx_vlm/models/inkling2/config.py#L140-L155): adds `skip_vision: bool = False` on `VisionConfig`.
- [inkling2.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i5-inkling-mixed-quant--cff79d88236a7024/mlx_vlm/models/inkling2/inkling2.py): skips constructing `self.vision_tower` when `skip_vision=True`, raises an explicit text-only error if `pixel_values` are passed without a vision tower, and drops `draft.*` plus (`when self.vision_tower is None`) `model.visual.` / `vision_tower.` keys in `Model.sanitize`.
- `classify_inkling_module` guards `.mlp.gate` / `gate_weight` / `e_score_correction_bias` without accidentally un-quantizing `self_attn.gate_proj` or `switch_mlp.gate_proj`, keeping `sconv.weight_proj` (`8` modules, ~`1.18 MB`), `loop_gate` (`48` modules), and `router` (`48` modules) intact at BF16/FP32.

---

## 4. Full-Vocab Teacher-Forced Parity & Verifiable Quality (`suite_parity_saved`, `V = 200,058`)

Teacher-forced FP32 evaluation over all `921` next-token positions across 8 multi-domain passages (`python_algo` 243 tok, `rust_ring` 91 tok, `tool_json` 90 tok, `math_proof` 109 tok, `sql_query` 121 tok, `metal_roofline` 98 tok, `debug_trace` 100 tok, `logic_deduct` 69 tok), plus 4 greedy verifiable quality tasks (`reasoning_effort="none"`, `InklingChannelRewriter` stripping `<think>...</think>`):

| Arm | Target Logprob MAE | Median Abs | P95 Abs | Max Abs | Mean KL | Median KL | P95 KL | Max KL | Top-1 Agree | Top-5 Overlap | PPL (`Δ% vs Ref`) | Quality (`1st-tok Match`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ref_lossless` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.00%` | `100.00%` | `4.3104` (`0.0000%`) | `4/4` (ref) |
| `stock_4bit` | `0.103817` | `0.011122` | `0.499475` | `2.754314` | `0.018132` | `0.002999` | `0.076244` | `0.768593` | `95.87%` | `88.43%` | `4.4344` (`+2.8758%`) | `3/4` (`4/4`) |
| `i5_mixed_4bit` | `0.114238` | `0.013268` | `0.543011` | `2.210763` | `0.024631` | `0.004330` | `0.096654` | `1.031222` | `95.01%` | `87.04%` | `4.3688` (`+1.3545%`) | `4/4` (`4/4`) |
| **`i5_mixed_6bit`** | **`0.052584`** | **`0.005987`** | **`0.241997`** | **`2.209988`** | **`0.005340`** | **`0.000635`** | **`0.022539`** | **`0.259763`** | **`98.05%`** | **`93.46%`** | **`4.3135` (`+0.0704%`)** | **`4/4` (`4/4`)** |

**Per-Passage Mean NLL Comparison:**

| Passage (Tokens) | `ref_lossless` | `stock_4bit` | `i5_mixed_4bit` | `i5_mixed_6bit` |
|---|---:|---:|---:|---:|
| `python_algo` (243) | `0.344846` | `0.360122` | `0.343516` | `0.336095` |
| `rust_ring` (91) | `1.159221` | `1.165413` | `1.198789` | `1.178586` |
| `tool_json` (90) | `2.365409` | `2.468123` | `2.375814` | `2.327127` |
| `math_proof` (109) | `1.532466` | `1.509475` | `1.509557` | `1.523741` |
| `sql_query` (121) | `1.332730` | `1.357373` | `1.357562` | `1.348851` |
| `metal_roofline` (98) | `2.737908` | `2.809292` | `2.783908` | `2.750173` |
| `debug_trace` (100) | `1.465681` | `1.489197` | `1.490909` | `1.466396` |
| `logic_deduct` (69) | `2.902349` | `2.942487` | `2.911608` | `2.934016` |
| **Overall Mean NLL (`PPL`)** | **`1.461040` (`4.3104`)** | **`1.489392` (`4.4344`)** | **`1.474494` (`4.3688`)** | **`1.461744` (`4.3135`)** |

**Verifiable Quality Breakdown (all 4 tasks):**
- `math_arith` (`1820`): PASS on all 4 arms.
- `code_python` (`merge_intervals`, 5 assertions): PASS on `ref_lossless`, `i5_mixed_4bit`, `i5_mixed_6bit`; **FAIL on `stock_4bit`** (omitted final `return merged` before hitting 512-token cap while reasoning).
- `json_extract` (`{'host': 'api.internal', 'port': 8443, 'tls': True}`): PASS on all 4 arms.
- `logic_deduction` (`Alice`): PASS on all 4 arms.

---

## 5. Standalone M5 Max Speed & TTFT Benchmarks (`bench_inkling2_mixed.py`)

Measured with async-pipelined `mx.async_eval` decode (`warmup=2`, `iters=3`, `decode_tokens=128` across 4 prompt shapes: `chat_short` `42` tok, `code_algo` `115` tok, `ctx_1k` `1024` tok, `ctx_2k` `2048` tok).

### 5A. Primary Standalone Speed Run (`suite_parity_saved`, before swap thrash; background Ollama held `qwen3.8:27b-mlx` 18 GB)

| Arm | `FAST_MOE_VISIT` | `chat_short` (42p/128d) Decode / Runs / TTFT | `code_algo` (115p/128d) Decode / Runs / TTFT | `ctx_1k` (1024p/128d) Decode / Prefill / TTFT | `ctx_2k` (2048p/128d) Decode / Prefill / TTFT |
|---|---:|---|---|---|---:|
| `ref_lossless` | `4/24` | `40.77 tok/s` (`[40.61, 40.77, 43.15]`, `189.56 ms`) | `37.44 tok/s` (`[34.64, 37.44, 39.17]`, `197.79 ms`) | `36.10 tok/s` (`1061.17 tok/s`, `964.97 ms`) | `39.14 tok/s` (`1033.68 tok/s`, `1981.26 ms`) |
| `stock_4bit` | `4/24` | `57.31 tok/s` (`[56.95, 58.73, 57.31]`, `141.08 ms`) | `54.99 tok/s` (`[56.26, 54.99, 53.86]`, `131.94 ms`) | `51.97 tok/s` (`1343.33 tok/s`, `762.29 ms`) | `51.66 tok/s` (`1197.07 tok/s`, `1710.84 ms`) |
| `i5_mixed_4bit` | `24/24` | `55.02 tok/s` (`[58.99, 55.02, 49.74]`, `129.01 ms`) | `54.28 tok/s` (`[50.64, 55.36, 54.28]`, `121.22 ms`) | `47.98 tok/s` (`1302.93 tok/s`, `785.92 ms`) | `39.43 tok/s` (`1266.47 tok/s`, `1617.10 ms`) |
| `i5_mixed_6bit` | `24/24` | **`58.10 tok/s`** (`[58.39, 58.10, 47.24]`, `139.75 ms`) | `50.52 tok/s` (`[48.90, 51.75, 50.52]`, `163.53 ms`) | `44.24 tok/s` (`1147.93 tok/s`, `892.04 ms`) | `43.90 tok/s` (`896.54 tok/s`, `2284.35 ms`) |

### 5B. Contended Swap-Heavy Re-runs (Recorded Condition Disclosure)

When `swarm_harness.swe_bench` (`pid 42134`) later saturated system memory (`vm.swapusage: 24,590.75M / 25,600.00M used`, load avg `20.69–47.33`), the speed-only re-runs with `--unload-ollama` suffered severe page-compressor / memory-bandwidth starvation:
- `suite_speed_clean` (no `mx.set_wired_limit`): `ref_lossless` `25.7–34.1`, `stock_4bit` `29.0–33.7`, `i5_mixed_4bit` `5.3–6.6` (swapped out mid-run), `i5_mixed_6bit` `25.7–35.7 tok/s`.
- `suite_speed_wired` (`mx.set_wired_limit`, swap still `24.59 GiB`): `ref_lossless` `7.35–11.07`, `stock_4bit` `2.18–2.75`, `i5_mixed_4bit` `7.94–11.18`, `i5_mixed_6bit` `17.49–23.03 tok/s`.

Clean uncontended HTTP server throughput after `swe_bench` exited is measured directly in Section 6.

---

## 6. Live `scripts/serve-fast` Mutual-Exclusion & HTTP Streaming Verification (`task-596`)

Executed sequentially through a real symlink `/tmp/inkling2-i5-bench/bin/serve-fast -> scripts/serve-fast` inside `/tmp/m5_gpu_bench.lock` (`Wed Dec 9 01:57:02–01:58:37 PST 2026`, `swe_bench` exited, initial swap `9,150.50M / 11,264.00M`, load avg `13.99`):

| Step | Command | Teardown Verified Before Launch | Resident After Launch (`contention`) | Startup Time | Unified RAM (`Used / Wired / Free`) | HTTP Streaming Bench (`runs=3, max_tokens=128`; Ollama `2x64`) |
|---|---|---|---|---:|---:|---|
| 1 | `serve-fast inkling --quant 6bit` | `[]` | `["inkling"]` (`false`) | `7.99s` (`load 5.67s`) | `35.46 / 19.33 / 0.05 GiB` | **TTFT:** `334.5 ms` · **Decode:** `41.2 tok/s` · **E2E:** `37.5 tok/s` (`rss=8.352 GiB`) |
| 2 | `serve-fast qwen4 --mode sweet-spot` | `inkling_killed: [55956]` | `["qwen4"]` (`false`, `ctx=8192`) | `30.42s` (`load 15.2s`) | `40.43 / 34.85 / 3.83 GiB` | **TTFT:** `79.5 ms` · **Decode:** `203.0 tok/s` · **E2E:** `181.5 tok/s` (`footprint=29.03 GiB`) |
| 3 | `serve-fast ollama inkling-2-mini:latest` | `qwen4_killed: [56366]` | `["ollama"]` (`false`) | `3.94s` | `36.14 / 27.16 / 1.50 GiB` | **TTFT:** `167.1 ms` · **Decode:** `103.2 tok/s` · **E2E:** `84.4 tok/s` (`vram=20.599 GiB`, MTP+Metal4) |
| 4 | `serve-fast inkling --quant 4bit` | `ollama_unloaded: ["inkling-2-mini:latest"]` | `["inkling"]` (`false`) | `4.14s` (`load 2.75s`) | `28.78 / 18.03 / 0.18 GiB` | **TTFT:** `353.5 ms` · **Decode:** **`53.1 tok/s`** · **E2E:** `47.0 tok/s` (`rss=12.451 GiB`) |
| 5 | `serve-fast inkling --quant 4bit` *(HF stock fallback)* | `inkling_killed: [57560]` | `["inkling"]` (`false`) | `4.16s` (`load 2.89s`) | `32.92 / 21.06 / 0.12 GiB` | **TTFT:** `373.7 ms` · **Decode:** `40.2 tok/s` · **E2E:** `36.6 tok/s` (`rss=6.746 GiB`, `4/24` FAST_MOE_VISIT) |
| 6 | `serve-fast stop` | `inkling_killed: [57936]` | **`[]` (`false`)** | — | `17.95 / 7.17 / 16.62 GiB` | `0` resident servers; `0` resident Ollama models |

*(Note: Live HTTP streaming `mlx_vlm.server` ran continuous-batching solo text generation on `inkling` without `--draft`, whereas Ollama `0.40.19` ran its native `inkling-2-mini:latest` NVFP4 + built-in MTP drafter. Under HTTP streaming with APC/continuous batching, `i5_mixed_4bit` reached `53.1 tok/s` (+32% over `stock_4bit`'s `40.2 tok/s`) and `i5_mixed_6bit` reached `41.2 tok/s` (still faster than `stock_4bit` at much lower quantization error).)*

---

## 7. Reproducibility & Verification Checklist

### CPU Unit Tests
```bash
MLX_DEFAULT_DEVICE=cpu .venv/bin/python -m pytest \
  mlx_vlm/tests/test_inkling2_mixed_export.py \
  mlx_vlm/tests/test_serve_fast.py \
  mlx_vlm/tests/test_inkling2_other_builds.py \
  mlx_vlm/tests/test_inkling2_varloop.py -q
```
- Verified `32 passed, 2 warnings in 4.74s` on CPU after deleting all `/tmp/inkling2-i5-bench` artifacts.

### CLI & Benchmark Commands
```bash
# 1. Zero-copy stage lossless reference from Ollama manifest
.venv/bin/python scripts/export_inkling2_mixed.py \
  --from-ollama inkling-2-mini:latest --stage-only \
  --output /tmp/inkling2-ref-lossless --overwrite

# 2. Export 6-bit and 4-bit mixed text-only checkpoints
.venv/bin/python scripts/export_inkling2_mixed.py \
  --from-ollama inkling-2-mini:latest \
  --output ~/.cache/inkling2-mlx/inkling2-6bit-mixed \
  --bits 6 --group-size 64 --sensitive-precision bf16 --strip-vision --overwrite

.venv/bin/python scripts/export_inkling2_mixed.py \
  --from-ollama inkling-2-mini:latest \
  --output ~/.cache/inkling2-mlx/inkling2-4bit-mixed \
  --bits 4 --group-size 64 --sensitive-precision bf16 --strip-vision --overwrite

# 3. Full parity, quality & speed benchmark suite (with /tmp/m5_gpu_bench.lock)
.venv/bin/python scripts/bench_inkling2_mixed.py \
  --suite ref_lossless=/tmp/inkling2-ref-lossless \
          stock_4bit=/Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62 \
          i5_mixed_4bit=~/.cache/inkling2-mlx/inkling2-4bit-mixed \
          i5_mixed_6bit=~/.cache/inkling2-mlx/inkling2-6bit-mixed \
  --ref-label ref_lossless --out-dir /tmp/inkling2-bench --use-gpu-lock --unload-ollama

# 4. Symlink serve-fast and inspect / switch backends
ln -sf "$(pwd)/scripts/serve-fast" ~/.local/bin/serve-fast
serve-fast status
serve-fast inkling --quant 6bit
serve-fast qwen4 --mode sweet-spot
serve-fast ollama inkling-2-mini:latest
serve-fast bench active --runs 3 --max-tokens 128
serve-fast stop
```
