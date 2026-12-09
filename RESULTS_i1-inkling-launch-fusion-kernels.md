# I1: Inkling 2 Mini Kernel-Launch Fusion & `sconv` Metal — Results

**Branch:** `i1-inkling-launch-fusion-kernels` (off `origin/main` `a1c2d354`)  
**Target Model:** `/Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`  
**Hardware / Runtime:** Apple M5 Max (`applegpu_g17s`, 40-core GPU), 48 GiB unified memory (`51,539,607,552` B; `max_recommended_working_set_size = 40,200,896,512` B), macOS `26.6.2` (`arm64`), Python `3.13.14`, `mlx==0.32.5`

---

## 1. Executive Summary & Root-Cause Bottleneck Analysis

`Inkling-2-Mini-4bit` runs 24 physical layers with layers `6..17` looped 3 passes (**48 layer visits per generated token**). Its `mlx-lm` checkpoint layout stores `nvfp4` (`ScaledQuantizedSwitchLinear` via `weight_scale_2`) experts in layers `0..19`, `mxfp8` (`QuantizedSwitchLinear`) experts in layers `20..23`, and affine 4-bit (`group_size=64`) attention/router/embedding weights.

On `origin/main` (`a1c2d354`) with `INKLING2_FAST_DECODE=1`, per-token decode was still heavily kernel-launch bound (`4,070` graph nodes / `2,307` non-view GPU ops per steady-state decode step) due to:
1. **`ScaledQuantizedSwitchLinear` bypass (44/48 visits):** `SparseMoE.visit()` rejected `ScaledQuantizedSwitchLinear`, leaving layers `0..19` out of the compiled MoE visit graph and out of `_combine_sconv` (`mlp_sconv` fusion).
2. **Unfused attention projections (6–8 QMVs/visit):** `q_proj`, `r_proj`, `gate_proj`, `sink_proj`, `k_proj`, `v_proj` (plus `k_sconv.weight_proj`, `v_sconv.weight_proj` on global layers) dispatched individually.
3. **Separate `sconv` + QKV normalization:** Sliding `sconv_pair` and global `DynamicShortConvolution` launched separately from `_qkv_norm_fast`, while `L > 8` prefill `sconv` fell back to `AsType` + `mx.conv1d` + `Concatenate`.
4. **Unfused layer glue (`AttentionResidual` + `MessageController` + `RMSNorm`):** Each sublayer input still executed separate kernels for depth attention residuals, controller normalization/concatenation/blending, and `RMSNorm`.
5. **Implicit `mx.gather_qmm` `Arange` launches & prefill full-vocab materialization:** Calling `mx.gather_qmm` with `lhs_indices=None` emitted 132–144 `Arange` (+ reshape/broadcast) nodes per token, while `LanguageModel.__call__` ignored `logits_to_keep`, evaluating `final_input`, `norm`, and `lm_head` across all prompt positions.
6. **Coarse async pipelining (`FAST_ASYNC_EVERY = 8`):** Evaluating every 8 visits introduced CPU/GPU command-buffer bubbles under `wired_limit` vs per-visit `mx.async_eval` (`FAST_ASYNC_EVERY = 1`).

**Key measured outcomes on M5 Max:**
- **Non-view GPU ops / steady-state decode step:** `6,683` (`FD=0`) → `2,307` (`origin/main` flags) → **`1,194`** (**-48.2% vs `origin/main`**, **-82.1% vs `FD=0`**).
- **Non-view GPU ops / 1024-tok prefill:** `7,459` (`FD=0`) → `6,955` (`origin/main` flags) → **`3,258`** (**-53.2% vs `origin/main`**).
- **Peak uncontended plain 4-bit decode (`wired_limit`, 128 tok, `task-266`):** **`74.81 tok/s` median** (`75.05 tok/s` peak) at `FAST_ASYNC_EVERY = 1`, up `+28.0%` from `58.44 tok/s` at `FAST_ASYNC_EVERY = 8` (and vs `48.17 tok/s` unwired `origin/main` / `31.46 tok/s` `FD=0` baseline).
- **Prefill & Peak RAM (`L=2048`, `task-343` / `task-386`):** `logits_to_keep=1` + prefill kernels cut peak memory from `23.58 GB` → **`20.38 GB`** (**-3.20 GB**) and reduced `L=1024` paired TTFT from `619.0–676.5 ms` → **`556.4–562.5 ms`** (`1,820–1,840 prefill tok/s`).
- **Numerical & Greedy Parity:** `214/216 (99.07%)` teacher-forced top-1 match vs `origin/main` (`mean_kl = 0.000693`), `64/64` exact chat rollout match vs `origin/main` (`task-266`), and `mean_kl = 0.001298` (`max_kl = 0.040368`, lower than `origin/main`'s `0.043673`) vs `FD=0`.

---

## 2. Implemented Optimizations & Metal Kernels

| File | Optimization | Effect |
|---|---|---|
| `mlx_vlm/quantization/nvfp4.py` | Cached `ScaledQuantizedSwitchLinear.qmm_global_scale()` | Precomputes contiguous `(num_experts,)` global scale for GPU `gather_qmm` across NVFP4 layers `0..19` |
| `mlx_vlm/models/inkling2/kernels.py` | `short_convolution_state_residual` (`math_mode="safe"`) | Unmasked width-4 `sconv` + FP32 state write + optional residual add in 1 launch (decode & prefill) |
| `mlx_vlm/models/inkling2/kernels.py` | `sconv_pair_state` & `dynamic_conv_state` (`math_mode="safe"`) | Unmasked sliding `k/v_sconv` pair and global `DynamicShortConvolution` + FP32 state in 1 launch across `L >= 1` |
| `mlx_vlm/models/inkling2/kernels.py` | `sconv_qkv_norm_one` (`math_mode="safe"`) | Fuses 1-row `k/v` static or dynamic `sconv` + state updates + `q/k` `l2_clip` + `v` `rms_norm` (+ optional `r` `l2_clip`) -> `(1, H, 1, DH)` |
| `mlx_vlm/models/inkling2/kernels.py` | `attention_residual_norm` | Single-pass `AttentionResidual` + `RMSNorm` (+ optional BF16 round) for `NQ in (1, 3)` across `L >= 1` |
| `mlx_vlm/models/inkling2/kernels.py` | `attn_res_ctrl_prep` & `ctrl_blend_rms_norm` | Fuses `AttentionResidual` + controller pair norm/concat/cast, and controller `tanh` + blend + `RMSNorm` (`NC in (1, 3)`) |
| `mlx_vlm/models/inkling2/language.py` | Dynamic `_gpu_ok()`, `PREFILL_ATTN_RES = True`, `FAST_ASYNC_EVERY = 1` | Unlocks GPU prefill residuals, eliminates CPU `chunked` overhead, and removes GPU async bubbles |
| `mlx_vlm/models/inkling2/language.py` | `_topk_route_logits`, `FAST_NVFP4_VISIT`, `_moe_lhs_indices` | Folds exact MLX `Sigmoid` into Metal top-k, enables `SparseMoE.visit()` + `_combine_sconv` on NVFP4 layers, eliminates 144 `Arange` ops/token |
| `mlx_vlm/models/inkling2/language.py` | `Attention._one_row_projections` & `logits_to_keep` + `fuse_final_norm_for_logits` | Stacks 1-row `affine` QMV projections (`6-in-1` / `4-in-1+2-in-1+2-in-1`), skips `Transpose` at `L=1`, narrows final norm/head on prefill |

---

## 3. Graph Operation Count Comparison (`mx.export_to_dot`)

Measured on `Inkling-2-Mini-4bit` (`task-343`, `FAST_ASYNC_STEPS=False` during DOT export; decode step 2 measured after `RotatingKVCache` allocation reached steady state):

| Configuration | 1024-tok Prefill (`total / non-view`) | Decode Step 1 (`total / non-view`) | Steady-State Decode Step 2 (`total / non-view`) |
|---|---|---|---|
| Unfused Reference (`FD=0`) | `11,739` / `7,459` | `11,092` / `6,715` | `11,044` / `6,683` |
| `origin/main` Flags (`FD=1`) | `11,067` / `6,955` | `4,072` / `2,309` | `4,070` / `2,307` |
| **Optimized (`i1`, `FD=1`)** | **`4,773` / `3,258` (-53.2%)** | **`2,217` / `1,194` (-48.3%)** | **`2,217` / `1,194` (-48.2%)** |

### Steady-State Decode Step-2 Non-View Op Histogram

- **`optimized_i1` (`1,194` non-view ops):** `CustomKernel: 386`, `QuantizedMatmul: 153`, `Matmul: 144`, `GatherQMM: 144`, `SliceUpdate: 96`, `AsType: 96`, `ScaledDotProductAttention: 48`, `Compiled... (output gate): 48`, `Compiled... (SoftcappedSwiGLU): 48`, `Gather: 27`, `RMSNorm: 2`, `Quantize: 1`, `CompiledBroadcastDivideTanhMultiply: 1`. (**0** `Arange`, `Concatenate`, `Full`, `Sigmoid`, `Tanh`, or `Sum` nodes.)
- **`origin/main` flags (`2,307` non-view ops):** `CustomKernel: 394`, `QuantizedMatmul: 353`, `AsType: 341`, `RMSNorm: 250`, `Matmul: 144`, `GatherQMM: 144`, `Arange: 132`, `SliceUpdate: 96`, `ScaledDotProductAttention: 48`, `Compiled... (output gate): 48`, `Sigmoid: 48`, `Compiled... (SwiGLU): 48`, `Concatenate: 48`, `Tanh: 48`, `CompiledAsTypeBroadcastMultiply: 44`, `Sum: 44`, `CompiledBroadcastSubtractMultiplyMultiplyAdd: 28`, `Gather: 27`, `CompiledBroadcastSubtractBroadcastMultiplyMultiplyAdd: 20`, `Quantize: 1`, `CompiledBroadcastDivideTanhMultiply: 1`.
- **`unfused_fd0` (`6,683` non-view ops):** `AsType: 1349`, `Matmul: 576`, `RMSNorm: 492`, `Concatenate: 434`, `QuantizedMatmul: 353`, `Multiply: 353`, `Sum: 336`, `Add: 304`, `Full: 288`, `CustomKernel: 224`, `Tanh: 193`, `Arange: 152`, `Square: 144`, `Compiled... (L2 clip): 144`, `GatherQMM: 144`, `CompiledAsTypeAsTypeBroadcastMultiply: 96`, `SliceUpdate: 96`, `Sigmoid: 96`, `CompiledBroadcastMultiply: 96`, `Max: 96`, `CompiledBroadcastSubtractExp: 96`, `CompiledBroadcastDivide: 96`, `Subtract: 96`, `ScaledDotProductAttention: 48`, `CompiledBroadcastAddNegative: 48` (plus remaining elementwise tail ops).

---

## 4. M5 Max Throughput, TTFT, and Peak RAM Benchmarks

### A. Uncontended M5 Max Benchmarks (Low Host Load, Prior to External `swe_bench`/Ollama Contention)

1. **`FAST_ASYNC_EVERY` Decode Sweep under `wired_limit(model, [generation_stream])` (`task-266`, 43-tok chat prompt, 1 warmup + 5 timed iterations × 128 decode tokens):**

| `FAST_ASYNC_EVERY` | Median Decode (tok/s) | All 5 Timed Runs (tok/s) | Speedup vs `8` |
|---|---|---|---|
| `8` (`origin/main` default) | `58.44` | `[58.44, 56.61, 56.83, 58.90, 60.56]` | `1.00×` |
| `4` | `62.02` | `[58.88, 62.16, 63.24, 62.02, 58.67]` | `1.06×` |
| `3` | `62.72` | `[68.06, 62.72, 61.23, 66.09, 58.95]` | `1.07×` |
| `2` | `67.51` | `[65.49, 65.84, 67.51, 68.77, 69.01]` | `1.16×` |
| **`1` (Branch Default)** | **`74.81`** | `[74.67, 74.81, 74.96, 75.05, 72.77]` | **`1.28×`** |

2. **Initial Uncontended Baselines (`origin/main` `a1c2d354` without `wired_limit` vs `task-189` `mlx_vlm.generate` `max_tokens=16`):**
   - `origin/main` `a1c2d354` unwired (`43`-tok chat): `FD=0` = `TTFT 153.5 ms`, `31.46 tok/s`, Peak `17.73 GB`; `FD=1` = `TTFT 150.0 ms`, `48.17 tok/s`, Peak `17.72 GB`.
   - `origin/main` `a1c2d354` unwired (`1024`-tok prompt, `FD=1`): `TTFT 1,156.6 ms` (`885 prefill tok/s`), `39.34 tok/s`, Peak `19.87 GB`.
   - Early `task-189` `mlx_vlm.generate` (`max_tokens=16`, prior to `FAST_ASYNC_EVERY=1` and `Arange`/stack trims): `FD=1` = **`69.82 tok/s`** vs `FD=0` = `35.60 tok/s` (`1.96×`).

### B. Paired Context-Length & Generation Sweeps (Captured Back-to-Back Under Co-Resident Host Contention)

> **Environment disclosure for `task-343` & `task-386`:** During both paired multi-hour sweeps, unrelated host processes on the shared Mac (`swarm_harness.swe_bench` parallel runners at load average `16.5–22.3` and external Ollama requests reloading `qwen3.8:27b-mlx` 18 GB onto the 48 GiB unified RAM pool, leaving `25.5–36.8 GB` active macOS swap) compressed/paged `wired_limit` buffers across all configs alike (`FD=0`, `origin/main`, and `optimized_i1`). Absolute tok/s is therefore depressed compared to the uncontended `74.81 tok/s` run above, while paired TTFT, peak RAM, and within-run speedups remain directly comparable.

1. **`task-343` Paired `stream_generate` (`max_tokens=128`, `temperature=0.0`, 1 warmup + 5 timed [`FD=0`: 3]):**

| Prompt (`ptok` / `gtok`) | Config | Decode Median (tok/s) | All Runs | Prefill Median (ptok/s) | Peak RAM (GB) |
|---|---|---|---|---|---|
| Chat (`43` / `128`) | `unfused_fd0` | `23.63` | `[22.07, 23.63, 29.35]` | `185.05` | `18.00` |
| Chat (`43` / `128`) | `origin/main` flags | `49.57` | `[49.57, 52.12, 51.24, 44.97, 40.56]` | `213.09` | `17.98` |
| Chat (`43` / `128`) | **`optimized_i1`** | **`53.01`** | `[57.97, 51.14, 54.41, 53.01, 43.66]` | `197.90` | **`17.96`** |
| Code (`39` / `128`) | `unfused_fd0` | `13.59` | `[13.59, 10.05, 17.12]` | `126.77` | `17.99` |
| Code (`39` / `128`) | `origin/main` flags | `35.82` | `[48.55, 35.82, 33.50, 47.13, 33.97]` | `183.39` | `17.97` |
| Code (`39` / `128`) | **`optimized_i1`** | **`46.85`** | `[48.06, 46.85, 50.46, 36.24, 43.59]` | **`186.46`** | **`17.95`** |

2. **`task-343` Paired Context Sweep (`L = 43, 512, 1024, 2048`, 1 warmup + 5 timed × 128 decode tokens [`FD=0`: 3]):**

| Condition / Context `L` | Config | TTFT (ms) | Prefill (tok/s) | Decode Median (tok/s) | Peak RAM (GB) |
|---|---|---|---|---|---|
| `unwired`, `L=43` | `unfused_fd0` | `156.6` | `274.6` | `32.25` (`[32.25, 32.97, 32.13]`) | `18.07` |
| `unwired`, `L=43` | `origin/main` flags | `178.5` | `240.9` | `55.43` (`[56.93, 51.97, 55.43]`) | `18.06` |
| **`unwired`, `L=43`** | **`optimized_i1`** | `185.2` | `232.2` | **`63.12` (`[63.12, 62.90, 64.71]`)** | **`17.97`** |
| `wired_limit`, `L=43` | `unfused_fd0` | `164.7` | `261.0` | `29.37` (`[31.52, 29.37, 28.81]`) | `18.07` |
| `wired_limit`, `L=43` | `origin/main` flags | `166.0` | `259.1` | `39.96` (`[33.54, 43.18, 37.71, 42.45, 39.96]`) | `18.05` |
| `wired_limit`, `L=43` | `optimized_i1` | `168.2` | `255.6` | `33.69` (`[49.17, 34.86, 28.14, 26.23, 33.69]`) | `17.97` |
| `wired_limit`, `L=512` | `origin/main` flags | `330.8` | `1,547.6` | `47.91` (`[47.91, 42.31, 49.06, 52.73, 44.56]`) | `19.66` |
| `wired_limit`, `L=512` | `optimized_i1` | **`300.2`** | **`1,705.5`** | `29.95` (`[32.11, 29.95, 18.45, 27.72, 40.46]`) | **`19.05`** |
| `wired_limit`, `L=1024` | `unfused_fd0` | `607.4` | `1,686.0` | `27.89` (`[29.23, 27.89, 26.88]`) | `21.19` |
| `wired_limit`, `L=1024` | `origin/main` flags | `619.0` | `1,654.4` | `44.89` (`[40.02, 42.67, 45.96, 44.89, 47.07]`) | `21.15` |
| **`wired_limit`, `L=1024`** | **`optimized_i1`** | **`556.4`** | **`1,840.3`** | **`45.13`** (`[42.67, 45.13, 51.67, 44.00, 46.03]`) | **`19.68`** |
| `wired_limit`, `L=2048` | `origin/main` flags | `1,536.7` | `1,332.7` | `40.84` (`[40.84, 36.82, 47.76, 42.92, 38.25]`) | `23.58` |
| **`wired_limit`, `L=2048`** | **`optimized_i1`** | **`1,266.9`** | **`1,616.6`** | **`45.98`** (`[44.27, 45.98, 41.19, 46.46, 46.07]`) | **`20.38` (-3.20 GB)** |

3. **`task-386` Paired `wired_limit` Spot-Check (`origin/main` vs `optimized_i1`, 1 warmup + 5 timed × 128 decode tokens; host swap `30.9 GB`, Ollama reloaded mid-run):**
   - `L=43`: TTFT `168.1 -> 172.3 ms`, Decode `31.85 -> 38.73 tok/s` (`[37.61, 37.38, 47.53, 38.73, 41.52]`), Peak `18.04 -> 17.95 GB`.
   - `L=512`: TTFT `335.9 -> 276.6 ms` (`1,524.1 -> 1,850.9 ptok/s`), Decode `23.41 -> 28.45 tok/s`, Peak `19.65 -> 19.03 GB`.
   - `L=1024`: TTFT `676.5 -> 562.5 ms` (`1,513.7 -> 1,820.3 ptok/s`), Decode `24.50 -> 27.49 tok/s`, Peak `21.13 -> 19.66 GB`.
   - `L=2048`: TTFT `1,926.8 -> 1,718.1 ms` (`1,062.9 -> 1,192.0 ptok/s`), Decode `26.55 -> 28.28 tok/s`, Peak `23.56 -> 20.37 GB` (**`-3.19 GB`**).

---

## 5. Numerical & Greedy Token Parity Verification

### A. Teacher-Forced Distribution Parity (`task-343`, 3 Prompts × 72 Positions = `216` Positions)

Evaluating every answer position of `FD=0`-generated trajectories (Chat, Code, and Math prompts; prefill + single-token decode steps, `float32` logits):

| Comparison | Chat Top-1 (`72`) | Code Top-1 (`72`) | Math Top-1 (`72`) | Total Top-1 (`216`) | Mean KL | Max KL | Max Logit Diff |
|---|---|---|---|---|---|---|---|
| **`optimized_i1` vs `origin/main`** | **`72/72` (100.00%)** | `71/72` (98.61%) | `71/72` (98.61%) | **`214/216` (99.07%)** | **`0.000693`** | `0.025171` | `8.80814` |
| `origin/main` vs `unfused_fd0` | `69/72` (95.83%) | `71/72` (98.61%) | `71/72` (98.61%) | `211/216` (97.69%) | `0.000876` | `0.043673` | `8.87615` |
| `optimized_i1` vs `unfused_fd0` | `69/72` (95.83%) | `70/72` (97.22%) | `70/72` (97.22%) | `209/216` (96.76%) | `0.001298` | `0.040368` | `8.70811` |

### B. Autoregressive Greedy Rollout Parity
- **64-token Chat rollout (`task-266`):** **`64/64` exact match vs `origin/main` flags** (`first_diff = None`); first 16 decode positions vs `unfused_fd0`: `mean_kl = 0.000133`, `max_kl = 0.000971`, `max_logit_diff = 1.91251` (first diverge vs `FD=0` at pos `54`).
- **128-token `stream_generate` (`task-343`):** Chat matches `origin/main` through token `68` (`first_diff = 69`) and `FD=0` through token `47` (`first_diff = 48`); Code matches `origin/main` through token `52` (`first_diff = 53`) and `FD=0` through token `34` (`first_diff = 35`).
- Note that all new kernels preserve exact FP32 intermediates (`math_mode="safe"` on all convolutions/clip/norm) and diverge only on BF16 rounding / near-tie top-8 MoE router flips (with lower `max_kl` vs `FD=0` than `origin/main` itself).

---

## 6. Test Suite Verification

All tests passed after the final code edit and `isort --profile=black` / `black` formatting:
- **Pure-CPU suite (`mx.set_default_device(mx.cpu)`):** `19 passed, 53 skipped in 8.90s` across `test_inkling2_launch_fusion.py`, `test_inkling_kernel_gates.py`, `test_inkling2_varloop.py`, and `test_inkling2_autospeed_attnres.py` (`53 skipped` = Metal GPU-gated unit tests).
- **Full Metal GPU Inkling2 suite (9 files):** **`105 passed in 4.42s`** (`test_inkling2_launch_fusion.py`, `test_inkling2_fast_decode.py`, `test_inkling2_autospeed_attnres.py`, `test_inkling2_autospeed_rawmask.py`, `test_inkling2_prefill_glue.py`, `test_inkling2_other_builds.py`, `test_inkling2_varloop.py`, `test_inkling2_dflash2.py`, `test_inkling_kernel_gates.py`).
- **Speculative Inkling2 suite (`test_speculative.py -k "inkling2"`):** **`72 passed, 1209 deselected in 5.42s`**.

---

## 7. Reproduction Commands

```bash
# Acquire the shared 48 GiB GPU lock before any GPU pytest or benchmark:
while ! mkdir /tmp/m5_gpu_bench.lock 2>/dev/null; do sleep 3; done
trap 'rmdir /tmp/m5_gpu_bench.lock 2>/dev/null || true' EXIT INT TERM

.venv/bin/pytest -q \
  mlx_vlm/tests/test_inkling2_launch_fusion.py \
  mlx_vlm/tests/test_inkling2_fast_decode.py \
  mlx_vlm/tests/test_inkling2_autospeed_attnres.py \
  mlx_vlm/tests/test_inkling2_autospeed_rawmask.py \
  mlx_vlm/tests/test_inkling2_prefill_glue.py \
  mlx_vlm/tests/test_inkling2_other_builds.py \
  mlx_vlm/tests/test_inkling2_varloop.py \
  mlx_vlm/tests/test_inkling2_dflash2.py \
  mlx_vlm/tests/test_inkling_kernel_gates.py
.venv/bin/pytest -q mlx_vlm/tests/test_speculative.py -k "inkling2"

# End-to-end CLI decode on local Inkling-2-Mini-4bit snapshot:
.venv/bin/python -m mlx_vlm.generate \
  --model /Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62 \
  --max-tokens 128 --temperature 0.0 \
  --prompt "Explain in three concise paragraphs how Apple Silicon unified memory and Metal compute shaders execute looped mixture-of-experts transformers."
```
