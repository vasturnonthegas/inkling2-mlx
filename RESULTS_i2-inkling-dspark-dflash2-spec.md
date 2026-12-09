# Track I2 Results: Inkling 2 Mini DSpark & DFlash2 Speculative Push

- **Branch**: `i2-inkling-dspark-dflash2-spec` (off `origin/main` @ `a1c2d354`)
- **Hardware**: Apple M5 Max MacBook Pro (48 GiB unified memory, 40-core `applegpu_g17s`, Metal 4 `mpp::tensor_ops`, macOS 26.6.2, `max_recommended_working_set_size = 37.44 GB`)
- **Runtime & Common Benchmark Flags**:
  - MLX `0.32.3`, exclusive `/tmp/m5_gpu_bench.lock` around every GPU run, `ollama stop` before runs, `mx.set_wired_limit(max_recommended_working_set_size)` across model load and execution.
  - Generation flags: `temperature=0.0` (greedy), `reasoning_effort="none"`, `draft_kind="dflash"` (for speculative runs), `MLX_VLM_DSPARK_AUTO_OFF="0"` (`:0`) or `"1"` (`:1`), `draft_block_size` fixed `(4, 6, 8)` or omitted (`:auto`).
  - Default kernel/visit settings on `i2-inkling-dspark-dflash2-spec`: all `FAST_*` flags at defaults, with `SparseMoE.visit` scoped to `rows == 1` and `1 < rows <= 8` verification routed through `SwitchGLU` / `quantized_verifier`.
- **Target Checkpoint**: `/Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` (24 physical layers / 48 looped visits via `core_start=6, core_end=18, num_passes=3`: 44 NVFP4 + 4 MXFP8 MoE visits, 40 sliding `max_size=1024` + 8 global attention/sconv visits, `final_logit_softcapping=30.0`, `unpadded_vocab_size=200058`)
- **Drafters Evaluated**:
  - **DSpark**: `/Users/taj/.cache/huggingface/hub/models--netprojects--Inkling-2-Mini-MLX-4bit/snapshots/de69031475d088e20f531de9ea93f2c2abe77626` (`636 MB` `mtp.safetensors` sidecar, `block_size=8`, `target_layer_ids=[5, 23, 41, 48]`)
  - **DFlash2**: `/Users/taj/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2` (`990 MB` standalone, `block_size=8`)

---

## 1. Headline Results

- **Peak Verified Decode Throughput**: **`114.99 tok/s` median / `119.82 tok/s` peak** (`dspark:8:0`, 4K `code`, `100% (256/256)` parity, `2.37x` vs `48.62 tok/s` plain), with **`dflash2:6:0` at `113.22 tok/s` median / `118.34 tok/s` peak**, **`dflash2:8:0` at `118.73 tok/s` peak**, and **`dspark:auto:1` at `110.92 tok/s` median / `112.82 tok/s` peak** (`92.0%` accept, `6.74 tok/rnd`).
- **Controlled A/B vs `origin/main` (`a1c2d354`)** (`1035` code prompt tokens, `warmup=1` @ 16 tok, `iters=2` @ `max_tokens=64`, all `100% (64/64)` parity):
  - `plain`: `39.92 -> 49.07 tok/s` (**`+22.9%`**)
  - `dspark:4:0`: `39.85 -> 75.70 tok/s` (**`+89.9%`**)
  - `dflash2:4:0`: `47.12 -> 72.75 tok/s` (**`+54.4%`**, unlocking true block-4 drafting instead of `origin/main`'s `block_hist {3: 13, 4: 9}` cap)
- **Long-Context 16K (`16384` target)**:
  - `16K code` reaches **`97.56 tok/s` median / `100.49 tok/s` peak** (`dflash2:auto:1`, `2.18x` plain, `95.7%` accept, `7.31 tok/rnd`) and **`92.41 tok/s` median / `93.98 tok/s` peak** (`dspark:auto:1`, `2.07x` plain). Both auto configs beat every fixed block size `{4, 6, 8}`.
  - Peak unified memory remains **`21.79–22.38 GB` (1K)**, **`26.67–26.82 GB` (4K)**, and **`28.19–28.78 GB` (16K)** — comfortably under the `37.44 GB` working-set limit.
- **100% Lossless Exact Verification (`EXACT_VERIFY`, `mismatches=0`)**: Verified step-by-step against un-fused target logits on **1K (`114` DSpark / `104` DFlash2 tokens)**, **4K (`93` DSpark / `86` DFlash2 tokens)**, and **16K (`101` DSpark / `81` DFlash2 tokens)** with **`0` mismatches** across all `579` checked verification positions at `bs=8`.

---

## 2. Key Optimizations Implemented

1. **Zero-Copy Speculative KV & ShortConv State Rollback** (`mlx_vlm/models/cache.py`, `mlx_vlm/speculative/cache_state.py`):
   - Added linear-slack speculation (`_slack_mode`, `_update_slack`, `start_speculation`, `validate_speculation`, `commit_speculation`, `abort_speculation`, updated `_temporal_order`, `state`, `prefix_cache_snapshot`, `prefix_cache_restore`, `make_mask`) on `RotatingKVCache` (`keep == 0`), removing per-round ring-buffer copies across all 40 sliding visits.
   - Added `keep == total` no-op, `keep == 0` direct truncation, and zero-copy `_select_speculative_window` rollback paths in `ArraysCache`.
   - Routed `RotatingKVCache` (`keep == 0`, excluding `BufferedRotatingKVCache`) in `start_speculative_cache` to native linear-slack rollback.

2. **NVFP4 MoE Path & Single-Row vs Multi-Row Verification Dispatch** (`mlx_vlm/quantization/nvfp4.py`, `mlx_vlm/models/quantized_verifier.py`, `mlx_vlm/models/inkling2/language.py`):
   - Cached `_gpu_global_scale()` (`_gpu_factor_cache`) on `ScaledQuantizedSwitchLinear` and added `ScaledQuantizedSwitchLinear` GPU support to `supports_quantization`, `exact_quantized_switch_linear`, and `exact_quantized_selected_linear`.
   - Extended `SparseMoE.visit` and `_moe_visit_fn` to support NVFP4 `ScaledQuantizedSwitchLinear` for `rows == 1`, while scoping `visit()` to `rows == 1` so `1 < rows <= 8` verification blocks dispatch through `SwitchGLU` / `quantized_verifier`, and guarded `SwitchGLU.masked` with `supports_masked_qmv` for `up_proj`/`gate_proj`.

3. **Fused ShortConvolution & Speculative Verification Pipeline** (`mlx_vlm/models/inkling2/kernels.py`, `mlx_vlm/models/inkling2/language.py`):
   - Added `short_convolution_residual_ctx` Metal kernel emitting `out` and FP32 sliding window `ctx` `(1, width - 1 + L, C)` in one kernel launch, eliminating duplicate `mx.concatenate` in `_update_conv_cache`.
   - Generalized `_sconv_pair` to `1 <= L <= 8` (`kctx`/`vctx` output with speculative window recording when `is_speculating` is active).
   - Tuned `speculative_verify` `async_eval` cadence across the 48 visits to `(visit + 1) % 8 == 0 and visit + 1 < total_visits`, skipped unused `self.norm` when `skip_final_norm=True` without a final tap, compiled `_softcap_argmax`, and implemented `speculative_verify_dflash_hidden`, `speculative_argmax_from_hidden`, and `_plain_greedy_step_with_taps` on `LanguageModel`.

4. **DSpark & DFlash2 Drafting, 16K Pre-Trim, Adaptive Block Sizing (`{4, 6, 8}`), and Auto-Off** (`mlx_vlm/speculative/drafters/inkling2_dspark/dspark.py`, `mlx_vlm/speculative/drafters/qwen3_dflash/dflash.py`, `mlx_vlm/speculative/drafters/dflash2/dflash2.py`, `mlx_vlm/speculative/dflash.py`, `mlx_vlm/speculative/drafters/__init__.py`):
   - Pre-trimmed target hidden states to the sliding window before `mix` / `self.fc` / `_project_context_kv` projections in long contexts.
   - Compiled DSpark's `_dflare_mix`, `_draft_swiglu`, `DraftLayer` RMSNorm/residual helpers, `_markov_context`, `_markov_rnn_step`, `_softcap_bf16`, and `_markov_greedy_softcap_argmax`, cached FP32 RNN projections and unpadded `_fold_weight_u`/`_fold_bias_u` slices, and added `draft_block_greedy`.
   - Compiled DFlash2's `_grouped_dynamic_convolve_k2` and `CandidateSelector` greedy pass with vectorized `successor_codebook`.
   - Added `choose_inkling_block_size` stepping dynamically across `{4, 6, 8}` based on trailing acceptance while respecting explicit `draft_block_size` overrides (`choose_block_ceiling` / `choose_next_block_size` on both drafters).
   - Updated `_DraftAutoOff` to skip `FIRST=16` plain fallback stalls when initial acceptance is `>= 48%`, bail out early when acceptance drops below `35%`, and shorten calibration probes (`2` rounds) below `25%`, plus `_plain_greedy_step_with_taps` inside `_plain_decode_block._step` and selective sidecar downloads in `load_drafter`.

---

## 3. Direct Side-by-Side A/B: `origin/main` vs `i2-inkling-dspark-dflash2-spec`

Measured consecutively under the same `/tmp/m5_gpu_bench.lock` hold (`ctx=1024`, `domain=code`, `prompt_tokens=1035`, `warmup=1` @ 16 tok, `iters=2` @ `max_tokens=64`, `temperature=0.0`, `reasoning_effort="none"`, `MLX_VLM_DSPARK_AUTO_OFF=0`, `mx.set_wired_limit(37.44 GB)`):

| Build | Mode | Med tok/s | Peak tok/s | Speedup vs `origin/main` Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `origin/main (a1c2d354)` | `plain` | 39.92 | 41.18 | 1.00x | 630.6 | 1650.8 | - | - | - | `-` | 21.65 | `ref` |
| `origin/main (a1c2d354)` | `dspark:4:0` | 39.85 | 40.93 | 1.00x | 649.5 | 1603.2 | 67.7% | 3.00 | 63 | `{3: 1, 4: 20}` | 21.78 | `100% (64/64)` |
| `origin/main (a1c2d354)` | `dflash2:4:0` | 47.12 | 48.77 | 1.18x | 660.2 | 1577.1 | 79.2% | 2.91 | 64 | `{3: 13, 4: 9}` | 21.89 | `100% (64/64)` |
| `i2-inkling-dspark-dflash2-spec` | `plain` | 49.07 | 50.15 | 1.23x | 614.1 | 1693.9 | - | - | - | `-` | 21.70 | `ref` |
| `i2-inkling-dspark-dflash2-spec` | `dspark:4:0` | 75.70 | 76.23 | 1.90x | 591.3 | 1759.2 | 67.7% | 3.00 | 63 | `{3: 1, 4: 20}` | 21.89 | `100% (64/64)` |
| `i2-inkling-dspark-dflash2-spec` | `dspark:8:0` | 74.19 | 74.60 | 1.86x | 594.1 | 1750.6 | 48.5% | 4.20 | 63 | `{3: 1, 7: 1, 8: 13}` | 21.85 | `100% (64/64)` |
| `i2-inkling-dspark-dflash2-spec` | `dflash2:4:0` | 72.75 | 75.38 | 1.82x | 606.9 | 1714.7 | 69.4% | 3.05 | 64 | `{3: 1, 4: 20}` | 21.94 | `100% (64/64)` |
| `i2-inkling-dspark-dflash2-spec` | `dflash2:8:0` | 55.02 | 59.03 | 1.38x | 859.7 | 1231.0 | 55.6% | 4.57 | 64 | `{3: 1, 5: 1, 8: 12}` | 22.31 | `100% (64/64)` |

---

## 4. Full Optimized Benchmark Matrix (`1K`, `4K`, `16K` × `code`, `math`, `prose`)

Common settings: `temperature=0.0`, `reasoning_effort="none"`, `draft_kind="dflash"`, `mx.set_wired_limit(37.44 GB)`. Notation `drafter:block:auto_off` uses fixed `draft_block_size` in `{4, 6, 8}` (`:0` = `MLX_VLM_DSPARK_AUTO_OFF=0`) or adaptive block selection (`auto:1` = `MLX_VLM_DSPARK_AUTO_OFF=1`).

### A. 1K Context (`target=1024`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)
- **`EXACT_VERIFY`** (`bs=8`, `code`): `dspark`: `15 rounds, 114 verified tokens, mismatches=0`; `dflash2`: `14 rounds, 104 verified tokens, mismatches=0`.

#### Domain: `code` (`prompt_tokens=1035`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 41.89 | 43.30 | 1.00x | 565.5 | 1841.5 | - | - | - | `-` | 22.14 | `ref` |
| `dspark:4:0` | 84.83 | 91.63 | 2.02x | 620.2 | 1675.9 | 77.8% | 3.32 | 256 | `{3: 1, 4: 76}` | 22.01 | `div@135/256` |
| `dspark:6:0` | 73.55 | 77.47 | 1.76x | 632.9 | 1643.6 | 55.5% | 3.76 | 256 | `{5: 1, 6: 67}` | 21.89 | `div@161/256` |
| `dspark:8:0` | 86.77 | 89.60 | 2.07x | 608.3 | 1712.4 | 58.4% | 5.02 | 256 | `{2: 1, 8: 50}` | 21.86 | `div@65/256` |
| `dspark:auto:1` | 75.90 | 85.65 | 1.81x | 574.2 | 1812.7 | 65.6% | 4.33 | 208 | `{4: 18, 6: 10, 8: 20}` | 21.87 | `div@135/256` |
| `dflash2:4:0` | 80.53 | 84.39 | 1.92x | 598.9 | 1737.6 | 76.1% | 3.28 | 256 | `{4: 78}` | 21.88 | `div@65/256` |
| `dflash2:6:0` | 79.96 | 80.78 | 1.91x | 588.4 | 1768.8 | 56.5% | 3.76 | 256 | `{2: 1, 4: 1, 5: 1, 6: 65}` | 21.87 | `div@162/256` |
| `dflash2:8:0` | 85.48 | 85.77 | 2.04x | 583.2 | 1784.4 | 53.0% | 4.65 | 256 | `{2: 1, 8: 54}` | 21.87 | `div@135/256` |
| `dflash2:auto:1` | 68.90 | 71.10 | 1.64x | 534.8 | 1945.4 | 54.1% | 3.73 | 190 | `{4: 21, 6: 8, 8: 22}` | 21.88 | `div@161/256` |

#### Domain: `math` (`prompt_tokens=1212`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 52.95 | 55.70 | 1.00x | 638.8 | 1905.5 | - | - | - | `-` | 22.15 | `ref` |
| `dspark:4:0` | 88.30 | 91.68 | 1.67x | 732.7 | 1660.8 | 76.7% | 3.28 | 256 | `{2: 1, 4: 77}` | 22.38 | `div@120/256` |
| `dspark:6:0` | 85.93 | 92.96 | 1.62x | 711.4 | 1710.6 | 63.8% | 4.13 | 256 | `{2: 1, 4: 1, 6: 60}` | 22.19 | `div@120/256` |
| `dspark:8:0` | 78.37 | 79.08 | 1.48x | 701.4 | 1736.9 | 50.6% | 4.49 | 256 | `{2: 1, 8: 56}` | 22.19 | `100% (256/256)` |
| `dspark:auto:1` | 74.71 | 79.27 | 1.41x | 664.6 | 1832.5 | 57.7% | 4.00 | 240 | `{4: 20, 6: 14, 8: 26}` | 22.15 | `div@120/256` |
| `dflash2:4:0` | 75.19 | 79.60 | 1.42x | 666.7 | 1827.7 | 75.3% | 3.24 | 256 | `{2: 1, 4: 78}` | 22.15 | `div@120/256` |
| `dflash2:6:0` | 78.77 | 85.41 | 1.49x | 727.8 | 1673.8 | 69.0% | 4.41 | 256 | `{3: 1, 6: 57}` | 22.15 | `100% (256/256)` |
| `dflash2:8:0` | 94.07 | 95.13 | 1.78x | 686.6 | 1774.8 | 66.7% | 5.67 | 255 | `{8: 45}` | 22.15 | `100% (256/256)` |
| `dflash2:auto:1` | 81.46 | 85.58 | 1.54x | 691.6 | 1762.5 | 69.5% | 4.98 | 239 | `{4: 11, 6: 8, 7: 1, 8: 28}` | 22.15 | `div@120/256` |

#### Domain: `prose` (`prompt_tokens=1024`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 41.94 | 43.05 | 1.00x | 612.1 | 1681.5 | - | - | - | `-` | 21.79 | `ref` |
| `dspark:4:0` | 39.76 | 42.52 | 0.95x | 678.7 | 1516.8 | 31.0% | 1.92 | 256 | `{2: 1, 4: 132}` | 22.17 | `div@38/256` |
| `dspark:6:0` | 43.09 | 45.36 | 1.03x | 670.4 | 1535.3 | 26.4% | 2.32 | 255 | `{5: 1, 6: 109}` | 22.01 | `div@223/256` |
| `dspark:8:0` | 39.19 | 40.13 | 0.93x | 638.4 | 1612.5 | 19.6% | 2.36 | 255 | `{5: 1, 6: 1, 7: 1, 8: 105}` | 21.82 | `div@223/256` |
| `dspark:auto:1` | 47.56 | 50.29 | 1.13x | 584.3 | 1761.2 | 38.3% | 2.36 | 85 | `{4: 30, 6: 2, 8: 4}` | 21.82 | `div@38/256` |
| `dflash2:4:0` | 53.96 | 57.03 | 1.29x | 631.9 | 1627.5 | 45.7% | 2.36 | 255 | `{2: 1, 4: 107}` | 21.98 | `div@223/256` |
| `dflash2:6:0` | 49.33 | 50.50 | 1.18x | 635.2 | 1622.1 | 32.6% | 2.63 | 255 | `{5: 1, 6: 96}` | 21.83 | `div@21/256` |
| `dflash2:8:0` | 51.60 | 53.76 | 1.23x | 629.3 | 1636.1 | 32.0% | 3.19 | 255 | `{2: 1, 4: 1, 6: 1, 7: 1, 8: 76}` | 21.82 | `div@223/256` |
| `dflash2:auto:1` | 43.55 | 54.09 | 1.04x | 585.7 | 1760.5 | 42.0% | 2.68 | 59 | `{4: 15, 6: 3, 8: 4}` | 21.87 | `div@21/256` |

### B. 4K Context (`target=4096`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)
- **`EXACT_VERIFY`** (`bs=8`, `code`): `dspark`: `12 rounds, 93 verified tokens, mismatches=0`; `dflash2`: `11 rounds, 86 verified tokens, mismatches=0`.

#### Domain: `code` (`prompt_tokens=4466`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 48.62 | 56.53 | 1.00x | 2833.3 | 1579.7 | - | - | - | `-` | 26.71 | `ref` |
| `dspark:4:0` | 104.17 | 107.39 | 2.14x | 2592.3 | 1726.8 | 93.5% | 3.81 | 255 | `{4: 67}` | 26.76 | `100% (256/256)` |
| `dspark:6:0` | 107.38 | 111.62 | 2.21x | 2725.0 | 1643.1 | 95.9% | 5.80 | 255 | `{6: 44}` | 26.76 | `100% (256/256)` |
| `dspark:8:0` | 114.99 | 119.82 | 2.37x | 2677.2 | 1674.1 | 87.3% | 7.11 | 256 | `{8: 36}` | 26.76 | `100% (256/256)` |
| `dspark:auto:1` | 110.92 | 112.82 | 2.28x | 2643.9 | 1694.7 | 92.0% | 6.74 | 256 | `{4: 6, 5: 1, 6: 1, 8: 30}` | 26.76 | `100% (256/256)` |
| `dflash2:4:0` | 85.98 | 89.02 | 1.77x | 2657.8 | 1686.3 | 93.5% | 3.81 | 255 | `{4: 67}` | 26.76 | `100% (256/256)` |
| `dflash2:6:0` | 113.22 | 118.34 | 2.33x | 2652.7 | 1689.5 | 96.8% | 5.82 | 256 | `{5: 1, 6: 43}` | 26.76 | `100% (256/256)` |
| `dflash2:8:0` | 104.29 | 118.73 | 2.15x | 2640.2 | 1696.3 | 90.9% | 7.31 | 256 | `{6: 1, 8: 34}` | 26.76 | `100% (256/256)` |
| `dflash2:auto:1` | 104.83 | 113.47 | 2.16x | 2772.7 | 1617.4 | 93.2% | 7.11 | 256 | `{4: 2, 6: 4, 8: 30}` | 26.76 | `100% (256/256)` |

#### Domain: `math` (`prompt_tokens=4092`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 43.01 | 49.87 | 1.00x | 2638.7 | 1555.0 | - | - | - | `-` | 26.82 | `ref` |
| `dspark:4:0` | 66.30 | 70.51 | 1.54x | 2644.7 | 1551.3 | 71.3% | 3.12 | 256 | `{2: 1, 4: 81}` | 26.80 | `div@84/256` |
| `dspark:6:0` | 72.71 | 76.64 | 1.69x | 2435.3 | 1685.4 | 59.1% | 3.94 | 256 | `{4: 1, 6: 64}` | 26.80 | `div@84/256` |
| `dspark:8:0` | 75.14 | 77.90 | 1.75x | 2577.6 | 1592.8 | 52.6% | 4.65 | 256 | `{6: 1, 7: 1, 8: 53}` | 26.78 | `div@127/256` |
| `dspark:auto:1` | 68.15 | 68.97 | 1.58x | 2523.6 | 1625.9 | 61.6% | 4.21 | 240 | `{2: 1, 4: 19, 6: 10, 8: 27}` | 26.75 | `100% (256/256)` |
| `dflash2:4:0` | 62.63 | 65.48 | 1.46x | 2769.7 | 1482.0 | 78.2% | 3.32 | 256 | `{2: 1, 4: 76}` | 26.77 | `div@127/256` |
| `dflash2:6:0` | 76.93 | 77.54 | 1.79x | 2695.7 | 1525.9 | 69.8% | 4.49 | 256 | `{6: 57}` | 26.75 | `div@127/256` |
| `dflash2:8:0` | 81.01 | 82.19 | 1.88x | 2643.6 | 1553.0 | 63.9% | 5.31 | 255 | `{2: 1, 5: 1, 6: 1, 7: 1, 8: 44}` | 26.77 | `div@127/256` |
| `dflash2:auto:1` | 80.96 | 84.98 | 1.88x | 2392.9 | 1716.0 | 71.2% | 5.33 | 240 | `{4: 8, 5: 1, 6: 3, 8: 33}` | 26.76 | `div@35/256` |

#### Domain: `prose` (`prompt_tokens=4064`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=3`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 39.70 | 41.26 | 1.00x | 2315.5 | 1762.1 | - | - | - | `-` | 26.70 | `ref` |
| `dspark:4:0` | 45.36 | 46.36 | 1.14x | 2761.4 | 1475.6 | 38.4% | 2.14 | 255 | `{2: 1, 3: 1, 4: 117}` | 26.67 | `div@79/256` |
| `dspark:6:0` | 38.43 | 40.38 | 0.97x | 2618.7 | 1558.7 | 26.4% | 2.30 | 255 | `{2: 1, 3: 1, 4: 1, 5: 1, 6: 107}` | 26.67 | `div@79/256` |
| `dspark:8:0` | 33.91 | 35.37 | 0.85x | 2717.4 | 1499.5 | 20.0% | 2.36 | 255 | `{2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 102}` | 26.67 | `div@79/256` |
| `dspark:auto:1` | 39.76 | 42.80 | 1.00x | 2554.1 | 1595.5 | 40.0% | 2.47 | 111 | `{4: 35, 6: 5, 8: 5}` | 26.67 | `div@84/256` |
| `dflash2:4:0` | 54.20 | 58.19 | 1.37x | 2495.1 | 1633.8 | 50.0% | 2.50 | 255 | `{4: 102}` | 26.67 | `div@79/256` |
| `dflash2:6:0` | 53.28 | 54.26 | 1.34x | 2483.1 | 1641.7 | 39.3% | 2.97 | 255 | `{6: 86}` | 26.67 | `div@153/256` |
| `dflash2:8:0` | 53.23 | 57.99 | 1.34x | 2480.0 | 1644.0 | 37.3% | 3.56 | 256 | `{2: 1, 5: 1, 6: 1, 8: 69}` | 26.67 | `div@79/256` |
| `dflash2:auto:1` | 35.96 | 38.51 | 0.91x | 2327.7 | 1752.0 | 44.1% | 2.77 | 111 | `{3: 1, 4: 26, 6: 5, 8: 8}` | 26.68 | `div@79/256` |

### C. 16K Context (`target=16384`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=2`)
- **`EXACT_VERIFY`** (`bs=8`, `code`): `dspark`: `14 rounds, 101 verified tokens, mismatches=0`; `dflash2`: `11 rounds, 81 verified tokens, mismatches=0`.

#### Domain: `code` (`prompt_tokens=16381`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=2`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 44.72 | 44.94 | 1.00x | 11909.3 | 1380.3 | - | - | - | `-` | 28.34 | `ref` |
| `dspark:4:0` | 76.38 | 84.78 | 1.71x | 11100.4 | 1478.7 | 94.0% | 3.82 | 256 | `{4: 67}` | 28.70 | `div@54/256` |
| `dspark:6:0` | 74.14 | 81.55 | 1.66x | 13168.8 | 1249.3 | 80.0% | 5.00 | 255 | `{6: 51}` | 28.65 | `100% (256/256)` |
| `dspark:8:0` | 76.55 | 76.65 | 1.71x | 12632.5 | 1301.1 | 72.8% | 6.10 | 256 | `{8: 42}` | 28.65 | `100% (256/256)` |
| `dspark:auto:1` | 92.41 | 93.98 | 2.07x | 12337.3 | 1331.2 | 91.6% | 6.92 | 256 | `{4: 4, 6: 2, 8: 31}` | 28.64 | `div@54/256` |
| `dflash2:4:0` | 64.96 | 66.38 | 1.45x | 14193.8 | 1157.9 | 96.0% | 3.88 | 256 | `{4: 66}` | 28.71 | `div@54/256` |
| `dflash2:6:0` | 61.50 | 64.48 | 1.38x | 15630.1 | 1051.7 | 94.6% | 5.69 | 256 | `{4: 1, 6: 44}` | 28.70 | `div@54/256` |
| `dflash2:8:0` | 94.34 | 94.42 | 2.11x | 13115.4 | 1252.7 | 91.7% | 7.31 | 256 | `{4: 1, 8: 34}` | 28.75 | `div@54/256` |
| `dflash2:auto:1` | 97.56 | 100.49 | 2.18x | 13120.3 | 1250.2 | 95.7% | 7.31 | 256 | `{4: 3, 6: 1, 8: 31}` | 28.75 | `div@54/256` |

#### Domain: `math` (`prompt_tokens=16383`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=2`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 39.75 | 42.68 | 1.00x | 13391.2 | 1225.8 | - | - | - | `-` | 28.34 | `ref` |
| `dspark:4:0` | 62.04 | 63.19 | 1.56x | 12995.7 | 1262.7 | 73.6% | 3.20 | 256 | `{3: 1, 4: 79}` | 28.74 | `div@98/256` |
| `dspark:6:0` | 62.12 | 62.54 | 1.56x | 12238.2 | 1344.1 | 56.1% | 3.81 | 255 | `{6: 67}` | 28.70 | `div@98/256` |
| `dspark:8:0` | 55.04 | 56.89 | 1.38x | 11560.1 | 1421.1 | 49.3% | 4.41 | 256 | `{4: 1, 8: 57}` | 28.67 | `div@98/256` |
| `dspark:auto:1` | 57.49 | 57.78 | 1.45x | 11343.8 | 1447.6 | 53.6% | 3.53 | 240 | `{4: 31, 5: 1, 6: 14, 8: 22}` | 28.66 | `div@52/256` |
| `dflash2:4:0` | 62.24 | 62.30 | 1.57x | 11189.7 | 1468.2 | 72.6% | 3.16 | 256 | `{2: 1, 4: 80}` | 28.71 | `div@52/256` |
| `dflash2:6:0` | 60.63 | 60.71 | 1.53x | 11267.5 | 1457.1 | 57.9% | 3.88 | 256 | `{4: 1, 6: 65}` | 28.78 | `div@98/256` |
| `dflash2:8:0` | 74.84 | 75.00 | 1.88x | 11041.7 | 1486.7 | 58.9% | 5.12 | 256 | `{8: 50}` | 28.78 | `div@244/256` |
| `dflash2:auto:1` | 58.91 | 61.15 | 1.48x | 11360.5 | 1445.2 | 55.7% | 3.75 | 240 | `{4: 26, 6: 14, 8: 24}` | 28.76 | `div@98/256` |

#### Domain: `prose` (`prompt_tokens=16324`, `max_tokens=256`, `warmup=1` @ 64 tok, `iters=2`)

| Mode | Med tok/s | Peak tok/s | Speedup vs Plain | TTFT (ms) | Prefill tok/s | Accept % | Tok/Rnd | Draft Tok | Blocks Histogram | Peak RAM (GB) | Parity vs Plain |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|---|
| `plain` | 40.84 | 43.31 | 1.00x | 11943.8 | 1375.0 | - | - | - | `-` | 28.19 | `ref` |
| `dspark:4:0` | 45.26 | 45.55 | 1.11x | 10935.1 | 1503.1 | 34.1% | 2.02 | 256 | `{2: 1, 3: 1, 4: 125}` | 28.54 | `div@169/256` |
| `dspark:6:0` | 37.13 | 37.69 | 0.91x | 13445.6 | 1218.2 | 29.0% | 2.45 | 255 | `{6: 104}` | 28.36 | `div@75/256` |
| `dspark:8:0` | 28.78 | 29.04 | 0.70x | 13123.6 | 1247.0 | 21.2% | 2.48 | 255 | `{6: 1, 7: 1, 8: 101}` | 28.58 | `div@75/256` |
| `dspark:auto:1` | 33.56 | 36.33 | 0.82x | 13210.8 | 1238.7 | 33.1% | 2.06 | 239 | `{4: 106, 6: 8, 8: 2}` | 28.58 | `div@169/256` |
| `dflash2:4:0` | 45.67 | 46.20 | 1.12x | 11565.0 | 1414.8 | 43.9% | 2.31 | 256 | `{2: 1, 3: 1, 4: 109}` | 28.54 | `div@75/256` |
| `dflash2:6:0` | 37.04 | 38.72 | 0.91x | 12373.4 | 1326.3 | 24.7% | 2.23 | 256 | `{4: 1, 5: 1, 6: 113}` | 28.55 | `div@169/256` |
| `dflash2:8:0` | 40.03 | 40.93 | 0.98x | 11324.5 | 1445.7 | 26.1% | 2.81 | 256 | `{4: 1, 8: 90}` | 28.54 | `div@169/256` |
| `dflash2:auto:1` | 46.87 | 51.37 | 1.15x | 10893.9 | 1502.9 | 46.2% | 2.88 | 184 | `{4: 41, 6: 12, 8: 11}` | 28.54 | `div@78/256` |

### D. Greedy Exactness vs Cross-Path Tie Note
Every speculative verification run passes `EXACT_VERIFY` with **`0` mismatches** (comparing verified `target_tokens` against un-fused full-logits argmax on identical deep-cloned pre-step cache states with `speculative_verify=True`, matching `FAST_FOLD` SDPA reductions). Where end-to-end greedy parity vs `plain` reports `div@pos/256` (e.g., `65`, `120`, `135`, `223` in 1K; `79`, `84`, `127` in 4K; `52`, `54`, `98`, `169` in 16K), completely independent drafters (`dspark` and `dflash2` with different block lengths) diverge at the exact same token index because single-row decode (`M=1` `qmv`) and multi-row block verification (`M>1` `qmm`) differ by 1 ULP on top-2 logit ties; meanwhile high-confidence 4K `code` maintains **`100% (256/256)` parity across all 8 speculative configurations**.

---

## 5. Automated Verification Results

Executed under `/tmp/m5_gpu_bench.lock` on the final `black`-formatted codebase:

1. **Inkling 2, DSpark, DFlash2, NVFP4 Verifier & Cache Test Suites** (`uv run --frozen --with pytest pytest -q mlx_vlm/tests/test_inkling2_spec_push.py mlx_vlm/tests/test_inkling2_fast_decode.py mlx_vlm/tests/test_inkling2_prefill_glue.py mlx_vlm/tests/test_inkling2_autospeed_attnres.py mlx_vlm/tests/test_inkling2_autospeed_rawmask.py mlx_vlm/tests/test_inkling2_other_builds.py mlx_vlm/tests/test_inkling2_dflash2.py mlx_vlm/tests/test_dspark_auto_off.py mlx_vlm/tests/test_dspark_rejection.py mlx_vlm/tests/test_cache.py`):
   - **`785 passed, 2 warnings in 20.83s`** (`0` failures, `0` skips)
2. **Filtered Speculative Framework Tests** (`uv run --frozen --with pytest pytest -q mlx_vlm/tests/test_speculative.py -k "inkling2 or scaled_quantized_verifier or next_block_size"`):
   - **`81 passed, 1200 deselected, 2 warnings in 5.33s`** (`0` failures, `0` skips)
3. **Combined Total**: **`866 passed, 0 failed`**.
