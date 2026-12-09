# Track I3 Results: Inkling 2 Mini Loop KV Quantization (Affine8/4), Zero-Copy Growth & Multi-Session CoW Prefix Cache

**Branch:** `i3-inkling-loop-kv-prefix-cache` (base `a1c2d354` off `origin/main`)  
**Hardware / Software:** Apple M5 Max (`applegpu_g17s`, 40-core GPU, Metal 4 `mpp::tensor_ops`), 48 GiB unified RAM (`51,539,607,552` bytes, `max_recommended_working_set_size = 40,200,896,512` bytes / ~37.44 GiB), macOS `26.6.2`, `mlx 0.32.5`  
**Evaluated Checkpoint:** `/Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` (`active_mem = 17.311 GB` loaded)

---

## 1. Architecture Audit & Key Findings

Inkling 2 Mini (`num_hidden_layers=24`, `loop_config={core_start:6, core_end:18, num_passes:3}`, `n_heads=24`, `n_kv=8`, `head_dim=128`, `sliding_window_size=1024`) executes **48 logical layer visits** per token via `config.layer_indices`:

1. **40 Sliding Visits** (`RotatingKVCache(max_size=1024, keep=0)`): Hold at most 1,024 tokens (`4.00 MiB` BF16/visit, `160 MiB` total across 40 visits). Prior code grew in 256-token increments (4 reallocations/copies per visit) and left chunked-prefill buffers oversized after `_update_concat` (`3071` rows = `~503 MiB`).
2. **8 Global Visits** (visits `5, 11, 17, 23, 29, 35, 41, 47`, physical layers `5, 11, 17, 23`): Unbounded history (`32 KiB/token` BF16 across 8 visits = `2.00 GiB` @ 64K, `4.00 GiB` @ 128K, `7.75 GiB` @ 245K slabs). Furthermore, `Attention.__call__`'s `_mask_with_sink` materialized `[B, 24, L_q, S+1]` BF16 additive masks during long prefill chunks (`~22.50 GiB` for one tensor at `L_q=2048, S=245,760`).
3. **192 `sconv` Tap Buffers** (`48` x `ArraysCache(4)`): Four FP32 `[B, 3, C]` states per visit (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`, `3.66 MiB` total @ `B=1`). Correct sentence-boundary rollback must atomically rewind both global/sliding KV caches **and** all 192 `sconv` states.
4. **Chunked Sliding Wrap Fix Discovered:** Trimming `RotatingKVCache.keys` and resetting `kv._idx = kv.max_size` **before** `kv._temporal_order(k)` during `length > 1` chunked prefill scrambled chronological key order (`logit_max_diff = 1.463` on synthetic wrapped prefill). Moving the trim strictly **after** `kv._temporal_order(k)` restores exact `0.0` chunked parity.

---

## 2. Implemented Optimizations

1. **Zero-Copy KV & Single-Allocation Sliding Cache** ([cache.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/models/cache.py), [language.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/models/inkling2/language.py)):
   - `KVCache.update_with_zero_slot` eliminates `mx.concatenate([k, zero_k], axis=2)` copies on `FAST_SLOT` global visits while preserving trailing zero sink slots.
   - `KVCache.reserve` + `_reserved_capacity` enable upfront capacity reservation; `QuantizedKVCache` expansion bug (`prev % self.step != 0` -> `prev < self.keys[0].shape[2]`) fixed.
   - `RotatingKVCache` uses `step = sliding_window_size` (1,024) and trims oversized post-chunk buffers back to trailing `max_size` rows *after* temporal ordering.
   - `InklingPagedKVCache` stores geometric zero-copy BF16 slabs (`4096` -> `65536` max tokens/slab) without recopying history.

2. **Metal 4 `mpp::tensor_ops` Affine8/4 & BF16 Zero-Mask Kernels** ([kv_cache.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/models/inkling2/kv_cache.py)):
   - `InklingQuantizedKVCache` packs stacked `[B, 2*H_kv, cap, ...]` uint32 words (`bits in {4, 8}`, `group_size in {32, 64, 128}`) in slabs up to `65536` tokens.
   - `inkling2_quant_sdpa` & `inkling2_bf16_sdpa_nax` (`_NAX_PREFILL_SRC` using `mpp::tensor_ops::matmul2d`) fuse causal/sliding masking, 1024-band `rel_proj` bias (with `all_far` tile skip), affine dequantization (`c * s + b`), and attention sinks in registers (`0`-byte DRAM mask, `max_diff <= 0.0078` vs reference).
   - `inkling2_quant_sdpa` & `inkling2_bf16_sdpa_splitk` (`_SPLITK_DECODE_SRC` + `_REDUCE_SRC`) execute 2-pass Split-K GQA decode with fused `raw_r` L2-clip across arbitrary numbers of slabs with zero slab concatenation (`max_diff <= 0.0039`).
   - Config opt-in (`kv_bits`, `kv_group_size` in [config.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/models/inkling2/config.py)), [apc_adapters.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/apc_adapters.py) (`Capability.CHECKPOINT`), and `maybe_quantize_kv_cache` support for Inkling2 `CacheList` in [common.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/generate/common.py) / [ar.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/generate/ar.py).

3. **Multi-Session CoW Prefix Cache & `tb160` Rollback** ([prefix_cache.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/models/inkling2/prefix_cache.py), [dispatch.py](file:///Users/taj/.t3/worktrees/inkling2-mlx/i3-inkling-loop-kv-pref-9df898fc7598c2c3/mlx_vlm/generate/dispatch.py)):
   - `snapshot_inkling_cache` / `restore_inkling_cache`: `cow=True` seals global slabs once for zero-copy multi-session sharing and wraps `RotatingKVCache`/`ArraysCache(4)` in `[:]` CoW views (plus `CacheList` `prefix_cache_snapshot/restore` & `RotatingKVCache` `[:]` isolation fix in `cache.py`); `cow=False` uses O(1) global `trim()` for in-session rollback without slab fragmentation.
   - `InklingMultiSessionPrefixCache`: longest-prefix LRU store across concurrent sessions with deduplicated CoW slab tracking.
   - `InklingTB160Controller` & `generate_with_tb160`: monitors `<|content_thinking|>` (`200008`), snapshots KV + all 192 `sconv` buffers at sentence boundaries (`is_sentence_boundary_piece`), rolls back mid-sentence tokens on budget overflow, and forwards `<|end_message|><|message_model|><|content_text|>` (`200010, 200001, 200004`).

---

## 3. Verification & Benchmark Results (`Inkling-2-Mini-4bit`, `/tmp/m5_gpu_bench.lock`)

### 3.1 4K Throughput & Teacher-Forced Quality Parity (Run 1, `chunk_size=1024`, 256 non-repetitive tokens after 2K prefix)

> Conditions (`bench_run1.py` Section A): Checkpoint `/Users/taj/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` (`active_mem=17.311 GB`); default `INKLING2_FAST_DECODE=1` (`language.py:61`); `mx.set_cache_limit(1024**3)` (1 GiB); initial `10`-token JIT warmup via `lm.make_cache()`; throughput reports the median of `3` timed iterations (`range(4)`, iteration `0` warmup) over `4,096` diverse synthetic tokens (`chunk_size=1024`) + `4` warmup decode + `128` timed greedy decode steps. Teacher-forced quality parity runs a separate single pass prefilling `2,048` diverse tokens (`chunk_size=1024`) followed by `255` single-token teacher-forced steps (`256` target predictions over offsets `[2048, 2304)`). `make_cache` kwargs: `bf16_default={}`, `bf16_zero_copy={"zero_copy": True}`, `affine8_g64={"kv_bits": 8, "kv_group_size": 64}`, `affine4_g64={"kv_bits": 4, "kv_group_size": 64}`, `affine4_g32={"kv_bits": 4, "kv_group_size": 32}`.
> Note: `bf16_zero_copy` in Run 1 executed prior to adding `inkling2_bf16_sdpa_splitk` (see Section 3.4 for post-`bf16_splitk` 4K numbers). Under light host load before fixing a Section B variable bug (`steps/402`, `mx.set_cache_limit` unset, `chunk_size=2048` over `4,096` repetitive prose tokens, `1` warmup + `3` timed runs, `4` warmup + `128` timed decode, `256` continuation tokens), Section A measured `1347.29 / 49.94` (`bf16_default`), `1366.89 / 48.98` (`bf16_zero_copy`), `1199.15 / 46.07` (`affine8_g64`), `1065.29 / 44.62` (`affine4_g64`), and `722.75 / 45.99` tok/s (`affine4_g32`) with `100.0%` top-1 agreement across all modes.

| Mode | Prefill 4K (tok/s) | Decode 4K (tok/s) | KV Cache (MB) | Peak RAM (GB) | NLL | PPL | Mean KL vs BF16 | Mean \|Δlogp\| | Max \|Δlogp\| | Top-1 Agree (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_default` (`KVCache`) | 897.64 | 31.64 | 299.66 | 24.385 | 0.23227 | 1.2615 | 0.000000 | 0.000000 | 0.00000 | 100.00% |
| `bf16_zero_copy` (`InklingPagedKVCache`*) | 685.07 | 10.63* | 419.66 | 24.385 | 0.23319 | 1.2626 | 0.000944 | 0.004936 | 0.66797 | 98.83% |
| `affine8_g64` (`bits=8, gs=64`) | 769.14 | 21.85 | 299.66 | 24.360 | 0.23630 | 1.2666 | 0.000292 | 0.004144 | 0.91718 | 97.66% |
| `affine4_g64` (`bits=4, gs=64`) | 933.26 | 28.86 | 235.66 | 24.289 | 0.23599 | 1.2662 | 0.001189 | 0.008755 | 1.53287 | 98.05% |
| `affine4_g32` (`bits=4, gs=32`) | 1086.26 | **36.65** | 243.66 | 24.293 | 0.23426 | 1.2640 | 0.000731 | 0.005464 | 0.77542 | 98.44% |

Standalone kernel microbenchmark (`steps/406`: `inkling2_quant_sdpa`, synthetic `bfloat16` tensors `B=1, HQ=24, HKV=8, D=128, D_REL=16, REL_EXT=1024, S=2048, LQ=2048`, `2` warmup + `8` timed calls, 8-layer sum): `affine8_g64 = 5.74 ms/layer` (`45.9 ms`), `affine4_g64 = 5.01 ms/layer` (`40.1 ms`), `affine4_g32 = 4.82 ms/layer` (`38.6 ms`).

### 3.2 Multi-Session CoW Prefix Cache TTFT Speedup & RAM Savings (Run 1, 4 Concurrent Sessions + 64-Token Suffix)

> Conditions (`bench_run1.py` Section B): Same loaded checkpoint (`17.311 GB` active), `INKLING2_FAST_DECODE=1`, `mx.set_cache_limit(1024**3)`, `chunk_size=1024`, `checkpoint_chunks=False` in `InklingMultiSessionPrefixCache(max_entries=8)` at prefix lengths `4,096` and `16,384` tokens across `make_cache_kwargs` `{"zero_copy": True}`, `{"kv_bits": 8, "kv_group_size": 64}`, and `{"kv_bits": 4, "kv_group_size": 64}` (`1` cold baseline run on `shared + suffixes[0]`, `1` prefix-populate pass, `4` warm session suffix hits each with `64` suffix tokens + `1` decode step; `warm_ttft_ms` = median of the `4` hits).

| Shared Prefix | KV Mode | Cold TTFT (ms) | Warm Prefix-Hit TTFT (ms) | TTFT Speedup | Uncached 4x RAM (MB) | CoW 4-Session RAM (MB) | RAM Saved | Cold vs Hit Max Diff | Shared Slab Identity |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 4,096 | `bf16_zero_copy` | 4,651.39 | 140.52 | **33.10x** | 1,678.62 | 783.13 | 53.35% | `0.0` | `True` |
| 4,096 | `affine8_g64` | 4,005.55 | 188.72 | **21.22x** | 1,198.62 | 722.89 | 39.69% | `0.0` | `True` |
| 4,096 | `affine4_g64` | 3,820.41 | 130.13 | **29.36x** | 942.62 | 690.77 | 26.72% | `0.0` | `True` |
| 16,384 | `bf16_zero_copy` | 16,469.69 | 140.37 | **117.33x** | 3,214.62 | 1,167.13 | 63.69% | `0.0` | `True` |
| 16,384 | `affine8_g64` | 16,094.21 | 139.54 | **115.34x** | 2,014.62 | 926.89 | 53.99% | `0.0` | `True` |
| 16,384 | `affine4_g64` | 15,948.42 | 136.32 | **117.00x** | 1,374.62 | 798.77 | 41.89% | `0.0` | `True` |

### 3.3 Real `tb160` Sentence-Boundary Rollback Exact Oracle Parity (Run 1, 76 Prompt Tokens -> `thinking_budget=160`)

> Conditions (`bench_run1.py` Section C): Same loaded checkpoint (`17.311 GB` active), `INKLING2_FAST_DECODE=1`, `mx.set_cache_limit(1024**3)`. Calls `generate_with_tb160(..., thinking_budget=160, max_tokens=260, prefill_step_size=1024, make_cache_kwargs=kw)` on the `76`-token chat-templated prompt (`bf16_zero_copy`: `{"zero_copy": True}`, `affine8_g64`: `{"kv_bits": 8, "kv_group_size": 64}`, `affine4_g64`: `{"kv_bits": 4, "kv_group_size": 64}`) and diffs against a clean token-by-token `lm.make_cache(**kw)` oracle at both post-rollback transition (`offset=203` + transition) and post-answer completion (`final_offset=336`).

Tested `generate_with_tb160` on a number-theory reasoning prompt across BF16, Affine8 (`g64`), and Affine4 (`g64`), replaying `[prompt + kept_sentences + <|end_message|><|message_model|><|content_text|> + generated_answer]` through a clean unrolledback oracle:

| Mode | Rolled Back | Thinking Emitted / Discarded | Rollback Offset / Final Offset | Kept Tail Boundary | Post-Rollback Logit Max Diff | 8 Global KV Max Diff | 40 Wrapped Rotating KV Max Diff | 192 `sconv` Buffers Max Diff |
| --- | :---: | :---: | :---: | --- | ---: | ---: | ---: | ---: |
| `bf16_zero_copy` | `True` | `160` / `35` | `203` / `336` | `...Let's calculate carefully.\n\n` | `0.0` | `0.0` | `0.0` | `0.0` |
| `affine8_g64` | `True` | `160` / `35` | `203` / `336` | `...Let's calculate carefully.\n\n` | `0.0` | `0.0` | `0.0` | `0.0` |
| `affine4_g64` | `True` | `160` / `35` | `203` / `336` | `...Let's calculate carefully.\n\n` | `0.0` | `0.0` | `0.0` | `0.0` |

### 3.4 Long-Context Scaling (64K, 128K, 245K) & Post-SplitK Refresh (Run 2)

> Conditions (`bench_run2_longctx.py` Parts 1 & 2): Same checkpoint (`17.311 GB` active), default `INKLING2_FAST_DECODE=1`, `mx.set_cache_limit(512 * 1024**2)` (512 MiB), preceded by explicit Metal kernel warmup (`32`-token prefill + `1`-token decode per mode: `zero_copy=True`, `kv_bits=8/gs=64`, `kv_bits=4/gs=64`, `kv_bits=4/gs=32`). Part 1 measures `4,096`-token (`2 x 2048`) prefill + `4` warmup + `64` timed decode tokens across `range(3)` runs (run `0` warmup, median of runs `1..2`) -> `bf16_default` (`{}`, `885.03 / 5.11` tok/s, `299.66 MB`, `26.757 GB`), `bf16_zero_copy_splitk` (`{"zero_copy": True}`, `856.50 / 3.90` tok/s, `419.66 MB`, `25.633 GB`), `affine8_g64` (`903.80 / 3.91` tok/s, `299.66 MB`, `26.123 GB`), `affine4_g64` (`802.27 / 3.51` tok/s, `235.66 MB`, `26.389 GB`), and `affine4_g32` (`857.53 / 4.15` tok/s, `243.66 MB`, `25.791 GB`). Part 2 populates `65,536`, `131,072`, and `250,880` tokens in `4,096`-token blocks from a captured 48-visit 4K activation seed (`291.7 MiB`, subtracted from standalone active/peak GB), measuring `1` iteration per `(depth, mode)` of CoW `snapshot_inkling_cache(cow=True, evaluate=True)`, `restore_inkling_cache` + `64`-token suffix TTFT, `2` decode warmup + `16` timed decode tokens (plus logprob/KL parity vs `bf16_zero_copy_nax`), and `512`-token NAX prefill directly at depth. Both Part 1 and Part 2 ran on a heavily loaded shared host (multiple sibling suites competing for 48 GiB RAM), so absolute tok/s values reflect shared memory bandwidth while isolating memory footprint, relative scaling, and parity.

| Context Tokens | Mode | Total KV (GiB) | Global KV (GiB) | Standalone Active (GB) | Standalone Peak (GB) | Chunk-512 Prefill (tok/s) | CoW Snapshot (ms) | Prefix-Hit 64-tok TTFT (ms) | Decode (tok/s) | Mean KL vs BF16 | Mean \|Δlogp\| | Max \|Δlogp\| | Top-1 Agree (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | `bf16_zero_copy_nax` | 2.160 | 2.000 | 21.315 | 23.594 | 443.93 | 0.30 | 628.81 | 3.96 | 0.000000 | 0.000000 | 0.00000 | 100.00% |
| 65,536 | `affine8_g64` | 1.222 | 1.062 | 20.322 | 22.251 | 433.52 | 0.27 | 704.88 | 3.74 | 0.000458 | 0.004764 | 0.06799 | 100.00% |
| 65,536 | `affine4_g64` | 0.722 | 0.562 | 19.798 | 21.967 | **499.33** | 0.35 | 492.10 | 2.91 | 0.000710 | 0.003483 | 0.04211 | 100.00% |
| 65,536 | `affine4_g32` | 0.785 | 0.625 | 19.865 | 21.752 | 433.59 | 20.45 | 951.20 | 4.66 | 0.003185 | 0.016726 | 0.25140 | 100.00% |
| 131,072 | `bf16_zero_copy_nax` | 4.160 | 4.000 | 23.476 | 25.545 | 328.42 | 0.29 | 474.88 | 2.69 | 0.000000 | 0.000000 | 0.00000 | 100.00% |
| 131,072 | `affine8_g64` | 2.285 | 2.125 | 21.476 | 23.549 | 274.37 | 0.43 | 716.39 | **3.96** | 0.000631 | 0.002029 | 0.01807 | 100.00% |
| 131,072 | `affine4_g64` | 1.285 | 1.125 | 20.402 | 22.311 | **331.47** | 0.50 | 751.28 | 3.13 | 0.002171 | 0.004192 | 0.03641 | 100.00% |
| 131,072 | `affine4_g32` | 1.410 | 1.250 | 20.536 | 22.799 | 293.18 | 0.46 | 779.45 | 2.99 | 0.001954 | 0.006967 | 0.05298 | 100.00% |
| 250,880 | `bf16_zero_copy_nax` | 7.910 | 7.750 | 27.503 | 29.854 | 193.83 | 11.93 | 1,359.49 | 2.53 | 0.000000 | 0.000000 | 0.00000 | 100.00% |
| 250,880 | `affine8_g64` | 4.277 | 4.117 | 23.615 | 25.941 | 193.41 | 26.22 | 946.47 | 2.68 | **0.000271** | **0.000327** | **0.00211** | 100.00% |
| 250,880 | `affine4_g64` | **2.340** | **2.180** | **21.534** | **23.790** | 236.98 | 5.97 | **789.65** | **2.86** | 0.000372 | 0.001609 | 0.01822 | 100.00% |
| 250,880 | `affine4_g32` | 2.582 | 2.422 | 21.794 | 24.091 | **248.62** | 4.75 | 1,107.41 | 2.59 | 0.000482 | 0.001401 | 0.01233 | 100.00% |

At **245K (`250,880`)**:
- `affine8_g64` reduces global KV by **46.9%** (`7.750 GiB -> 4.117 GiB`) and peak RAM by **3.91 GB** while maintaining `mean_kl = 0.000271` and `100.00%` top-1 agreement.
- `affine4_g64` reduces global KV by **71.9%** (`7.750 GiB -> 2.180 GiB`, total KV `7.910 -> 2.340 GiB`), cuts peak RAM by **6.06 GB** (`29.854 -> 23.790 GB`), and runs 512-token chunk prefill **+22.3% faster** than BF16 NAX (`236.98` vs `193.83 tok/s`) with `100.00%` top-1 agreement (`mean_kl = 0.000372`).

---

## 4. Test Suite & Formatting Verification

Formatted all 13 modified/added Python files with `black` and ran full verification afterward:

- `mlx_vlm/tests/test_inkling2_fast_decode.py`, `test_inkling2_prefill_glue.py`, `test_inkling2_varloop.py`, `test_inkling2_autospeed_attnres.py`, `test_inkling2_autospeed_rawmask.py`, `test_inkling_kernel_gates.py`, `test_inkling_channels.py`, `test_cache.py`: **774 passed, 0 failed**.
- `mlx_vlm/tests/test_models.py -k TestInkling2LoopKVQuantAndPrefixCache`: **4 passed, 586 deselected, 0 failed**.
- `mlx_vlm/tests/test_generate.py -k "TestBatchTurboQuantizedKVStart or thinking_budget"`: **2 passed, 625 deselected, 0 failed**.
- Metal 4 NAX & Split-K synthetic parity (`kv_cache.py`): `inkling2_quant_sdpa` `max_diff <= 0.003906` (`bits=4,8`, `gs=32,64`, `all_far=0.001953`), `inkling2_bf16_sdpa_nax` `max_diff <= 0.007812`, `inkling2_bf16_sdpa_splitk` `max_diff = 0.000977`.
