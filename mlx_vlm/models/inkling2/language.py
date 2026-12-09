# Copyright 2026 the HuggingFace Team. All rights reserved.
# Adapted for MLX from Transformers' Inkling2 implementation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import math
import os
from functools import partial
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ...quantization.nvfp4 import ScaledQuantizedSwitchLinear
from ..base import LanguageModelOutput, project_logits
from ..cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)
from ..inkling.language import InklingShortConvolution
from ..inkling.language import LanguageModel as InklingLanguageModel
from ..inkling.language import (
    _cache_padding_mask,
    _next_conv_state,
    banded_additive_mask,
)
from ..masked_quantized import supports_masked_qmv
from ..switch_layers import QuantizedSwitchLinear, SwitchGLU
from .config import TextConfig, validate_sharding
from .kernels import (
    attention_residual_norm,
    attn_res_ctrl_prep,
    ctrl_blend_rms_norm,
    dynamic_conv_state,
    sconv_pair_state,
    sconv_qkv_norm_one,
    short_convolution_residual,
    short_convolution_residual_ctx,
    short_convolution_state_residual,
)
from .kv_cache import (
    InklingPagedKVCache,
    InklingQuantizedKVCache,
    _nax_ok,
    inkling2_bf16_sdpa_nax,
    inkling2_bf16_sdpa_splitk,
    inkling2_quant_sdpa,
)

# One-token decode without per-step copies of the key/value history (inkling2-mlx).
# Off: the attention below runs exactly as upstream. On: a one-row step of a single
# conversation passes the query-dependent sink to the fused attention as a per-head
# sink (one row, so per query and per head coincide) instead of appending a zero key
# and value to the whole history, and a full sliding ring is read in its physical
# order with the relative-bias mask rolled to match, instead of copying the ring
# into chronological order. Same arithmetic; the keys are summed in another order,
# so results can differ in the last bits.
FAST_DECODE = os.environ.get("INKLING2_FAST_DECODE", "1").strip().lower() not in (
    "0",
    "off",
    "false",
    "no",
)
# Parts of the fast path, for diagnosis only (each needs FAST_DECODE on).
FAST_SINK = FAST_ROLL = FAST_GATE = FAST_SLOT = FAST_CTRL = True
# Compiled elementwise glue (output gate, residual adds, dynamic conv, log scaling).
FAST_GLUE = True
# One Metal kernel per attention-residual mix for short (decode/check) rows.
FAST_ATTN_RES = True
# Prefill: the same per-row kernel for the depth reads of a whole chunk (no stacked
# FP32 copy of every block), and the message controller as one compiled graph.
PREFILL_ATTN_RES = FAST_DECODE
PREFILL_CTRL_COMPILE = FAST_DECODE
# Prefill: the banded mask kernel writes the sink logit as its last column, so the
# (heads x rows x keys) mask is not copied again to append it.
PREFILL_MASK_SINK = FAST_DECODE
# Attention-residual kernel: sum of squares and query dots in one pass.
FAST_ATTN_RES_ONEPASS = True
# One Metal kernel for the q/k/r l2 clips and the value RMS norm (short rows).
FAST_QKV_NORM = True
# Cross-pass messages of the looped core through the attention-residual kernel.
FAST_MESSAGES = True
# Banded relative mask for short rows: 1-D threadgroups, sliding-ring roll folded in.
FAST_MASK = True
# attn_sconv / mlp_sconv write the decoder residual sum directly (short rows).
FAST_SCONV_RES = True
# Speculative check rows of one conversation: rows folded into heads so the
# query-dependent sink is a per-head SDPA sink (no zero K/V row appended).
FAST_FOLD = True
# One-row MoE visit (norm, router, experts, combine) as one compiled graph.
FAST_MOE_VISIT = True
# Sliding k/v short convolutions of a plain one-row step in one Metal kernel that
# also writes both next conv states.
FAST_SCONV_PAIR = True
# Plain one-row step: the MoE weighted expert combine, mlp_sconv, its residual
# add and its next fp32 conv state in one Metal kernel.
FAST_COMBINE_SCONV = True
# Global layers: dynamic k/v short convolution of one conversation (no mask) as one
# Metal kernel that also writes the fp32 context (next state, speculative window).
FAST_DYN_CONV = True
# Global layers: skip the log-position scaling while it is exactly 1 (all positions
# <= log_scaling_n_floor, so log(max(p/floor, 1)) == 0).
FAST_LOG_SKIP = True
# Looped passes: every core layer's cross-pass messages in one launch per pass.
FAST_PASS_MESSAGES = True
# RMSNorm on FP32 rows reads a cached exact FP32 copy of its weight.
FAST_NORM_F32 = True
# Quantized affine lm_head on FP32 rows reads cached exact FP32 scales/biases.
FAST_HEAD_F32 = True
# Final logit softcap as one compiled kernel for short rows.
FAST_SOFTCAP = True
# One-row MoE visit: top-k selection, score gather and renormalise * route_scale
# as one Metal kernel (the router matmul and sigmoid stay in MLX).
FAST_TOPK = True
# Relative mask from the raw r projection: the mask kernel applies the r l2 clip
# itself (same lanes/arithmetic as the qkv-norm kernel) and takes the key count
# from a small array, so it no longer waits for the norm kernel or the k update.
FAST_MASK_RAW = True
# Speculative check rows (2..8): top-k + renormalise * route_scale as the Metal
# kernel after the unchanged compiled router matmul and sigmoid.
FAST_TOPK_ROWS = True
# Plain one-row decode steps: start evaluating the hidden state every
# FAST_ASYNC_EVERY layer visits (as speculative checks do), so the GPU runs the
# early visits while Python builds the later ones. Same ops, same results.
FAST_ASYNC_STEPS = True
FAST_ASYNC_EVERY = 1
# Fused AttentionResidual + RMSNorm (+ optional BF16 round) across decode and prefill.
FAST_ATTN_RES_NORM = True
# Fused AttentionResidual + MessageController prep/blend + RMSNorm across decode and prefill.
FAST_CTRL_FUSE = True
# Stack 1-row attention QMV projections into single quantized_matmul launches.
FAST_ATTN_STACK = True
# Fuse 1-row k/v sconv + state write + q/k/r clip + v RMSNorm into one Metal launch.
FAST_SCONV_QKV_NORM = True
# Single-launch state-writing sconv kernels on prefill (L > 8) as well as decode.
FAST_PREFILL_SCONV = True
# Fold router sigmoid directly into the Metal top-k routing kernel.
FAST_TOPK_LOGITS = True
# Run SparseMoE one-row compiled visit on NVFP4 ScaledQuantizedSwitchLinear layers.
FAST_NVFP4_VISIT = True
# Narrow final AttentionResidual + RMSNorm to trailing logits_to_keep tokens when requested.
FAST_LOGITS_TO_KEEP = True

_METAL_OK = []


_MASK_SINK_SRC = r"""
    // banded_additive_mask (inkling_banded_mask_v2) with one more column: column S
    // holds the row's sink logit. Same arithmetic for every other element.
    const int B  = rel_shape[0];
    const int LQ = rel_shape[1];
    const int H  = rel_shape[2];
    const int S  = kshape_shape[2];
    uint j  = thread_position_in_grid.x;   // key position [0, S], S = sink
    uint i  = thread_position_in_grid.y;   // query position [0, LQ)
    uint bh = thread_position_in_grid.z;   // b * H + h
    if ((int)i >= LQ || (int)j > S || (int)bh >= B * H) return;
    uint b = bh / H, h = bh % H;
    T val;
    if ((int)j == S) {
        val = (T)sinks[(size_t)b * sinks_strides[0] + (size_t)i * sinks_strides[1]
                       + (size_t)h * sinks_strides[2]];
    } else {
        int dist = ((int)i + (S - LQ)) - (int)j;
        if (dist < 0) {
            val = (T)(-1e30f);
        } else if (SLIDING > 0 && dist >= (int)SLIDING) {
            val = (T)(-1e30f);
        } else if (dist < (int)REL_EXTENT) {
            float acc = 0.0f;
            const size_t rbase = (size_t)b * rel_strides[0]
                + (size_t)i * rel_strides[1] + (size_t)h * rel_strides[2];
            for (uint d = 0; d < D_REL; ++d)
                acc += (float)rel[rbase + (size_t)d * rel_strides[3]]
                     * (float)proj[(size_t)d * proj_strides[0]
                                   + (size_t)dist * proj_strides[1]];
            val = (T)acc;
        } else {
            val = (T)0;
        }
    }
    out[(((size_t)b * H + h) * LQ + i) * (S + 1) + j] = val;
"""
_MASK_SINK_KERNEL = []


def _mask_with_sink(rel, proj, kref, sliding, rel_extent, sinks):
    """[B, H, LQ, S + 1]: banded_additive_mask(rel, proj, S - LQ, S, ...) with the
    sink logits sinks [B, LQ, H] as the last column; None when not applicable."""
    B, LQ, H, d_rel = rel.shape
    S = kref.shape[2]
    if not (PREFILL_MASK_SINK and sinks.shape == (B, LQ, H) and S >= LQ and _gpu_ok()):
        return None
    if not _MASK_SINK_KERNEL:
        _MASK_SINK_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_banded_mask_sink",
                input_names=["rel", "proj", "kshape", "sinks"],
                output_names=["out"],
                source=_MASK_SINK_SRC,
                ensure_row_contiguous=False,
            )
        )
    rup = lambda a: ((a + 7) // 8) * 8  # noqa: E731
    return _MASK_SINK_KERNEL[0](
        inputs=[rel, proj, kref, sinks],
        template=[
            ("T", rel.dtype),
            ("D_REL", d_rel),
            ("REL_EXTENT", int(rel_extent)),
            ("SLIDING", int(sliding)),
        ],
        grid=(rup(S + 1), rup(LQ), B * H),
        threadgroup=(8, 8, 1),
        output_shapes=[(B, H, LQ, S + 1)],
        output_dtypes=[rel.dtype],
    )[0]


def _gpu_ok():
    """Metal is available and the GPU is the default device."""
    return bool(mx.metal.is_available()) and mx.default_device() == mx.gpu


_ROW_MASK_SRC = r"""
    const int B  = rel_shape[0];
    const int LQ = rel_shape[1];
    const int H  = rel_shape[2];
    const int S  = kshape_shape[2];
    uint p  = thread_position_in_grid.x;
    uint i  = thread_position_in_grid.y;
    uint bh = thread_position_in_grid.z;
    if ((int)i >= LQ || (int)p >= S || (int)bh >= B * H) return;
    uint b = bh / H, h = bh % H;
    int j = (int)p - shift[0];
    if (j < 0) j += S;
    int dist = ((int)i + (S - LQ)) - j;
    T val;
    if (HAS_LPAD && j < (int)lpad[b * lpad_strides[0]]) {
        val = (T)(-1e30f);
    } else if (dist < 0) {
        val = (T)(-1e30f);
    } else if (SLIDING > 0 && dist >= (int)SLIDING) {
        val = (T)(-1e30f);
    } else if (dist < (int)REL_EXTENT) {
        float acc = 0.0f;
        const size_t rbase = (size_t)b * rel_strides[0]
            + (size_t)i * rel_strides[1] + (size_t)h * rel_strides[2];
        for (uint d = 0; d < D_REL; ++d)
            acc += (float)rel[rbase + (size_t)d * rel_strides[3]]
                 * (float)proj[(size_t)d * proj_strides[0]
                               + (size_t)dist * proj_strides[1]];
        val = (T)acc;
    } else {
        val = (T)0;
    }
    out[(((size_t)b * H + h) * LQ + i) * S + p] = val;
"""
_ROW_MASK_KERNEL = []
_ROW_MASK_SHIFTS = {}
_ROW_MASK_DUMMY_LPAD = []


def _dummy_lpad():
    if not _ROW_MASK_DUMMY_LPAD:
        _ROW_MASK_DUMMY_LPAD.append(mx.zeros((1,), mx.int32))
    return _ROW_MASK_DUMMY_LPAD[0]


def _normalize_lpad(left_padding, b: int):
    if left_padding is None:
        return None
    if left_padding.ndim != 1 or left_padding.shape[0] != b:
        return False
    return (
        left_padding
        if left_padding.dtype == mx.int32
        else left_padding.astype(mx.int32)
    )


def _row_mask_fast(rel, proj, kref, size, sliding, rel_extent, roll, left_padding=None):
    """Banded additive mask [B, H, LQ, S] for a few query rows, with physical
    slot p holding chronological key (p - roll) mod S. Same per-element
    arithmetic as the v2 mask kernel; None when not applicable."""
    b, lq, h, d_rel = rel.shape
    lpad = _normalize_lpad(left_padding, b)
    if lpad is False:
        return None
    if (
        rel.ndim != 4
        or lq > 8
        or kref.ndim < 3
        or kref.shape[2] != size
        or size < 1
        or rel.dtype not in _ATTN_RES_DTYPES
        or not _gpu_ok()
    ):
        return None
    if not _ROW_MASK_KERNEL:
        _ROW_MASK_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_banded_mask_rows",
                input_names=["rel", "proj", "kshape", "shift", "lpad"],
                output_names=["out"],
                source=_ROW_MASK_SRC,
                ensure_row_contiguous=False,
            )
        )
    roll = int(roll) % size
    shift = _ROW_MASK_SHIFTS.get(roll)
    if shift is None:
        if len(_ROW_MASK_SHIFTS) > 8192:
            _ROW_MASK_SHIFTS.clear()
        shift = mx.array([roll], mx.int32)
        _ROW_MASK_SHIFTS[roll] = shift
    tg = min(256, size)
    return _ROW_MASK_KERNEL[0](
        inputs=[rel, proj, kref, shift, _dummy_lpad() if lpad is None else lpad],
        template=[
            ("T", rel.dtype),
            ("D_REL", d_rel),
            ("REL_EXTENT", int(rel_extent)),
            ("SLIDING", int(sliding)),
            ("HAS_LPAD", lpad is not None),
        ],
        grid=(((size + tg - 1) // tg) * tg, lq, b * h),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, h, lq, size)],
        output_dtypes=[rel.dtype],
    )[0]


_ROW_MASK_RAW_SRC = r"""
    const int B  = rel_shape[0];
    const int LQ = rel_shape[1];
    const int H  = rel_shape[2];
    const int S  = meta[1];
    uint p  = thread_position_in_grid.x;
    uint i  = thread_position_in_grid.y;
    uint bh = thread_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    if ((int)i >= LQ || (int)bh >= B * H) return;
    uint b = bh / H, h = bh % H;
    const size_t rbase = (size_t)b * rel_strides[0]
        + (size_t)i * rel_strides[1] + (size_t)h * rel_strides[2];
    float rv = 0.0f;
    if (lane < D_REL)
        rv = float(rel[rbase + (size_t)lane * rel_strides[3]])
            * float(rscale[(size_t)h * rscale_strides[0]
                           + (size_t)lane * rscale_strides[1]]);
    float ss = 0.0f;
    ss += rv * rv;
    ss = simd_sum(ss);
    float f = metal::min(
        metal::precise::divide(th[0], metal::precise::sqrt(ss) + 1e-6f), 1.0f);
    float rc = float(T(rv * f));
    float rr[D_REL];
    for (uint d = 0; d < D_REL; ++d) rr[d] = simd_shuffle(rc, (ushort)d);
    if ((int)p >= S) return;
    int j = (int)p - meta[0];
    if (j < 0) j += S;
    int dist = ((int)i + (S - LQ)) - j;
    T val;
    if (HAS_LPAD && j < (int)lpad[b * lpad_strides[0]]) {
        val = (T)(-1e30f);
    } else if (dist < 0) {
        val = (T)(-1e30f);
    } else if (SLIDING > 0 && dist >= (int)SLIDING) {
        val = (T)(-1e30f);
    } else if (dist < (int)REL_EXTENT) {
        float acc = 0.0f;
        for (uint d = 0; d < D_REL; ++d)
            acc += rr[d] * (float)proj[(size_t)d * proj_strides[0]
                                       + (size_t)dist * proj_strides[1]];
        val = (T)acc;
    } else {
        val = (T)0;
    }
    out[(((size_t)b * H + h) * LQ + i) * S + p] = val;
"""
_ROW_MASK_RAW_KERNEL = []
_ROW_MASK_META = {}
_ROW_MASK_TH = {}


def _row_mask_raw(
    rp, rscale, rth, proj, size, sliding, rel_extent, roll, left_padding=None
):
    """Banded mask [B, H, LQ, S] from the raw r projection rp [B, LQ, H, d_rel]:
    r = bf16(l2_clip(rp * rscale, rth)) computed in-kernel exactly as the qkv-norm
    kernel does (same simd lanes), then the same mask arithmetic as
    _row_mask_fast. Only shape-free inputs, so it does not wait for the k
    update. None when not applicable."""
    if rp.ndim != 4:
        return None
    b, lq, h, d_rel = rp.shape
    lpad = _normalize_lpad(left_padding, b)
    if lpad is False:
        return None
    if (
        lq > 8
        or not 1 <= d_rel <= 32
        or rp.dtype not in _ATTN_RES_DTYPES
        or rscale.shape != (h, d_rel)
        or rscale.dtype not in _ATTN_RES_DTYPES
        or proj.ndim != 2
        or proj.shape[0] != d_rel
        or proj.shape[1] < int(rel_extent)
        or proj.dtype not in _ATTN_RES_DTYPES
        or size < 1
        or not _gpu_ok()
    ):
        return None
    if not _ROW_MASK_RAW_KERNEL:
        _ROW_MASK_RAW_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_banded_mask_rows_raw",
                input_names=["rel", "proj", "rscale", "th", "meta", "lpad"],
                output_names=["out"],
                source=_ROW_MASK_RAW_SRC,
                ensure_row_contiguous=False,
            )
        )
    size = int(size)
    roll = int(roll) % size
    key = (roll, size)
    meta = _ROW_MASK_META.get(key)
    if meta is None:
        if len(_ROW_MASK_META) > 8192:
            _ROW_MASK_META.clear()
        meta = mx.array([roll, size], mx.int32)
        _ROW_MASK_META[key] = meta
    th = _ROW_MASK_TH.get(float(rth))
    if th is None:
        th = mx.array([float(rth)], mx.float32)
        _ROW_MASK_TH[float(rth)] = th
    tg = min(256, ((size + 31) // 32) * 32)
    return _ROW_MASK_RAW_KERNEL[0](
        inputs=[rp, proj, rscale, th, meta, _dummy_lpad() if lpad is None else lpad],
        template=[
            ("T", rp.dtype),
            ("D_REL", d_rel),
            ("REL_EXTENT", int(rel_extent)),
            ("SLIDING", int(sliding)),
            ("HAS_LPAD", lpad is not None),
        ],
        grid=(((size + tg - 1) // tg) * tg, lq, b * h),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, h, lq, size)],
        output_dtypes=[rp.dtype],
    )[0]


def _message_bank(states):
    return mx.fast.rms_norm(mx.stack(states, axis=-2).astype(mx.float32), None, 1e-6)


_ATTN_RES_TG = 512
_ATTN_RES_SRC = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint NS = TG / 32;
    constexpr uint NB = @NB@;
    threadgroup float red[NS * NB * NQ];
    threadgroup float tot[NB * NQ];
    size_t base = (size_t)row * D;
    float ss[NB];
    for (uint k = 0; k < NB; ++k) ss[k] = 0.0f;
    for (uint d = tid; d < D; d += TG) {
@SUMSQ@
    }
    for (uint k = 0; k < NB; ++k) {
        float s = simd_sum(ss[k]);
        if (lane == 0) red[sg * NB + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NB) {
        float s = 0.0f;
        for (uint g = 0; g < NS; ++g) s += red[g * NB + tid];
        tot[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[NB];
    for (uint k = 0; k < NB; ++k)
        inv[k] = metal::precise::rsqrt(tot[k] / (float)D + 1e-6f);
    float dots[NB * NQ];
    for (uint j = 0; j < NB * NQ; ++j) dots[j] = 0.0f;
    for (uint d = tid; d < D; d += TG) {
        float qv[NQ];
        for (uint q = 0; q < NQ; ++q) qv[q] = float(query[q * D + d]);
@DOTS@
    }
    for (uint j = 0; j < NB * NQ; ++j) {
        float s = simd_sum(dots[j]);
        if (lane == 0) red[sg * NB * NQ + j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NB * NQ) {
        float s = 0.0f;
        for (uint g = 0; g < NS; ++g) s += red[g * NB * NQ + tid];
        tot[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = metal::precise::rsqrt((float)D);
    float wts[NB * NQ];
    for (uint q = 0; q < NQ; ++q) {
        float m = -INFINITY;
        for (uint k = 0; k < NB; ++k) {
            wts[k * NQ + q] = tot[k * NQ + q] * scale;
            m = metal::max(m, wts[k * NQ + q]);
        }
        float sum = 0.0f;
        for (uint k = 0; k < NB; ++k) {
            wts[k * NQ + q] = metal::precise::exp(wts[k * NQ + q] - m);
            sum += wts[k * NQ + q];
        }
        for (uint k = 0; k < NB; ++k) wts[k * NQ + q] = wts[k * NQ + q] / sum;
    }
    for (uint d = tid; d < D; d += TG) {
        float vals[NB];
@VALUES@
        for (uint q = 0; q < NQ; ++q) {
            float o = 0.0f;
            for (uint k = 0; k < NB; ++k) o += wts[k * NQ + q] * vals[k];
            out[((size_t)row * NQ + q) * D + d] = o;
        }
    }
"""
_ATTN_RES_ONEPASS_SRC = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint NS = TG / 32;
    constexpr uint NB = @NB@;
    constexpr uint NV = NB + NB * NQ;
    threadgroup float red[NS * NV];
    threadgroup float tot[NV];
    size_t base = (size_t)row * D;
    float acc[NV];
    for (uint j = 0; j < NV; ++j) acc[j] = 0.0f;
    for (uint d = tid; d < D; d += TG) {
        float qv[NQ];
        for (uint q = 0; q < NQ; ++q) qv[q] = float(query[q * D + d]);
@FUSED@
    }
    for (uint j = 0; j < NV; ++j) {
        float s = simd_sum(acc[j]);
        if (lane == 0) red[sg * NV + j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NV) {
        float s = 0.0f;
        for (uint g = 0; g < NS; ++g) s += red[g * NV + tid];
        tot[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[NB];
    for (uint k = 0; k < NB; ++k)
        inv[k] = metal::precise::rsqrt(tot[k] / (float)D + 1e-6f);
    float scale = metal::precise::rsqrt((float)D);
    float wts[NB * NQ];
    for (uint q = 0; q < NQ; ++q) {
        float m = -INFINITY;
        for (uint k = 0; k < NB; ++k) {
            wts[k * NQ + q] = (tot[NB + k * NQ + q] * inv[k]) * scale;
            m = metal::max(m, wts[k * NQ + q]);
        }
        float sum = 0.0f;
        for (uint k = 0; k < NB; ++k) {
            wts[k * NQ + q] = metal::precise::exp(wts[k * NQ + q] - m);
            sum += wts[k * NQ + q];
        }
        for (uint k = 0; k < NB; ++k) wts[k * NQ + q] = wts[k * NQ + q] / sum;
    }
    for (uint d = tid; d < D; d += TG) {
        float vals[NB];
@VALUES@
        for (uint q = 0; q < NQ; ++q) {
            float o = 0.0f;
            for (uint k = 0; k < NB; ++k) o += wts[k * NQ + q] * vals[k];
            out[((size_t)row * NQ + q) * D + d] = o;
        }
    }
"""
_ATTN_RES_KERNELS = {}


def _attn_res_kernel(count):
    onepass = bool(FAST_ATTN_RES_ONEPASS)
    kernel = _ATTN_RES_KERNELS.get((count, onepass))
    if kernel is None and onepass:
        fused = "\n".join(
            f"        {{ float v = float(x{k}[base + d]); acc[{k}] += v * v;"
            f" for (uint q = 0; q < NQ; ++q) acc[NB + {k} * NQ + q] += v * qv[q]; }}"
            for k in range(count)
        )
        values = "\n".join(
            f"        {{ float v = float(x{k}[base + d]);"
            f" vals[{k}] = NORMALIZE ? v * inv[{k}] : v; }}"
            for k in range(count)
        )
        source = (
            _ATTN_RES_ONEPASS_SRC.replace("@NB@", str(count))
            .replace("@FUSED@", fused)
            .replace("@VALUES@", values)
        )
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_attention_residual_onepass_{count}",
            input_names=[*(f"x{k}" for k in range(count)), "query"],
            output_names=["out"],
            source=source,
        )
        _ATTN_RES_KERNELS[(count, onepass)] = kernel
    if kernel is None:
        sumsq = "\n".join(
            f"        {{ float v = float(x{k}[base + d]); ss[{k}] += v * v; }}"
            for k in range(count)
        )
        dots = "\n".join(
            f"        {{ float key = float(x{k}[base + d]) * inv[{k}];"
            f" for (uint q = 0; q < NQ; ++q) dots[{k} * NQ + q] += key * qv[q]; }}"
            for k in range(count)
        )
        values = "\n".join(
            f"        {{ float v = float(x{k}[base + d]);"
            f" vals[{k}] = NORMALIZE ? v * inv[{k}] : v; }}"
            for k in range(count)
        )
        source = (
            _ATTN_RES_SRC.replace("@NB@", str(count))
            .replace("@SUMSQ@", sumsq)
            .replace("@DOTS@", dots)
            .replace("@VALUES@", values)
        )
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_attention_residual_{count}",
            input_names=[*(f"x{k}" for k in range(count)), "query"],
            output_names=["out"],
            source=source,
        )
        _ATTN_RES_KERNELS[(count, onepass)] = kernel
    return kernel


_ATTN_RES_DTYPES = (mx.float32, mx.bfloat16, mx.float16)


def _attention_residual_fast(blocks, partial, query, normalize_values):
    """Fused attention residual for a few rows; None when not applicable."""
    inputs = [*blocks, partial]
    shape = partial.shape
    if (
        len(shape) != 3
        or (shape[0] * shape[1] > 8 and not PREFILL_ATTN_RES)
        or len(inputs) > 8
        or query.ndim not in (1, 2)
        or query.shape[-1] != shape[-1]
        or query.dtype not in _ATTN_RES_DTYPES
        or not _gpu_ok()
    ):
        return None
    for a in inputs:
        if a.shape != shape or a.dtype not in _ATTN_RES_DTYPES:
            return None
    width = shape[-1]
    nq = 1 if query.ndim == 1 else query.shape[0]
    if nq < 1 or nq > 4:
        return None
    rows = shape[0] * shape[1]
    return _attn_res_kernel(len(inputs))(
        inputs=[*inputs, query],
        template=[
            ("TG", _ATTN_RES_TG),
            ("NQ", nq),
            ("D", width),
            ("NORMALIZE", bool(normalize_values)),
        ],
        grid=(_ATTN_RES_TG, rows, 1),
        threadgroup=(_ATTN_RES_TG, 1, 1),
        output_shapes=[(shape[0], shape[1], nq, width)],
        output_dtypes=[mx.float32],
    )[0]


_ATTN_RES_LAYERED = {}


def _attention_residual_layers(blocks, partial, queries, normalize_values):
    """The one-pass attention-residual kernel for every query set of queries
    [layers, nq, D] in one launch (grid z = layer); per layer the same
    arithmetic as _attention_residual_fast. None when not applicable."""
    inputs = [*blocks, partial]
    shape = partial.shape
    if (
        not FAST_ATTN_RES_ONEPASS
        or len(shape) != 3
        or (shape[0] * shape[1] > 8 and not PREFILL_ATTN_RES)
        or len(inputs) > 8
        or queries.ndim != 3
        or not 1 <= queries.shape[1] <= 4
        or queries.shape[-1] != shape[-1]
        or queries.dtype not in _ATTN_RES_DTYPES
        or any(a.shape != shape or a.dtype not in _ATTN_RES_DTYPES for a in inputs)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    count = len(inputs)
    kernel = _ATTN_RES_LAYERED.get(count)
    if kernel is None:
        fused = "\n".join(
            f"        {{ float v = float(x{k}[base + d]); acc[{k}] += v * v;"
            f" for (uint q = 0; q < NQ; ++q) acc[NB + {k} * NQ + q] += v * qv[q]; }}"
            for k in range(count)
        )
        values = "\n".join(
            f"        {{ float v = float(x{k}[base + d]);"
            f" vals[{k}] = NORMALIZE ? v * inv[{k}] : v; }}"
            for k in range(count)
        )
        source = (
            _ATTN_RES_ONEPASS_SRC.replace("@NB@", str(count))
            .replace("@FUSED@", fused)
            .replace("@VALUES@", values)
            .replace("query[q * D + d]", "query[((size_t)layer * NQ + q) * D + d]")
            .replace(
                "out[((size_t)row * NQ + q) * D + d]",
                "out[(((size_t)layer * ROWS + row) * NQ + q) * D + d]",
            )
        )
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_attention_residual_layers_{count}",
            input_names=[*(f"x{k}" for k in range(count)), "query"],
            output_names=["out"],
            source="    uint layer = threadgroup_position_in_grid.z;\n" + source,
        )
        _ATTN_RES_LAYERED[count] = kernel
    layers, nq, width = queries.shape
    rows = shape[0] * shape[1]
    return kernel(
        inputs=[*inputs, queries],
        template=[
            ("TG", _ATTN_RES_TG),
            ("NQ", nq),
            ("D", width),
            ("NORMALIZE", bool(normalize_values)),
            ("ROWS", rows),
        ],
        grid=(_ATTN_RES_TG, rows, layers),
        threadgroup=(_ATTN_RES_TG, 1, 1),
        output_shapes=[(layers, shape[0], shape[1], nq, width)],
        output_dtypes=[mx.float32],
    )[0]


def _norm_weight_f32(norm):
    """Exact FP32 copy of an RMSNorm weight without mutating module keys."""
    weight = norm["weight"]
    if weight.dtype == mx.float32:
        return weight
    cached = vars(norm).get("_weight_f32_cache")
    if cached is None or cached[0] is not weight:
        cached = (weight, weight.astype(mx.float32))
        object.__setattr__(norm, "_weight_f32_cache", cached)
    return cached[1]


def _norm_weight(norm, x):
    """An exact FP32 copy of an RMSNorm weight for FP32 rows (rms_norm would
    cast the weight on every call); None when not applicable."""
    if not (
        FAST_DECODE
        and FAST_NORM_F32
        and type(norm) is nn.RMSNorm
        and not norm.training
        and x.dtype == mx.float32
    ):
        return None
    return _norm_weight_f32(norm)


def _rms(norm, x):
    weight = _norm_weight(norm, x)
    if weight is None:
        return norm(x)
    return mx.fast.rms_norm(x, weight, norm.eps)


@mx.compile
def _softcap(logits, cap):
    return mx.tanh(logits / cap) * cap


@mx.compile
def _softcap_argmax(logits, cap):
    return mx.argmax(mx.tanh(logits / cap) * cap, axis=-1)


def _fast_glue(x):
    return FAST_DECODE and FAST_GLUE and x.shape[1] <= 8


_QKV_NORM_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint slot = threadgroup_position_in_grid.y;
    uint row = threadgroup_position_in_grid.z;
    const device T* src;
    device T* dst;
    uint width;
    uint head;
    int kind;
    if (slot < HQ) {
        kind = 0; head = slot; width = DH;
        src = q + ((size_t)row * HQ + head) * DH;
        dst = q_out + ((size_t)row * HQ + head) * DH;
    } else if (slot < HQ + HKV) {
        kind = 1; head = slot - HQ; width = DH;
        src = k + ((size_t)row * HKV + head) * DH;
        dst = k_out + ((size_t)row * HKV + head) * DH;
    } else if (slot < HQ + 2 * HKV) {
        kind = 2; head = slot - HQ - HKV; width = DH;
        src = v + ((size_t)row * HKV + head) * DH;
        dst = v_out + ((size_t)row * HKV + head) * DH;
    } else {
        kind = 3; head = slot - HQ - 2 * HKV; width = DR;
        src = r + ((size_t)row * HQ + head) * DR;
        dst = r_out + ((size_t)row * HQ + head) * DR;
    }
    float ss = 0.0f;
    for (uint d = lane; d < width; d += 32) {
        float val = float(src[d]);
        if (kind == 0) val = val * float(q_scale[head * DH + d]);
        else if (kind == 3) val = val * float(rel_scale[head * DR + d]);
        ss += val * val;
    }
    ss = simd_sum(ss);
    float f;
    if (kind == 2) {
        f = metal::precise::rsqrt(ss / float(width) + params[2]);
    } else {
        float th = kind == 3 ? params[1] : params[0];
        f = metal::min(th / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
    }
    for (uint d = lane; d < width; d += 32) {
        float val = float(src[d]);
        if (kind == 0) val = val * float(q_scale[head * DH + d]);
        else if (kind == 3) val = val * float(rel_scale[head * DR + d]);
        dst[d] = T(val * f);
    }
"""
_QKV_NORM_KERNEL = []
_QKV_NORM_PARAMS = {}


def _qkv_norm_fast(
    q, k, v, r, q_scale, rel_scale, n_heads, n_kv, head_dim, d_rel, qk_th, rel_th, eps
):
    """l2_clip(q*q_scale), l2_clip(k), rms_norm(v), l2_clip(r*rel_scale) in one
    launch for a few rows; None when not applicable."""
    dtype = q.dtype
    if (
        q.ndim != 3
        or dtype not in _ATTN_RES_DTYPES
        or any(a.dtype != dtype for a in (k, v, r))
        or q_scale.dtype not in _ATTN_RES_DTYPES
        or rel_scale.dtype not in _ATTN_RES_DTYPES
        or q.shape[0] * q.shape[1] > 8
        or q.shape[-1] != n_heads * head_dim
        or k.shape != (q.shape[0], q.shape[1], n_kv * head_dim)
        or v.shape != k.shape
        or r.shape != (q.shape[0], q.shape[1], n_heads * d_rel)
        or q_scale.shape != (n_heads, head_dim)
        or rel_scale.shape != (n_heads, d_rel)
        or not _gpu_ok()
    ):
        return None
    if not _QKV_NORM_KERNEL:
        _QKV_NORM_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_qkv_norm",
                input_names=["q", "k", "v", "r", "q_scale", "rel_scale", "params"],
                output_names=["q_out", "k_out", "v_out", "r_out"],
                source=_QKV_NORM_SRC,
                compile_options={"math_mode": "safe"},
            )
        )
    key = (float(qk_th), float(rel_th), float(eps))
    params = _QKV_NORM_PARAMS.get(key)
    if params is None:
        params = mx.array(list(key), mx.float32)
        _QKV_NORM_PARAMS[key] = params
    rows = q.shape[0] * q.shape[1]
    return _QKV_NORM_KERNEL[0](
        inputs=[q, k, v, r, q_scale, rel_scale, params],
        template=[
            ("T", dtype),
            ("HQ", n_heads),
            ("HKV", n_kv),
            ("DH", head_dim),
            ("DR", d_rel),
        ],
        grid=(32, 2 * n_heads + 2 * n_kv, rows),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape, k.shape, v.shape, r.shape],
        output_dtypes=[dtype, dtype, dtype, dtype],
    )


@partial(mx.compile, shapeless=True)
def _output_gate(out, gate):
    return (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(
        out.dtype
    )


@mx.compile
def _sum_f32(a, b):
    return a.astype(mx.float32) + b.astype(mx.float32)


_SUM_AS = {}


def _sum_f32_as(a, b, dtype):
    fn = _SUM_AS.get(dtype)
    if fn is None:
        fn = mx.compile(
            lambda p, q: (p.astype(mx.float32) + q.astype(mx.float32)).astype(dtype)
        )
        _SUM_AS[dtype] = fn
    return fn(a, b)


@mx.compile
def _log_scale(q, r, offset, alpha, floor):
    positions = mx.arange(q.shape[1]) + offset[..., None] + 1
    tau = 1 + alpha * mx.log(mx.maximum(positions / floor, 1))
    tau = tau[..., None, None]
    return (
        (q.astype(mx.float32) * tau).astype(q.dtype),
        (r.astype(mx.float32) * tau).astype(r.dtype),
    )


@mx.compile
def _dynamic_conv(x, context, dynamic, static_weight, num_heads):
    b, length, channels = x.shape
    k = static_weight.shape[0]
    xf = x.astype(mx.float32)
    dynamic = dynamic.astype(mx.float32).reshape(b, length, num_heads, 1, k)
    weights = static_weight.T.reshape(num_heads, -1, k) + dynamic
    out = mx.zeros_like(xf).reshape(b, length, num_heads, -1)
    for lag in range(k):
        values = context[:, k - 1 - lag : k - 1 - lag + length].reshape(out.shape)
        out = out + values * weights[..., lag]
    return ((out.reshape(x.shape) + xf) / math.sqrt(2 * k + 1)).astype(x.dtype)


@mx.compile
def _blend_controllers(x, message, down, gates, eps):
    """Several MessageControllers at once: row i of the second-to-last axis uses
    controller i (stacked weights). Same per-row arithmetic as MessageController."""
    x = mx.broadcast_to(x, message.shape)
    width = x.shape[-1]
    count = message.shape[-2]
    pair = mx.concatenate(
        [mx.fast.rms_norm(x, None, eps), mx.fast.rms_norm(message, None, eps)],
        axis=-1,
    )
    pair = pair.reshape(-1, count, 2 * width).swapaxes(0, 1).astype(down.dtype)
    hidden = (pair @ down.swapaxes(-1, -2)).astype(mx.float32)
    fg = mx.tanh(hidden @ gates.swapaxes(-1, -2))
    fg = fg.swapaxes(0, 1).reshape(*message.shape[:-1], 2 * width)
    forget, gain = fg[..., :width], fg[..., width:]
    return (1 - forget) * x + gain * message


@mx.compile
def l2_clip(x, threshold, scale=None):
    dtype = x.dtype
    x = x.astype(mx.float32)
    if scale is not None:
        x = x * scale.astype(mx.float32)
    norm = mx.sqrt(mx.sum(mx.square(x), axis=-1, keepdims=True))
    return (x * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(dtype)


@mx.compile
def _softcapped_swiglu(up, gate, gate_cap, up_cap):
    dtype = gate.dtype
    gate, up = gate.astype(mx.float32), up.astype(mx.float32)
    return (
        mx.tanh(gate / gate_cap)
        * gate_cap
        * mx.sigmoid(gate)
        * mx.tanh(up / up_cap)
        * up_cap
    ).astype(dtype)


@mx.compile
def _route(x, weight, bias, top_k, route_scale):
    scores = mx.sigmoid(x.astype(mx.float32) @ weight.astype(mx.float32).T)
    indices = mx.argpartition(-(scores + bias), top_k - 1, axis=-1)[..., :top_k]
    indices = mx.stop_gradient(indices)
    weights = mx.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20) * route_scale
    return indices, weights


@partial(mx.compile, shapeless=True)
def _route_logits(x, weight):
    return x.astype(mx.float32) @ weight.astype(mx.float32).T


@mx.compile
def _route_scores(x, weight):
    return mx.sigmoid(x.astype(mx.float32) @ weight.astype(mx.float32).T)


@mx.compile
def _combine_routes(out, weights):
    return (out.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(out.dtype)


@mx.compile
def _attention_residual(states, query, normalize_values):
    states = states.astype(mx.float32)
    keys = mx.fast.rms_norm(states, None, 1e-6)
    scores = (keys @ query.reshape(-1, states.shape[-1]).T) * states.shape[-1] ** -0.5
    weights = mx.softmax(scores, axis=-2).swapaxes(-1, -2)
    return weights @ (keys if normalize_values else states)


_conv_history_kernel = mx.fast.metal_kernel(
    name="inkling_masked_conv_history",
    input_names=["state", "inputs", "mask"],
    output_names=["out"],
    ensure_row_contiguous=False,
    source=r"""
    uint index = thread_position_in_grid.x;
    int B = inputs_shape[0], L = inputs_shape[1], C = inputs_shape[2];
    int W = state_shape[1];
    if (index >= B * L * W * C) return;
    int c = index % C, w = (index / C) % W;
    int t = (index / (C * W)) % L, b = index / (C * W * L);
    int count = 0, start = 0;
    for (int j = 0; j <= t; ++j) {
        if (mask[b * mask_strides[0] + j * mask_strides[1]]) {
            if (count == 0) start = j;
            ++count;
        }
    }
    int logical = count - W + w;
    out[index] = logical < 0
        ? state[b * state_strides[0] + (W + logical) * state_strides[1]
                + c * state_strides[2]]
        : inputs[b * inputs_strides[0] + (start + logical) * inputs_strides[1]
                 + c * inputs_strides[2]];
    """,
)


@mx.compile
def _conv_state_history_fallback(state, inputs, mask):
    width = state.shape[1]
    count = mx.cumsum(mask.astype(mx.int32), axis=1)
    start = mx.argmax(mask.astype(mx.int32), axis=1)
    logical = mx.arange(width)[None, None, :] + count[:, :, None] - width
    indices = mx.where(
        logical >= 0,
        width + start[:, None, None] + mx.maximum(logical, 0),
        width + logical,
    )
    combined = mx.concatenate([state, inputs], axis=1)
    return mx.take_along_axis(combined[:, None], indices[..., None], axis=2)


def _conv_state_history(state, inputs, mask):
    """Select every masked prefix's state without repeated prefix forwards."""
    batch, length, channels = inputs.shape
    width = state.shape[1]
    if (
        width > 0
        and length <= 8
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        return _conv_history_kernel(
            inputs=[state, inputs, mask],
            grid=(batch * length * width * channels, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, length, width, channels)],
            output_dtypes=[state.dtype],
        )[0]
    return _conv_state_history_fallback(state, inputs, mask)


def _update_conv_cache(cache, index, state, inputs, mask):
    if cache is None:
        return
    speculating = getattr(cache, "is_speculating", False)
    if speculating and mask is not None:
        # Physical prefixes can retain different numbers of valid tokens.
        # Avoid rebuilding a separate reduction, concat and gather per prefix.
        states = _conv_state_history(state, inputs, mask)
        final = states[:, -1]
        cache.record_speculative_states(
            index, states[:, :-1] if inputs.shape[1] > 1 else None, final
        )
    elif speculating and state.shape[1] > 0:
        ctx = mx.concatenate([state, inputs], axis=1)
        cache.record_speculative_window(index, ctx, state.shape[1])
        final = ctx[:, -state.shape[1] :]
    else:
        final = _next_conv_state(state, inputs, mask)
    cache[index] = final


def _dyn_conv_ok(mod, x, dyn, cache, mask):
    """Whether the one-launch dynamic conv applies (no mask)."""
    k = mod.kernel_size
    if not (
        FAST_DECODE
        and FAST_DYN_CONV
        and not mod.training
        and cache is not None
        and mask is None
        and k >= 2
        and x.ndim == 3
        and x.dtype in _ATTN_RES_DTYPES
        and dyn.dtype in _ATTN_RES_DTYPES
        and dyn.shape == (x.shape[0], x.shape[1], mod.num_heads * k)
        and x.shape[-1] % mod.num_heads == 0
        and mod.static_weight.shape == (k, x.shape[-1])
        and mod.static_weight.dtype in _ATTN_RES_DTYPES
        and _gpu_ok()
    ):
        return False
    is_spec = getattr(cache, "is_speculating", False)
    state = cache[mod.conv_idx]
    if is_spec:
        return (
            x.shape[0] == 1
            and 1 <= x.shape[1] <= 8
            and state is not None
            and state.shape == (1, k - 1, x.shape[-1])
            and state.dtype == mx.float32
        )
    if x.shape[1] > 8 and not FAST_PREFILL_SCONV:
        return False
    return state is None or (
        state.shape == (x.shape[0], k - 1, x.shape[-1]) and state.dtype == mx.float32
    )


def _dyn_conv_fast(mod, x, dyn, cache):
    """Dynamic short conv in one launch, writing next fp32 state (or ctx when
    speculating). Same per-element arithmetic as _dynamic_conv."""
    k = mod.kernel_size
    state = cache[mod.conv_idx]
    if state is None:
        state = mx.zeros((x.shape[0], k - 1, x.shape[-1]), mx.float32)
    is_spec = getattr(cache, "is_speculating", False)
    out, ns = dynamic_conv_state(
        x, state, mod["static_weight"], dyn, mod.num_heads, k, is_spec
    )
    if is_spec:
        cache.record_speculative_window(mod.conv_idx, ns, k - 1)
        cache[mod.conv_idx] = ns[:, x.shape[1] :]
    else:
        cache[mod.conv_idx] = ns
    return out


_SCONV_PAIR_SRC = r"""
    uint i = thread_position_in_grid.x;
    int L = kx_shape[1];
    int C = kx_shape[2];
    if ((int)i >= 2 * L * C) return;
    bool second = (int)i >= L * C;
    int rem = second ? (int)i - L * C : (int)i;
    int t = rem / C;
    int c = rem % C;
    float xt, v0, v1, v2;
    float w0, w1, w2, w3;
    if (second) {
        xt = float(vx[(size_t)t * vx_strides[1] + (size_t)c * vx_strides[2]]);
        vctx[(size_t)(3 + t) * C + c] = xt;
        if (t == 0) {
            vctx[0 * C + c] = float(vs[0 * vs_strides[1] + (size_t)c * vs_strides[2]]);
            vctx[1 * C + c] = float(vs[1 * vs_strides[1] + (size_t)c * vs_strides[2]]);
            vctx[2 * C + c] = float(vs[2 * vs_strides[1] + (size_t)c * vs_strides[2]]);
        }
        v0 = t < 3 ? float(vs[(size_t)t * vs_strides[1] + (size_t)c * vs_strides[2]])
                   : float(vx[(size_t)(t - 3) * vx_strides[1] + (size_t)c * vx_strides[2]]);
        v1 = (t + 1) < 3 ? float(vs[(size_t)(t + 1) * vs_strides[1] + (size_t)c * vs_strides[2]])
                         : float(vx[(size_t)(t - 2) * vx_strides[1] + (size_t)c * vx_strides[2]]);
        v2 = (t + 2) < 3 ? float(vs[(size_t)(t + 2) * vs_strides[1] + (size_t)c * vs_strides[2]])
                         : float(vx[(size_t)(t - 1) * vx_strides[1] + (size_t)c * vx_strides[2]]);
        w0 = float(vw[(size_t)c * vw_strides[0] + 0 * vw_strides[1]]);
        w1 = float(vw[(size_t)c * vw_strides[0] + 1 * vw_strides[1]]);
        w2 = float(vw[(size_t)c * vw_strides[0] + 2 * vw_strides[1]]);
        w3 = float(vw[(size_t)c * vw_strides[0] + 3 * vw_strides[1]]);
    } else {
        xt = float(kx[(size_t)t * kx_strides[1] + (size_t)c * kx_strides[2]]);
        kctx[(size_t)(3 + t) * C + c] = xt;
        if (t == 0) {
            kctx[0 * C + c] = float(ks[0 * ks_strides[1] + (size_t)c * ks_strides[2]]);
            kctx[1 * C + c] = float(ks[1 * ks_strides[1] + (size_t)c * ks_strides[2]]);
            kctx[2 * C + c] = float(ks[2 * ks_strides[1] + (size_t)c * ks_strides[2]]);
        }
        v0 = t < 3 ? float(ks[(size_t)t * ks_strides[1] + (size_t)c * ks_strides[2]])
                   : float(kx[(size_t)(t - 3) * kx_strides[1] + (size_t)c * kx_strides[2]]);
        v1 = (t + 1) < 3 ? float(ks[(size_t)(t + 1) * ks_strides[1] + (size_t)c * ks_strides[2]])
                         : float(kx[(size_t)(t - 2) * kx_strides[1] + (size_t)c * kx_strides[2]]);
        v2 = (t + 2) < 3 ? float(ks[(size_t)(t + 2) * ks_strides[1] + (size_t)c * ks_strides[2]])
                         : float(kx[(size_t)(t - 1) * kx_strides[1] + (size_t)c * kx_strides[2]]);
        w0 = float(kw[(size_t)c * kw_strides[0] + 0 * kw_strides[1]]);
        w1 = float(kw[(size_t)c * kw_strides[0] + 1 * kw_strides[1]]);
        w2 = float(kw[(size_t)c * kw_strides[0] + 2 * kw_strides[1]]);
        w3 = float(kw[(size_t)c * kw_strides[0] + 3 * kw_strides[1]]);
    }
    float value = 0.0f;
    value = value + v0 * w0;
    value = value + v1 * w1;
    value = value + v2 * w2;
    value = value + xt * w3;
    T y = T((value + xt) / divisor);
    device T* yo = second ? vo : ko;
    yo[(size_t)t * C + c] = y;
"""
_SCONV_PAIR_KERNEL = []
_SCONV_PAIR_DIVISOR = {}


def _sconv_pair(attn, k, v, conv, mask):
    """k_sconv and v_sconv of an unmasked sliding step in one launch, writing the
    next fp32 conv states (and the fp32 window context when speculating); None
    when not applicable."""
    ksc, vsc = attn["k_sconv"], attn["v_sconv"]
    if not (
        FAST_DECODE
        and FAST_SCONV_PAIR
        and not attn.training
        and conv is not None
        and mask is None
        and type(ksc) is ShortConvolution
        and type(vsc) is ShortConvolution
        and ksc.kernel_size == 4
        and vsc.kernel_size == 4
        and k.ndim == 3
        and (k.shape[1] <= 8 or FAST_PREFILL_SCONV)
        and v.shape == k.shape
        and k.dtype in _ATTN_RES_DTYPES
        and v.dtype == k.dtype
        and _gpu_ok()
    ):
        return None
    batch, length, width = k.shape
    speculating = getattr(conv, "is_speculating", False)
    if speculating and (batch != 1 or length > 8):
        return None
    ks, vs = conv[ksc.conv_idx], conv[vsc.conv_idx]
    kw, vw = ksc["conv"]["weight"], vsc["conv"]["weight"]
    if (
        (ks is not None and (ks.shape != (batch, 3, width) or ks.dtype != mx.float32))
        or (
            vs is not None and (vs.shape != (batch, 3, width) or vs.dtype != mx.float32)
        )
        or kw.ndim != 3
        or vw.ndim != 3
        or kw.shape[0] != width
        or vw.shape[0] != width
        or kw.shape[1] != 4
        or vw.shape[1] != 4
    ):
        return None
    if ks is None:
        ks = mx.zeros((batch, 3, width), mx.float32)
    if vs is None:
        vs = mx.zeros((batch, 3, width), mx.float32)
    if not speculating:
        ko, vo, kn, vn = sconv_pair_state(k, v, ks, vs, kw, vw)
        conv[ksc.conv_idx] = kn
        conv[vsc.conv_idx] = vn
        return ko, vo
    if not _SCONV_PAIR_KERNEL:
        _SCONV_PAIR_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_sconv_pair",
                input_names=["kx", "vx", "ks", "vs", "kw", "vw", "divisor"],
                output_names=["ko", "vo", "kctx", "vctx"],
                source=_SCONV_PAIR_SRC,
                ensure_row_contiguous=False,
                compile_options={"math_mode": "safe"},
            )
        )
    divisor = _SCONV_PAIR_DIVISOR.get(4)
    if divisor is None:
        divisor = mx.array(math.sqrt(4 + 1), mx.float32)
        _SCONV_PAIR_DIVISOR[4] = divisor
    ko, vo, kctx, vctx = _SCONV_PAIR_KERNEL[0](
        inputs=[k, v, ks, vs, kw, vw, divisor],
        template=[("T", k.dtype)],
        grid=(2 * length * width, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            k.shape,
            v.shape,
            (1, 3 + length, width),
            (1, 3 + length, width),
        ],
        output_dtypes=[k.dtype, v.dtype, mx.float32, mx.float32],
    )
    conv.record_speculative_window(ksc.conv_idx, kctx, 3)
    conv.record_speculative_window(vsc.conv_idx, vctx, 3)
    conv[ksc.conv_idx] = kctx[:, length:]
    conv[vsc.conv_idx] = vctx[:, length:]
    return ko, vo


_COMBINE_SCONV_SRC = r"""
    uint c = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    const int B = res_shape[0];
    const int C = res_shape[2];
    if ((int)b >= B || (int)c >= C) return;
    size_t eo_base = (size_t)b * K * C;
    size_t rw_base = (size_t)b * K;
    size_t st_base = (size_t)b * 3 * C;
    size_t bc = (size_t)b * C + c;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float p = float(eo[eo_base + (size_t)k * C + c]) * float(rw[rw_base + k]);
        acc = acc + p;
    }
    T h = T(acc);
    float xh = float(h);
    float s0 = state[st_base + c];
    float s1 = state[st_base + C + c];
    float s2 = state[st_base + 2 * C + c];
    float w0 = weight[c * 4 + 0];
    float w1 = weight[c * 4 + 1];
    float w2 = weight[c * 4 + 2];
    float w3 = weight[c * 4 + 3];
    float value = 0;
    value = value + s0 * w0;
    value = value + s1 * w1;
    value = value + s2 * w2;
    value = value + xh * w3;
    T y = T((value + xh) / divisor);
    out[bc] = O(float(res[bc]) + float(y));
    ns[st_base + c] = s1;
    ns[st_base + C + c] = s2;
    ns[st_base + 2 * C + c] = xh;
"""
_COMBINE_SCONV_KERNEL = []
_COMBINE_SCONV_DIVISOR = {}


def _combine_sconv_state(sconv, conv, mask, residual):
    """The fp32 conv state when the combine+mlp_sconv kernel applies, else None."""
    if not (
        FAST_DECODE
        and FAST_COMBINE_SCONV
        and not sconv.training
        and conv is not None
        and mask is None
        and not getattr(conv, "is_speculating", False)
        and type(sconv) is ShortConvolution
        and sconv.kernel_size == 4
        and residual.ndim == 3
        and 1 <= residual.shape[0] <= 8
        and residual.shape[1] == 1
        and residual.dtype == mx.float32
        and residual.shape[-1] % 128 == 0
        and _gpu_ok()
    ):
        return None
    batch, width = residual.shape[0], residual.shape[-1]
    state = conv[sconv.conv_idx]
    weight = sconv["conv"]["weight"]
    if (
        state is None
        or state.shape != (batch, 3, width)
        or state.dtype != mx.float32
        or weight.shape != (width, 4, 1)
    ):
        return None
    return state


def _combine_sconv(sconv, conv, state, out, weights, residual, dtype):
    """bf16(sum_k out_k * w_k) -> short conv -> residual + conv (dtype), and the
    next fp32 conv state, in one launch for 1 <= B <= 8 plain decode rows."""
    if not _COMBINE_SCONV_KERNEL:
        _COMBINE_SCONV_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_moe_combine_sconv",
                input_names=["eo", "rw", "state", "weight", "res", "divisor"],
                output_names=["out", "ns"],
                source=_COMBINE_SCONV_SRC,
                compile_options={"math_mode": "safe"},
            )
        )
    divisor = _COMBINE_SCONV_DIVISOR.get(4)
    if divisor is None:
        divisor = mx.array(math.sqrt(4 + 1), mx.float32)
        _COMBINE_SCONV_DIVISOR[4] = divisor
    batch, width = residual.shape[0], residual.shape[-1]
    y, ns = _COMBINE_SCONV_KERNEL[0](
        inputs=[out, weights, state, sconv["conv"]["weight"], residual, divisor],
        template=[("T", out.dtype), ("O", dtype), ("K", out.shape[-2])],
        grid=(width, batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[residual.shape, (batch, 3, width)],
        output_dtypes=[dtype, mx.float32],
    )
    conv[sconv.conv_idx] = ns
    return y


_TOPK_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    constexpr int PER = (E + 31) / 32;
    float sc[PER];
    float sel[PER];
    bool taken[PER];
    for (int t = 0; t < PER; ++t) {
        int j = (int)lane + t * 32;
        taken[t] = j >= E;
        sc[t] = j < E ? float(scores[(size_t)row * E + j]) : 0.0f;
        sel[t] = j < E ? sc[t] + float(bias[j]) : -INFINITY;
    }
    float wv[K];
    uint wi[K];
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int bt = -1;
        for (int t = 0; t < PER; ++t) {
            if (!taken[t] && (bt < 0 || sel[t] > best)) {
                best = sel[t];
                bt = t;
            }
        }
        float g = simd_max(bt >= 0 ? best : -INFINITY);
        uint cand = (bt >= 0 && best == g) ? (uint)((int)lane + bt * 32) : 0xFFFFFFFFu;
        uint win = simd_min(cand);
        float w = simd_shuffle(bt >= 0 ? sc[bt] : 0.0f, (ushort)(win & 31u));
        if (bt >= 0 && cand == win) taken[bt] = true;
        wi[k] = win;
        wv[k] = w;
        total = total + w;
    }
    if (lane == 0) {
        float denom = total + 1e-20f;
        float rs = scale[0];
        for (int k = 0; k < K; ++k) {
            idx[(size_t)row * K + k] = wi[k];
            wts[(size_t)row * K + k] = wv[k] / denom * rs;
        }
    }
"""
_TOPK_KERNEL = []
_TOPK_LOGITS_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    constexpr int PER = (E + 31) / 32;
    float sc[PER];
    float sel[PER];
    bool taken[PER];
    for (int t = 0; t < PER; ++t) {
        int j = (int)lane + t * 32;
        taken[t] = j >= E;
        if (j < E) {
            float l = float(logits[(size_t)row * E + j]);
            float y = 1.0f / (1.0f + metal::exp(metal::abs(l)));
            sc[t] = (l < 0.0f) ? y : (1.0f - y);
            sel[t] = sc[t] + float(bias[j]);
        } else {
            sc[t] = 0.0f;
            sel[t] = -INFINITY;
        }
    }
    float wv[K];
    uint wi[K];
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int bt = -1;
        for (int t = 0; t < PER; ++t) {
            if (!taken[t] && (bt < 0 || sel[t] > best)) {
                best = sel[t];
                bt = t;
            }
        }
        float g = simd_max(bt >= 0 ? best : -INFINITY);
        uint cand = (bt >= 0 && best == g) ? (uint)((int)lane + bt * 32) : 0xFFFFFFFFu;
        uint win = simd_min(cand);
        float w = simd_shuffle(bt >= 0 ? sc[bt] : 0.0f, (ushort)(win & 31u));
        if (bt >= 0 && cand == win) taken[bt] = true;
        wi[k] = win;
        wv[k] = w;
        total = total + w;
    }
    if (lane == 0) {
        float denom = total + 1e-20f;
        float rs = scale[0];
        for (int k = 0; k < K; ++k) {
            idx[(size_t)row * K + k] = wi[k];
            wts[(size_t)row * K + k] = wv[k] / denom * rs;
        }
    }
"""
_TOPK_LOGITS_KERNEL = []
_ROUTE_SCALE = {}


def _route_scale_array(value):
    arr = _ROUTE_SCALE.get(float(value))
    if arr is None:
        arr = mx.array([float(value)], mx.float32)
        _ROUTE_SCALE[float(value)] = arr
    return arr


def _topk_route(scores, bias, scale, top_k):
    """Top-k of scores + bias (lowest index on ties), weights = chosen scores /
    (sum + 1e-20) * scale, for one row in one launch."""
    if not _TOPK_KERNEL:
        _TOPK_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_route_topk",
                input_names=["scores", "bias", "scale"],
                output_names=["idx", "wts"],
                source=_TOPK_SRC,
                compile_options={"math_mode": "safe"},
            )
        )
    shape = (*scores.shape[:-1], top_k)
    idx, wts = _TOPK_KERNEL[0](
        inputs=[scores, bias, scale],
        template=[("E", scores.shape[-1]), ("K", top_k)],
        grid=(32, max(1, scores.size // scores.shape[-1]), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return idx, wts


def _topk_route_logits(logits, bias, scale, top_k):
    """Sigmoid(logits) + bias top-k routing and renormalization in one launch."""
    if not _TOPK_LOGITS_KERNEL:
        _TOPK_LOGITS_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_route_topk_logits",
                input_names=["logits", "bias", "scale"],
                output_names=["idx", "wts"],
                source=_TOPK_LOGITS_SRC,
            )
        )
    shape = (*logits.shape[:-1], top_k)
    idx, wts = _TOPK_LOGITS_KERNEL[0](
        inputs=[logits, bias, scale],
        template=[("E", logits.shape[-1]), ("K", top_k)],
        grid=(32, max(1, logits.size // logits.shape[-1]), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return idx, wts


_MOE_VISIT = {}
_MOE_VISIT_KEYS = ("weight", "scales", "biases")
_MOE_LHS_INDICES = {}


def _moe_lhs_indices(top_k):
    pair = _MOE_LHS_INDICES.get(top_k)
    if pair is None:
        lhs_zero = mx.zeros((1, 1, top_k), dtype=mx.uint32)
        lhs_seq = mx.arange(top_k, dtype=mx.uint32).reshape(1, 1, top_k)
        mx.eval(lhs_zero, lhs_seq)
        pair = (lhs_zero, lhs_seq)
        _MOE_LHS_INDICES[top_k] = pair
    return pair


def _moe_visit_fn(key):
    fn = _MOE_VISIT.get(key)
    if fn is not None:
        return fn
    (
        eps,
        dtype,
        top_k,
        route_scale,
        gate_cap,
        up_cap,
        quants,
        split,
        topk,
        topk_logits,
        has_norm,
    ) = key

    def run(hidden, gate_w, bias, scale, lhs_zero, lhs_seq, *arrays):
        pos = 0
        norm_w = None
        if has_norm:
            norm_w = arrays[0]
            pos = 1
        projs = []
        for group_size, bits, mode, has_b, has_gs in quants:
            w, s = arrays[pos], arrays[pos + 1]
            pos += 2
            b = arrays[pos] if has_b else None
            if has_b:
                pos += 1
            gs = arrays[pos] if has_gs else None
            if has_gs:
                pos += 1
            projs.append((w, s, b, gs, group_size, bits, mode))

        def project(value, lhs_idx, idx, p):
            w, s, b, gs, group_size, bits, mode = p
            return mx.gather_qmm(
                value,
                w,
                s,
                b,
                lhs_indices=lhs_idx,
                rhs_indices=idx,
                transpose=True,
                group_size=group_size,
                bits=bits,
                mode=mode,
                global_scale=gs,
                sorted_indices=False,
            )

        x = mx.fast.rms_norm(hidden, norm_w, eps).astype(dtype) if has_norm else hidden
        logits = x.astype(mx.float32) @ gate_w.astype(mx.float32).T
        if topk and topk_logits:
            indices, weights = _topk_route_logits(logits, bias, scale, top_k)
        elif topk:
            scores = mx.sigmoid(logits)
            indices, weights = _topk_route(scores, bias, scale, top_k)
        else:
            scores = mx.sigmoid(logits)
            indices = mx.argpartition(-(scores + bias), top_k - 1, axis=-1)[..., :top_k]
            weights = mx.take_along_axis(scores, indices, axis=-1)
            weights = (
                weights / (weights.sum(axis=-1, keepdims=True) + 1e-20) * route_scale
            )
        xe = mx.expand_dims(x, (-2, -3))
        up = project(xe, lhs_zero, indices, projs[1])
        gate = project(xe, lhs_zero, indices, projs[0])
        down = projs[2]
        gf, uf = gate.astype(mx.float32), up.astype(mx.float32)
        act = (
            mx.tanh(gf / gate_cap)
            * gate_cap
            * mx.sigmoid(gf)
            * mx.tanh(uf / up_cap)
            * up_cap
        ).astype(gate.dtype)
        out = project(act, lhs_seq, indices, down).squeeze(-2)
        if split:
            return out, weights
        return (
            (out.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(out.dtype)
        )

    fn = mx.compile(run)
    _MOE_VISIT[key] = fn
    return fn


class ShortConvolution(InklingShortConvolution):
    def fused(self, x, cache, mask, residual, mode):
        """Kernel with the decoder's residual add and state update folded in.

        mode 1: fp32 out = conv (+ residual); mode 2: model-dtype out = residual + conv.
        """
        if not (
            FAST_DECODE
            and FAST_SCONV_RES
            and not self.training
            and x.ndim == 3
            and self.kernel_size == 4
            and (
                residual is None
                or (residual.shape == x.shape and residual.dtype in _ATTN_RES_DTYPES)
            )
            and _gpu_ok()
        ):
            return None
        speculating = cache is not None and getattr(cache, "is_speculating", False)
        if (
            cache is not None
            and mask is None
            and not speculating
            and x.dtype in _ATTN_RES_DTYPES
            and (x.shape[1] <= 8 or FAST_PREFILL_SCONV)
        ):
            state = cache[self.conv_idx]
            if state is None:
                state = mx.zeros((x.shape[0], self.kernel_size - 1, x.shape[-1]))
            out, ns = short_convolution_state_residual(
                state, self["conv"]["weight"], x, self.kernel_size, residual, mode
            )
            cache[self.conv_idx] = ns
            return out
        if not (
            x.dtype == mx.bfloat16
            and x.shape[0] <= 8
            and x.shape[1] <= 8
            and x.shape[-1] % 128 == 0
        ):
            return None
        state = cache[self.conv_idx] if cache is not None else None
        if state is None:
            state = mx.zeros((x.shape[0], self.kernel_size - 1, x.shape[-1]))
        if (
            cache is not None
            and mask is None
            and x.shape[0] == 1
            and state.shape == (1, self.kernel_size - 1, x.shape[-1])
            and state.dtype == mx.float32
        ):
            out, ctx = short_convolution_residual_ctx(
                state,
                self["conv"]["weight"],
                x,
                self.kernel_size,
                residual,
                mode,
            )
            if getattr(cache, "is_speculating", False):
                cache.record_speculative_window(
                    self.conv_idx, ctx, self.kernel_size - 1
                )
            cache[self.conv_idx] = ctx[:, x.shape[1] :]
            return out
        _update_conv_cache(cache, self.conv_idx, state, x, mask)
        return short_convolution_residual(
            state, self["conv"]["weight"], x, mask, self.kernel_size, residual, mode
        )

    def __call__(self, x, cache=None, mask=None):
        # Keep the convolution, residual, and scaling in FP32. The checkpoint
        # stores BF16 taps, but rounding the convolution before adding the
        # residual changes both reference parity and prefill/decode consistency.
        state = cache[self.conv_idx] if cache is not None else None
        if state is None:
            state = mx.zeros((x.shape[0], self.kernel_size - 1, x.shape[-1]))
        speculating = cache is not None and getattr(cache, "is_speculating", False)
        if (
            FAST_DECODE
            and FAST_PREFILL_SCONV
            and not self.training
            and cache is not None
            and mask is None
            and not speculating
            and self.kernel_size == 4
            and x.ndim == 3
            and x.dtype in _ATTN_RES_DTYPES
            and _gpu_ok()
        ):
            out, ns = short_convolution_state_residual(
                state, self["conv"]["weight"], x, self.kernel_size, None, 0
            )
            cache[self.conv_idx] = ns
            return out
        if (
            not self.training
            and x.dtype == mx.bfloat16
            and self.kernel_size == 4
            and x.shape[0] <= 8
            and x.shape[1] <= 8
            and x.shape[-1] % 128 == 0
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        ):
            from .kernels import short_convolution

            # Temporal selection promotes selected BF16 values into FP32 state.
            # Invalid positions never enter that state. The convolution itself
            # reads masked inputs directly, without materializing a concat.
            _update_conv_cache(cache, self.conv_idx, state, x, mask)
            return short_convolution(state, self.conv.weight, x, mask, self.kernel_size)
        xf = x.astype(mx.float32)
        inputs = xf if mask is None else mx.where(mask[..., None], xf, 0)
        context = mx.concatenate([state, inputs], axis=1)
        _update_conv_cache(cache, self.conv_idx, state, inputs, mask)
        out = mx.conv1d(
            context, self.conv.weight.astype(mx.float32), groups=x.shape[-1]
        )
        return ((out + xf) / math.sqrt(self.kernel_size + 1)).astype(x.dtype)


class DynamicShortConvolution(nn.Module):
    def __init__(self, config, channels, num_heads, conv_idx):
        super().__init__()
        self.kernel_size = config.sconv_kernel_size
        self.num_heads = num_heads
        self.conv_idx = conv_idx
        self.static_weight = mx.zeros((self.kernel_size, channels))
        self.weight_proj = nn.Linear(
            config.hidden_size, num_heads * self.kernel_size, bias=False
        )

    def __call__(self, x, dynamic_input, cache=None, mask=None, dyn=None):
        b, length, channels = x.shape
        k = self.kernel_size
        if dyn is None:
            dyn = self["weight_proj"](dynamic_input)
        if _dyn_conv_ok(self, x, dyn, cache, mask):
            return _dyn_conv_fast(self, x, dyn, cache)
        xf = x.astype(mx.float32)
        inputs = xf if mask is None else mx.where(mask[..., None], xf, 0)
        state = cache[self.conv_idx] if cache is not None else None
        if state is None:
            state = mx.zeros((b, k - 1, channels), mx.float32)
        context = mx.concatenate([state, inputs], axis=1)
        _update_conv_cache(cache, self.conv_idx, state, inputs, mask)
        if _fast_glue(x) and not self.training:
            return _dynamic_conv(
                x,
                context,
                dyn,
                self.static_weight,
                self.num_heads,
            )
        dynamic = dyn.astype(mx.float32).reshape(b, length, self.num_heads, 1, k)
        weights = self.static_weight.T.reshape(self.num_heads, -1, k) + dynamic
        out = mx.zeros_like(xf).reshape(b, length, self.num_heads, -1)
        for lag in range(k):
            values = context[:, k - 1 - lag : k - 1 - lag + length].reshape(out.shape)
            out = out + values * weights[..., lag]
        return ((out.reshape(x.shape) + xf) / math.sqrt(2 * k + 1)).astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.is_sliding = config.layer_is_sliding(layer_idx)
        self.head_dim = config.swa_head_dim if self.is_sliding else config.head_dim
        self.n_heads = (
            config.swa_num_attention_heads
            if self.is_sliding
            else config.num_attention_heads
        )
        self.n_kv = (
            config.swa_num_key_value_heads
            if self.is_sliding
            else config.num_key_value_heads
        )
        self.sliding = config.sliding_window_size if self.is_sliding else 0
        self.rel_extent = self.sliding or config.rel_extent
        self.sharding_group = None
        self.head_start = 0
        self.q_proj = nn.Linear(
            config.hidden_size, self.n_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.n_kv * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.n_kv * self.head_dim, bias=False
        )
        self.r_proj = nn.Linear(
            config.hidden_size, self.n_heads * config.d_rel, bias=False
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.gate_proj = nn.Linear(
            config.hidden_size, self.n_heads * self.head_dim, bias=False
        )
        self.sink_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.q_scale = mx.ones((self.n_heads, self.head_dim))
        self.rel_scale = mx.ones((self.n_heads, config.d_rel))
        self.rel_proj = mx.zeros((config.d_rel, self.rel_extent))
        for idx, name in enumerate(("k_sconv", "v_sconv")):
            channels = self.n_kv * self.head_dim
            self[name] = (
                ShortConvolution(channels, config.sconv_kernel_size, idx)
                if self.is_sliding
                else DynamicShortConvolution(config, channels, self.n_kv, idx)
            )

    def shard(self, group):
        """Split complete heads and output rows without splitting dot products."""
        if self.sharding_group is not None:
            return
        projections = ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "o_proj")
        # Preserve the dense kernels' output-row tiles. Other configurations
        # retain replicated attention while the experts are still partitioned.
        if (
            group.size() != 2
            or self.n_heads % 2
            or self.n_kv % 2
            or not mx.metal.is_available()
            or mx.default_device() != mx.gpu
            or any(
                type(self[name]) is not nn.Linear
                or "bias" in self[name]
                or self[name].weight.shape[0] % 256
                for name in projections
            )
            or (
                not self.is_sliding
                and any(
                    type(self[name].weight_proj) is not nn.Linear
                    or "bias" in self[name].weight_proj
                    for name in ("k_sconv", "v_sconv")
                )
            )
        ):
            return
        rank = group.rank()
        for name in projections:
            projection = self[name]
            width = projection.weight.shape[0] // 2
            projection.weight = mx.contiguous(
                projection.weight[rank * width : (rank + 1) * width]
            )
        for name in ("q_scale", "rel_scale"):
            value = self[name]
            width = value.shape[0] // 2
            self[name] = mx.contiguous(value[rank * width : (rank + 1) * width])
        for name in ("k_sconv", "v_sconv"):
            conv = self[name]
            if self.is_sliding:
                width = conv.conv.weight.shape[0] // 2
                conv.conv.weight = mx.contiguous(
                    conv.conv.weight[rank * width : (rank + 1) * width]
                )
            else:
                conv.num_heads //= 2
                width = conv.static_weight.shape[1] // 2
                conv.static_weight = mx.contiguous(
                    conv.static_weight[:, rank * width : (rank + 1) * width]
                )
                width = conv.weight_proj.weight.shape[0] // 2
                conv.weight_proj.weight = mx.contiguous(
                    conv.weight_proj.weight[rank * width : (rank + 1) * width]
                )
        self.n_heads //= 2
        self.n_kv //= 2
        self.head_start = rank * self.n_heads
        self.sharding_group = group

    def _gather_features(self, x):
        if self.sharding_group is None:
            return x
        shape = x.shape
        return (
            mx.distributed.all_gather(
                x.reshape(1, -1, shape[-1]), group=self.sharding_group
            )
            .transpose(1, 0, 2)
            .reshape(*shape[:-1], shape[-1] * self.sharding_group.size())
        )

    def _project(self, projection, x):
        if self.sharding_group is None:
            return projection(x)
        # Both GEMV and GEMM dispatch can depend on N, including short batches
        # on older GPUs. Preserve the original N with zero rows for the other
        # rank, then select our complete rows. No remote weights are retained.
        width = projection.weight.shape[0]
        start = self.sharding_group.rank() * width
        weight = mx.pad(projection.weight, ((start, width - start), (0, 0)))
        return (x @ weight.T)[..., start : start + width]

    def _one_row_projections(self, x, key_input, value_input):
        """Stack 1-row affine QMV projections into single quantized_matmul launches."""
        if not (
            FAST_DECODE
            and FAST_ATTN_STACK
            and not self.training
            and self.sharding_group is None
            and x.shape[0] == 1
            and x.shape[1] == 1
            and _gpu_ok()
        ):
            return None
        q_proj = self["q_proj"]
        r_proj = self["r_proj"]
        gate_proj = self["gate_proj"]
        sink_proj = self["sink_proj"]
        k_proj = self["k_proj"]
        v_proj = self["v_proj"]
        if self.is_sliding:
            projs = (q_proj, r_proj, gate_proj, sink_proj, k_proj, v_proj)
        else:
            k_wp = self["k_sconv"].get("weight_proj")
            v_wp = self["v_sconv"].get("weight_proj")
            if k_wp is None or v_wp is None:
                return None
            projs = (
                q_proj,
                r_proj,
                gate_proj,
                sink_proj,
                k_proj,
                k_wp,
                v_proj,
                v_wp,
            )
        first = projs[0]
        if type(first) is not nn.QuantizedLinear:
            return None
        group_size, bits, mode = first.group_size, first.bits, first.mode
        if mode != "affine":
            return None
        sources = []
        for p in projs:
            if (
                type(p) is not nn.QuantizedLinear
                or "bias" in p
                or p.get("biases") is None
                or p.group_size != group_size
                or p.bits != bits
                or p.mode != mode
                or p["weight"].shape[0] % 8 != 0
            ):
                return None
            sources.extend((p["weight"], p["scales"], p["biases"]))
        sources = tuple(sources)
        cached = vars(self).get("_proj_stack_cache")
        if (
            cached is None
            or len(cached[0]) != len(sources)
            or any(a is not b for a, b in zip(cached[0], sources))
        ):
            if self.is_sliding:
                w_all = mx.concatenate([p["weight"] for p in projs], axis=0)
                s_all = mx.concatenate([p["scales"] for p in projs], axis=0)
                b_all = mx.concatenate([p["biases"] for p in projs], axis=0)
                dims = tuple(p["weight"].shape[0] for p in projs)
                qrgs_rows = sum(dims[:4])
                w_qrgs = w_all[:qrgs_rows]
                s_qrgs = s_all[:qrgs_rows]
                b_qrgs = b_all[:qrgs_rows]
                mx.eval(w_all, s_all, b_all, w_qrgs, s_qrgs, b_qrgs)
                cached = (sources, w_all, s_all, b_all, dims, w_qrgs, s_qrgs, b_qrgs)
            else:
                groups = []
                for grp in (projs[:4], projs[4:6], projs[6:8]):
                    w = mx.concatenate([p["weight"] for p in grp], axis=0)
                    s = mx.concatenate([p["scales"] for p in grp], axis=0)
                    b = mx.concatenate([p["biases"] for p in grp], axis=0)
                    dims = tuple(p["weight"].shape[0] for p in grp)
                    mx.eval(w, s, b)
                    groups.append((w, s, b, dims))
                cached = (sources, *groups)
            object.__setattr__(self, "_proj_stack_cache", cached)
        if self.is_sliding:
            _, w_all, s_all, b_all, dims, w_qrgs, s_qrgs, b_qrgs = cached
            if key_input is None and value_input is None:
                flat = mx.quantized_matmul(
                    x,
                    w_all,
                    s_all,
                    b_all,
                    transpose=True,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                ).reshape(-1)
                d0, d1, d2, d3, d4, d5 = dims
                o0 = d0
                o1 = o0 + d1
                o2 = o1 + d2
                o3 = o2 + d3
                o4 = o3 + d4
                return (
                    flat[:o0].reshape(1, 1, d0),
                    flat[o0:o1].reshape(1, 1, d1),
                    flat[o1:o2].reshape(1, 1, d2),
                    flat[o2:o3].reshape(1, 1, d3),
                    flat[o3:o4].reshape(1, 1, d4),
                    flat[o4 : o4 + d5].reshape(1, 1, d5),
                    None,
                    None,
                )
            flat = mx.quantized_matmul(
                x,
                w_qrgs,
                s_qrgs,
                b_qrgs,
                transpose=True,
                group_size=group_size,
                bits=bits,
                mode=mode,
            ).reshape(-1)
            d0, d1, d2, d3 = dims[:4]
            o0 = d0
            o1 = o0 + d1
            o2 = o1 + d2
            k = k_proj(x if key_input is None else key_input)
            v = v_proj(x if value_input is None else value_input)
            return (
                flat[:o0].reshape(1, 1, d0),
                flat[o0:o1].reshape(1, 1, d1),
                flat[o1:o2].reshape(1, 1, d2),
                flat[o2 : o2 + d3].reshape(1, 1, d3),
                k,
                v,
                None,
                None,
            )
        _, (wq, sq, bq, dq), (wk, sk, bk, dk), (wv, sv, bv, dv) = cached
        ki = x if key_input is None else key_input
        vi = x if value_input is None else value_input
        fq = mx.quantized_matmul(
            x,
            wq,
            sq,
            bq,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
        ).reshape(-1)
        fk = mx.quantized_matmul(
            ki,
            wk,
            sk,
            bk,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
        ).reshape(-1)
        fv = mx.quantized_matmul(
            vi,
            wv,
            sv,
            bv,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
        ).reshape(-1)
        d0, d1, d2, d3 = dq
        o0 = d0
        o1 = o0 + d1
        o2 = o1 + d2
        return (
            fq[:o0].reshape(1, 1, d0),
            fq[o0:o1].reshape(1, 1, d1),
            fq[o1:o2].reshape(1, 1, d2),
            fq[o2 : o2 + d3].reshape(1, 1, d3),
            fk[: dk[0]].reshape(1, 1, dk[0]),
            fv[: dv[0]].reshape(1, 1, dv[0]),
            fk[dk[0] : dk[0] + dk[1]].reshape(1, 1, dk[1]),
            fv[dv[0] : dv[0] + dv[1]].reshape(1, 1, dv[1]),
        )

    def __call__(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
        b, length, _ = x.shape
        cfg = self.config
        kv, conv = cache if cache is not None else (None, None)
        proj = self._one_row_projections(x, key_input, value_input)
        key_input = x if key_input is None else key_input
        value_input = x if value_input is None else value_input
        if proj is not None:
            qp, rp, pre_gate, pre_sinks, k, v, kdyn, vdyn = proj
        else:
            k = self._project(self["k_proj"], key_input)
            v = self._project(self["v_proj"], value_input)
            qp = self._project(self["q_proj"], x)
            rp = self._project(self["r_proj"], x)
            pre_gate = pre_sinks = kdyn = vdyn = None
        padding = getattr(kv, "left_padding", None)
        needs_log_scale = not self.is_sliding and cfg.log_scaling_n_floor is not None
        offset = kv.offset if (needs_log_scale and kv is not None) else 0
        log_skip = (not needs_log_scale) or (
            FAST_DECODE
            and FAST_LOG_SKIP
            and (
                (
                    type(offset) is int
                    and 0 <= offset
                    and offset + length <= cfg.log_scaling_n_floor
                )
                or (
                    type(kv) is BatchKVCache
                    and getattr(kv, "_right_padding", None) is None
                    and type(getattr(kv, "_idx", None)) is int
                    and 0 <= kv._idx
                    and kv._idx + length <= cfg.log_scaling_n_floor
                )
            )
        )
        fused_qkv = False
        raw_r = None
        r = None
        if (
            FAST_DECODE
            and FAST_QKV_NORM
            and FAST_SCONV_QKV_NORM
            and not self.training
            and cfg.use_value_norm_no_gamma
            and b == 1
            and length == 1
            and conv is not None
            and conv_mask is None
            and not getattr(conv, "is_speculating", False)
            and 1 <= cfg.d_rel <= 32
            and qp.dtype in _ATTN_RES_DTYPES
            and k.dtype == qp.dtype
            and v.dtype == qp.dtype
            and rp.dtype == qp.dtype
            and self["q_scale"].shape == (self.n_heads, self.head_dim)
            and self["rel_scale"].shape == (self.n_heads, cfg.d_rel)
            and self["q_scale"].dtype in _ATTN_RES_DTYPES
            and self["rel_scale"].dtype in _ATTN_RES_DTYPES
            and _gpu_ok()
        ):
            ksc, vsc = self["k_sconv"], self["v_sconv"]
            width = self.n_kv * self.head_dim
            ks, vs = conv[ksc.conv_idx], conv[vsc.conv_idx]
            ks_ok = ks is None or (ks.shape == (1, 3, width) and ks.dtype == mx.float32)
            vs_ok = vs is None or (vs.shape == (1, 3, width) and vs.dtype == mx.float32)
            if (
                self.is_sliding
                and type(ksc) is ShortConvolution
                and type(vsc) is ShortConvolution
                and ksc.kernel_size == 4
                and vsc.kernel_size == 4
                and ks_ok
                and vs_ok
            ):
                kw, vw = ksc["conv"]["weight"], vsc["conv"]["weight"]
                if kw.shape == (width, 4, 1) and vw.shape == (width, 4, 1):
                    is_dyn = False
                    fused_qkv = True
            elif (
                not self.is_sliding
                and type(ksc) is DynamicShortConvolution
                and type(vsc) is DynamicShortConvolution
                and ksc.kernel_size == 4
                and vsc.kernel_size == 4
                and ks_ok
                and vs_ok
            ):
                if kdyn is None:
                    kdyn = ksc["weight_proj"](key_input)
                if vdyn is None:
                    vdyn = vsc["weight_proj"](value_input)
                kw, vw = ksc["static_weight"], vsc["static_weight"]
                if (
                    kw.shape == (4, width)
                    and vw.shape == (4, width)
                    and kw.dtype in _ATTN_RES_DTYPES
                    and vw.dtype in _ATTN_RES_DTYPES
                    and kdyn.shape == (1, 1, self.n_kv * 4)
                    and vdyn.shape == (1, 1, self.n_kv * 4)
                    and kdyn.dtype == qp.dtype
                    and vdyn.dtype == qp.dtype
                ):
                    is_dyn = True
                    fused_qkv = True
        if fused_qkv:
            if ks is None:
                ks = mx.zeros((1, 3, width), mx.float32)
            if vs is None:
                vs = mx.zeros((1, 3, width), mx.float32)
            can_raw = (
                FAST_MASK
                and padding is None
                and FAST_MASK_RAW
                and log_skip
                and self["rel_proj"].dtype in _ATTN_RES_DTYPES
                and self["rel_proj"].shape == (cfg.d_rel, self.rel_extent)
            )
            q, k, v, r, kn, vn = sconv_qkv_norm_one(
                qp,
                k,
                v,
                rp,
                ks,
                vs,
                kw,
                vw,
                kdyn,
                vdyn,
                self["q_scale"],
                self["rel_scale"],
                self.n_heads,
                self.n_kv,
                self.head_dim,
                cfg.d_rel,
                cfg.qk_l2_clip_threshold,
                cfg.rel_l2_clip_threshold,
                cfg.rms_norm_eps,
                is_dyn,
                not can_raw,
            )
            conv[ksc.conv_idx] = kn
            conv[vsc.conv_idx] = vn
            if can_raw:
                raw_r = rp.reshape(b, length, self.n_heads, cfg.d_rel)
            elif not log_skip:
                q_tmp = q.reshape(b, length, self.n_heads, self.head_dim)
                if _fast_glue(x) and q_tmp.dtype == x.dtype and r.dtype == x.dtype:
                    q_tmp, r = _log_scale(
                        q_tmp,
                        r,
                        mx.array(offset),
                        cfg.log_scaling_alpha,
                        cfg.log_scaling_n_floor,
                    )
                else:
                    positions = mx.arange(length) + mx.array(offset)[..., None] + 1
                    tau = 1 + cfg.log_scaling_alpha * mx.log(
                        mx.maximum(positions / cfg.log_scaling_n_floor, 1)
                    )
                    q_tmp = (q_tmp.astype(mx.float32) * tau[..., None, None]).astype(
                        x.dtype
                    )
                    r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                q = q_tmp.transpose(0, 2, 1, 3)
        else:
            if self.is_sliding:
                pair = _sconv_pair(self, k, v, conv, conv_mask)
                if pair is None:
                    k = self["k_sconv"](k, conv, conv_mask)
                    v = self["v_sconv"](v, conv, conv_mask)
                else:
                    k, v = pair
            else:
                k = self["k_sconv"](k, key_input, conv, conv_mask, dyn=kdyn)
                v = self["v_sconv"](v, value_input, conv, conv_mask, dyn=vdyn)
            post = None
            if (
                FAST_DECODE
                and FAST_QKV_NORM
                and not self.training
                and cfg.use_value_norm_no_gamma
                and qp.dtype == x.dtype
            ):
                post = _qkv_norm_fast(
                    qp,
                    k,
                    v,
                    rp,
                    self["q_scale"],
                    self["rel_scale"],
                    self.n_heads,
                    self.n_kv,
                    self.head_dim,
                    cfg.d_rel,
                    cfg.qk_l2_clip_threshold,
                    cfg.rel_l2_clip_threshold,
                    cfg.rms_norm_eps,
                )
            if post is not None:
                q, k, v, r = post
                if FAST_MASK_RAW:
                    raw_r = rp.reshape(b, length, self.n_heads, cfg.d_rel)
                q = q.reshape(b, length, self.n_heads, self.head_dim)
                k = k.reshape(b, length, self.n_kv, self.head_dim)
                v = v.reshape(b, length, self.n_kv, self.head_dim)
                r = r.reshape(b, length, self.n_heads, cfg.d_rel)
            else:
                q = l2_clip(
                    qp.reshape(b, length, self.n_heads, self.head_dim),
                    cfg.qk_l2_clip_threshold,
                    self.q_scale,
                )
                k = l2_clip(
                    k.reshape(b, length, self.n_kv, self.head_dim),
                    cfg.qk_l2_clip_threshold,
                )
                v = v.reshape(b, length, self.n_kv, self.head_dim)
                if cfg.use_value_norm_no_gamma:
                    v = mx.fast.rms_norm(
                        v.astype(mx.float32), None, cfg.rms_norm_eps
                    ).astype(x.dtype)
                r = l2_clip(
                    rp.reshape(b, length, self.n_heads, cfg.d_rel),
                    cfg.rel_l2_clip_threshold,
                    self.rel_scale,
                )
            if needs_log_scale:
                if log_skip:
                    # Every position p <= floor: max(p / floor, 1) == 1, log == 0,
                    # tau == 1 exactly, so q and r are unchanged bit for bit.
                    pass
                elif _fast_glue(x) and q.dtype == x.dtype and r.dtype == x.dtype:
                    raw_r = None
                    q, r = _log_scale(
                        q,
                        r,
                        mx.array(offset),
                        cfg.log_scaling_alpha,
                        cfg.log_scaling_n_floor,
                    )
                else:
                    raw_r = None
                    positions = mx.arange(length) + mx.array(offset)[..., None] + 1
                    tau = 1 + cfg.log_scaling_alpha * mx.log(
                        mx.maximum(positions / cfg.log_scaling_n_floor, 1)
                    )
                    q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                    r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
            q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
        fast = (
            FAST_DECODE
            and length == 1
            and (b == 1 or (1 < b <= 8 and self.sharding_group is None))
        )
        fold = (
            FAST_DECODE
            and FAST_FOLD
            and not self.training
            and b == 1
            and 1 < length <= 8
            and kv is not None
            and (
                getattr(conv, "is_speculating", False)
                or getattr(kv, "is_speculating", False)
            )
        )
        roll = 0
        if isinstance(kv, InklingQuantizedKVCache):
            kv.update(k, v)
            if (
                getattr(kv, "left_padding", None) is None
                and not self.training
                and self.sharding_group is None
            ):
                sinks = self["sink_proj"](x)
                out = inkling2_quant_sdpa(
                    q,
                    kv,
                    r,
                    self["rel_proj"].astype(x.dtype),
                    sinks,
                    self.head_dim**-0.5,
                    self.sliding,
                    self.rel_extent,
                    raw_r=raw_r,
                    rel_scale=self.rel_scale,
                    rel_threshold=cfg.rel_l2_clip_threshold,
                )
                return self._finish(out, x, b, length)
            k, v = kv.dequantize_kv()
            slot = False
        elif isinstance(kv, InklingPagedKVCache):
            kv.update(k, v)
            slabs = [
                (s.kv[:, : self.n_kv], s.kv[:, self.n_kv :]) for s in kv.active_slabs()
            ]
            if (
                getattr(kv, "left_padding", None) is None
                and not self.training
                and self.sharding_group is None
            ):
                if length >= 8 and _nax_ok():
                    sinks = self["sink_proj"](x)
                    out = inkling2_bf16_sdpa_nax(
                        q,
                        slabs,
                        r,
                        self["rel_proj"].astype(x.dtype),
                        sinks,
                        self.head_dim**-0.5,
                        self.sliding,
                        self.rel_extent,
                        kv.offset,
                    )
                    if out is not None:
                        return self._finish(out, x, b, length)
                elif len(slabs) > 1:
                    sinks = self["sink_proj"](x)
                    out = inkling2_bf16_sdpa_splitk(
                        q,
                        slabs,
                        r,
                        self["rel_proj"].astype(x.dtype),
                        sinks,
                        self.head_dim**-0.5,
                        self.sliding,
                        self.rel_extent,
                        kv.offset,
                        raw_r=raw_r,
                        rel_scale=self.rel_scale,
                        rel_threshold=cfg.rel_l2_clip_threshold,
                    )
                    if out is not None:
                        return self._finish(out, x, b, length)
            k, v = slabs[0] if len(slabs) == 1 else kv.kv_arrays()
            slot = False
        else:
            use_kv_nax = (
                type(kv) is KVCache
                and length >= 8
                and (kv.offset + length) * length >= 2_097_152
                and getattr(kv, "left_padding", None) is None
                and not self.training
                and self.sharding_group is None
                and _nax_ok()
            )
            # A plain growing cache (global layers) stores the zero sink key/value in its
            # spare row after the new rows, so the attention reads it in place instead of
            # copying the whole history to append it (prompt, check rows, batches).
            slot = (
                FAST_DECODE
                and FAST_SLOT
                and not (fast and FAST_SINK)
                and not fold
                and not use_kv_nax
                and (
                    type(kv) is KVCache
                    or (
                        type(kv) is BatchKVCache
                        and getattr(kv, "_right_padding", None) is None
                    )
                )
            )
            if use_kv_nax:
                k, v = kv.update_and_fetch(k, v)
                sinks = self["sink_proj"](x)
                out = inkling2_bf16_sdpa_nax(
                    q,
                    [(k, v)],
                    r,
                    self["rel_proj"].astype(x.dtype),
                    sinks,
                    self.head_dim**-0.5,
                    self.sliding,
                    self.rel_extent,
                    kv.offset,
                )
                if out is not None:
                    return self._finish(out, x, b, length)
            elif slot and type(kv) is KVCache:
                k, v = kv.update_with_zero_slot(k, v)
            elif slot:
                zero_k = mx.zeros((b, self.n_kv, 1, self.head_dim), k.dtype)
                zero_v = mx.zeros((b, self.n_kv, 1, self.head_dim), v.dtype)
                k, v = kv.update_and_fetch(
                    mx.concatenate([k, zero_k], axis=2),
                    mx.concatenate([v, zero_v], axis=2),
                )
                kv.trim(1)
            elif kv is not None:
                k, v = kv.update_and_fetch(k, v)
                # Relative logits index backward distance, so ring buffers must be
                # read in chronological order (ordinary RoPE attention does not care).
                if (
                    fast
                    and FAST_ROLL
                    and (
                        (
                            type(kv) is RotatingKVCache
                            and not getattr(kv, "_slack_mode", False)
                            and kv.keep == 0
                            and k.shape[2] == kv.max_size
                            and 0 < kv._idx < kv.offset
                        )
                        or (
                            type(kv) is BatchRotatingKVCache
                            and kv.rotated
                            and k.shape[2] == kv.max_size
                        )
                    )
                ):
                    # Physical slot p holds chronological row (p - _idx) mod S: roll the
                    # mask (heads x S) instead of copying the keys and values.
                    roll = int(kv._idx % kv.max_size)
                elif isinstance(kv, RotatingKVCache):
                    k, v = kv._temporal_order(k), kv._temporal_order(v)
                elif isinstance(kv, BatchRotatingKVCache) and kv.rotated:
                    k, v = mx.roll(k, -kv._idx, axis=2), mx.roll(v, -kv._idx, axis=2)
                if (
                    length > 1
                    and type(kv) is RotatingKVCache
                    and not getattr(kv, "_slack_mode", False)
                    and kv.keep == 0
                    and kv.keys is not None
                    and kv.keys.shape[2] > kv.max_size
                ):
                    # Bound sliding cache buffer to trailing max_size rows after chunk prefill
                    kv.keys = kv.keys[..., -kv.max_size :, :]
                    kv.values = kv.values[..., -kv.max_size :, :]
                    kv._idx = kv.max_size
        size = k.shape[2] - (1 if slot else 0)
        kref = k[..., :size, :] if slot else k
        proj = self["rel_proj"].astype(x.dtype)
        mask = None
        if FAST_DECODE and FAST_MASK and not self.training:
            if raw_r is not None:
                mask = _row_mask_raw(
                    raw_r,
                    self["rel_scale"],
                    cfg.rel_l2_clip_threshold,
                    proj,
                    size,
                    self.sliding,
                    self.rel_extent,
                    roll,
                    left_padding=padding,
                )
            if mask is None and r is not None:
                mask = _row_mask_fast(
                    r,
                    proj,
                    kref,
                    size,
                    self.sliding,
                    self.rel_extent,
                    roll,
                    left_padding=padding,
                )
            if mask is not None:
                roll = 0
        if mask is None and r is None:
            r = l2_clip(raw_r, cfg.rel_l2_clip_threshold, self.rel_scale)
        mask_has_sink = False
        if (
            mask is None
            and padding is None
            and not self.training
            and length > 8
            and self.sharding_group is None
        ):
            sinks = pre_sinks if pre_sinks is not None else self["sink_proj"](x)
            mask = _mask_with_sink(r, proj, kref, self.sliding, self.rel_extent, sinks)
            mask_has_sink = mask is not None
        if mask is None:
            mask = banded_additive_mask(
                r,
                proj,
                size - length,
                size,
                self.sliding,
                self.rel_extent,
                left_padding=padding,
                shape_ref=kref,
            )
        # A query-dependent sink is represented by a zero K/V and its own logit.
        # Keep this tiny projection's original width: splitting its 48 output
        # rows changes the prefill GEMM reduction and hence BF16 rounding.
        if mask_has_sink:
            # The mask already ends with the sink column.
            if not slot:
                k = mx.concatenate(
                    [k, mx.zeros((b, self.n_kv, 1, self.head_dim), k.dtype)], axis=2
                )
                v = mx.concatenate(
                    [v, mx.zeros((b, self.n_kv, 1, self.head_dim), v.dtype)], axis=2
                )
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.head_dim**-0.5, mask=mask
            )
            return self._finish(out, x, b, length, gate=pre_gate)
        if roll:
            mask = mx.roll(mask, roll, axis=-1)
        sinks = pre_sinks if pre_sinks is not None else self["sink_proj"](x)
        if self.sharding_group is not None:
            sinks = sinks[..., self.head_start : self.head_start + self.n_heads]
        if (
            fast
            and FAST_SINK
            and (
                b == 1
                or (
                    mask is not None
                    and mask.shape == (b, self.n_heads, 1, size)
                    and k.shape[2] == size
                )
            )
        ):
            # Fold B into heads so 1 <= B <= 8 decode rows use fused SDPA sinks natively.
            if b == 1:
                out = mx.fast.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    scale=self.head_dim**-0.5,
                    mask=mask,
                    sinks=sinks.reshape(-1),
                )
            else:
                out = mx.fast.scaled_dot_product_attention(
                    q.reshape(1, b * self.n_heads, 1, self.head_dim),
                    k.reshape(1, b * self.n_kv, size, self.head_dim),
                    v.reshape(1, b * self.n_kv, size, self.head_dim),
                    scale=self.head_dim**-0.5,
                    mask=mask.reshape(1, b * self.n_heads, 1, size),
                    sinks=sinks.reshape(-1),
                ).reshape(b, self.n_heads, 1, self.head_dim)
            return self._finish(out, x, b, length, gate=pre_gate)
        if fold and mask.shape == (b, q.shape[1], length, k.shape[2]):
            # Fold query rows into heads: folded head h*L+i is query row i of head
            # h, which maps to the same KV head under GQA; one sink per folded head.
            heads = q.shape[1]
            qf = q.reshape(b, heads * length, 1, self.head_dim)
            mf = mask.reshape(b, heads * length, 1, k.shape[2])
            sf = sinks[0].T.reshape(-1)
            out = mx.fast.scaled_dot_product_attention(
                qf, k, v, scale=self.head_dim**-0.5, mask=mf, sinks=sf
            )
            out = out.reshape(b, heads, length, self.head_dim)
            return self._finish(out, x, b, length, gate=pre_gate)
        sinks = sinks.transpose(0, 2, 1)[..., None]
        mask = mx.concatenate([mask, sinks], axis=-1)
        if slot:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.head_dim**-0.5, mask=mask
            )
            return self._finish(out, x, b, length, gate=pre_gate)
        k = mx.concatenate(
            [k, mx.zeros((b, self.n_kv, 1, self.head_dim), k.dtype)], axis=2
        )
        v = mx.concatenate(
            [v, mx.zeros((b, self.n_kv, 1, self.head_dim), v.dtype)], axis=2
        )
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        return self._finish(out, x, b, length, gate=pre_gate)

    def _finish(self, out, x, b, length, gate=None):
        out = (
            out.reshape(b, 1, -1)
            if length == 1
            else out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        )
        if gate is None:
            gate = self._project(self["gate_proj"], x)
        if FAST_DECODE and FAST_GLUE and not self.training and out.dtype == x.dtype:
            out = _output_gate(out, gate)
        else:
            out = (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(
                x.dtype
            )
        # Every output dot still consumes all heads on one rank. Gather the
        # heads first, project complete output rows, then restore hidden order.
        return self._gather_features(
            self._project(self["o_proj"], self._gather_features(out))
        )


class SoftcappedSwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap

    def __call__(self, up, gate):
        return _softcapped_swiglu(up, gate, self.gate_cap, self.up_cap)


class SparseMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.sharding_group = None
        self.expert_start = 0
        self.expert_end = config.n_routed_experts
        self.gate_weight = mx.zeros((config.n_routed_experts, config.hidden_size))
        self.e_score_correction_bias = mx.zeros((config.n_routed_experts,))
        self.switch_mlp = SwitchGLU(
            config.hidden_size,
            config.intermediate_size,
            config.n_routed_experts,
            activation=SoftcappedSwiGLU(config),
        )

    def _gate_f32(self):
        # The router multiplies in FP32; keep the converted weight instead of
        # converting it again on every call (the same values).
        weight = self.gate_weight
        if weight.dtype == mx.float32:
            return weight
        cached = self.get("_gate_weight_f32")
        if cached is None or cached[0] is not weight:
            self._gate_weight_f32 = (weight, weight.astype(mx.float32))
        return self._gate_weight_f32[1]

    def visit(self, hidden, norm, dtype, split=False):
        """norm -> cast -> route -> experts -> combine for one plain row as one
        compiled graph (same ops and order); None when not applicable. The
        compiled function and its arguments are reused while every source
        module and array is still the same object."""
        if not (
            FAST_DECODE
            and FAST_MOE_VISIT
            and not self.training
            and self.sharding_group is None
            and hidden.ndim == 3
            and 1 <= hidden.shape[0] * hidden.shape[1] <= 8
            and _gpu_ok()
        ):
            return None
        split = bool(split)
        plans = vars(self).get("_visit_plans")
        if plans is None:
            plans = {}
            object.__setattr__(self, "_visit_plans", plans)
        pkey = (
            dtype,
            split,
            hidden.dtype,
            bool(FAST_GATE),
            bool(FAST_NORM_F32),
            bool(FAST_TOPK),
            bool(FAST_TOPK_LOGITS),
            bool(FAST_NVFP4_VISIT),
            norm is not None,
        )
        plan = plans.get(pkey)
        if plan is not None:
            if plan[0] is not norm:
                plan = None
            else:
                for parent, name, value in plan[1]:
                    if parent.get(name) is not value:
                        plan = None
                        break
        if plan is None:
            plan = self._visit_plan(hidden, norm, dtype, split)
            if plan is None:
                return None
            plans[pkey] = plan
        return plan[2](hidden, *plan[3])

    def _visit_plan(self, hidden, norm, dtype, split):
        sm = self.get("switch_mlp")
        if not (
            (norm is None or type(norm) is nn.RMSNorm)
            and type(sm) is SwitchGLU
            and type(sm.get("activation")) is SoftcappedSwiGLU
        ):
            return None
        act = sm["activation"]
        checks = [(self, "switch_mlp", sm), (sm, "activation", act)]
        quants = []
        arrays = []
        if norm is not None:
            norm_w = _norm_weight(norm, hidden)
            if norm_w is None:
                norm_w = norm["weight"]
            checks.append((norm, "weight", norm["weight"]))
            arrays.append(norm_w)
            norm_eps = norm.eps
        else:
            norm_eps = 0.0
        for pname in ("gate_proj", "up_proj", "down_proj"):
            proj = sm.get(pname)
            is_scaled = type(proj) is ScaledQuantizedSwitchLinear
            if is_scaled and not FAST_NVFP4_VISIT:
                return None
            if (
                (not is_scaled and type(proj) is not QuantizedSwitchLinear)
                or "bias" in proj
                or "pre_quant_scale" in proj
                or getattr(proj, "_quantize_activations", False)
            ):
                return None
            if is_scaled:
                gs = proj.qmm_global_scale()
                if gs is None or proj.get("biases") is not None:
                    return None
                allowed = ("weight", "scales", proj._scale_name)
                if any(name not in allowed for name in proj):
                    return None
                w, s, b = proj["weight"], proj["scales"], None
                checks += [
                    (sm, pname, proj),
                    (proj, "weight", w),
                    (proj, "scales", s),
                    (proj, "biases", None),
                    (proj, proj._scale_name, proj.global_scale),
                ]
                quants.append((proj.group_size, proj.bits, proj.mode, False, True))
                arrays += [w, s, gs]
            else:
                if any(name not in _MOE_VISIT_KEYS for name in proj):
                    return None
                w, s, b = proj["weight"], proj["scales"], proj.get("biases")
                checks += [
                    (sm, pname, proj),
                    (proj, "weight", w),
                    (proj, "scales", s),
                    (proj, "biases", b),
                    (proj, "bias", None),
                ]
                quants.append(
                    (proj.group_size, proj.bits, proj.mode, b is not None, False)
                )
                arrays += [w, s] if b is None else [w, s, b]
        bias = self["e_score_correction_bias"]
        rows = self["gate_weight"].shape[0]
        topk = bool(
            FAST_TOPK
            and 1 <= self.top_k <= min(rows, 32)
            and rows <= 4096
            and bias.shape == (rows,)
            and bias.dtype in _ATTN_RES_DTYPES
        )
        key = (
            norm_eps,
            dtype,
            self.top_k,
            self.route_scale,
            act.gate_cap,
            act.up_cap,
            tuple(quants),
            bool(split),
            topk,
            bool(FAST_TOPK_LOGITS),
            norm is not None,
        )
        gate = self._gate_f32() if FAST_GATE else self["gate_weight"]
        checks += [
            (self, "gate_weight", self["gate_weight"]),
            (self, "e_score_correction_bias", bias),
        ]
        lhs_zero, lhs_seq = _moe_lhs_indices(self.top_k)
        return (
            norm,
            tuple(checks),
            _moe_visit_fn(key),
            (
                gate,
                bias,
                _route_scale_array(self.route_scale),
                lhs_zero,
                lhs_seq,
                *arrays,
            ),
        )

    def _route_rows(self, x):
        """Check rows: compiled router matmul, then Metal top-k kernel per row;
        None when not applicable."""
        bias = self["e_score_correction_bias"]
        rows = self["gate_weight"].shape[0]
        if not (
            FAST_DECODE
            and FAST_TOPK
            and FAST_TOPK_ROWS
            and not self.training
            and x.ndim == 3
            and 1 <= x.shape[0] * x.shape[1] <= 8
            and 1 <= self.top_k <= min(rows, 32)
            and rows <= 4096
            and bias.shape == (rows,)
            and bias.dtype in _ATTN_RES_DTYPES
            and _gpu_ok()
        ):
            return None
        gate = self._gate_f32() if FAST_GATE else self.gate_weight
        if FAST_TOPK_LOGITS:
            return _topk_route_logits(
                _route_logits(x, gate),
                bias,
                _route_scale_array(self.route_scale),
                self.top_k,
            )
        scores = _route_scores(x, gate)
        return _topk_route(
            scores, bias, _route_scale_array(self.route_scale), self.top_k
        )

    def __call__(self, x):
        routed = self._route_rows(x)
        if routed is None:
            routed = _route(
                x,
                self._gate_f32() if FAST_DECODE and FAST_GATE else self.gate_weight,
                self.e_score_correction_bias,
                self.top_k,
                self.route_scale,
            )
        indices, weights = routed
        if self.sharding_group is None:
            if (
                not self.training
                and x.shape[0] <= 8
                and 1 < x.shape[1] <= 8
                and getattr(self.switch_mlp.down_proj, "mode", None) == "nvfp4"
                and supports_masked_qmv(self.switch_mlp.up_proj)
                and supports_masked_qmv(self.switch_mlp.gate_proj)
            ):
                out = self.switch_mlp.masked(x, indices.astype(mx.int32))
            else:
                out = self.switch_mlp(x, indices)
        else:
            owned = (indices >= self.expert_start) & (indices < self.expert_end)
            local = mx.where(owned, indices.astype(mx.int32) - self.expert_start, -1)
            out = self.switch_mlp.masked(x, local)
            # Exactly one rank owns each route. Reduce route outputs before
            # weighting to retain the unsharded FP32 accumulation order.
            out = mx.distributed.all_sum(out, group=self.sharding_group)
        return _combine_routes(out, weights)


class AttentionResidual(nn.Module):
    def __init__(self, config, num_queries=1):
        super().__init__()
        self.query = mx.zeros(
            (config.hidden_size,)
            if num_queries == 1
            else (num_queries, config.hidden_size)
        )
        self.normalize_values = config.attn_res_normalize_values

    def __call__(self, blocks, partial):
        if FAST_DECODE and FAST_ATTN_RES and not self.training:
            out = _attention_residual_fast(
                blocks, partial, self["query"], self.normalize_values
            )
            if out is not None:
                return out
        return _attention_residual(
            mx.stack([*blocks, partial], axis=-2), self.query, self.normalize_values
        )


@partial(mx.compile, shapeless=False)
def _message_ctrl(x, message, down, forget_w, gain_w, eps):
    """MessageController.__call__ as one compiled graph (the same ops)."""
    pair = mx.concatenate(
        [mx.fast.rms_norm(v, None, eps) for v in (x, message)], axis=-1
    )
    hidden = (pair.astype(down.dtype) @ down.T).astype(mx.float32)
    forget = mx.tanh(hidden @ forget_w.T)
    gain = mx.tanh(hidden @ gain_w.T)
    return (1 - forget) * x + gain * message


class MessageController(nn.Module):
    """Blend a previous pass's message into one sublayer input."""

    def __init__(self, config):
        super().__init__()
        rank, width = config.loop_config.gate_rank, config.hidden_size
        self.down_weight = mx.zeros((rank, 2 * width))
        self.forget_weight = mx.zeros((width, rank))
        self.gain_weight = mx.zeros((width, rank))
        self.eps = config.rms_norm_eps

    def __call__(self, x, message):
        if (
            PREFILL_CTRL_COMPILE
            and not self.training
            and x.ndim == 3
            and x.shape[1] > 8
        ):
            return _message_ctrl(
                x,
                message,
                self.down_weight,
                self.forget_weight,
                self.gain_weight,
                self.eps,
            )
        pair = mx.concatenate(
            [mx.fast.rms_norm(v, None, self.eps) for v in (x, message)], axis=-1
        )
        hidden = (pair.astype(self.down_weight.dtype) @ self.down_weight.T).astype(
            mx.float32
        )
        forget = mx.tanh(hidden @ self.forget_weight.T)
        gain = mx.tanh(hidden @ self.gain_weight.T)
        return (1 - forget) * x + gain * message


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.is_block_boundary = layer_idx % config.n_layers_per_attn_res_block == 0
        self.is_sliding = config.layer_is_sliding(layer_idx)
        self.attention_input = (
            AttentionResidual(config, 1 if self.is_sliding else 3)
            if layer_idx
            else None
        )
        self.mlp_input = AttentionResidual(config)
        self.self_attn = Attention(config, layer_idx)
        self.mlp = SparseMoE(config)
        names = (
            ("input_layernorm",)
            if self.is_sliding
            else ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm")
        )
        for name in (*names, "post_attention_layernorm"):
            self[name] = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn_sconv = ShortConvolution(
            config.hidden_size, config.sconv_kernel_size, 2
        )
        self.mlp_sconv = ShortConvolution(
            config.hidden_size, config.sconv_kernel_size, 3
        )
        loop = config.loop_config
        if loop is not None and loop.core_start <= layer_idx < loop.core_end:
            self.controllers = {
                name: MessageController(config) for name in ("attn", "k", "v", "mlp")
            }

    def _fast_controllers(self, x):
        return (
            FAST_DECODE
            and FAST_CTRL
            and not self.training
            and x.shape[1] <= 8
            and "controllers" in self
        )

    def _controller_stack(self, names):
        # Stacked controller weights (and contiguous transposed copies), rebuilt
        # only when the weights change.
        controllers = self["controllers"]
        ctrls = [controllers[n] for n in names]
        sources = []
        for c in ctrls:
            sources += (c["down_weight"], c["forget_weight"], c["gain_weight"])
        sources = tuple(sources)
        stacks = vars(self).get("_ctrl_stacks")
        if stacks is None:
            stacks = {}
            object.__setattr__(self, "_ctrl_stacks", stacks)
        cached = stacks.get(names)
        if (
            cached is None
            or len(cached[0]) != len(sources)
            or any(a is not b for a, b in zip(cached[0], sources))
        ):
            down = mx.stack([c.down_weight for c in ctrls])
            gates = mx.stack(
                [
                    mx.concatenate([c.forget_weight, c.gain_weight], axis=0).astype(
                        mx.float32
                    )
                    for c in ctrls
                ]
            )
            down_t = mx.contiguous(down.swapaxes(-1, -2))
            gates_t = mx.contiguous(gates.swapaxes(-1, -2))
            mx.eval(down, gates, down_t, gates_t)
            cached = (sources, down, gates, down_t, gates_t)
            stacks[names] = cached
        return cached[1], cached[2], cached[3], cached[4]

    def _attn_norm_weight(self, stack_three):
        """Cached FP32 input layernorm weight(s): (D,) for single or (3, D) stacked."""
        norms = (
            (self["input_layernorm"],) * 3
            if self.is_sliding and stack_three
            else (
                (self["input_layernorm"],)
                if self.is_sliding
                else (
                    self["q_input_layernorm"],
                    self["k_input_layernorm"],
                    self["v_input_layernorm"],
                )
            )
        )
        sources = tuple(n["weight"] for n in norms)
        cache_dict = vars(self).get("_attn_norm_cache")
        if cache_dict is None:
            cache_dict = {}
            object.__setattr__(self, "_attn_norm_cache", cache_dict)
        cached = cache_dict.get(bool(stack_three))
        if (
            cached is None
            or len(cached[0]) != len(sources)
            or any(a is not b for a, b in zip(cached[0], sources))
        ):
            if len(norms) == 1:
                w = _norm_weight_f32(norms[0])
            else:
                w = mx.stack([_norm_weight_f32(n) for n in norms], axis=0)
                mx.eval(w)
            cached = (sources, w)
            cache_dict[bool(stack_three)] = cached
        return cached[1]

    def __call__(self, x, blocks, cache=None, messages=None):
        conv = cache[1] if cache is not None else None
        if (
            FAST_DECODE
            and conv is not None
            and getattr(conv, "left_padding", None) is None
            and getattr(conv, "lengths", None) is None
        ):
            mask = None
        else:
            mask = _cache_padding_mask(conv, x.shape[1])
        attention_input = self.get("attention_input")
        fused_attn = False
        if (
            FAST_DECODE
            and FAST_ATTN_RES
            and not self.training
            and attention_input is not None
            and messages is None
            and FAST_ATTN_RES_NORM
            and (x.shape[1] <= 8 or PREFILL_ATTN_RES)
            and _gpu_ok()
        ):
            norm_eps = self[
                "input_layernorm" if self.is_sliding else "q_input_layernorm"
            ].eps
            normed = attention_residual_norm(
                blocks,
                x,
                attention_input["query"],
                self._attn_norm_weight(False),
                attention_input.normalize_values,
                norm_eps,
                x.dtype,
            )
            if normed is not None:
                fused_attn = True
                if self.is_sliding:
                    attn = self["self_attn"](normed, cache=cache, conv_mask=mask)
                else:
                    attn = self["self_attn"](*normed, cache=cache, conv_mask=mask)
        elif (
            FAST_DECODE
            and FAST_ATTN_RES
            and FAST_CTRL
            and FAST_CTRL_FUSE
            and not self.training
            and attention_input is not None
            and messages is not None
            and "controllers" in self
            and (x.shape[1] <= 8 or PREFILL_ATTN_RES)
            and _gpu_ok()
        ):
            _, _, down_t, gates_t = self._controller_stack(("attn", "k", "v"))
            prep = attn_res_ctrl_prep(
                blocks,
                x,
                attention_input["query"],
                messages,
                attention_input.normalize_values,
                self["controllers"]["attn"].eps,
                0,
                3,
                down_t.dtype,
            )
            if prep is not None:
                fused_attn = True
                mixed_rows, pair = prep
                fg_pre = (pair @ down_t).astype(mx.float32) @ gates_t
                norm_eps = self[
                    "input_layernorm" if self.is_sliding else "q_input_layernorm"
                ].eps
                parts = ctrl_blend_rms_norm(
                    fg_pre,
                    mixed_rows,
                    messages,
                    self._attn_norm_weight(True),
                    norm_eps,
                    0,
                    3,
                    x.shape[:2],
                    x.dtype,
                )
                attn = self["self_attn"](*parts, cache=cache, conv_mask=mask)
        if not fused_attn:
            mixed = (
                attention_input(blocks, x)
                if attention_input is not None
                else x[..., None, :]
            )
            if self.is_sliding and messages is None:
                attn = self["self_attn"](
                    _rms(self["input_layernorm"], mixed[..., 0, :]).astype(x.dtype),
                    cache=cache,
                    conv_mask=mask,
                )
            else:
                fast_ctrl = messages is not None and self._fast_controllers(x)
                if fast_ctrl:
                    down, gates, _, _ = self._controller_stack(("attn", "k", "v"))
                    blended = _blend_controllers(
                        mixed,
                        messages[..., :3, :],
                        down,
                        gates,
                        self.controllers["attn"].eps,
                    )
                    parts = [blended[..., i, :] for i in range(3)]
                else:
                    parts = [
                        mixed[..., min(i, mixed.shape[-2] - 1), :] for i in range(3)
                    ]
                if messages is not None and not fast_ctrl:
                    parts = [
                        self.controllers[name](part, messages[..., i, :])
                        for i, (name, part) in enumerate(zip(("attn", "k", "v"), parts))
                    ]
                norms = (
                    (self["input_layernorm"],) * 3
                    if self.is_sliding
                    else (
                        self["q_input_layernorm"],
                        self["k_input_layernorm"],
                        self["v_input_layernorm"],
                    )
                )
                parts = [
                    _rms(norm, part).astype(x.dtype) for norm, part in zip(norms, parts)
                ]
                attn = self["self_attn"](*parts, cache=cache, conv_mask=mask)
        glue = (
            FAST_DECODE
            and FAST_GLUE
            and not self.training
            and (x.shape[1] <= 8 or FAST_PREFILL_SCONV)
        )
        residual = None
        if glue:
            residual = self["attn_sconv"].fused(
                attn, conv, mask, None if self.is_block_boundary else x, 1
            )
        if residual is None:
            attn_out = self.attn_sconv(attn, conv, mask)
            if self.is_block_boundary:
                residual = attn_out.astype(mx.float32)
            elif _fast_glue(x) and not self.training:
                residual = _sum_f32(attn_out, x)
            else:
                residual = attn_out.astype(mx.float32) + x.astype(mx.float32)
        if self.is_block_boundary:
            blocks.append(x)
        state = None
        if glue and x.dtype == mx.bfloat16 and residual.dtype == mx.float32:
            state = _combine_sconv_state(self["mlp_sconv"], conv, mask, residual)
        mlp_norm = self["post_attention_layernorm"]
        normed_mlp = None
        if (
            FAST_DECODE
            and FAST_ATTN_RES
            and not self.training
            and messages is None
            and FAST_ATTN_RES_NORM
            and (x.shape[1] <= 8 or PREFILL_ATTN_RES)
            and _gpu_ok()
        ):
            normed_mlp = attention_residual_norm(
                blocks,
                residual,
                self["mlp_input"]["query"],
                _norm_weight_f32(mlp_norm) if FAST_NORM_F32 else mlp_norm["weight"],
                self["mlp_input"].normalize_values,
                mlp_norm.eps,
                x.dtype,
            )
        elif (
            FAST_DECODE
            and FAST_ATTN_RES
            and FAST_CTRL
            and FAST_CTRL_FUSE
            and not self.training
            and messages is not None
            and "controllers" in self
            and (x.shape[1] <= 8 or PREFILL_ATTN_RES)
            and _gpu_ok()
        ):
            _, _, down_t, gates_t = self._controller_stack(("mlp",))
            prep = attn_res_ctrl_prep(
                blocks,
                residual,
                self["mlp_input"]["query"],
                messages,
                self["mlp_input"].normalize_values,
                self["controllers"]["mlp"].eps,
                3,
                1,
                down_t.dtype,
            )
            if prep is not None:
                mixed_rows, pair = prep
                fg_pre = (pair @ down_t).astype(mx.float32) @ gates_t
                normed_mlp = ctrl_blend_rms_norm(
                    fg_pre,
                    mixed_rows,
                    messages,
                    _norm_weight_f32(mlp_norm) if FAST_NORM_F32 else mlp_norm["weight"],
                    mlp_norm.eps,
                    3,
                    1,
                    x.shape[:2],
                    x.dtype,
                )
        if normed_mlp is not None:
            moe = self["mlp"].visit(normed_mlp, None, x.dtype, state is not None)
            if isinstance(moe, tuple):
                out = _combine_sconv(
                    self["mlp_sconv"], conv, state, moe[0], moe[1], residual, x.dtype
                )
            else:
                hidden = moe if moe is not None else self.mlp(normed_mlp)
                out = None
                if glue and hidden.dtype == x.dtype and residual.dtype == mx.float32:
                    out = self["mlp_sconv"].fused(hidden, conv, mask, residual, 2)
        else:
            hidden = self["mlp_input"](blocks, residual)[..., 0, :]
            if messages is not None and self._fast_controllers(x):
                down, gates, _, _ = self._controller_stack(("mlp",))
                hidden = _blend_controllers(
                    hidden[..., None, :],
                    messages[..., 3:, :],
                    down,
                    gates,
                    self.controllers["mlp"].eps,
                )[..., 0, :]
            elif messages is not None:
                hidden = self.controllers["mlp"](hidden, messages[..., 3, :])
            moe = self["mlp"].visit(hidden, mlp_norm, x.dtype, state is not None)
            out = None
            if isinstance(moe, tuple):
                out = _combine_sconv(
                    self["mlp_sconv"], conv, state, moe[0], moe[1], residual, x.dtype
                )
            else:
                hidden = (
                    moe
                    if moe is not None
                    else self.mlp(_rms(mlp_norm, hidden).astype(x.dtype))
                )
                if glue and hidden.dtype == x.dtype and residual.dtype == mx.float32:
                    out = self["mlp_sconv"].fused(hidden, conv, mask, residual, 2)
        if out is None:
            mlp_out = self.mlp_sconv(hidden, conv, mask)
            if _fast_glue(x) and not self.training:
                out = _sum_f32_as(residual, mlp_out, x.dtype)
            else:
                out = (residual + mlp_out.astype(mx.float32)).astype(x.dtype)
        if conv is not None:
            conv.advance(x.shape[1])
        return out


class TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.layer_indices = config.layer_indices
        self.loop = config.loop_config
        if self.loop is not None:
            self.message_queries = mx.zeros(
                (self.loop.core_end - self.loop.core_start, 4, config.hidden_size)
            )
        self.final_input = AttentionResidual(config)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed(self, inputs):
        return self.embed_norm(self.embed_tokens(inputs))

    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        skip_final_norm=False,
        capture_layer_ids=None,
        speculative_verify=False,
        logits_to_keep=0,
        fuse_final_norm_for_logits=False,
    ):
        captures = {}
        if capture_layer_ids is not None and (
            len(capture_layer_ids) != len(set(capture_layer_ids))
            or any(
                type(i) is not int or not 0 <= i <= len(self.layer_indices)
                for i in capture_layer_ids
            )
        ):
            raise ValueError("Invalid Inkling 2 capture_layer_ids")
        requested = set(capture_layer_ids or [])
        x = self.embed(inputs) if input_embeddings is None else input_embeddings
        blocks = []
        bank = None
        bank_states = None
        pass_messages = None
        if cache and len(cache) != len(self.layer_indices):
            raise ValueError(
                "Inkling 2 requires a separate cache for every layer visit"
            )
        layers = self["layers"]
        total_visits = len(self.layer_indices)
        chunked = bool(
            FAST_DECODE
            and FAST_ASYNC_STEPS
            and FAST_ASYNC_EVERY > 0
            and not speculative_verify
            and not self.training
            and cache
            and x.ndim == 3
            and x.shape[1] == 1
            and x.shape[0] <= 8
            and _gpu_ok()
        )
        for visit, index in enumerate(self.layer_indices):
            if self.loop is not None and index == self.loop.core_start:
                if visit == index:
                    prelude, prelude_blocks = x, blocks.copy()
                else:
                    # The first block appended in the core is the prelude partial.
                    # Only completed core blocks and the last partial supply messages.
                    bank_states = [*blocks[len(prelude_blocks) + 1 :], x]
                    bank = None
                    pass_messages = None
                    if not (
                        FAST_DECODE
                        and FAST_MESSAGES
                        and not self.training
                        and x.ndim == 3
                        and (x.shape[0] * x.shape[1] <= 8 or PREFILL_ATTN_RES)
                    ):
                        bank = _message_bank(bank_states)
                    elif FAST_PASS_MESSAGES:
                        pass_messages = _attention_residual_layers(
                            bank_states[:-1],
                            bank_states[-1],
                            self.message_queries,
                            True,
                        )
                    x, blocks = prelude, prelude_blocks.copy()
            messages = None
            if pass_messages is not None and index < self.loop.core_end:
                messages = pass_messages[index - self.loop.core_start]
            elif bank_states is not None and index < self.loop.core_end:
                query = self.message_queries[index - self.loop.core_start]
                if bank is None:
                    messages = _attention_residual_fast(
                        bank_states[:-1], bank_states[-1], query, True
                    )
                    if messages is None:
                        bank = _message_bank(bank_states)
                if bank is not None:
                    scores = (query @ bank.swapaxes(-1, -2)) * x.shape[-1] ** -0.5
                    messages = mx.softmax(scores, axis=-1) @ bank
            # DSpark taps the partial block entering the layer, not its output.
            if visit in requested:
                captures[visit] = x
            x = layers[index](x, blocks, cache[visit] if cache else None, messages)
            if speculative_verify and (visit + 1) % 8 == 0 and visit + 1 < total_visits:
                mx.async_eval(x)
            elif (
                chunked
                and (visit + 1) % FAST_ASYNC_EVERY == 0
                and visit + 1 < total_visits
            ):
                mx.async_eval(x)
        if fuse_final_norm_for_logits and capture_layer_ids is None:
            if logits_to_keep:
                if logits_to_keep < 0:
                    raise ValueError("logits_to_keep must be nonnegative")
                if x.shape[1] > logits_to_keep:
                    blocks = [bk[:, -logits_to_keep:, :] for bk in blocks]
                    x = x[:, -logits_to_keep:, :]
            round_dt = self.embed_norm.weight.dtype
            norm_w = (
                _norm_weight_f32(self.norm) if FAST_NORM_F32 else self.norm["weight"]
            )
            out = None
            if (
                FAST_DECODE
                and FAST_ATTN_RES
                and FAST_ATTN_RES_NORM
                and not self.training
                and (x.shape[1] <= 8 or PREFILL_ATTN_RES)
                and _gpu_ok()
            ):
                out = attention_residual_norm(
                    blocks,
                    x,
                    self.final_input["query"],
                    norm_w,
                    self.final_input.normalize_values,
                    self.norm.eps,
                    mx.float32,
                    round_dtype=round_dt,
                )
            if out is None:
                h = self.final_input(blocks, x)[..., 0, :]
                out = _rms(self.norm, h).astype(round_dt).astype(mx.float32)
            return out
        need_norm = (not skip_final_norm) or (len(self.layer_indices) in requested)
        normalized = None
        h = None
        if (
            need_norm
            and skip_final_norm is False
            and len(self.layer_indices) not in requested
            and FAST_DECODE
            and FAST_ATTN_RES
            and FAST_ATTN_RES_NORM
            and not self.training
            and (x.shape[1] <= 8 or PREFILL_ATTN_RES)
            and _gpu_ok()
        ):
            norm_w = (
                _norm_weight_f32(self.norm) if FAST_NORM_F32 else self.norm["weight"]
            )
            normalized = attention_residual_norm(
                blocks,
                x,
                self.final_input["query"],
                norm_w,
                self.final_input.normalize_values,
                self.norm.eps,
                x.dtype,
            )
        if normalized is None:
            h = self.final_input(blocks, x)[..., 0, :]
            if need_norm:
                normalized = _rms(self.norm, h).astype(x.dtype)
        if len(self.layer_indices) in requested:
            captures[len(self.layer_indices)] = normalized
        result = h if skip_final_norm else normalized
        if capture_layer_ids is not None:
            return result, [captures[i] for i in capture_layer_ids]
        return result


class LanguageModel(InklingLanguageModel):
    def __init__(self, config: TextConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.model = TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.sharding_group = None

    def chunked_prefill_policy(self, **kwargs):
        # Captures are per-token partial blocks; the shared prefill collector
        # retains them across chunks. Preserve the caller's target chunk size.
        return True

    def __call__(
        self,
        inputs=None,
        inputs_embeds=None,
        cache=None,
        return_hidden=False,
        return_shared_kv=False,
        skip_logits=False,
        capture_layer_ids=None,
        speculative_verify=False,
        **kwargs,
    ):
        from ...speculative.cache_state import start_speculative_cache

        logits_to_keep = (
            (kwargs.get("logits_to_keep", 0) or 0) if FAST_LOGITS_TO_KEEP else 0
        )
        fuse_final = not skip_logits and not return_hidden and capture_layer_ids is None
        transaction = None
        if speculative_verify:
            length = inputs.shape[1] if inputs is not None else inputs_embeds.shape[1]
            transaction = start_speculative_cache(cache, length)
        try:
            result = self.model(
                inputs,
                cache=cache,
                input_embeddings=inputs_embeds,
                skip_final_norm=True,
                capture_layer_ids=capture_layer_ids,
                speculative_verify=speculative_verify,
                logits_to_keep=logits_to_keep if fuse_final else 0,
                fuse_final_norm_for_logits=fuse_final,
            )
            pre_norm, captured = (
                result if capture_layer_ids is not None else (result, None)
            )
            normed = None
            final_id = len(self.model.layer_indices)
            if capture_layer_ids is not None and final_id in capture_layer_ids:
                candidate = captured[capture_layer_ids.index(final_id)]
                if candidate.dtype == self.model.embed_norm.weight.dtype:
                    normed = candidate
            if skip_logits:
                out = LanguageModelOutput(
                    logits=None,
                    hidden_states=(
                        captured
                        if capture_layer_ids is not None
                        else ([pre_norm] if return_hidden else None)
                    ),
                    shared_kv_states={} if return_shared_kv else None,
                    gdn_states=transaction,
                )
                out._pre_norm = pre_norm
                out._normed_hidden = normed
                return out
            if fuse_final:
                logits = self._logits_from_norm(pre_norm, already_promoted=True)
            elif normed is not None:
                logits = project_logits(normed, self._logits_from_norm, logits_to_keep)
            else:
                logits = project_logits(
                    pre_norm,
                    lambda hs: self._logits_from_norm(_rms(self.model.norm, hs)),
                    logits_to_keep,
                )
            return LanguageModelOutput(
                logits=logits,
                hidden_states=(
                    captured
                    if capture_layer_ids is not None
                    else ([pre_norm] if return_hidden else None)
                ),
                shared_kv_states={} if return_shared_kv else None,
                gdn_states=transaction,
            )
        except BaseException:
            if transaction is not None:
                transaction.abort()
            raise

    def shard(self, group=None):
        group = group or mx.distributed.init()
        size, rank = group.size(), group.rank()
        count = self.config.n_routed_experts
        validate_sharding(vars(self.config), size)
        if not 0 <= rank < size:
            raise ValueError("Each distributed rank must own at least one expert")
        if self.sharding_group is not None:
            raise ValueError("Inkling 2 is already sharded")
        if size == 1:
            return
        start, end = count * rank // size, count * (rank + 1) // size
        scalar_scales = {"weight_scale_2", "weight_global_scale"}
        # Check every layer before changing any weights, including native
        # packed weights, group scales, and per-expert FP32 outer scales.
        for layer in self.layers:
            for name in ("gate_proj", "up_proj", "down_proj"):
                projection = getattr(layer.mlp.switch_mlp, name)
                for key, value in projection.parameters().items():
                    if not isinstance(value, mx.array):
                        continue
                    if key in scalar_scales and value.size == 1:
                        continue
                    if not value.ndim or value.shape[0] != count:
                        raise ValueError(
                            f"Invalid expert partition for {name}.{key}: "
                            f"expected {count} experts, got {value.shape}"
                        )
        for layer in self.layers:
            moe = layer.mlp
            for name in ("gate_proj", "up_proj", "down_proj"):
                projection = getattr(moe.switch_mlp, name)
                projection.update(
                    {
                        key: mx.contiguous(value[start:end])
                        for key, value in projection.parameters().items()
                        if isinstance(value, mx.array)
                        and not (key in scalar_scales and value.size == 1)
                    }
                )
            # Materialize one layer at a time and release the full expert
            # buffers; lazy slices alone retain the unpartitioned allocation.
            mx.eval(moe.switch_mlp.parameters())
            mx.clear_cache()
            moe.expert_start, moe.expert_end = start, end
            moe.sharding_group = group
            layer.self_attn.shard(group)
            mx.eval(layer.self_attn.parameters())
            mx.clear_cache()
        self.sharding_group = group

    def _quantized_head_f32(self, h):
        """Quantized affine head on FP32 rows with cached exact FP32 scales and
        biases (quantized_matmul would cast them on every call); None when not
        applicable."""
        head = self.lm_head
        if not (
            FAST_DECODE
            and FAST_HEAD_F32
            and not self.training
            and type(head) is nn.QuantizedLinear
            and self.sharding_group is None
            and "bias" not in head
            and getattr(head, "mode", "affine") == "affine"
            and head.get("biases") is not None
            and h.dtype == mx.float32
            and h.ndim == 3
            and h.shape[0] * h.shape[1] <= 15
            and head["scales"].dtype != mx.float32
        ):
            return None
        scales, biases = head["scales"], head["biases"]
        cached = self.get("_head_f32_scales")
        if cached is None or cached[0] is not scales or cached[1] is not biases:
            self._head_f32_scales = (
                scales,
                biases,
                scales.astype(mx.float32),
                biases.astype(mx.float32),
            )
        s32, b32 = self._head_f32_scales[2], self._head_f32_scales[3]
        return mx.quantized_matmul(
            h,
            head["weight"],
            s32,
            b32,
            transpose=True,
            group_size=head.group_size,
            bits=head.bits,
            mode="affine",
        )

    def _raw_logits_from_norm(self, h, already_promoted=False):
        # hf_quant_config.json stores BF16 unembedding weights but requires
        # fwd_output_dtype=float32. Promote the product before multiplication;
        # casting BF16 scores afterwards loses the accumulator's low bits.
        if not already_promoted:
            h = h.astype(self.model.embed_norm.weight.dtype).astype(mx.float32)
        if (
            not self.training
            and type(self.lm_head) is nn.Linear
            and "bias" not in self.lm_head
            and h.ndim == 3
            and h.shape[0] * h.shape[1] <= 15
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        ):
            # Retain the exact conversion instead of reading and promoting the
            # entire vocabulary matrix again on every decode step. Whole output
            # rows can be shared across the two expert ranks without splitting
            # any dot product or changing its FP32 accumulation.
            weight = self.lm_head.weight
            group = self.sharding_group
            partition = (
                group is not None
                and group.size() == 2
                and weight.shape[0] % group.size() == 0
            )
            size, rank = (group.size(), group.rank()) if partition else (1, 0)
            cached = self.get("_head_projection_cache")
            if cached is None or cached[0] is not weight or cached[1:3] != (size, rank):
                width = weight.shape[0] // size
                projected = weight[rank * width : (rank + 1) * width].astype(mx.float32)
                self._head_projection_cache = (weight, size, rank, projected)
            projected = self._head_projection_cache[-1]
            logits = h @ projected.T
            if partition:
                width = projected.shape[0]
                logits = (
                    mx.distributed.all_gather(logits.reshape(1, -1, width), group=group)
                    .transpose(1, 0, 2)
                    .reshape(*h.shape[:-1], weight.shape[0])
                )
        else:
            logits = self._quantized_head_f32(h)
            if logits is None:
                logits = self.lm_head(h)
        return logits[..., : self.config.unpadded_vocab_size]

    def _logits_from_norm(self, h, already_promoted=False):
        logits = self._raw_logits_from_norm(h, already_promoted)
        cap = self.config.final_logit_softcapping
        if cap:
            if (
                FAST_DECODE
                and FAST_SOFTCAP
                and not self.training
                and h.ndim == 3
                and h.shape[0] * h.shape[1] <= 15
            ):
                return _softcap(logits, cap)
            return mx.tanh(logits / cap) * cap
        return logits

    def make_cache(
        self,
        max_kv_size: Optional[int] = None,
        *,
        kv_bits: Optional[int] = None,
        kv_group_size: Optional[int] = None,
        zero_copy: bool = False,
    ):
        del max_kv_size
        bits = kv_bits if kv_bits is not None else self.config.kv_bits
        gs = kv_group_size if kv_group_size is not None else self.config.kv_group_size
        caches = []
        for i in self.model.layer_indices:
            if self.model.layers[i].is_sliding:
                kv = RotatingKVCache(max_size=self.config.sliding_window_size, keep=0)
                kv.step = self.config.sliding_window_size
            elif bits is not None:
                kv = InklingQuantizedKVCache(group_size=int(gs), bits=int(bits))
            elif zero_copy:
                kv = InklingPagedKVCache()
            else:
                kv = KVCache()
            caches.append(CacheList(kv, ArraysCache(4)))
        return caches

    def speculative_verify_hidden(self, inputs, cache):
        out = self(
            inputs,
            cache=cache,
            return_hidden=True,
            skip_logits=True,
            speculative_verify=True,
        )
        return out.hidden_states[-1], {}, out.gdn_states

    def _normed_from_skip_logits(self, out):
        normed = getattr(out, "_normed_hidden", None)
        if normed is not None:
            return normed
        pre_norm = getattr(out, "_pre_norm", None)
        if pre_norm is None:
            raise RuntimeError("Missing hidden state for Inkling 2 verification")
        return _rms(self.model.norm, pre_norm)

    def speculative_verify_dflash_hidden(self, inputs, cache, capture_layer_ids):
        out = self(
            inputs,
            cache=cache,
            capture_layer_ids=capture_layer_ids,
            skip_logits=True,
            speculative_verify=True,
        )
        return out.hidden_states, self._normed_from_skip_logits(out), out.gdn_states

    def speculative_argmax_from_hidden(self, hidden):
        logits = self._raw_logits_from_norm(hidden)
        cap = self.config.final_logit_softcapping
        if cap:
            if (
                FAST_DECODE
                and FAST_SOFTCAP
                and not self.training
                and hidden.ndim == 3
                and hidden.shape[0] * hidden.shape[1] <= 15
            ):
                return _softcap_argmax(logits, cap)
            return mx.argmax(mx.tanh(logits / cap) * cap, axis=-1)
        return mx.argmax(logits, axis=-1)

    def _plain_greedy_step_with_taps(self, token, cache, capture_layer_ids):
        out = self(
            token,
            cache=cache,
            capture_layer_ids=capture_layer_ids,
            skip_logits=True,
        )
        normed = self._normed_from_skip_logits(out)
        return (
            self.speculative_argmax_from_hidden(normed)[:, -1],
            mx.concatenate(out.hidden_states, axis=-1),
        )

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        from ...speculative.cache_state import rollback_speculative_cache

        return rollback_speculative_cache(caches, gdn_states, accepted, block_size)
