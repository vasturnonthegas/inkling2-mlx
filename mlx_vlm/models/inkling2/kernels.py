"""Inference kernels that retain Inkling 2's FP32 intermediate arithmetic."""

import math
from functools import lru_cache

import mlx.core as mx

_SUPPORTED_DTYPES = (mx.float32, mx.bfloat16, mx.float16)
_ATTN_RES_TG = 512

_SCALAR_CONSTANTS = {}


def _const_f32(key, value):
    arr = _SCALAR_CONSTANTS.get(key)
    if arr is None:
        arr = mx.array([float(value)], mx.float32)
        _SCALAR_CONSTANTS[key] = arr
    return arr


@lru_cache(maxsize=1)
def _short_convolution():
    return mx.fast.metal_kernel(
        name="inkling2_virtual_short_convolution",
        input_names=["state", "weight", "x", "mask", "divisor"],
        output_names=["out"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=r"""
        uint i = thread_position_in_grid.x;
        int B = x_shape[0], L = x_shape[1], C = x_shape[2];
        if (i >= B * L * C) return;
        int c = i % C, t = (i / C) % L, b = i / (C * L);
        float value = 0;
        for (int j = 0; j < W; ++j) {
            int p = t + j - W + 1;
            float xv = p < 0
                ? float(state[b * state_strides[0] + (p + W - 1) * state_strides[1]
                              + c * state_strides[2]])
                : ((HAS_MASK && !mask[b * mask_strides[0] + p * mask_strides[1]])
                    ? 0.0f
                    : float(x[b * x_strides[0] + p * x_strides[1] + c * x_strides[2]]));
            float w = weight[c * weight_strides[0] + j * weight_strides[1]];
            value = value + xv * w;
        }
        out[i] = T((value + float(x[b * x_strides[0] + t * x_strides[1]
                                   + c * x_strides[2]])) / divisor);
        """,
    )


def short_convolution(state, weight, x, mask, width):
    """Read the virtual state/input concatenation without an FP32 input copy."""
    return _short_convolution()(
        inputs=[
            state,
            weight,
            x,
            mask if mask is not None else mx.zeros((1, 1), mx.bool_),
            mx.array(math.sqrt(width + 1), mx.float32),
        ],
        template=[("T", x.dtype), ("W", width), ("HAS_MASK", mask is not None)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


@lru_cache(maxsize=1)
def _short_convolution_residual():
    return mx.fast.metal_kernel(
        name="inkling2_short_convolution_residual",
        input_names=["state", "weight", "x", "mask", "divisor", "res"],
        output_names=["out"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=r"""
        uint i = thread_position_in_grid.x;
        int B = x_shape[0], L = x_shape[1], C = x_shape[2];
        if (i >= B * L * C) return;
        int c = i % C, t = (i / C) % L, b = i / (C * L);
        float value = 0;
        for (int j = 0; j < W; ++j) {
            int p = t + j - W + 1;
            float xv = p < 0
                ? float(state[b * state_strides[0] + (p + W - 1) * state_strides[1]
                              + c * state_strides[2]])
                : ((HAS_MASK && !mask[b * mask_strides[0] + p * mask_strides[1]])
                    ? 0.0f
                    : float(x[b * x_strides[0] + p * x_strides[1] + c * x_strides[2]]));
            float w = weight[c * weight_strides[0] + j * weight_strides[1]];
            value = value + xv * w;
        }
        T y = T((value + float(x[b * x_strides[0] + t * x_strides[1]
                                 + c * x_strides[2]])) / divisor);
        float rv = HAS_RES
            ? float(res[b * res_strides[0] + t * res_strides[1] + c * res_strides[2]])
            : 0.0f;
        if (MODE == 2) {
            out[i] = O(rv + float(y));
        } else {
            out[i] = O(HAS_RES ? float(y) + rv : float(y));
        }
        """,
    )


_RESIDUAL_CONSTANTS = {}


def short_convolution_residual(state, weight, x, mask, width, residual, mode):
    """short_convolution's output rounded to x.dtype, then the decoder glue:
    mode 1 -> fp32 (conv + residual, or conv alone); mode 2 -> x.dtype
    (residual + conv). Constants are cached instead of rebuilt per call."""
    consts = _RESIDUAL_CONSTANTS.get(width)
    if consts is None:
        consts = (
            mx.array(math.sqrt(width + 1), mx.float32),
            mx.array([[False]]),
        )
        _RESIDUAL_CONSTANTS[width] = consts
    divisor, dummy = consts
    res = x if residual is None else residual
    out_dtype = mx.float32 if mode == 1 else x.dtype
    return _short_convolution_residual()(
        inputs=[state, weight, x, mask if mask is not None else dummy, divisor, res],
        template=[
            ("T", x.dtype),
            ("O", out_dtype),
            ("W", width),
            ("HAS_MASK", mask is not None),
            ("HAS_RES", residual is not None),
            ("MODE", int(mode)),
        ],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )[0]


@lru_cache(maxsize=1)
def _short_convolution_residual_ctx():
    return mx.fast.metal_kernel(
        name="inkling2_short_convolution_residual_ctx",
        input_names=["state", "weight", "x", "divisor", "res"],
        output_names=["out", "ctx"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=r"""
        uint i = thread_position_in_grid.x;
        int L = x_shape[1], C = x_shape[2];
        if ((int)i >= L * C) return;
        int c = (int)i % C, t = (int)i / C;
        float xt = float(x[(size_t)t * x_strides[1] + (size_t)c * x_strides[2]]);
        ctx[(size_t)(WM1 + t) * C + c] = xt;
        if (t == 0) {
            for (int s = 0; s < WM1; ++s) {
                ctx[(size_t)s * C + c] = float(
                    state[(size_t)s * state_strides[1] + (size_t)c * state_strides[2]]
                );
            }
        }
        float value = 0.0f;
        for (int j = 0; j < W; ++j) {
            int p = t + j - WM1;
            float xv = p < 0
                ? float(state[(size_t)(p + WM1) * state_strides[1]
                              + (size_t)c * state_strides[2]])
                : float(x[(size_t)p * x_strides[1] + (size_t)c * x_strides[2]]);
            float w = float(weight[c * weight_strides[0] + j * weight_strides[1]]);
            value = value + xv * w;
        }
        T y = T((value + xt) / divisor);
        float rv = HAS_RES
            ? float(res[(size_t)t * res_strides[1] + (size_t)c * res_strides[2]])
            : 0.0f;
        if (MODE == 2) {
            out[i] = O(rv + float(y));
        } else {
            out[i] = O(HAS_RES ? float(y) + rv : float(y));
        }
        """,
    )


def short_convolution_residual_ctx(state, weight, x, width, residual, mode):
    """Fused residual short conv that also materializes the FP32 sliding window ctx."""
    consts = _RESIDUAL_CONSTANTS.get(width)
    if consts is None:
        consts = (
            mx.array(math.sqrt(width + 1), mx.float32),
            mx.array([[False]]),
        )
        _RESIDUAL_CONSTANTS[width] = consts
    divisor, _ = consts
    res = x if residual is None else residual
    out_dtype = mx.float32 if mode == 1 else x.dtype
    length, channels = x.shape[1], x.shape[2]
    return _short_convolution_residual_ctx()(
        inputs=[state, weight, x, divisor, res],
        template=[
            ("T", x.dtype),
            ("O", out_dtype),
            ("W", width),
            ("WM1", width - 1),
            ("HAS_RES", residual is not None),
            ("MODE", int(mode)),
        ],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, (1, width - 1 + length, channels)],
        output_dtypes=[out_dtype, mx.float32],
    )


@lru_cache(maxsize=1)
def _short_convolution_state_residual():
    return mx.fast.metal_kernel(
        name="inkling2_short_convolution_state_residual",
        input_names=["state", "weight", "x", "divisor", "res"],
        output_names=["out", "ns"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=r"""
        size_t i = (size_t)thread_position_in_grid.x;
        const size_t B = (size_t)x_shape[0];
        const size_t L = (size_t)x_shape[1];
        const size_t C = (size_t)x_shape[2];
        if (i >= B * L * C) return;
        size_t c = i % C;
        size_t bl = i / C;
        int t = (int)(bl % L);
        int b = (int)(bl / L);
        float value = 0.0f;
        for (int j = 0; j < W; ++j) {
            int p = t + j - W + 1;
            float xv = p < 0
                ? float(state[(size_t)b * state_strides[0]
                              + (size_t)(p + W - 1) * state_strides[1]
                              + c * state_strides[2]])
                : float(x[(size_t)b * x_strides[0] + (size_t)p * x_strides[1]
                          + c * x_strides[2]]);
            float w = float(weight[c * weight_strides[0] + (size_t)j * weight_strides[1]]);
            value = value + xv * w;
        }
        float xt = float(x[(size_t)b * x_strides[0] + (size_t)t * x_strides[1]
                           + c * x_strides[2]]);
        T y = T((value + xt) / divisor[0]);
        if (MODE == 0) {
            out[i] = O(y);
        } else {
            float rv = HAS_RES
                ? float(res[(size_t)b * res_strides[0] + (size_t)t * res_strides[1]
                            + c * res_strides[2]])
                : 0.0f;
            if (MODE == 2) {
                out[i] = O(rv + float(y));
            } else {
                out[i] = O(HAS_RES ? float(y) + rv : float(y));
            }
        }
        if (t == (int)L - 1) {
            for (int s = 0; s < W - 1; ++s) {
                int p = (int)L - (W - 1) + s;
                float sv = p < 0
                    ? float(state[(size_t)b * state_strides[0]
                                  + (size_t)(p + W - 1) * state_strides[1]
                                  + c * state_strides[2]])
                    : float(x[(size_t)b * x_strides[0] + (size_t)p * x_strides[1]
                              + c * x_strides[2]]);
                ns[(((size_t)b * (size_t)(W - 1)) + (size_t)s) * C + c] = sv;
            }
        }
        """,
    )


def short_convolution_state_residual(state, weight, x, width, residual, mode):
    """Unmasked ShortConvolution + next fp32 state write + optional residual add.

    Works for any batch and sequence length (decode and prefill).
    mode 0 -> x.dtype conv only; mode 1 -> fp32 (conv + residual);
    mode 2 -> x.dtype (residual + conv). Returns (out, next_state).
    """
    divisor = _const_f32(("sconv_div", int(width)), math.sqrt(width + 1))
    res = x if residual is None else residual
    out_dtype = mx.float32 if mode == 1 else x.dtype
    b, _, channels = x.shape
    return _short_convolution_state_residual()(
        inputs=[state, weight, x, divisor, res],
        template=[
            ("T", x.dtype),
            ("O", out_dtype),
            ("W", int(width)),
            ("HAS_RES", residual is not None),
            ("MODE", int(mode)),
        ],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, (b, width - 1, channels)],
        output_dtypes=[out_dtype, mx.float32],
    )


@lru_cache(maxsize=1)
def _sconv_pair_state():
    return mx.fast.metal_kernel(
        name="inkling2_sconv_pair_state",
        input_names=["kx", "vx", "ks", "vs", "kw", "vw", "divisor"],
        output_names=["ko", "vo", "kn", "vn"],
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=r"""
        size_t i = (size_t)thread_position_in_grid.x;
        const size_t B = (size_t)kx_shape[0];
        const size_t L = (size_t)kx_shape[1];
        const size_t C = (size_t)kx_shape[2];
        const size_t total = B * L * C;
        if (i >= 2 * total) return;
        bool second = i >= total;
        size_t idx = second ? i - total : i;
        size_t c = idx % C;
        size_t bl = idx / C;
        int t = (int)(bl % L);
        int b = (int)(bl / L);
        float value = 0.0f;
        float xt = 0.0f;
        if (second) {
            for (int j = 0; j < 4; ++j) {
                int p = t + j - 3;
                float xv = p < 0
                    ? float(vs[(size_t)b * vs_strides[0] + (size_t)(p + 3) * vs_strides[1] + c * vs_strides[2]])
                    : float(vx[(size_t)b * vx_strides[0] + (size_t)p * vx_strides[1] + c * vx_strides[2]]);
                value = value + xv * float(vw[c * vw_strides[0] + (size_t)j * vw_strides[1]]);
            }
            xt = float(vx[(size_t)b * vx_strides[0] + (size_t)t * vx_strides[1] + c * vx_strides[2]]);
            vo[idx] = T((value + xt) / divisor[0]);
            if (t == (int)L - 1) {
                for (int r = 0; r < 3; ++r) {
                    int p = (int)L - 3 + r;
                    float sv = p < 0
                        ? float(vs[(size_t)b * vs_strides[0] + (size_t)(p + 3) * vs_strides[1] + c * vs_strides[2]])
                        : float(vx[(size_t)b * vx_strides[0] + (size_t)p * vx_strides[1] + c * vx_strides[2]]);
                    vn[(((size_t)b * 3) + (size_t)r) * C + c] = sv;
                }
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                int p = t + j - 3;
                float xv = p < 0
                    ? float(ks[(size_t)b * ks_strides[0] + (size_t)(p + 3) * ks_strides[1] + c * ks_strides[2]])
                    : float(kx[(size_t)b * kx_strides[0] + (size_t)p * kx_strides[1] + c * kx_strides[2]]);
                value = value + xv * float(kw[c * kw_strides[0] + (size_t)j * kw_strides[1]]);
            }
            xt = float(kx[(size_t)b * kx_strides[0] + (size_t)t * kx_strides[1] + c * kx_strides[2]]);
            ko[idx] = T((value + xt) / divisor[0]);
            if (t == (int)L - 1) {
                for (int r = 0; r < 3; ++r) {
                    int p = (int)L - 3 + r;
                    float sv = p < 0
                        ? float(ks[(size_t)b * ks_strides[0] + (size_t)(p + 3) * ks_strides[1] + c * ks_strides[2]])
                        : float(kx[(size_t)b * kx_strides[0] + (size_t)p * kx_strides[1] + c * kx_strides[2]]);
                    kn[(((size_t)b * 3) + (size_t)r) * C + c] = sv;
                }
            }
        }
        """,
    )


def sconv_pair_state(kx, vx, ks, vs, kw, vw):
    """Unmasked k_sconv and v_sconv (width 4) + both fp32 states in one launch."""
    divisor = _const_f32(("sconv_div", 4), math.sqrt(5.0))
    b, _, channels = kx.shape
    return _sconv_pair_state()(
        inputs=[kx, vx, ks, vs, kw, vw, divisor],
        template=[("T", kx.dtype)],
        grid=(2 * kx.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[kx.shape, vx.shape, (b, 3, channels), (b, 3, channels)],
        output_dtypes=[kx.dtype, vx.dtype, mx.float32, mx.float32],
    )


_DYN_CONV_STATE_SRC = r"""
    size_t i = (size_t)thread_position_in_grid.x;
    const size_t B = (size_t)x_shape[0];
    const size_t L = (size_t)x_shape[1];
    const size_t C = (size_t)x_shape[2];
    if (i >= B * L * C) return;
    size_t c = i % C;
    size_t bl = i / C;
    int t = (int)(bl % L);
    int b = (int)(bl / L);
    int h = (int)c / ((int)C / NH);
    float xv = float(x[(size_t)b * x_strides[0] + (size_t)t * x_strides[1]
                       + c * x_strides[2]]);
    if (RECORD_CTX) {
        ns[(size_t)(KM1 + t) * C + c] = xv;
        if (t == 0) {
            for (int s = 0; s < KM1; ++s)
                ns[(size_t)s * C + c] =
                    float(state[(size_t)s * state_strides[1] + c * state_strides[2]]);
        }
    } else if (t == (int)L - 1) {
        for (int s = 0; s < KM1; ++s) {
            int p = (int)L - KM1 + s;
            ns[(((size_t)b * (size_t)KM1) + (size_t)s) * C + c] = p < 0
                ? float(state[(size_t)b * state_strides[0]
                              + (size_t)(p + KM1) * state_strides[1]
                              + c * state_strides[2]])
                : float(x[(size_t)b * x_strides[0] + (size_t)p * x_strides[1]
                          + c * x_strides[2]]);
        }
    }
    float acc = 0.0f;
    for (int lag = 0; lag < KS; ++lag) {
        int p = t + KM1 - lag;
        float v = p < KM1
            ? float(state[(size_t)b * state_strides[0] + (size_t)p * state_strides[1]
                          + c * state_strides[2]])
            : float(x[(size_t)b * x_strides[0] + (size_t)(p - KM1) * x_strides[1]
                      + c * x_strides[2]]);
        float w = float(sw[(size_t)lag * sw_strides[0] + c * sw_strides[1]])
            + float(dyn[(size_t)b * dyn_strides[0] + (size_t)t * dyn_strides[1]
                        + (size_t)(h * KS + lag) * dyn_strides[2]]);
        acc = acc + v * w;
    }
    out[i] = T((acc + xv) / divisor[0]);
"""
_DYN_CONV_STATE_KERNELS = {}


def dynamic_conv_state(x, state, sw, dyn, num_heads, kernel_size, record_ctx):
    """Unmasked DynamicShortConvolution + next fp32 state (or full ctx if speculating)."""
    record_ctx = bool(record_ctx)
    kernel = _DYN_CONV_STATE_KERNELS.get(record_ctx)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=(
                "inkling2_dynamic_conv_ctx"
                if record_ctx
                else "inkling2_dynamic_conv_state"
            ),
            input_names=["x", "state", "sw", "dyn", "divisor"],
            output_names=["out", "ns"],
            source=_DYN_CONV_STATE_SRC,
            ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        )
        _DYN_CONV_STATE_KERNELS[record_ctx] = kernel
    divisor = _const_f32(
        ("dyn_conv_div", int(kernel_size)), math.sqrt(2 * kernel_size + 1)
    )
    b, length, width = x.shape
    ns_shape = (
        (b, kernel_size - 1 + length, width)
        if record_ctx
        else (b, kernel_size - 1, width)
    )
    return kernel(
        inputs=[x, state, sw, dyn, divisor],
        template=[
            ("T", x.dtype),
            ("NH", int(num_heads)),
            ("KS", int(kernel_size)),
            ("KM1", int(kernel_size) - 1),
            ("RECORD_CTX", record_ctx),
        ],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, ns_shape],
        output_dtypes=[x.dtype, mx.float32],
    )


_SCONV_QKV_NORM_BASE = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint slot = threadgroup_position_in_grid.y;
    constexpr uint RK = (DH + 31) / 32;
    constexpr uint C = HKV * DH;
    if (slot < HQ) {
        uint head = slot;
        float vals[RK];
        float ss = 0.0f;
        for (uint i = 0; i < RK; ++i) {
            uint d = lane + i * 32;
            float val = 0.0f;
            if (d < DH) {
                val = float(qp[(size_t)(head * DH + d) * qp_strides[2]])
                    * float(q_scale[(size_t)head * q_scale_strides[0]
                                    + (size_t)d * q_scale_strides[1]]);
            }
            vals[i] = val;
            ss += val * val;
        }
        ss = simd_sum(ss);
        float f = metal::min(params[0] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
        for (uint i = 0; i < RK; ++i) {
            uint d = lane + i * 32;
            if (d < DH) q_out[(size_t)head * DH + d] = T(vals[i] * f);
        }
        return;
    }
    if (slot < HQ + 2 * HKV) {
        bool is_v = slot >= HQ + HKV;
        uint head = is_v ? (slot - HQ - HKV) : (slot - HQ);
        float vals[RK];
        float ss = 0.0f;
        float inv_div = params[3];
        if (is_v) {
            for (uint i = 0; i < RK; ++i) {
                uint d = lane + i * 32;
                float y = 0.0f;
                if (d < DH) {
                    size_t c = (size_t)head * DH + d;
                    float s0 = float(vs[0 * vs_strides[1] + c * vs_strides[2]]);
                    float s1 = float(vs[1 * vs_strides[1] + c * vs_strides[2]]);
                    float s2 = float(vs[2 * vs_strides[1] + c * vs_strides[2]]);
                    float x0 = float(vx[c * vx_strides[2]]);
                    float acc = 0.0f;
                    if (IS_DYN) {
                        float w0 = float(vw[0 * vw_strides[0] + c * vw_strides[1]])
                            + float(vdyn[(head * 4 + 0) * vdyn_strides[2]]);
                        float w1 = float(vw[1 * vw_strides[0] + c * vw_strides[1]])
                            + float(vdyn[(head * 4 + 1) * vdyn_strides[2]]);
                        float w2 = float(vw[2 * vw_strides[0] + c * vw_strides[1]])
                            + float(vdyn[(head * 4 + 2) * vdyn_strides[2]]);
                        float w3 = float(vw[3 * vw_strides[0] + c * vw_strides[1]])
                            + float(vdyn[(head * 4 + 3) * vdyn_strides[2]]);
                        acc = acc + x0 * w0;
                        acc = acc + s2 * w1;
                        acc = acc + s1 * w2;
                        acc = acc + s0 * w3;
                    } else {
                        float w0 = float(vw[c * vw_strides[0] + 0 * vw_strides[1]]);
                        float w1 = float(vw[c * vw_strides[0] + 1 * vw_strides[1]]);
                        float w2 = float(vw[c * vw_strides[0] + 2 * vw_strides[1]]);
                        float w3 = float(vw[c * vw_strides[0] + 3 * vw_strides[1]]);
                        acc = acc + s0 * w0;
                        acc = acc + s1 * w1;
                        acc = acc + s2 * w2;
                        acc = acc + x0 * w3;
                    }
                    vn[c] = s1;
                    vn[C + c] = s2;
                    vn[2 * C + c] = x0;
                    y = float(T((acc + x0) / inv_div));
                }
                vals[i] = y;
                ss += y * y;
            }
            ss = simd_sum(ss);
            float f = metal::precise::rsqrt(ss / float(DH) + params[2]);
            for (uint i = 0; i < RK; ++i) {
                uint d = lane + i * 32;
                if (d < DH) v_out[(size_t)head * DH + d] = T(vals[i] * f);
            }
        } else {
            for (uint i = 0; i < RK; ++i) {
                uint d = lane + i * 32;
                float y = 0.0f;
                if (d < DH) {
                    size_t c = (size_t)head * DH + d;
                    float s0 = float(ks[0 * ks_strides[1] + c * ks_strides[2]]);
                    float s1 = float(ks[1 * ks_strides[1] + c * ks_strides[2]]);
                    float s2 = float(ks[2 * ks_strides[1] + c * ks_strides[2]]);
                    float x0 = float(kx[c * kx_strides[2]]);
                    float acc = 0.0f;
                    if (IS_DYN) {
                        float w0 = float(kw[0 * kw_strides[0] + c * kw_strides[1]])
                            + float(kdyn[(head * 4 + 0) * kdyn_strides[2]]);
                        float w1 = float(kw[1 * kw_strides[0] + c * kw_strides[1]])
                            + float(kdyn[(head * 4 + 1) * kdyn_strides[2]]);
                        float w2 = float(kw[2 * kw_strides[0] + c * kw_strides[1]])
                            + float(kdyn[(head * 4 + 2) * kdyn_strides[2]]);
                        float w3 = float(kw[3 * kw_strides[0] + c * kw_strides[1]])
                            + float(kdyn[(head * 4 + 3) * kdyn_strides[2]]);
                        acc = acc + x0 * w0;
                        acc = acc + s2 * w1;
                        acc = acc + s1 * w2;
                        acc = acc + s0 * w3;
                    } else {
                        float w0 = float(kw[c * kw_strides[0] + 0 * kw_strides[1]]);
                        float w1 = float(kw[c * kw_strides[0] + 1 * kw_strides[1]]);
                        float w2 = float(kw[c * kw_strides[0] + 2 * kw_strides[1]]);
                        float w3 = float(kw[c * kw_strides[0] + 3 * kw_strides[1]]);
                        acc = acc + s0 * w0;
                        acc = acc + s1 * w1;
                        acc = acc + s2 * w2;
                        acc = acc + x0 * w3;
                    }
                    kn[c] = s1;
                    kn[C + c] = s2;
                    kn[2 * C + c] = x0;
                    y = float(T((acc + x0) / inv_div));
                }
                vals[i] = y;
                ss += y * y;
            }
            ss = simd_sum(ss);
            float f = metal::min(params[0] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
            for (uint i = 0; i < RK; ++i) {
                uint d = lane + i * 32;
                if (d < DH) k_out[(size_t)head * DH + d] = T(vals[i] * f);
            }
        }
        return;
    }
"""
_SCONV_QKV_NORM_R_TAIL = r"""
    uint head = slot - (HQ + 2 * HKV);
    float val = 0.0f;
    if (lane < DR) {
        val = float(rp[(size_t)(head * DR + lane) * rp_strides[2]])
            * float(rel_scale[(size_t)head * rel_scale_strides[0]
                              + (size_t)lane * rel_scale_strides[1]]);
    }
    float ss = simd_sum(val * val);
    float f = metal::min(params[1] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
    if (lane < DR) {
        r_out[(size_t)head * DR + lane] = T(val * f);
    }
"""
_SCONV_QKV_NORM_KERNELS = {}
_SCONV_QKV_PARAMS = {}


def sconv_qkv_norm_one(
    qp,
    kx,
    vx,
    rp,
    ks,
    vs,
    kw,
    vw,
    kdyn,
    vdyn,
    q_scale,
    rel_scale,
    n_heads,
    n_kv,
    head_dim,
    d_rel,
    qk_th,
    rel_th,
    eps,
    is_dynamic,
    need_r,
):
    """Fused 1-row k/v sconv + fp32 next states + q/k l2_clip + v rms_norm (+ optional r clip).

    Returns (q_out [1, HQ, 1, DH], k_out [1, HKV, 1, DH], v_out [1, HKV, 1, DH],
    r_out [1, 1, HQ, DR] or None, kn [1, 3, HKV*DH], vn [1, 3, HKV*DH]).
    """
    need_r = bool(need_r)
    is_dynamic = bool(is_dynamic)
    kernel = _SCONV_QKV_NORM_KERNELS.get(need_r)
    if kernel is None:
        out_names = (
            ["q_out", "k_out", "v_out", "r_out", "kn", "vn"]
            if need_r
            else ["q_out", "k_out", "v_out", "kn", "vn"]
        )
        src = _SCONV_QKV_NORM_BASE + (_SCONV_QKV_NORM_R_TAIL if need_r else "")
        kernel = mx.fast.metal_kernel(
            name=(
                "inkling2_sconv_qkvr_norm_one"
                if need_r
                else "inkling2_sconv_qkv_norm_one"
            ),
            input_names=[
                "qp",
                "kx",
                "vx",
                "rp",
                "ks",
                "vs",
                "kw",
                "vw",
                "kdyn",
                "vdyn",
                "q_scale",
                "rel_scale",
                "params",
            ],
            output_names=out_names,
            source=src,
            ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        )
        _SCONV_QKV_NORM_KERNELS[need_r] = kernel
    div = math.sqrt(9.0) if is_dynamic else math.sqrt(5.0)
    pkey = (float(qk_th), float(rel_th), float(eps), div)
    params = _SCONV_QKV_PARAMS.get(pkey)
    if params is None:
        params = mx.array(list(pkey), mx.float32)
        _SCONV_QKV_PARAMS[pkey] = params
    dtype = qp.dtype
    kv_w = n_kv * head_dim
    out_shapes = [
        (1, n_heads, 1, head_dim),
        (1, n_kv, 1, head_dim),
        (1, n_kv, 1, head_dim),
    ]
    out_dtypes = [dtype, dtype, dtype]
    if need_r:
        out_shapes.append((1, 1, n_heads, d_rel))
        out_dtypes.append(dtype)
    out_shapes.extend([(1, 3, kv_w), (1, 3, kv_w)])
    out_dtypes.extend([mx.float32, mx.float32])
    slots = n_heads + 2 * n_kv + (n_heads if need_r else 0)
    outs = kernel(
        inputs=[
            qp,
            kx,
            vx,
            rp,
            ks,
            vs,
            kw,
            vw,
            kdyn if is_dynamic else qp,
            vdyn if is_dynamic else qp,
            q_scale,
            rel_scale,
            params,
        ],
        template=[
            ("T", dtype),
            ("HQ", int(n_heads)),
            ("HKV", int(n_kv)),
            ("DH", int(head_dim)),
            ("DR", int(d_rel)),
            ("IS_DYN", is_dynamic),
        ],
        grid=(32, slots, 1),
        threadgroup=(32, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if need_r:
        return outs[0], outs[1], outs[2], outs[3], outs[4], outs[5]
    return outs[0], outs[1], outs[2], None, outs[3], outs[4]


_ATTN_RES_NORM_SRC = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint NS = TG / 32;
    constexpr uint NB = @NB@;
    constexpr uint NV = NB + NB * NQ;
    threadgroup float red[NS * NV];
    threadgroup float tot[NV];
    threadgroup float inv_rms[NQ];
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
    float o[NQ][R];
    float ss_o[NQ];
    for (uint q = 0; q < NQ; ++q) {
        ss_o[q] = 0.0f;
        for (uint r = 0; r < R; ++r) o[q][r] = 0.0f;
    }
    for (uint r = 0; r < R; ++r) {
        uint d = tid + r * TG;
        if (d < D) {
            float vals[NB];
@VALUES@
            for (uint q = 0; q < NQ; ++q) {
                float v = 0.0f;
                for (uint k = 0; k < NB; ++k) v += wts[k * NQ + q] * vals[k];
                o[q][r] = v;
                ss_o[q] += v * v;
            }
        }
    }
    for (uint q = 0; q < NQ; ++q) {
        float s = simd_sum(ss_o[q]);
        if (lane == 0) red[sg * NQ + q] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NQ) {
        float s = 0.0f;
        for (uint g = 0; g < NS; ++g) s += red[g * NQ + tid];
        inv_rms[tid] = metal::precise::rsqrt(s / (float)D + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < R; ++r) {
        uint d = tid + r * TG;
        if (d < D) {
@WRITE_OUT@
        }
    }
"""
_ATTN_RES_NORM_KERNELS = {}


def attention_residual_norm(
    blocks,
    partial,
    query,
    norm_weight,
    normalize_values,
    eps,
    out_dtype,
    round_dtype=None,
):
    """Fused one-pass AttentionResidual + RMSNorm (+ optional BF16 round) in one launch.

    For NQ == 1 returns (B, L, D); for NQ == 3 returns tuple of 3 contiguous (B, L, D).
    Returns None when shapes/dtypes/count are outside the fast path.
    """
    inputs = [*blocks, partial]
    shape = partial.shape
    if (
        len(shape) != 3
        or len(inputs) > 8
        or query.ndim not in (1, 2)
        or query.shape[-1] != shape[-1]
        or query.dtype not in _SUPPORTED_DTYPES
        or norm_weight.dtype not in _SUPPORTED_DTYPES
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    for a in inputs:
        if a.shape != shape or a.dtype not in _SUPPORTED_DTYPES:
            return None
    width = shape[-1]
    nq = 1 if query.ndim == 1 else query.shape[0]
    if nq not in (1, 3):
        return None
    expected_nw = (width,) if nq == 1 else (3, width)
    if norm_weight.shape != expected_nw and not (
        nq == 3 and norm_weight.shape == (width,)
    ):
        return None
    if nq == 3 and norm_weight.shape == (width,):
        norm_weight = mx.broadcast_to(norm_weight[None, :], (3, width))
    count = len(inputs)
    round_flag = round_dtype is not None
    key = (count, nq, round_flag)
    kernel = _ATTN_RES_NORM_KERNELS.get(key)
    if kernel is None:
        fused = "\n".join(
            f"        {{ float v = float(x{k}[base + d]); acc[{k}] += v * v;"
            f" for (uint q = 0; q < NQ; ++q) acc[NB + {k} * NQ + q] += v * qv[q]; }}"
            for k in range(count)
        )
        values = "\n".join(
            f"            {{ float v = float(x{k}[base + d]);"
            f" vals[{k}] = NORMALIZE ? v * inv[{k}] : v; }}"
            for k in range(count)
        )
        if nq == 1:
            out_names = ["out0"]
            if round_flag:
                write_out = (
                    "            float nv = o[0][r] * inv_rms[0] * float(norm_w[d]);\n"
                    "            out0[(size_t)row * D + d] = O(float(RT(nv)));"
                )
            else:
                write_out = (
                    "            float nv = o[0][r] * inv_rms[0] * float(norm_w[d]);\n"
                    "            out0[(size_t)row * D + d] = O(nv);"
                )
        else:
            out_names = ["out0", "out1", "out2"]
            write_out = "\n".join(
                f"            out{q}[(size_t)row * D + d] = O(o[{q}][r] * inv_rms[{q}] * float(norm_w[{q} * D + d]));"
                for q in range(3)
            )
        source = (
            _ATTN_RES_NORM_SRC.replace("@NB@", str(count))
            .replace("@FUSED@", fused)
            .replace("@VALUES@", values)
            .replace("@WRITE_OUT@", write_out)
        )
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_attn_res_norm_{count}_q{nq}{'_r' if round_flag else ''}",
            input_names=[*(f"x{k}" for k in range(count)), "query", "norm_w", "eps"],
            output_names=out_names,
            source=source,
        )
        _ATTN_RES_NORM_KERNELS[key] = kernel
    rows = shape[0] * shape[1]
    reg_chunks = (width + _ATTN_RES_TG - 1) // _ATTN_RES_TG
    template = [
        ("TG", _ATTN_RES_TG),
        ("NQ", nq),
        ("D", width),
        ("R", reg_chunks),
        ("NORMALIZE", bool(normalize_values)),
        ("O", out_dtype),
    ]
    if round_flag:
        template.append(("RT", round_dtype))
    outs = kernel(
        inputs=[*inputs, query, norm_weight, _const_f32(("eps", float(eps)), eps)],
        template=template,
        grid=(_ATTN_RES_TG, rows, 1),
        threadgroup=(_ATTN_RES_TG, 1, 1),
        output_shapes=[shape] * (1 if nq == 1 else 3),
        output_dtypes=[out_dtype] * (1 if nq == 1 else 3),
    )
    return outs[0] if nq == 1 else tuple(outs)


_ATTN_RES_CTRL_PREP_SRC = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint NS = TG / 32;
    constexpr uint NB = @NB@;
    constexpr uint NV = NB + NB * NQ;
    constexpr uint NRED = NQ + NC;
    threadgroup float red[NS * (NV > NRED ? NV : NRED)];
    threadgroup float tot[NV];
    threadgroup float inv_x[NQ];
    threadgroup float inv_m[NC];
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
    float o[NQ][R];
    float mv[NC][R];
    float ss_xm[NRED];
    for (uint j = 0; j < NRED; ++j) ss_xm[j] = 0.0f;
    for (uint q = 0; q < NQ; ++q)
        for (uint r = 0; r < R; ++r) o[q][r] = 0.0f;
    for (uint c = 0; c < NC; ++c)
        for (uint r = 0; r < R; ++r) mv[c][r] = 0.0f;
    for (uint r = 0; r < R; ++r) {
        uint d = tid + r * TG;
        if (d < D) {
            float vals[NB];
@VALUES@
            for (uint q = 0; q < NQ; ++q) {
                float v = 0.0f;
                for (uint k = 0; k < NB; ++k) v += wts[k * NQ + q] * vals[k];
                o[q][r] = v;
                ss_xm[q] += v * v;
            }
            for (uint c = 0; c < NC; ++c) {
                float mval = float(messages[((size_t)row * 4 + (size_t)(MSG_OFF + c)) * D + d]);
                mv[c][r] = mval;
                ss_xm[NQ + c] += mval * mval;
            }
        }
    }
    for (uint j = 0; j < NRED; ++j) {
        float s = simd_sum(ss_xm[j]);
        if (lane == 0) red[sg * NRED + j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NRED) {
        float s = 0.0f;
        for (uint g = 0; g < NS; ++g) s += red[g * NRED + tid];
        float inv_v = metal::precise::rsqrt(s / (float)D + eps[0]);
        if (tid < NQ) inv_x[tid] = inv_v;
        else inv_m[tid - NQ] = inv_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < R; ++r) {
        uint d = tid + r * TG;
        if (d < D) {
            for (uint q = 0; q < NQ; ++q) {
                mixed_out[((size_t)row * NQ + q) * D + d] = o[q][r];
            }
            for (uint c = 0; c < NC; ++c) {
                uint qsrc = (NQ == 1) ? 0 : c;
                size_t pbase = ((size_t)c * (size_t)ROWS + (size_t)row) * (size_t)(2 * D);
                pair_out[pbase + d] = PT(o[qsrc][r] * inv_x[qsrc]);
                pair_out[pbase + D + d] = PT(mv[c][r] * inv_m[c]);
            }
        }
    }
"""
_ATTN_RES_CTRL_PREP_KERNELS = {}


def attn_res_ctrl_prep(
    blocks,
    partial,
    query,
    messages,
    normalize_values,
    eps,
    msg_offset,
    num_ctrls,
    pair_dtype,
):
    """Fused AttentionResidual + controller pair RMSNorm/concat/cast in one launch.

    Returns (mixed_out [ROWS, NQ, D] fp32, pair_out [NC, ROWS, 2*D] pair_dtype)
    or None if not applicable.
    """
    inputs = [*blocks, partial]
    shape = partial.shape
    if (
        len(shape) != 3
        or len(inputs) > 8
        or query.ndim not in (1, 2)
        or query.shape[-1] != shape[-1]
        or query.dtype not in _SUPPORTED_DTYPES
        or messages.shape != (shape[0], shape[1], 4, shape[2])
        or messages.dtype not in _SUPPORTED_DTYPES
        or pair_dtype not in _SUPPORTED_DTYPES
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    for a in inputs:
        if a.shape != shape or a.dtype not in _SUPPORTED_DTYPES:
            return None
    nq = 1 if query.ndim == 1 else query.shape[0]
    if nq not in (1, 3) or num_ctrls not in (1, 3):
        return None
    count = len(inputs)
    kernel = _ATTN_RES_CTRL_PREP_KERNELS.get(count)
    if kernel is None:
        fused = "\n".join(
            f"        {{ float v = float(x{k}[base + d]); acc[{k}] += v * v;"
            f" for (uint q = 0; q < NQ; ++q) acc[NB + {k} * NQ + q] += v * qv[q]; }}"
            for k in range(count)
        )
        values = "\n".join(
            f"            {{ float v = float(x{k}[base + d]);"
            f" vals[{k}] = NORMALIZE ? v * inv[{k}] : v; }}"
            for k in range(count)
        )
        source = (
            _ATTN_RES_CTRL_PREP_SRC.replace("@NB@", str(count))
            .replace("@FUSED@", fused)
            .replace("@VALUES@", values)
        )
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_attn_res_ctrl_prep_{count}",
            input_names=[*(f"x{k}" for k in range(count)), "query", "messages", "eps"],
            output_names=["mixed_out", "pair_out"],
            source=source,
        )
        _ATTN_RES_CTRL_PREP_KERNELS[count] = kernel
    width = shape[-1]
    rows = shape[0] * shape[1]
    reg_chunks = (width + _ATTN_RES_TG - 1) // _ATTN_RES_TG
    return kernel(
        inputs=[*inputs, query, messages, _const_f32(("eps", float(eps)), eps)],
        template=[
            ("TG", _ATTN_RES_TG),
            ("NQ", nq),
            ("NC", int(num_ctrls)),
            ("MSG_OFF", int(msg_offset)),
            ("D", width),
            ("R", reg_chunks),
            ("ROWS", rows),
            ("NORMALIZE", bool(normalize_values)),
            ("PT", pair_dtype),
        ],
        grid=(_ATTN_RES_TG, rows, 1),
        threadgroup=(_ATTN_RES_TG, 1, 1),
        output_shapes=[(rows, nq, width), (int(num_ctrls), rows, 2 * width)],
        output_dtypes=[mx.float32, pair_dtype],
    )


_CTRL_BLEND_RMS_NORM_SRC = r"""
    uint row = threadgroup_position_in_grid.y;
    uint c = threadgroup_position_in_grid.z;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint NS = TG / 32;
    threadgroup float red[NS];
    threadgroup float inv_rms[1];
    float bvals[R];
    float ss = 0.0f;
    uint qsrc = (NQ == 1) ? 0 : c;
    size_t fg_base = ((size_t)c * (size_t)ROWS + (size_t)row) * (size_t)(2 * D);
    size_t mx_base = ((size_t)row * NQ + qsrc) * D;
    size_t msg_base = ((size_t)row * 4 + (size_t)(MSG_OFF + c)) * D;
    for (uint r = 0; r < R; ++r) {
        uint d = tid + r * TG;
        float b = 0.0f;
        if (d < D) {
            float forget = metal::precise::tanh(float(fg_pre[fg_base + d]));
            float gain = metal::precise::tanh(float(fg_pre[fg_base + D + d]));
            float mxv = mixed[mx_base + d];
            float msgv = float(messages[msg_base + d]);
            b = (1.0f - forget) * mxv + gain * msgv;
        }
        bvals[r] = b;
        ss += b * b;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < NS ? red[lane] : 0.0f);
        if (lane == 0) inv_rms[0] = metal::precise::rsqrt(tot / (float)D + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_rms[0];
    for (uint r = 0; r < R; ++r) {
        uint d = tid + r * TG;
        if (d < D) {
            O v = O(bvals[r] * inv * float(norm_w[(size_t)c * D + d]));
@WRITE_OUT@
        }
    }
"""
_CTRL_BLEND_RMS_NORM_KERNELS = {}


def ctrl_blend_rms_norm(
    fg_pre,
    mixed,
    messages,
    norm_weight,
    eps,
    msg_offset,
    num_ctrls,
    batch_shape,
    out_dtype,
):
    """Fused controller tanh + blend + RMSNorm in one launch.

    For num_ctrls == 1 returns (B, L, D); for num_ctrls == 3 returns tuple of 3 (B, L, D).
    """
    kernel = _CTRL_BLEND_RMS_NORM_KERNELS.get(int(num_ctrls))
    if kernel is None:
        if num_ctrls == 1:
            out_names = ["out0"]
            write_out = "            out0[(size_t)row * D + d] = v;"
        else:
            out_names = ["out0", "out1", "out2"]
            write_out = (
                "            if (c == 0) out0[(size_t)row * D + d] = v;\n"
                "            else if (c == 1) out1[(size_t)row * D + d] = v;\n"
                "            else out2[(size_t)row * D + d] = v;"
            )
        source = _CTRL_BLEND_RMS_NORM_SRC.replace("@WRITE_OUT@", write_out)
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_ctrl_blend_rms_norm_{int(num_ctrls)}",
            input_names=["fg_pre", "mixed", "messages", "norm_w", "eps"],
            output_names=out_names,
            source=source,
        )
        _CTRL_BLEND_RMS_NORM_KERNELS[int(num_ctrls)] = kernel
    rows, nq, width = mixed.shape
    if num_ctrls > 1 and norm_weight.shape == (width,):
        norm_weight = mx.broadcast_to(norm_weight[None, :], (int(num_ctrls), width))
    reg_chunks = (width + _ATTN_RES_TG - 1) // _ATTN_RES_TG
    out_shape = (*batch_shape, width)
    outs = kernel(
        inputs=[
            fg_pre,
            mixed,
            messages,
            norm_weight,
            _const_f32(("eps", float(eps)), eps),
        ],
        template=[
            ("TG", _ATTN_RES_TG),
            ("NQ", nq),
            ("MSG_OFF", int(msg_offset)),
            ("D", width),
            ("R", reg_chunks),
            ("ROWS", rows),
            ("O", out_dtype),
        ],
        grid=(_ATTN_RES_TG, rows, int(num_ctrls)),
        threadgroup=(_ATTN_RES_TG, 1, 1),
        output_shapes=[out_shape] * int(num_ctrls),
        output_dtypes=[out_dtype] * int(num_ctrls),
    )
    return outs[0] if num_ctrls == 1 else tuple(outs)
