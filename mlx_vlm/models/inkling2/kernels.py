"""Inference kernels that retain Inkling 2's FP32 intermediate arithmetic."""

import math
from functools import lru_cache

import mlx.core as mx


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
