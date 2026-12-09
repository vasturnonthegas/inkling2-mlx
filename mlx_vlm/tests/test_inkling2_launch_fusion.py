"""Tests for Inkling 2 Mini kernel-launch fusion and single-launch sconv Metal kernels."""

import copy
import math

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.inkling2 import Model, ModelConfig
from mlx_vlm.models.inkling2 import kernels as K
from mlx_vlm.models.inkling2 import language as L
from mlx_vlm.models.switch_layers import SwitchLinear
from mlx_vlm.quantization.nvfp4 import (
    ScaledQuantizedSwitchLinear,
    replace_scaled_quantized_linears,
)
from mlx_vlm.tests.test_models import model_case


def _gpu():
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def _tiny_loop_model(quantize=False, dtype=mx.bfloat16):
    mx.random.seed(17)
    config = copy.deepcopy(model_case("inkling2")["config"])
    config["model_type"] = "inkling2_loop"
    config["text_config"].update(
        model_type="inkling2_loop_text",
        hidden_size=128,
        intermediate_size=64,
        num_hidden_layers=4,
        n_layers_per_attn_res_block=1,
        num_attention_heads=8,
        num_key_value_heads=4,
        swa_num_attention_heads=8,
        swa_num_key_value_heads=4,
        head_dim=32,
        swa_head_dim=32,
        d_rel=16,
        n_routed_experts=16,
        num_experts_per_tok=4,
        vocab_size=256,
        unpadded_vocab_size=250,
        loop_config={
            "core_start": 1,
            "core_end": 3,
            "num_passes": 3,
            "gate_rank": 16,
        },
    )
    model = Model(ModelConfig.from_dict(config))
    model.set_dtype(dtype)
    noisy = (".query", ".rel_proj", "gate_weight", "message_queries", ".controllers.")
    updates = [
        (p, (mx.random.normal(v.shape) * 0.15).astype(v.dtype))
        for p, v in tree_flatten(model.parameters())
        if isinstance(v, mx.array) and any(n in p for n in noisy)
    ]
    model.load_weights(updates, strict=False)
    for layer in model.language_model.model.layers:
        layer.mlp.e_score_correction_bias = (
            mx.arange(layer.mlp.e_score_correction_bias.size, dtype=mx.float32) * 0.01
        )
    if quantize:

        def predicate(path, module):
            if not hasattr(module, "to_quantized"):
                return False
            if ".switch_mlp." in path:
                layer = int(path.split(".layers.")[1].split(".")[0])
                if layer < 3:
                    return {"group_size": 16, "bits": 4, "mode": "nvfp4"}
                return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            if path.startswith("language_model.") and any(
                path.endswith(s)
                for s in (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "r_proj",
                    "gate_proj",
                    "sink_proj",
                    "o_proj",
                    "weight_proj",
                    "lm_head",
                    "embed_tokens",
                )
            ):
                if module.weight.shape[-1] % 64 == 0:
                    return {"group_size": 64, "bits": 4, "mode": "affine"}
                return {"group_size": 32, "bits": 4, "mode": "affine"}
            return False

        nn.quantize(model, class_predicate=predicate)
        ws = {}
        for i in range(3):
            for p in ("gate_proj", "up_proj", "down_proj"):
                ws[
                    f"language_model.model.layers.{i}.mlp.switch_mlp.{p}.weight_scale_2"
                ] = mx.random.uniform(0.5, 1.5, (16,)).astype(mx.float32)
        replace_scaled_quantized_linears(model, ws)
    model.eval()
    mx.eval(model.parameters())
    return model


def test_cpu_fallback_forbids_metal_kernels(monkeypatch):
    """When Metal is unavailable, Inkling 2 executes pure-MLX fallback cleanly."""
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(
        mx.fast,
        "metal_kernel",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("metal_kernel created without Metal")
        ),
    )
    for name in (
        "_short_convolution_state_residual",
        "_sconv_pair_state",
        "_short_convolution",
        "_short_convolution_residual",
    ):
        monkeypatch.setattr(
            K,
            name,
            lambda *a, _n=name, **kw: (_ for _ in ()).throw(
                AssertionError(f"{_n} called without Metal")
            ),
        )
    for dict_name in (
        "_DYN_CONV_STATE_KERNELS",
        "_SCONV_QKV_NORM_KERNELS",
        "_ATTN_RES_NORM_KERNELS",
        "_ATTN_RES_CTRL_PREP_KERNELS",
        "_CTRL_BLEND_RMS_NORM_KERNELS",
    ):
        monkeypatch.setattr(K, dict_name, {})
    for name in (
        "short_convolution_state_residual",
        "sconv_pair_state",
        "dynamic_conv_state",
        "sconv_qkv_norm_one",
        "attention_residual_norm",
        "attn_res_ctrl_prep",
        "ctrl_blend_rms_norm",
    ):
        monkeypatch.setattr(
            L,
            name,
            lambda *a, _n=name, **kw: (_ for _ in ()).throw(
                AssertionError(f"{_n} called without Metal")
            ),
        )
    model = _tiny_loop_model(quantize=False, dtype=mx.float32)
    lm = model.language_model
    cache = lm.make_cache()
    out1 = lm(
        mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]), cache=cache, logits_to_keep=1
    ).logits
    out2 = lm(mx.array([[11]]), cache=cache, logits_to_keep=1).logits
    mx.eval(out1, out2)
    assert out1.shape == (1, 1, lm.config.unpadded_vocab_size)
    assert out2.shape == (1, 1, lm.config.unpadded_vocab_size)
    assert bool(mx.isfinite(out1).all()) and bool(mx.isfinite(out2).all())


def test_nvfp4_qmm_global_scale_cache_and_module_cleanliness():
    """Cached NVFP4 qmm_global_scale invalidates on scale update and stays off parameters."""
    mx.random.seed(3)
    base = SwitchLinear(64, 16, 4, bias=False).to_quantized(
        group_size=16, bits=4, mode="nvfp4"
    )
    s0 = mx.array([0.5, 1.0, 2.0, 4.0], dtype=mx.float32)
    mod = ScaledQuantizedSwitchLinear(base, s0, "weight_scale_2")
    f0 = mod.qmm_global_scale()
    assert f0 is not None
    assert mod.qmm_global_scale() is f0
    assert mx.allclose(f0, 2688.0 * s0).item()

    s1 = mx.array([1.0, 2.0, 3.0, 4.0], dtype=mx.float32)
    mod.weight_scale_2 = s1
    f1 = mod.qmm_global_scale()
    assert f1 is not f0
    assert mx.allclose(f1, 2688.0 * s1).item()

    mod_div = ScaledQuantizedSwitchLinear(base, mx.array([2.0]), "weight_global_scale")
    assert mx.allclose(mod_div.qmm_global_scale(), mx.full((4,), 1344.0)).item()
    assert not any(k.startswith("_") for k, _ in tree_flatten(mod.parameters()))


def test_logits_to_keep_contracts():
    """logits_to_keep slices output rows while preserving return_hidden and captures."""
    model = _tiny_loop_model(quantize=False, dtype=mx.float32)
    lm = model.language_model
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    full = lm(ids)
    kept1 = lm(ids, logits_to_keep=1)
    assert kept1.logits.shape == (1, 1, lm.config.unpadded_vocab_size)
    assert mx.allclose(
        kept1.logits, full.logits[:, -1:, :], atol=1e-5, rtol=1e-5
    ).item()

    with_hidden = lm(ids, return_hidden=True, logits_to_keep=2)
    assert with_hidden.logits.shape == (1, 2, lm.config.unpadded_vocab_size)
    assert with_hidden.hidden_states[0].shape == (1, 6, lm.config.hidden_size)
    assert mx.allclose(
        with_hidden.logits, full.logits[:, -2:, :], atol=1e-5, rtol=1e-5
    ).item()

    with_cap = lm(
        ids, capture_layer_ids=[1, len(lm.model.layer_indices)], logits_to_keep=1
    )
    assert with_cap.logits.shape == (1, 1, lm.config.unpadded_vocab_size)
    assert all(h.shape == (1, 6, lm.config.hidden_size) for h in with_cap.hidden_states)

    skipped = lm(ids, skip_logits=True, return_hidden=True, logits_to_keep=1)
    assert skipped.logits is None
    assert skipped.hidden_states[0].shape == (1, 6, lm.config.hidden_size)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("length", [1, 3, 8, 64, 300])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_short_convolution_state_residual_matches_reference(
    batch, length, mode, monkeypatch
):
    if not _gpu():
        pytest.skip("needs Metal")
    mx.random.seed(5)
    C = 128
    conv = L.ShortConvolution(C, 4, 0)
    conv.set_dtype(mx.bfloat16)
    conv.eval()
    state = mx.random.normal((batch, 3, C)).astype(mx.float32)
    # Use a prefix slice to ensure non-contiguous strides are handled cleanly.
    x_full = mx.random.normal((batch, length + 4, C)).astype(mx.bfloat16)
    x = x_full[:, :length, :]
    res = (
        None
        if mode == 0
        else mx.random.normal((batch, length, C)).astype(
            mx.bfloat16 if mode == 1 else mx.float32
        )
    )
    out, ns = K.short_convolution_state_residual(
        state, conv.conv.weight, x, 4, res, mode
    )

    ref_cache = ArraysCache(4)
    ref_cache[0] = state
    with monkeypatch.context() as m:
        m.setattr(L, "FAST_DECODE", False)
        m.setattr(mx.metal, "is_available", lambda: False)
        y_ref = conv(x, cache=ref_cache)
    if mode == 1:
        y_ref = (
            y_ref.astype(mx.float32)
            if res is None
            else y_ref.astype(mx.float32) + res.astype(mx.float32)
        )
    elif mode == 2:
        y_ref = (res.astype(mx.float32) + y_ref.astype(mx.float32)).astype(x.dtype)
    assert out.shape == y_ref.shape and out.dtype == y_ref.dtype
    assert ns.shape == (batch, 3, C) and ns.dtype == mx.float32
    assert mx.allclose(out, y_ref, atol=1e-4, rtol=1e-4).item()
    assert mx.array_equal(ns, ref_cache[0]).item()


@pytest.mark.parametrize("batch,length", [(1, 1), (1, 128), (2, 4)])
def test_sconv_pair_state_and_dyn_conv_state_match_reference(
    batch, length, monkeypatch
):
    if not _gpu():
        pytest.skip("needs Metal")
    mx.random.seed(7)
    C = 128
    ksc = L.ShortConvolution(C, 4, 0)
    vsc = L.ShortConvolution(C, 4, 1)
    ksc.set_dtype(mx.bfloat16)
    vsc.set_dtype(mx.bfloat16)
    ksc.eval()
    vsc.eval()
    kx = mx.random.normal((batch, length, C)).astype(mx.bfloat16)
    vx = mx.random.normal((batch, length, C)).astype(mx.bfloat16)
    ks = mx.random.normal((batch, 3, C)).astype(mx.float32)
    vs = mx.random.normal((batch, 3, C)).astype(mx.float32)

    ko, vo, kn, vn = K.sconv_pair_state(
        kx, vx, ks, vs, ksc.conv.weight, vsc.conv.weight
    )
    c_ref = ArraysCache(4)
    c_ref[0], c_ref[1] = ks, vs
    with monkeypatch.context() as m:
        m.setattr(L, "FAST_DECODE", False)
        m.setattr(mx.metal, "is_available", lambda: False)
        kr = ksc(kx, c_ref)
        vr = vsc(vx, c_ref)
    assert mx.allclose(ko, kr, atol=1e-4, rtol=1e-4).item()
    assert mx.allclose(vo, vr, atol=1e-4, rtol=1e-4).item()
    assert mx.array_equal(kn, c_ref[0]).item()
    assert mx.array_equal(vn, c_ref[1]).item()

    cfg = ModelConfig.from_dict(model_case("inkling2")["config"]).text_config
    dconv = L.DynamicShortConvolution(cfg, C, 4, 0)
    dconv.static_weight = mx.random.normal((4, C)).astype(mx.bfloat16)
    dconv.eval()
    dyn = mx.random.normal((batch, length, 4 * 4)).astype(mx.bfloat16)
    out_d, ns_d = K.dynamic_conv_state(kx, ks, dconv.static_weight, dyn, 4, 4, False)
    c_dref = ArraysCache(4)
    c_dref[0] = ks
    with monkeypatch.context() as m:
        m.setattr(L, "FAST_DECODE", False)
        m.setattr(mx.metal, "is_available", lambda: False)
        out_r = dconv(kx, None, cache=c_dref, dyn=dyn)
    assert mx.allclose(out_d, out_r, atol=1e-4, rtol=1e-4).item()
    assert mx.array_equal(ns_d, c_dref[0]).item()


@pytest.mark.parametrize("is_dynamic", [False, True])
@pytest.mark.parametrize("need_r", [False, True])
def test_sconv_qkv_norm_one_bit_exact(is_dynamic, need_r):
    if not _gpu():
        pytest.skip("needs Metal")
    mx.random.seed(9)
    HQ, HKV, DH, DR = 6, 2, 128, 16
    W = HKV * DH
    dt = mx.bfloat16
    qp = (mx.random.normal((1, 1, HQ * DH)) * 3).astype(dt)
    kx = (mx.random.normal((1, 1, W)) * 2).astype(dt)
    vx = (mx.random.normal((1, 1, W)) * 2).astype(dt)
    rp = (mx.random.normal((1, 1, HQ * DR)) * 3).astype(dt)
    ks = mx.random.normal((1, 3, W)).astype(mx.float32)
    vs = mx.random.normal((1, 3, W)).astype(mx.float32)
    q_scale = mx.random.uniform(0.5, 1.5, (HQ, DH)).astype(dt)
    rel_scale = mx.random.uniform(0.5, 1.5, (HQ, DR)).astype(dt)
    if is_dynamic:
        kw = mx.random.normal((4, W)).astype(dt)
        vw = mx.random.normal((4, W)).astype(dt)
        kdyn = mx.random.normal((1, 1, HKV * 4)).astype(dt)
        vdyn = mx.random.normal((1, 1, HKV * 4)).astype(dt)
    else:
        kw = mx.random.normal((W, 4, 1)).astype(dt)
        vw = mx.random.normal((W, 4, 1)).astype(dt)
        kdyn = vdyn = qp

    q, k, v, r, kn, vn = K.sconv_qkv_norm_one(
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
        HQ,
        HKV,
        DH,
        DR,
        22.627416997969522,
        8.0,
        1e-6,
        is_dynamic,
        need_r,
    )

    if is_dynamic:
        cfg = ModelConfig.from_dict(model_case("inkling2")["config"]).text_config
        kd_mod = L.DynamicShortConvolution(cfg, W, HKV, 0)
        vd_mod = L.DynamicShortConvolution(cfg, W, HKV, 1)
        kd_mod.static_weight, vd_mod.static_weight = kw, vw
        kd_mod.eval()
        vd_mod.eval()
        c_ref = ArraysCache(4)
        c_ref[0], c_ref[1] = ks, vs
        k_s = kd_mod(kx, None, cache=c_ref, dyn=kdyn)
        v_s = vd_mod(vx, None, cache=c_ref, dyn=vdyn)
        kn_ref, vn_ref = c_ref[0], c_ref[1]
    else:
        k_s, v_s, kn_ref, vn_ref = K.sconv_pair_state(kx, vx, ks, vs, kw, vw)

    q_r, k_r, v_r, r_r = L._qkv_norm_fast(
        qp,
        k_s,
        v_s,
        rp,
        q_scale,
        rel_scale,
        HQ,
        HKV,
        DH,
        DR,
        22.627416997969522,
        8.0,
        1e-6,
    )
    assert mx.array_equal(q, q_r.reshape(1, HQ, 1, DH)).item()
    assert mx.array_equal(k, k_r.reshape(1, HKV, 1, DH)).item()
    assert mx.array_equal(v, v_r.reshape(1, HKV, 1, DH)).item()
    assert mx.array_equal(kn, kn_ref).item()
    assert mx.array_equal(vn, vn_ref).item()
    if need_r:
        assert mx.array_equal(r, r_r.reshape(1, 1, HQ, DR)).item()
    else:
        assert r is None


@pytest.mark.parametrize("nq", [1, 3])
@pytest.mark.parametrize("length", [1, 64])
@pytest.mark.parametrize("round_bf16", [False, True])
def test_attention_residual_norm_matches_reference(nq, length, round_bf16):
    if not _gpu():
        pytest.skip("needs Metal")
    if round_bf16 and nq != 1:
        return
    mx.random.seed(13)
    D = 640
    blocks = [mx.random.normal((1, length, D)).astype(mx.bfloat16) for _ in range(2)]
    partial = mx.random.normal((1, length, D)).astype(mx.float32)
    query = mx.random.normal((D,) if nq == 1 else (nq, D)).astype(mx.float32)
    nw = mx.random.uniform(0.5, 1.5, (D,) if nq == 1 else (nq, D)).astype(mx.float32)
    out = K.attention_residual_norm(
        blocks,
        partial,
        query,
        nw,
        True,
        1e-6,
        mx.float32 if round_bf16 else mx.bfloat16,
        round_dtype=mx.bfloat16 if round_bf16 else None,
    )
    ref_mix = L._attention_residual(mx.stack([*blocks, partial], axis=-2), query, True)
    if nq == 1:
        ref = mx.fast.rms_norm(ref_mix[..., 0, :], nw, 1e-6).astype(mx.bfloat16)
        if round_bf16:
            ref = ref.astype(mx.float32)
        assert out.dtype == ref.dtype and out.shape == ref.shape
        assert mx.allclose(out, ref, atol=2e-2, rtol=2e-2).item()
    else:
        for q in range(3):
            ref = mx.fast.rms_norm(ref_mix[..., q, :], nw[q], 1e-6).astype(mx.bfloat16)
            assert mx.allclose(out[q], ref, atol=2e-2, rtol=2e-2).item()


@pytest.mark.parametrize("nq,nc,msg_off", [(1, 3, 0), (3, 3, 0), (1, 1, 3)])
@pytest.mark.parametrize("length", [1, 40])
def test_attn_res_ctrl_prep_and_blend_norm_match_reference(nq, nc, msg_off, length):
    if not _gpu():
        pytest.skip("needs Metal")
    mx.random.seed(15)
    D, R = 640, 16
    blocks = [mx.random.normal((1, length, D)).astype(mx.bfloat16) for _ in range(2)]
    partial = mx.random.normal((1, length, D)).astype(mx.float32)
    query = mx.random.normal((D,) if nq == 1 else (nq, D)).astype(mx.float32)
    messages = mx.random.normal((1, length, 4, D)).astype(mx.float32)
    down = mx.random.normal((nc, R, 2 * D)).astype(mx.bfloat16) * 0.1
    gates = mx.random.normal((nc, 2 * D, R)).astype(mx.float32) * 0.1
    down_t = mx.contiguous(down.swapaxes(-1, -2))
    gates_t = mx.contiguous(gates.swapaxes(-1, -2))
    nw = mx.random.uniform(0.5, 1.5, (D,) if nc == 1 else (nc, D)).astype(mx.float32)

    mixed_rows, pair = K.attn_res_ctrl_prep(
        blocks, partial, query, messages, True, 1e-6, msg_off, nc, mx.bfloat16
    )
    fg_pre = (pair @ down_t).astype(mx.float32) @ gates_t
    out = K.ctrl_blend_rms_norm(
        fg_pre, mixed_rows, messages, nw, 1e-6, msg_off, nc, (1, length), mx.bfloat16
    )

    ref_mix = L._attention_residual(mx.stack([*blocks, partial], axis=-2), query, True)
    msg_slice = messages[..., msg_off : msg_off + nc, :]
    ref_blend = L._blend_controllers(ref_mix, msg_slice, down, gates, 1e-6)
    if nc == 1:
        ref = mx.fast.rms_norm(ref_blend[..., 0, :], nw, 1e-6).astype(mx.bfloat16)
        assert mx.allclose(out, ref, atol=2e-2, rtol=2e-2).item()
    else:
        for c in range(3):
            ref = mx.fast.rms_norm(ref_blend[..., c, :], nw[c], 1e-6).astype(
                mx.bfloat16
            )
            assert mx.allclose(out[c], ref, atol=2e-2, rtol=2e-2).item()


def test_nvfp4_moe_visit_combine_sconv_and_attn_stack_match_unfused(monkeypatch):
    if not _gpu():
        pytest.skip("needs Metal")
    model = _tiny_loop_model(quantize=True, dtype=mx.bfloat16)
    lm = model.language_model

    # 1. Stacked 1-row Attention projections bit-exact vs unstacked
    x = mx.random.normal((1, 1, lm.config.hidden_size)).astype(mx.bfloat16)
    for layer_idx in (0, 3):  # sliding & global
        attn = lm.model.layers[layer_idx].self_attn
        with monkeypatch.context() as m:
            m.setattr(L, "FAST_ATTN_STACK", True)
            p_fast = attn._one_row_projections(x, None, None)
            p_fast_msg = attn._one_row_projections(x, x * 0.5, x * 0.25)
        assert p_fast is not None and p_fast_msg is not None
        for idx, name in enumerate(
            ("q_proj", "r_proj", "gate_proj", "sink_proj", "k_proj", "v_proj")
        ):
            ref = attn[name](x)
            assert mx.array_equal(p_fast[idx], ref).item(), (layer_idx, name)
        for idx, name in enumerate(("q_proj", "r_proj", "gate_proj", "sink_proj")):
            assert mx.array_equal(p_fast_msg[idx], attn[name](x)).item()
        assert mx.array_equal(p_fast_msg[4], attn["k_proj"](x * 0.5)).item()
        assert mx.array_equal(p_fast_msg[5], attn["v_proj"](x * 0.25)).item()

    # 2. Full tiny quantized looped model: FAST_DECODE=True vs FAST_DECODE=False
    prompt = mx.array([[1, 5, 9, 13, 17, 21, 25, 29, 33, 37]])

    def run_seq(fast):
        monkeypatch.setattr(L, "FAST_DECODE", fast)
        c = lm.make_cache()
        rows = [lm(prompt, cache=c).logits[:, -1:, :]]
        nxt = 41
        for _ in range(8):
            rows.append(lm(mx.array([[nxt]]), cache=c).logits)
            nxt = (nxt + 7) % 240
        mx.eval(rows)
        return mx.concatenate(rows, axis=1)

    ref = run_seq(False)
    got = run_seq(True)
    assert ref.shape == got.shape
    diff = float(mx.abs(ref - got).max().item())
    assert diff < 0.25, f"max diff {diff}"
    assert mx.array_equal(mx.argmax(ref, axis=-1), mx.argmax(got, axis=-1)).item()


def test_topk_route_logits_matches_reference_and_moe_visit_no_arange():
    if not _gpu():
        pytest.skip("needs Metal")
    import io
    import re

    mx.random.seed(21)
    logits = mx.random.normal((4, 128)).astype(mx.float32)
    bias = mx.random.normal((128,)).astype(mx.float32) * 0.2
    scale = L._route_scale_array(2.5)
    idx_got, wts_got = L._topk_route_logits(logits, bias, scale, 8)
    idx_ref, wts_ref = L._topk_route(mx.sigmoid(logits), bias, scale, 8)
    mx.eval(idx_got, wts_got, idx_ref, wts_ref)
    assert mx.array_equal(idx_got, idx_ref).item()
    assert mx.allclose(wts_got, wts_ref, atol=1e-7, rtol=1e-7).item()

    model = _tiny_loop_model(quantize=True, dtype=mx.bfloat16)
    moe = model.language_model.model.layers[0].mlp
    norm = model.language_model.model.layers[0].post_attention_layernorm
    x = mx.random.normal((1, 1, model.language_model.config.hidden_size)).astype(
        mx.bfloat16
    )
    out = moe.visit(x, norm, mx.bfloat16, split=False)
    buf = io.StringIO()
    mx.export_to_dot(buf, out=out)
    ops = re.findall(r'\[label ="([^"]+)", shape=rectangle\]', buf.getvalue())
    assert "Arange" not in ops
