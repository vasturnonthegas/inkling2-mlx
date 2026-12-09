"""Unit and GPU-kernel parity tests for Inkling 2 DSpark / DFlash2 speculative push."""

import copy
import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_vlm.models.cache import ArraysCache, RotatingKVCache
from mlx_vlm.models.inkling2 import language as I2
from mlx_vlm.models.quantized_verifier import (
    exact_quantized_selected_linear,
    exact_quantized_switch_linear,
    supports_quantization,
)
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear
from mlx_vlm.speculative import dflash as D
from mlx_vlm.speculative.drafters import load_drafter


def test_rotating_kv_slack_speculation_matches_reference():
    mx.random.seed(11)
    max_size = 6
    slack_cache = RotatingKVCache(max_size=max_size, keep=0)
    ref_cache = RotatingKVCache(max_size=max_size, keep=0)

    def step_ref(k, v):
        rk, rv = ref_cache.update_and_fetch(k, v)
        return ref_cache._temporal_order(rk), ref_cache._temporal_order(rv)

    # Empty rollback on keep == 0 restores empty state cleanly.
    gen0 = slack_cache.start_speculation(4)
    k0 = mx.random.normal((1, 2, 4, 8)).astype(mx.float32)
    v0 = mx.random.normal((1, 2, 4, 8)).astype(mx.float32)
    slack_cache.update_and_fetch(k0, v0)
    slack_cache.commit_speculation(0, gen0)
    assert slack_cache.keys is None and slack_cache.offset == 0
    assert not slack_cache._slack_mode

    # Fill past wraparound + run multiple rounds + compaction + abort.
    for r in range(70):
        L = 4
        k = mx.random.normal((1, 2, L, 8)).astype(mx.float32)
        v = mx.random.normal((1, 2, L, 8)).astype(mx.float32)
        gen = slack_cache.start_speculation(L)
        sk, sv = slack_cache.update_and_fetch(k, v)
        if r % 9 == 4:
            slack_cache.abort_speculation(gen)
            assert slack_cache.offset == ref_cache.offset
            assert not slack_cache.is_speculating
            continue
        keep = [L, L - 1, 2, 1][r % 4]
        slack_cache.commit_speculation(keep, gen)
        rk, rv = step_ref(k[..., :keep, :], v[..., :keep, :])
        assert slack_cache.offset == ref_cache.offset
        assert slack_cache.size() == ref_cache.size()
        assert mx.array_equal(
            slack_cache.state[0], rk[..., -slack_cache.size() :, :]
        ).item()
        assert mx.array_equal(
            slack_cache.state[1], rv[..., -slack_cache.size() :, :]
        ).item()
        # Verify make_mask(1, window_size=4) + single-step update matches reference.
        sm = slack_cache.make_mask(1, window_size=4)
        rm = ref_cache.make_mask(1, window_size=4)
        if rm is not None:
            assert sm is not None
            q = mx.random.normal((1, 2, 1, 8)).astype(mx.float32)
            k1 = mx.random.normal((1, 2, 1, 8)).astype(mx.float32)
            v1 = mx.random.normal((1, 2, 1, 8)).astype(mx.float32)
            sk1, sv1 = slack_cache.update_and_fetch(k1, v1)
            rk1, rv1 = ref_cache.update_and_fetch(k1, v1)
            out_s = mx.fast.scaled_dot_product_attention(
                q, sk1, sv1, scale=1.0, mask=sm
            )
            out_r = mx.fast.scaled_dot_product_attention(
                q, rk1, rv1, scale=1.0, mask=rm
            )
            assert mx.allclose(out_s, out_r, atol=1e-5, rtol=1e-5).item()

    # Snapshot and restore from slack mode leaves a clean contiguous cache.
    snap = slack_cache.prefix_cache_snapshot()
    restored = RotatingKVCache(max_size=max_size, keep=0)
    restored.prefix_cache_restore(snap)
    assert restored.offset == ref_cache.offset
    ref_k = ref_cache._temporal_order(ref_cache.keys)[..., -restored.size() :, :]
    ref_v = ref_cache._temporal_order(ref_cache.values)[..., -restored.size() :, :]
    assert mx.array_equal(restored.state[0], ref_k).item()
    assert mx.array_equal(restored.state[1], ref_v).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="kernel needs Metal GPU")
@pytest.mark.parametrize("scale_name", ["weight_scale_2", "weight_global_scale"])
@pytest.mark.parametrize("length", [1, 4, 6, 8])
def test_nvfp4_sparse_moe_visit_multirow_gpu(scale_name, length, monkeypatch):
    mx.random.seed(23)
    cfg = SimpleNamespace(
        hidden_size=128,
        intermediate_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        route_scale=1.0,
        mlp_gate_softcap=30.0,
        mlp_up_softcap=30.0,
    )
    moe = I2.SparseMoE(cfg)
    moe.gate_weight = mx.random.normal((8, 128)).astype(mx.bfloat16) * 0.2
    moe.e_score_correction_bias = mx.random.normal((8,)).astype(mx.float32) * 0.1
    for pname in ("gate_proj", "up_proj", "down_proj"):
        q = QuantizedSwitchLinear(
            128, 128, 8, bias=False, group_size=16, bits=4, mode="nvfp4"
        )
        gs = mx.random.uniform(low=0.5, high=2.0, shape=(8,)).astype(mx.float32)
        moe.switch_mlp[pname] = ScaledQuantizedSwitchLinear(q, gs, scale_name)
    norm = nn.RMSNorm(128, eps=1e-6)
    norm.weight = mx.random.uniform(low=0.8, high=1.2, shape=(128,)).astype(mx.bfloat16)
    moe.eval()

    x = mx.random.normal((1, length, 128)).astype(mx.float32)
    with mx.stream(mx.gpu):
        visit_out = moe.visit(x, norm, mx.bfloat16, split=False)
        h_bf16 = I2._rms(norm, x).astype(mx.bfloat16)
        actual = visit_out if visit_out is not None else moe(h_bf16)
        if length == 1:
            assert visit_out is not None
        else:
            assert visit_out is None
        assert actual.dtype == mx.bfloat16
        assert supports_quantization(moe.switch_mlp.gate_proj)
        monkeypatch.setattr(I2, "FAST_MOE_VISIT", False)
        ref = moe(h_bf16)
        mx.eval(actual, ref)
    assert mx.array_equal(actual, ref).item()

    # Verify quantized_verifier switch helpers work on ScaledQuantizedSwitchLinear too.
    indices = mx.array([[[0, 1]] * length], dtype=mx.int32)
    out_sw = exact_quantized_switch_linear(moe.switch_mlp.gate_proj, h_bf16, indices)
    assert out_sw is not None and out_sw.shape == (1, length, 2, 128)
    out_sel = exact_quantized_selected_linear(moe.switch_mlp.down_proj, out_sw, indices)
    assert out_sel is not None and out_sel.shape == (1, length, 2, 128)


@pytest.mark.skipif(not mx.metal.is_available(), reason="kernel needs Metal GPU")
@pytest.mark.parametrize("length", [1, 4, 8])
def test_speculating_sconv_pair_and_residual_ctx_gpu(length, monkeypatch):
    from mlx_vlm.models.inkling2.config import TextConfig

    mx.random.seed(29)
    cfg = TextConfig(
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        vocab_size=64,
        sliding_window_size=8,
        layer_types=["hybrid_sliding", "full_attention"],
        sconv_kernel_size=4,
        d_rel=8,
        rel_extent=8,
        qk_l2_clip_threshold=1.0,
        rel_l2_clip_threshold=1.0,
    )
    attn = I2.Attention(cfg, 0)
    sconv = I2.ShortConvolution(128, 4, 0)
    for sc in (attn.k_sconv, attn.v_sconv, sconv):
        sc.conv.weight = (
            mx.random.normal(sc.conv.weight.shape).astype(mx.bfloat16) * 0.2
        )
    attn.eval()
    sconv.eval()

    init_k = mx.random.normal((1, 3, 128)).astype(mx.float32)
    init_v = mx.random.normal((1, 3, 128)).astype(mx.float32)
    init_r = mx.random.normal((1, 3, 128)).astype(mx.float32)
    k = mx.random.normal((1, length, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, length, 128)).astype(mx.bfloat16)
    res = mx.random.normal((1, length, 128)).astype(mx.float32)

    for keep in (0, min(2, length), length):
        # _sconv_pair under speculation + rollback
        c_fast = ArraysCache(2)
        c_fast[0], c_fast[1] = mx.array(init_k), mx.array(init_v)
        g_fast = c_fast.start_speculation(length)
        pair = I2._sconv_pair(attn, k, v, c_fast, None)
        assert pair is not None
        c_fast.commit_speculation(keep, g_fast)

        c_ref = ArraysCache(2)
        c_ref[0], c_ref[1] = mx.array(init_k), mx.array(init_v)
        monkeypatch.setattr(I2, "FAST_SCONV_PAIR", False)
        g_ref = c_ref.start_speculation(length)
        rk = attn.k_sconv(k, c_ref, None)
        rv = attn.v_sconv(v, c_ref, None)
        c_ref.commit_speculation(keep, g_ref)
        monkeypatch.setattr(I2, "FAST_SCONV_PAIR", True)

        mx.eval(pair[0], pair[1], rk, rv, c_fast.state, c_ref.state)
        assert mx.array_equal(pair[0], rk).item()
        assert mx.array_equal(pair[1], rv).item()
        assert mx.array_equal(c_fast[0], c_ref[0]).item()
        assert mx.array_equal(c_fast[1], c_ref[1]).item()

        # ShortConvolution.fused residual_ctx under speculation + rollback
        for mode, residual in ((1, None), (2, res)):
            s_fast = ArraysCache(1)
            s_fast[0] = mx.array(init_r)
            gs_f = s_fast.start_speculation(length)
            out_f = sconv.fused(k, s_fast, None, residual, mode)
            assert out_f is not None
            s_fast.commit_speculation(keep, gs_f)

            s_ref = ArraysCache(1)
            s_ref[0] = mx.array(init_r)
            gs_r = s_ref.start_speculation(length)
            y_ref = sconv(k, s_ref, None)
            s_ref.commit_speculation(keep, gs_r)
            out_r = (
                y_ref.astype(mx.float32)
                if mode == 1
                else (residual + y_ref.astype(mx.float32)).astype(k.dtype)
            )
            mx.eval(out_f, out_r, s_fast[0], s_ref[0])
            assert mx.array_equal(out_f, out_r).item()
            assert mx.array_equal(s_fast[0], s_ref[0]).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="kernel needs Metal GPU")
def test_greedy_verify_and_plain_taps_parity_gpu():
    from mlx_vlm.tests.test_speculative import inkling2_dspark_case

    mx.random.seed(47)
    target, draft = inkling2_dspark_case(mx.bfloat16)
    lm = target.language_model
    taps = list(draft.config.target_layer_ids)
    prompt = mx.array([[1, 4, 7, 9, 2]])
    c1, c2 = lm.make_cache(), lm.make_cache()
    mx.eval(lm(prompt, cache=c1).logits, lm(prompt, cache=c2).logits)

    verify_ids = mx.array([[3, 5, 8, 11, 6, 10]])
    captured, normed, tx = lm.speculative_verify_dflash_hidden(verify_ids, c1, taps)
    toks_fast = lm.speculative_argmax_from_hidden(normed)
    out_ref = lm(verify_ids, cache=c2, capture_layer_ids=taps, speculative_verify=True)
    toks_ref = mx.argmax(out_ref.logits, axis=-1)
    mx.eval(toks_fast, toks_ref, captured, out_ref.hidden_states)
    assert mx.array_equal(toks_fast, toks_ref).item()
    for a, b in zip(captured, out_ref.hidden_states):
        assert mx.allclose(a, b, atol=1e-4, rtol=1e-4).item()
    tx.commit(4)
    out_ref.gdn_states.commit(4)

    # Plain greedy step with taps matches standard logits forward.
    nxt_t = mx.array([[4]])
    ptok_f, ptap_f = lm._plain_greedy_step_with_taps(nxt_t, c1, taps)
    pref = lm(nxt_t, cache=c2, capture_layer_ids=taps)
    ptok_r = mx.argmax(pref.logits[:, -1], axis=-1)
    ptap_r = mx.concatenate(pref.hidden_states, axis=-1)
    mx.eval(ptok_f, ptok_r, ptap_f, ptap_r)
    assert ptok_f.item() == ptok_r.item()
    assert mx.allclose(ptap_f, ptap_r, atol=1e-4, rtol=1e-4).item()


def test_inkling2_dspark_and_dflash2_pretrim(monkeypatch):
    from mlx_vlm.tests.test_speculative import greedy, inkling2_dspark_case

    mx.random.seed(61)
    target, draft = inkling2_dspark_case(mx.float32)
    draft.bind(target)
    hidden = mx.random.normal((1, 16, 3 * target.language_model.config.hidden_size))
    seen = []
    real_mix = draft.mix

    def spy_mix(h, row, norm):
        seen.append((row, int(h.shape[1])))
        return real_mix(h, row, norm)

    monkeypatch.setattr(draft, "mix", spy_mix)
    c = draft.make_cache()
    # Force layer 0 local window smaller than 16 to exercise _layer_context trim.
    draft.layers[0].self_attn.window = 4
    toks = draft.draft_block_greedy(3, hidden, c, 4, greedy)
    mx.eval(toks)
    # Local layer 0 trimmed to 4 before mix; global layer 1 saw full 16.
    assert seen[:2] == [(0, 4), (1, 16)]

    # DFlash2 sliding-window pre-trim before self.fc
    from mlx_vlm.tests.test_inkling2_dflash2 import _case

    t2, d2, _ = _case(mx.float32)
    d2.bind(t2)
    fc_lens = []
    real_fc = d2.fc
    monkeypatch.setattr(
        d2, "fc", lambda h: fc_lens.append(int(h.shape[1])) or real_fc(h)
    )
    h2 = mx.random.normal(
        (1, 16, len(d2.config.target_layer_ids) * d2.config.hidden_size)
    )
    dc = d2.make_cache()
    out_trimmed = d2.draft_block(2, h2, dc, 4, greedy)
    mx.eval(out_trimmed)
    assert fc_lens == [d2.config.sliding_window - 1]
    assert dc[0].offset == 16


def test_adaptive_block_4_6_8_and_explicit_honored():
    from mlx_vlm.speculative.drafters.inkling2_dspark import Model as Draft
    from mlx_vlm.speculative.drafters.inkling2_dspark import ModelConfig as DraftConfig
    from mlx_vlm.tests.test_inkling2_dflash2 import _case
    from mlx_vlm.tests.test_speculative import DATA, inkling2_dspark_case

    # Check both DSpark and Inkling-bound DFlash2 block size controller.
    t1, _ = inkling2_dspark_case(mx.float32)
    text_cfg = copy.deepcopy(t1.language_model.config.to_dict())
    text_cfg["mtp_config"] = {**copy.deepcopy(DATA["inkling2_dspark"]), "block_size": 8}
    dspark = Draft(DraftConfig(text_config=text_cfg))
    t2, dflash2, _ = _case(mx.float32, block=8)
    dflash2.bind(t2)

    for drafter in (dspark, dflash2):
        drafter.accept_lens, drafter.draft_lens = [], []
        # Explicit request (4, 6, 8) is always honored directly.
        for req in (4, 6, 8):
            assert drafter.choose_next_block_size(req, 64, explicit=True) == req
        assert drafter.choose_next_block_size(8, 3, explicit=True) == 3

        # Adaptive progression 4 -> 6 -> 8 -> 6 -> 4 when explicit=False.
        assert drafter.choose_next_block_size(8, 64, explicit=False) == 4
        drafter.accept_lens = [3, 3, 2, 3]
        drafter.draft_lens = [3, 3, 3, 3]  # 91.7%, 3/4 full hits -> step 4 -> 6
        assert drafter.choose_next_block_size(8, 64, explicit=False) == 6
        drafter.accept_lens = [5, 5, 4, 5]
        drafter.draft_lens = [5, 5, 5, 5]  # 95%, 3/4 full hits -> step 6 -> 8
        assert drafter.choose_next_block_size(8, 64, explicit=False) == 8
        drafter.accept_lens = [7, 7, 7, 7]
        drafter.draft_lens = [7, 7, 7, 7]  # stays at 8
        assert drafter.choose_next_block_size(8, 64, explicit=False) == 8
        drafter.accept_lens = [3, 4, 3, 4]
        drafter.draft_lens = [7, 7, 7, 7]  # 50% < 68% -> step 8 -> 6
        assert drafter.choose_next_block_size(8, 64, explicit=False) == 6
        drafter.accept_lens = [2, 2, 1, 2]
        drafter.draft_lens = [5, 5, 5, 5]  # 35% < 58% -> step 6 -> 4
        assert drafter.choose_next_block_size(8, 64, explicit=False) == 4


def test_auto_off_acceptance_aware():
    # High acceptance skips FIRST=16 calibration stall.
    a = D._DraftAutoOff()
    a.spec_done(4, 0.02, 5)  # skipped warmup
    for _ in range(a.SPEC_ROUNDS):
        a.spec_done(5, 0.03, 5)  # 4/5 = 80% accept
    assert a.plain_span(36, 256) == 0

    # Low acceptance triggers fast early bailout after SPEC_ROUNDS when max_tokens > WARM.
    b = D._DraftAutoOff()
    b.spec_done(1, 0.02, 3)  # skipped warmup
    for _ in range(b.SPEC_ROUNDS):
        b.spec_done(1, 0.02, 3)  # 0/3 = 0% accept
    assert b.plain_span(8, 256) == b.FIRST
    assert b.plain_span(8, 24) == 0  # short request guard preserved

    # Probe aborts after 2 low-acceptance rounds instead of PROBE=3.
    b.plain_done(15, 0.15)
    b.spec_done(1, 0.02, 3)
    assert b.plain_span(40, 256) == 0
    b.spec_done(1, 0.02, 3)
    assert b.plain_span(42, 256) == b.SPAN


def test_selective_sidecar_load_drafter(tmp_path, monkeypatch):
    sidecar = tmp_path / "repo"
    sidecar.mkdir()
    config = {
        "model_type": "inkling2",
        "text_config": {
            "model_type": "inkling2_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "vocab_size": 64,
            "mtp_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "markov_rank": 8,
                "max_position_embeddings": 64,
                "sliding_window_size": 8,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-6,
                "target_layer_ids": [0, 2],
                "local_layer_ids": [0],
                "block_size": 8,
                "markov_head_type": "rnn_hidden",
            },
        },
    }
    (sidecar / "config.json").write_text(json.dumps(config))
    calls = []

    def fake_get_model_path(repo, **kwargs):
        calls.append(kwargs.get("allow_patterns"))
        return sidecar

    class FakeSplitter:
        output_model_type = "inkling2_dspark"

        def read_text_config(self, cfg):
            return cfg["text_config"]

        def iter_selected(self, path, text_cfg):
            return [(sidecar / "mtp.safetensors", "mtp.")]

        def load(self, path, **kwargs):
            return SimpleNamespace(config=SimpleNamespace(model_type="inkling2_dspark"))

    (sidecar / "mtp.safetensors").write_bytes(b"")
    import mlx_vlm.utils as utils_mod
    import mlx_vlm.speculative.drafters as drafters_mod

    monkeypatch.setattr(utils_mod, "get_model_path", fake_get_model_path)
    monkeypatch.setattr(drafters_mod, "get_mtp_splitter", lambda **kw: FakeSplitter())
    model, kind = load_drafter("org/inkling2-sidecar")
    assert kind == "dflash"
    assert model.config.model_type == "inkling2_dspark"
    assert len(calls) == 1 and "mtp.safetensors" in calls[0]
