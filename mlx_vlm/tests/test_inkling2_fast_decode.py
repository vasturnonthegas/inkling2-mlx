"""inkling2-mlx: the one-token decode path that skips the per-step key/value copies.

``language.FAST_DECODE`` on must give the logits of the stock path (``FAST_DECODE``
off) at every step, including long after the sliding ring has wrapped, on the plain
config and with the loop. The fast path only changes the order in which the keys are
summed, so the comparison allows float32 rounding.
"""

import copy

import mlx.core as mx
import pytest

from mlx_vlm.models.inkling2 import Model, ModelConfig, language
from mlx_vlm.tests.test_models import model_case


def _model(loop):
    config = copy.deepcopy(model_case("inkling2")["config"])
    if loop:  # the looped Mini layout of the shared test fixture
        config["model_type"] = "inkling2_loop"
        config["text_config"].update(
            model_type="inkling2_loop_text",
            num_hidden_layers=4,
            n_layers_per_attn_res_block=1,
            loop_config={
                "core_start": 1,
                "core_end": 3,
                "num_passes": 3,
                "gate_rank": 8,
            },
        )
    model = Model(ModelConfig.from_dict(config))
    model.set_dtype(mx.float32)
    mx.random.seed(3)
    params = model.parameters()
    from mlx.utils import tree_flatten, tree_unflatten

    flat = [
        (k, (mx.random.normal(v.shape) * 0.2).astype(v.dtype))
        for k, v in tree_flatten(params)
        if isinstance(v, mx.array) and mx.issubdtype(v.dtype, mx.floating)
    ]
    model.update(tree_unflatten(flat))
    for layer in model.language_model.model.layers:
        layer.mlp.e_score_correction_bias = mx.arange(
            layer.mlp.e_score_correction_bias.size, dtype=mx.float32
        )
    model.eval()
    return model


def _decode(model, tokens, steps, fast, monkeypatch):
    monkeypatch.setattr(language, "FAST_DECODE", fast)
    lm = model.language_model
    cache = lm.make_cache()
    out = lm(mx.array([tokens]), cache=cache).logits[:, -1]
    rows = [out]
    nxt = tokens[-1]
    for i in range(steps):
        nxt = (nxt * 7 + 3 + i) % lm.config.unpadded_vocab_size
        out = lm(mx.array([[nxt]]), cache=cache).logits[:, -1]
        rows.append(out)
    mx.eval(rows)
    return mx.concatenate(rows)


@pytest.mark.parametrize("loop", [False, True])
def test_fast_decode_matches_stock(loop, monkeypatch):
    model = _model(loop)
    window = model.language_model.config.sliding_window_size
    steps = 5 * window + 3  # the ring wraps several times
    prompt = [1, 5, 9, 2, 7, 3]
    stock = _decode(model, prompt, steps, False, monkeypatch)
    fast = _decode(model, prompt, steps, True, monkeypatch)
    assert stock.shape == fast.shape
    assert mx.allclose(stock, fast, atol=1e-4, rtol=1e-4).item(), float(
        mx.abs(stock - fast).max()
    )
    assert (mx.argmax(stock, -1) == mx.argmax(fast, -1)).all().item()


def test_fast_decode_is_used_only_for_one_row(monkeypatch):
    """A prompt (several rows) and a batch take the stock path unchanged."""
    model = _model(False)
    lm = model.language_model
    monkeypatch.setattr(language, "FAST_DECODE", True)
    calls = []
    real = mx.fast.scaled_dot_product_attention

    def spy(*args, **kwargs):
        calls.append(kwargs.get("sinks") is not None)
        return real(*args, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", spy)
    cache = lm.make_cache()
    mx.eval(lm(mx.array([[1, 2, 3]]), cache=cache).logits)
    assert calls and not any(calls)
    calls.clear()
    mx.eval(lm(mx.array([[4]]), cache=cache).logits)
    assert calls and all(calls)


def _decode_rows(model, tokens, rounds, width, fast, monkeypatch, batch=1):
    monkeypatch.setattr(language, "FAST_DECODE", fast)
    lm = model.language_model
    cache = lm.make_cache()
    rows = [lm(mx.array([tokens] * batch), cache=cache).logits]
    nxt = tokens[-1]
    for i in range(rounds):
        block = []
        for j in range(width):
            nxt = (nxt * 7 + 3 + i + j) % lm.config.unpadded_vocab_size
            block.append(nxt)
        rows.append(lm(mx.array([block] * batch), cache=cache).logits)
    mx.eval(rows)
    return mx.concatenate(rows, axis=1)


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
def test_fast_check_rows_match_stock(loop, batch, monkeypatch):
    """Several rows at a time (a drafted check, or a batch): the global layers read
    the sink's zero key from the cache's spare row instead of a copied history."""
    model = _model(loop)
    window = model.language_model.config.sliding_window_size
    prompt = [1, 5, 9, 2, 7, 3]
    rounds = 3 * window + 2
    stock = _decode_rows(model, prompt, rounds, 3, False, monkeypatch, batch)
    fast = _decode_rows(model, prompt, rounds, 3, True, monkeypatch, batch)
    assert mx.allclose(stock, fast, atol=1e-4, rtol=1e-4).item(), float(
        mx.abs(stock - fast).max()
    )


def test_fast_slot_is_used_for_global_rows(monkeypatch):
    """The global layers' attention gets the cache buffer row, not a concatenation."""
    model = _model(False)
    lm = model.language_model
    monkeypatch.setattr(language, "FAST_DECODE", True)
    cache = lm.make_cache()
    mx.eval(lm(mx.array([[1, 2, 3]]), cache=cache).logits)
    from mlx_vlm.speculative.cache_state import iter_leaf_caches

    plain = [c for c in iter_leaf_caches(cache) if type(c) is language.KVCache]
    assert plain and all(c.offset == 3 for c in plain)
    mx.eval(lm(mx.array([[4, 5]]), cache=cache).logits)
    assert all(c.offset == 5 for c in plain)
    for c in plain:  # the spare row after the history holds the zero sink key
        assert mx.all(c.keys[..., c.offset, :] == 0).item()


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("batch_size", [2, 4])
def test_batch_generator_ragged_greedy_parity_and_post_decode_apc(
    loop, batch_size, monkeypatch
):
    """Ragged B=2/B=4 BatchGenerator matches B=1 greedy tokens and harvests APC."""
    from mlx_vlm import apc as _apc
    from mlx_vlm.generate.ar import BatchGenerator
    from mlx_vlm.models.cache import ArraysCache

    # Verify ArraysCache.extract survives None slots cleanly.
    conv_cache = ArraysCache(size=2)
    conv_cache[0] = mx.zeros((2, 3, 4))
    extracted = conv_cache.extract(1)
    assert extracted[0].shape == (1, 3, 4) and extracted[1] is None

    monkeypatch.setattr(language, "FAST_DECODE", True)
    monkeypatch.setenv("APC_ENABLED", "1")
    monkeypatch.setenv("APC_DISK_ENABLED", "0")
    monkeypatch.setenv("APC_CHECKPOINT_ENTRIES", "4")
    monkeypatch.setenv("APC_EXACT_MIN_TOKENS", "1")
    monkeypatch.setenv("APC_MEMORY_RESERVE_GB", "0")

    model = _model(loop)
    lm = model.language_model

    class _Stop:
        def __init__(self):
            self.eos = {999}

        def add_eos_token_ids(self, ids):
            if ids:
                self.eos.update(int(x) for x in ids)

        def __call__(self, tok):
            return int(tok) in self.eos

    class _Tok:
        eos_token_id = 999
        stopping_criteria = _Stop()

    prompts = [
        [1, 5, 9, 2, 7, 3, 4, 8, 6, 10],
        [2, 6, 10, 3, 8, 4, 5],
        [3, 7, 11, 4, 9, 5, 6, 12, 13, 14, 15],
        [4, 8, 12, 5, 10, 6, 7, 1],
    ][:batch_size]

    def _run_batch(batch_prompts, apc_mgr=None, max_tokens=10):
        gen = BatchGenerator(
            lm,
            _Tok(),
            stop_tokens={999},
            sampler=lambda x: mx.argmax(x, axis=-1),
            completion_batch_size=max(4, batch_size),
            prefill_batch_size=max(4, batch_size),
            prefill_step_size=64,
            apc_manager=apc_mgr,
            greedy_sampling=True,
        )
        try:
            uids = gen.insert(
                batch_prompts,
                max_tokens=max_tokens,
                prompt_kwargs=[
                    {
                        "inputs_embeds": model.get_input_embeddings(
                            mx.array([p])
                        ).inputs_embeds,
                        **({"_apc_semantic_hash": 0} if apc_mgr is not None else {}),
                    }
                    for p in batch_prompts
                ],
            )
            outputs = {u: [] for u in uids}
            cached_counts = {}
            while True:
                prompt_resps, gen_resps = gen.next()
                for pr in prompt_resps:
                    cached_counts[pr.uid] = getattr(pr, "cached_tokens", 0)
                for r in gen_resps:
                    outputs[r.uid].append(int(r.token))
                if not gen.has_work:
                    break
            return [outputs[u] for u in uids], cached_counts
        finally:
            gen.close()

    wrap_steps = 3 * lm.config.sliding_window_size + 5
    seq_outputs = [_run_batch([p], max_tokens=wrap_steps)[0][0] for p in prompts]
    batch_outputs, _ = _run_batch(prompts, max_tokens=wrap_steps)
    assert batch_outputs == seq_outputs

    # Verify post-decode APC checkpoint harvesting for multi-turn continuation.
    mgr = _apc.from_env(
        overrides=dict(
            enabled=True,
            disk_enabled=False,
            checkpoint_entries=4,
            checkpoint_guard_tokens=0,
            block_size=16,
            num_blocks=64,
            memory_reserve_gb=0.0,
        )
    )
    try:
        turn1_out, _ = _run_batch([prompts[0]], apc_mgr=mgr)
        follow_up = prompts[0] + turn1_out[0] + [11]
        cold_follow_up_out, _ = _run_batch([follow_up])
        warm_out, cached = _run_batch([follow_up], apc_mgr=mgr)
        assert list(cached.values()) == [len(prompts[0]) + len(turn1_out[0])]
        assert warm_out == cold_follow_up_out
    finally:
        mgr.close()


def test_fast_decode_bf16_quantized_ragged_batch_matches_stock(monkeypatch):
    """B=4 bfloat16 4-bit quantized decode kernels match stock MLX across ring wraps."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    from mlx_vlm.models.cache import (
        ArraysCache,
        BatchKVCache,
        BatchRotatingKVCache,
        CacheList,
    )

    config = copy.deepcopy(model_case("inkling2")["config"])
    config["model_type"] = "inkling2_loop"
    config["text_config"].update(
        model_type="inkling2_loop_text",
        hidden_size=128,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=32,
        d_rel=16,
        num_hidden_layers=4,
        n_layers_per_attn_res_block=1,
        loop_config={
            "core_start": 1,
            "core_end": 3,
            "num_passes": 3,
            "gate_rank": 8,
        },
    )
    model = Model(ModelConfig.from_dict(config))
    mx.random.seed(11)
    flat = [
        (k, (mx.random.normal(v.shape) * 0.15).astype(mx.bfloat16))
        for k, v in tree_flatten(model.parameters())
        if isinstance(v, mx.array) and mx.issubdtype(v.dtype, mx.floating)
    ]
    model.update(tree_unflatten(flat))
    lm = model.language_model
    for layer in lm.model.layers:
        layer.mlp.e_score_correction_bias = mx.arange(
            layer.mlp.e_score_correction_bias.size, dtype=mx.float32
        )
    nn.quantize(
        lm,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: (
            hasattr(m, "to_quantized")
            and getattr(m, "weight", None) is not None
            and m.weight.shape[-1] % 64 == 0
            and "lm_head" not in p
        ),
    )
    model.eval()

    window = lm.config.sliding_window_size
    steps = 2 * window + 3
    left_pad = [0, 3, 1, 2]
    prompt = mx.array(
        [
            [1, 5, 9, 2, 7, 3, 4, 8],
            [0, 0, 0, 2, 6, 10, 3, 8],
            [0, 3, 7, 11, 4, 9, 5, 6],
            [0, 0, 4, 8, 12, 5, 10, 6],
        ],
        dtype=mx.int32,
    )

    def _run_bf16_batch(fast: bool):
        monkeypatch.setattr(language, "FAST_DECODE", fast)
        caches = [
            CacheList(
                (
                    BatchRotatingKVCache(window, list(left_pad))
                    if lm.model.layers[i].is_sliding
                    else BatchKVCache(list(left_pad))
                ),
                ArraysCache(4, left_padding=list(left_pad)),
            )
            for i in lm.model.layer_indices
        ]
        out = [lm(prompt, cache=caches).logits[:, -1]]
        for c in caches:
            finalize = getattr(c, "finalize", None)
            if callable(finalize):
                finalize()
        cur = mx.array([[1], [2], [3], [4]], dtype=mx.int32)
        for s in range(steps):
            out.append(lm(cur, cache=caches).logits[:, -1])
            cur = ((cur * 5 + s + 1) % lm.config.unpadded_vocab_size).astype(mx.int32)
        mx.eval(out)
        return mx.stack(out, axis=1)

    stock_logits = _run_bf16_batch(False).astype(mx.float32)
    fast_logits = _run_bf16_batch(True).astype(mx.float32)
    assert (
        stock_logits.shape
        == fast_logits.shape
        == (4, steps + 1, lm.config.unpadded_vocab_size)
    )
    max_diff = float(mx.abs(stock_logits - fast_logits).max())
    assert mx.allclose(
        stock_logits, fast_logits, atol=5e-2, rtol=3e-2
    ).item(), f"bfloat16 B=4 fast-vs-stock max_diff={max_diff}"
