# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM's Inkling 2 DSpark implementation.
# Copyright contributors to the vLLM project.
"""Inkling 2's bundled BF16 DSpark with DFlare fusion and an RNN hidden head.

Reference: WoosukKwon/vllm@d664cd1e96052857aea2aa844eeba571c24758b4,
vllm/models/inkling2/{dspark,ops/dspark}.py (Apache-2.0).
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ....models.cache import KVCache, RotatingKVCache
from ....models.wide_linear import native_wide_linear
from ...dflash import choose_inkling_block_size
from .config import ModelConfig


@mx.compile
def _draft_swiglu(gate, up):
    return (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(gate.dtype)


@mx.compile
def _layer_pre_attn(x, residual, norm_w, eps):
    summed = x.astype(mx.float32) + residual.astype(mx.float32)
    return mx.fast.rms_norm(summed, norm_w, eps).astype(x.dtype), summed.astype(x.dtype)


@mx.compile
def _layer_pre_attn_first(x, norm_w, eps):
    return mx.fast.rms_norm(x, norm_w, eps).astype(x.dtype), x


@mx.compile
def _layer_pre_mlp(x, residual, norm_w, eps):
    summed = x.astype(mx.float32) + residual.astype(mx.float32)
    return mx.fast.rms_norm(summed, norm_w, eps).astype(x.dtype), summed.astype(x.dtype)


@mx.compile
def _dflare_mix(hidden, alpha_row, norm_w, eps, hidden_size):
    features = hidden.reshape(*hidden.shape[:2], -1, hidden_size).astype(mx.float32)
    mixed = mx.zeros_like(features[:, :, 0])
    for i in range(features.shape[2]):
        mixed = mixed + features[:, :, i] * alpha_row[i].astype(mx.float32)
    return mx.fast.rms_norm(mixed, norm_w, eps).astype(hidden.dtype)


@mx.compile
def _markov_context(hidden, f_rnn, w_ctx, b_ctx):
    inputs = mx.concatenate([hidden, mx.broadcast_to(f_rnn, hidden.shape)], axis=-1)
    return inputs.astype(mx.float32) @ w_ctx + b_ctx


@mx.compile
def _markov_rnn_step(state, emb, w_rec, context):
    inputs = mx.concatenate([state, emb], axis=-1)
    raw = (inputs.astype(mx.float32) @ w_rec + context).astype(state.dtype)
    gate, candidate, output = mx.split(raw, 3, axis=-1)
    gate = mx.sigmoid(gate.astype(mx.float32)).astype(state.dtype)
    candidate = mx.tanh(candidate.astype(mx.float32)).astype(state.dtype)
    state = gate * state + (1 - gate) * candidate
    latent = mx.tanh(output.astype(mx.float32)).astype(state.dtype)
    return state, latent


@mx.compile
def _markov_greedy_softcap_argmax(base_i, bias, cap):
    logits = base_i + bias
    return mx.argmax(
        (cap * mx.tanh(logits.astype(mx.float32) / cap)).astype(logits.dtype), axis=-1
    )


@mx.compile
def _softcap_bf16(logits, cap):
    return (cap * mx.tanh(logits.astype(mx.float32) / cap)).astype(logits.dtype)


def _rowwise_linear(module, x):
    """Share weights while retaining each request's original reduction width."""
    batch, length, hidden = x.shape
    output = (
        native_wide_linear(module.weight, x.reshape(length, batch, hidden))
        if length > 1 and type(module) is nn.Linear and "bias" not in module
        else None
    )
    if output is not None:
        return output.reshape(batch, length, -1)
    return mx.concatenate(
        [module(mx.contiguous(x[row : row + 1])) for row in range(batch)]
    )


class DraftAttention(nn.Module):
    def __init__(self, config, local):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.window = config.sliding_window_size if local else None
        for name, heads in (
            ("q_proj", self.heads),
            ("k_proj", self.kv_heads),
            ("v_proj", self.kv_heads),
            ("k_proj_ctx", self.kv_heads),
            ("v_proj_ctx", self.kv_heads),
        ):
            self[name] = nn.Linear(
                config.hidden_size, heads * self.head_dim, bias=False
            )
        self.o_proj = nn.Linear(
            self.heads * self.head_dim, config.hidden_size, bias=False
        )
        for name in ("q_norm", "k_norm", "k_norm_ctx"):
            self[name] = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=config.rope_theta)

    def _heads(self, x, heads):
        return x.reshape(*x.shape[:2], heads, self.head_dim).transpose(0, 2, 1, 3)

    def __call__(self, x, context, cache):
        # Every query sees the whole block and the same window BEFORE its anchor.
        # Only target context goes into persistent KV; proposals never do.
        if self.window and context.shape[1] > self.window:
            skip = context.shape[1] - self.window
            context = context[:, skip:]
            cache.offset += skip
        offset = cache.offset
        k = self.k_norm_ctx(self._heads(self.k_proj_ctx(context), self.kv_heads))
        v = self._heads(self.v_proj_ctx(context), self.kv_heads)
        k, v = cache.update_and_fetch(self.rope(k, offset=offset), v)
        if isinstance(cache, RotatingKVCache):
            k, v = cache._temporal_order(k), cache._temporal_order(v)
            k, v = k[..., -self.window :, :], v[..., -self.window :, :]
        offset += context.shape[1]
        q = self.q_norm(self._heads(self.q_proj(x), self.heads))
        block_k = self.k_norm(self._heads(self.k_proj(x), self.kv_heads))
        k = mx.concatenate([k, self.rope(block_k, offset=offset)], axis=2)
        v = mx.concatenate([v, self._heads(self.v_proj(x), self.kv_heads)], axis=2)
        out = mx.fast.scaled_dot_product_attention(
            self.rope(q, offset=offset), k, v, scale=self.head_dim**-0.5, mask=None
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1))


class DraftMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def __call__(self, x):
        if not self.training:
            act = _draft_swiglu(self.gate_proj(x), self.up_proj(x)).astype(x.dtype)
            return self.down_proj(act)
        gate, up = self.gate_proj(x).astype(mx.float32), self.up_proj(x).astype(
            mx.float32
        )
        return self.down_proj((nn.silu(gate) * up).astype(x.dtype))


class DraftLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        for name in ("input_layernorm", "post_attention_layernorm", "dflare_norm"):
            self[name] = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = DraftAttention(config, index in config.local_layer_ids)
        self.mlp = DraftMLP(config)

    def __call__(self, x, residual, context, cache):
        if (
            not self.training
            and type(self.input_layernorm) is nn.RMSNorm
            and type(self.post_attention_layernorm) is nn.RMSNorm
        ):
            if residual is None:
                normed, residual = _layer_pre_attn_first(
                    x, self.input_layernorm["weight"], self.input_layernorm.eps
                )
            else:
                normed, residual = _layer_pre_attn(
                    x,
                    residual,
                    self.input_layernorm["weight"],
                    self.input_layernorm.eps,
                )
            x = self.self_attn(normed, context, cache)
            normed_mlp, residual = _layer_pre_mlp(
                x,
                residual,
                self.post_attention_layernorm["weight"],
                self.post_attention_layernorm.eps,
            )
            return self.mlp(normed_mlp), residual
        # Fused add/RMSNorm normalizes the unrounded sum, but stores BF16 residuals.
        summed = (
            x
            if residual is None
            else x.astype(mx.float32) + residual.astype(mx.float32)
        )
        residual = summed.astype(x.dtype)
        x = self.self_attn(self.input_layernorm(summed).astype(x.dtype), context, cache)
        summed = x.astype(mx.float32) + residual.astype(mx.float32)
        return self.mlp(
            self.post_attention_layernorm(summed).astype(x.dtype)
        ), summed.astype(x.dtype)


class MarkovHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        rank, hidden = config.markov_rank, config.hidden_size
        self.unpadded_vocab_size = int(config.unpadded_vocab_size)
        self.markov_w1 = nn.Embedding(config.vocab_size, rank)
        self.rnn_proj = nn.Linear(2 * rank + 2 * hidden, 3 * rank)
        self.hidden_out = nn.Linear(rank, hidden)
        self.dflare_norm = nn.RMSNorm(hidden, eps=config.rms_norm_eps)
        self._fold_weight = self._fold_bias = None
        self._fold_weight_u = self._fold_bias_u = None

    def _rnn_weights_f32(self):
        rank = self.markov_w1.weight.shape[1]
        weight, bias = self.rnn_proj.weight, self.rnn_proj.bias
        cached = vars(self).get("_rnn_f32_cache")
        if cached is not None and cached[0] is weight and cached[1] is bias:
            return cached[2], cached[3], cached[4]
        w_rec = weight[:, : 2 * rank].astype(mx.float32).T
        w_ctx = weight[:, 2 * rank :].astype(mx.float32).T
        b_ctx = bias.astype(mx.float32)
        object.__setattr__(self, "_rnn_f32_cache", (weight, bias, w_rec, w_ctx, b_ctx))
        return w_rec, w_ctx, b_ctx

    def fold(self, lm_head):
        # Match the reference's one-time FP64 folding, bounded to vocabulary tiles.
        projection = np.array(self.hidden_out.weight.astype(mx.float32)).astype(
            np.float64
        )
        bias = np.array(self.hidden_out.bias.astype(mx.float32)).astype(np.float64)
        weights, biases = [], []
        dtype = self.hidden_out.weight.dtype
        for start in range(0, lm_head.weight.shape[0], 4096):
            rows = slice(start, start + 4096)
            weight = lm_head.weight[rows]
            if isinstance(lm_head, nn.QuantizedLinear):
                weight = mx.dequantize(
                    weight,
                    lm_head.scales[rows],
                    lm_head.biases[rows] if "biases" in lm_head else None,
                    group_size=lm_head.group_size,
                    bits=lm_head.bits,
                    mode=lm_head.mode,
                )
            head = np.array(weight.astype(mx.float32)).astype(np.float64)
            weights.append(
                mx.array((head @ projection).astype(np.float32)).astype(dtype)
            )
            biases.append(mx.array((head @ bias).astype(np.float32)).astype(dtype))
        self._fold_weight, self._fold_bias = mx.concatenate(weights), mx.concatenate(
            biases
        )
        v = min(self.unpadded_vocab_size, int(self._fold_weight.shape[0]))
        self._fold_weight_u = self._fold_weight[:v]
        self._fold_bias_u = self._fold_bias[:v]
        mx.eval(self._fold_weight, self._fold_bias)

    def context(self, hidden, f_rnn):
        _, w_ctx, b_ctx = self._rnn_weights_f32()
        return _markov_context(hidden, f_rnn, w_ctx, b_ctx)

    def step(self, state, previous, context):
        w_rec, _, _ = self._rnn_weights_f32()
        state, latent = _markov_rnn_step(
            state, self.markov_w1(previous), w_rec, context
        )
        bias = mx.addmm(self._fold_bias, latent, self._fold_weight.T)
        return state, bias

    def step_greedy(self, state, previous, context, base_i, cap):
        w_rec, _, _ = self._rnn_weights_f32()
        state, latent = _markov_rnn_step(
            state, self.markov_w1(previous), w_rec, context
        )
        fw = (
            self._fold_weight_u
            if self._fold_weight_u is not None
            else self._fold_weight[: base_i.shape[-1]]
        )
        fb = (
            self._fold_bias_u
            if self._fold_bias_u is not None
            else self._fold_bias[: base_i.shape[-1]]
        )
        bias = mx.addmm(fb, latent, fw.T)
        if cap:
            tok = _markov_greedy_softcap_argmax(base_i, bias, float(cap))
        else:
            tok = mx.argmax(base_i + bias, axis=-1)
        return state, tok.reshape(-1)


class Model(nn.Module):
    prefer_requested_block_size = True
    # Sampled rounds keep the draft logits for speculative (rejection) sampling.
    records_draft_logits = True
    supports_auto_off = True

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.layers = [DraftLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.markov_head = MarkovHead(config)
        self.fuse_weight = mx.zeros(
            (config.num_hidden_layers + 1, len(config.target_layer_ids))
        )
        self.mask_embed = mx.zeros((config.hidden_size,))
        self._target = None
        self.accept_lens, self.draft_lens = [], []

    def validate_target_compatibility(self, target_model):
        target = getattr(target_model, "language_model", target_model)
        args = getattr(target, "config", None)
        if (
            args is None
            or args.model_type not in ("inkling2_text", "inkling2_loop_text")
            or args.model_type != self.config.text_config.model_type
            or any(
                getattr(args, name) != getattr(self.config.text_config, name)
                for name in (
                    "hidden_size",
                    "vocab_size",
                    "num_hidden_layers",
                    "loop_config",
                )
            )
        ):
            raise ValueError("The DSpark head requires its matching Inkling 2 target")

    def bind(self, target_model):
        self.validate_target_compatibility(target_model)
        target = getattr(target_model, "language_model", target_model)
        if self._target is not target:
            self.markov_head.fold(target.lm_head)
            self._target = target
        return self

    def make_cache(self):
        return [
            (
                KVCache()
                if layer.self_attn.window is None
                else RotatingKVCache(max_size=layer.self_attn.window, keep=0)
            )
            for layer in self.layers
        ]

    def reset(self, target_model):
        self.bind(target_model)
        self.accept_lens, self.draft_lens = [], []
        return self.make_cache()

    def mix(self, hidden, row, norm):
        if not self.training and type(norm) is nn.RMSNorm:
            fw = self.fuse_weight
            cached = vars(self).get("_fuse_alpha_cache")
            if cached is not None and cached[0] is fw and cached[1] == hidden.dtype:
                alpha = cached[2]
            else:
                alpha = mx.softmax(fw.astype(mx.float32), axis=-1).astype(hidden.dtype)
                object.__setattr__(self, "_fuse_alpha_cache", (fw, hidden.dtype, alpha))
            return _dflare_mix(
                hidden,
                alpha[row],
                norm["weight"],
                norm.eps,
                self.config.hidden_size,
            )
        features = hidden.reshape(
            *hidden.shape[:2], -1, self.config.hidden_size
        ).astype(mx.float32)
        alpha = mx.softmax(self.fuse_weight.astype(mx.float32), axis=-1).astype(
            hidden.dtype
        )[row]
        mixed = mx.zeros_like(features[:, :, 0])
        for i in range(features.shape[2]):
            mixed = mixed + features[:, :, i] * alpha[i].astype(mx.float32)
        return norm(mixed).astype(hidden.dtype)

    def _layer_context(self, hidden, row, layer, entry):
        context = hidden
        if layer.self_attn.window and context.shape[1] > layer.self_attn.window:
            skip = context.shape[1] - layer.self_attn.window
            context = context[:, skip:]
            entry.offset += skip
        return self.mix(context, row, layer.dflare_norm)

    def choose_block_ceiling(
        self, context_length: int, requested_block_size: int
    ) -> int:
        return min(
            int(self.config.block_size),
            max(int(requested_block_size), min(8, int(self.config.block_size))),
        )

    def choose_next_block_size(
        self,
        requested_block_total: int,
        remaining_budget: int,
        *,
        explicit: bool = False,
    ) -> int:
        return choose_inkling_block_size(
            self, requested_block_total, remaining_budget, explicit=explicit
        )

    def draft_batch_greedy(
        self, anchors, hidden, caches, block_size, sampler, token_dtype
    ):
        """Distribute whole draft rows without changing their reduction order.

        A row's owner stays with its cache when requests finish, merge or resume.
        Only that rank advances the draft KV; every rank receives the proposals.
        Fresh singleton requests retain the ordinary replicated draft path.
        """
        count = int(block_size) - 1
        if not 0 <= count < self.config.block_size:
            raise ValueError("Requested DSpark block exceeds the trained depth")
        if count == 0:
            return mx.zeros((len(hidden), 0), token_dtype)
        if self._target is None:
            raise RuntimeError("Bind the target before drafting")
        group = getattr(self._target, "sharding_group", None)
        partition = (
            group is not None
            and group.size() > 1
            and (len(hidden) > 1 or hasattr(caches[0][0], "_draft_rank"))
        )
        local = []
        for index, (anchor, context, cache) in enumerate(zip(anchors, hidden, caches)):
            owned = True
            if partition:
                owner = getattr(cache[0], "_draft_rank", index % group.size())
                cache[0]._draft_rank = owner
                owned = owner == group.rank()
            if owned:
                local.append(index)
        if len(local) > 1:
            values = self._draft_local_batch(
                [anchors[i] for i in local],
                [hidden[i] for i in local],
                [caches[i] for i in local],
                block_size,
                sampler,
                token_dtype,
            )
        elif local:
            i = local[0]
            values = self.draft_block(
                anchors[i], hidden[i], caches[i], block_size, sampler, token_dtype
            )
        rows = [
            (
                values[local.index(i) : local.index(i) + 1]
                if i in local
                else mx.zeros((1, count), token_dtype)
            )
            for i in range(len(hidden))
        ]
        tokens = mx.concatenate(rows)
        return mx.distributed.all_sum(tokens, group=group) if partition else tokens

    def _draft_local_batch(
        self, anchors, hidden, caches, block_size, sampler, token_dtype
    ):
        """Batch owned MLP/head work, with independent attention and Markov state."""
        count = int(block_size) - 1
        anchor = mx.array(anchors, token_dtype).reshape(-1)
        embed = self._target.model.embed(anchor[:, None])
        masks = mx.broadcast_to(
            self.mask_embed.astype(embed.dtype),
            (anchor.size, self.config.block_size - 1, embed.shape[-1]),
        )
        x, residual = mx.concatenate([embed, masks], axis=1), None
        for i, layer in enumerate(self.layers):
            summed = (
                x
                if residual is None
                else x.astype(mx.float32) + residual.astype(mx.float32)
            )
            residual = summed.astype(x.dtype)
            normalized = layer.input_layernorm(summed).astype(x.dtype)
            x = mx.concatenate(
                [
                    layer.self_attn(
                        normalized[row : row + 1],
                        self._layer_context(h, i, layer, caches[row][i]),
                        caches[row][i],
                    )
                    for row, h in enumerate(hidden)
                ]
            )
            summed = x.astype(mx.float32) + residual.astype(mx.float32)
            normalized = layer.post_attention_layernorm(summed).astype(x.dtype)
            x = layer.mlp.down_proj(
                _draft_swiglu(
                    _rowwise_linear(layer.mlp.gate_proj, normalized),
                    _rowwise_linear(layer.mlp.up_proj, normalized),
                ).astype(x.dtype)
            )
            residual = summed.astype(x.dtype)
        x = self.norm(x.astype(mx.float32) + residual.astype(mx.float32)).astype(
            embed.dtype
        )[:, 1 : count + 1]
        base = _rowwise_linear(self._target.lm_head, x)[
            ..., : self.config.unpadded_vocab_size
        ].astype(x.dtype)
        f_rnn = [self.mix(h[:, -1:], -1, self.markov_head.dflare_norm) for h in hidden]
        context = mx.concatenate(
            [
                self.markov_head.context(mx.contiguous(x[row : row + 1]), f_rnn[row])
                for row in range(anchor.size)
            ]
        )
        state = mx.zeros((anchor.size, self.config.markov_rank), x.dtype)
        previous, tokens = anchor, []
        for i in range(count):
            parts = [
                self.markov_head.step(
                    state[row : row + 1],
                    previous[row : row + 1],
                    context[row : row + 1, i],
                )
                for row in range(anchor.size)
            ]
            state = mx.concatenate([part[0] for part in parts])
            logits = (
                base[:, i]
                + mx.concatenate([part[1] for part in parts])[
                    ..., : self.config.unpadded_vocab_size
                ]
            )
            cap = self.config.final_logit_softcapping
            if cap:
                logits = _softcap_bf16(logits, float(cap)).astype(x.dtype)
            previous = sampler(logits).reshape(-1)
            tokens.append(previous[:, None])
        return mx.concatenate(tokens, axis=1).astype(token_dtype)

    def draft_block_greedy(
        self, last_bonus, hidden, cache, block_size, sampler, token_dtype=mx.int32
    ):
        return self._draft_block_impl(
            last_bonus, hidden, cache, block_size, sampler, token_dtype, greedy=True
        )

    def draft_block(
        self, last_bonus, hidden, cache, block_size, sampler, token_dtype=mx.int32
    ):
        return self._draft_block_impl(
            last_bonus, hidden, cache, block_size, sampler, token_dtype, greedy=False
        )

    def _draft_block_impl(
        self,
        last_bonus,
        hidden,
        cache,
        block_size,
        sampler,
        token_dtype=mx.int32,
        *,
        greedy=False,
    ):
        count = int(block_size) - 1
        if not 0 <= count < self.config.block_size:
            raise ValueError("Requested DSpark block exceeds the trained depth")
        anchor = (
            mx.array([last_bonus], token_dtype)
            if isinstance(last_bonus, int)
            else last_bonus.reshape(-1)
        )
        if count == 0:
            return mx.zeros((anchor.size, 0), token_dtype)
        if self._target is None:
            raise RuntimeError("Bind the target before drafting")
        embed = self._target.model.embed(anchor[:, None])
        masks = mx.broadcast_to(
            self.mask_embed.astype(embed.dtype),
            (anchor.size, self.config.block_size - 1, embed.shape[-1]),
        )
        # Bidirectional attention needs the full trained block even near EOS/budget.
        x, residual = mx.concatenate([embed, masks], axis=1), None
        for i, (layer, entry) in enumerate(zip(self.layers, cache)):
            x, residual = layer(
                x, residual, self._layer_context(hidden, i, layer, entry), entry
            )
        x = self.norm(x.astype(mx.float32) + residual.astype(mx.float32)).astype(
            embed.dtype
        )[:, 1 : count + 1]
        # Draft logits are BF16, unlike the target's FP32 vocabulary projection.
        vocab = self.config.unpadded_vocab_size
        base = self._target.lm_head(x)[..., :vocab].astype(x.dtype)
        f_rnn = self.mix(hidden[:, -1:], -1, self.markov_head.dflare_norm)
        context = self.markov_head.context(x, f_rnn)
        state = mx.zeros((anchor.size, self.config.markov_rank), x.dtype)
        previous, tokens = anchor, []
        record = getattr(self, "_draft_logits_log", None)
        cap = self.config.final_logit_softcapping
        if greedy and record is None:
            for i in range(count):
                state, previous = self.markov_head.step_greedy(
                    state, previous, context[:, i], base[:, i], cap
                )
                tokens.append(previous[:, None])
            return mx.concatenate(tokens, axis=1).astype(token_dtype)
        seen = []
        for i in range(count):
            state, bias = self.markov_head.step(state, previous, context[:, i])
            logits = base[:, i] + bias[..., :vocab]
            if cap:
                logits = _softcap_bf16(logits, float(cap)).astype(x.dtype)
            if record is not None:
                seen.append(logits)
            previous = sampler(logits).reshape(-1)
            tokens.append(previous[:, None])
        if record is not None:
            record.append(mx.stack(seen, axis=1))
        return mx.concatenate(tokens, axis=1).astype(token_dtype)
