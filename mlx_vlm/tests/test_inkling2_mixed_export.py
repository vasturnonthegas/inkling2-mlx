"""CPU unit tests for Inkling 2 Mini mixed-precision export & Ollama staging."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.models.inkling2 import Model, ModelConfig
from mlx_vlm.models.inkling2.mixed_export import (
    classify_inkling_module,
    export_inkling2_mixed,
    stage_ollama_inkling2_checkpoint,
)
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear
from mlx_vlm.tests.test_models import model_case
from mlx_vlm.utils import load_model, save_config, save_weights


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _mini_config(num_layers: int = 4) -> dict:
    config = copy.deepcopy(model_case("inkling2")["config"])
    config["model_type"] = "inkling2_loop"
    config["text_config"].update(
        model_type="inkling2_loop_text",
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=4,
        local_layer_ids=[0, 2],
        d_rel=4,
        rel_extent=4,
        sconv_kernel_size=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=1,
        loop_config={"core_start": 1, "core_end": 3, "num_passes": 2, "gate_rank": 8},
    )
    config["vision_config"].update(
        native_patch_size=2,
        adapter_merge_size=2,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        projection_hidden_dim=32,
        posemb_grid_size=2,
    )
    return config


def _build_mini_model(seed: int = 7):
    mx.random.seed(seed)
    config = _mini_config()
    model = Model(ModelConfig.from_dict(config))
    flat = []
    for k, v in tree_flatten(model.parameters()):
        if not isinstance(v, mx.array) or not mx.issubdtype(v.dtype, mx.floating):
            continue
        dt = (
            mx.float32
            if any(
                s in k
                for s in (
                    "forget_weight",
                    "gain_weight",
                    "e_score_correction_bias",
                    ".query",
                    "message_queries",
                )
            )
            else mx.bfloat16
        )
        arr = (mx.random.normal(v.shape) * 0.15).astype(dt)
        flat.append((k, arr))
    model.load_weights(flat, strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model, config


def _write_checkpoint(dest: Path, model: Model, config: dict) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    save_weights(dest, model)
    save_config(config, dest / "config.json")
    return dest


def test_classify_inkling_module_distinguishes_router_from_gate_proj():
    assert (
        classify_inkling_module(
            "language_model.model.layers.5.self_attn.k_sconv.weight_proj"
        )
        == "sconv.weight_proj"
    )
    assert (
        classify_inkling_module(
            "language_model.model.layers.11.self_attn.v_sconv.weight_proj.weight"
        )
        == "sconv.weight_proj"
    )
    assert (
        classify_inkling_module(
            "language_model.model.layers.6.controllers.attn.down_weight"
        )
        == "loop_gate"
    )
    assert (
        classify_inkling_module("language_model.model.message_queries") == "loop_gate"
    )
    assert (
        classify_inkling_module("language_model.model.layers.0.mlp.gate_weight")
        == "router"
    )
    assert (
        classify_inkling_module(
            "language_model.model.layers.0.mlp.e_score_correction_bias"
        )
        == "router"
    )
    # Critical non-matches: MLP gate_proj and attention gate_proj must NEVER match router!
    assert (
        classify_inkling_module("language_model.model.layers.0.self_attn.gate_proj")
        is None
    )
    assert (
        classify_inkling_module(
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj"
        )
        is None
    )
    assert (
        classify_inkling_module("language_model.model.layers.0.self_attn.q_proj")
        is None
    )
    assert (
        classify_inkling_module(
            "language_model.model.layers.0.self_attn.sink_proj",
            extra_sensitive=("sink_proj",),
        )
        == "extra_sensitive"
    )


@pytest.mark.parametrize("bits", [4, 6])
def test_export_mixed_bf16_sensitive_4bit_and_6bit(tmp_path, bits):
    model, config = _build_mini_model()
    src = _write_checkpoint(tmp_path / "src", model, config)
    out = tmp_path / f"out-{bits}bit"
    res = export_inkling2_mixed(
        src,
        out,
        bits=bits,
        group_size=64,
        sensitive_precision="bf16",
        strip_vision=False,
    )
    assert res.protected_counts["sconv.weight_proj"] == 4  # layers 1 & 3 x (k, v)
    assert res.protected_counts["loop_gate"] == 8  # layers 1 & 2 x 4 controllers
    assert res.protected_counts["router"] == 8  # 4 layers x (gate_weight + bias)

    reloaded = load_model(out)
    # Global layers 1 & 3 keep sconv.weight_proj in BF16 nn.Linear
    for g_idx in (1, 3):
        for conv_name in ("k_sconv", "v_sconv"):
            wp = getattr(
                reloaded.language_model.model.layers[g_idx].self_attn, conv_name
            ).weight_proj
            assert type(wp) is nn.Linear
            assert wp.weight.dtype == mx.bfloat16
    # Loop controllers keep forget/gain in FP32 and down in BF16
    ctrl = reloaded.language_model.model.layers[1].controllers["attn"]
    assert ctrl.forget_weight.dtype == mx.float32
    assert ctrl.gain_weight.dtype == mx.float32
    assert ctrl.down_weight.dtype == mx.bfloat16
    # Router weights stay floating
    assert reloaded.language_model.model.layers[0].mlp.gate_weight.dtype == mx.bfloat16
    assert (
        reloaded.language_model.model.layers[0].mlp.e_score_correction_bias.dtype
        == mx.float32
    )
    # Attention, embed, lm_head, and experts are affine at `bits`
    assert isinstance(reloaded.language_model.lm_head, nn.QuantizedLinear)
    assert reloaded.language_model.lm_head.bits == bits
    assert reloaded.language_model.lm_head.mode == "affine"
    assert isinstance(reloaded.language_model.model.embed_tokens, nn.QuantizedEmbedding)
    assert reloaded.language_model.model.embed_tokens.bits == bits
    for lyr in reloaded.language_model.model.layers:
        assert type(lyr.self_attn.q_proj) is nn.QuantizedLinear
        assert lyr.self_attn.q_proj.bits == bits
        for p in ("gate_proj", "up_proj", "down_proj"):
            proj = lyr.mlp.switch_mlp[p]
            assert type(proj) is QuantizedSwitchLinear
            assert proj.bits == bits
            assert proj.mode == "affine"
    # Vision tower preserved in BF16 when strip_vision=False
    assert reloaded.vision_tower is not None
    assert type(reloaded.vision_tower.layers[0].self_attn.q_proj) is nn.Linear


def test_export_mixed_8bit_sensitive(tmp_path):
    model, config = _build_mini_model()
    src = _write_checkpoint(tmp_path / "src", model, config)
    out = tmp_path / "out-8bit-sens"
    export_inkling2_mixed(
        src,
        out,
        bits=4,
        group_size=64,
        sensitive_precision="8bit",
        strip_vision=True,
    )
    reloaded = load_model(out)
    assert reloaded.vision_tower is None
    wp = reloaded.language_model.model.layers[1].self_attn.k_sconv.weight_proj
    assert type(wp) is nn.QuantizedLinear
    assert wp.bits == 8
    assert wp.mode == "affine"
    assert reloaded.language_model.model.layers[1].self_attn.q_proj.bits == 4


def test_export_from_nvfp4_mxfp8_and_strip_vision(tmp_path):
    model, config = _build_mini_model()

    # Simulate an Inkling-2-Mini-4bit style source: NVFP4 experts on layers 0..1, MXFP8 on 2..3, 4-bit sconv.weight_proj
    def src_pred(path, mod):
        if "vision_tower" in path or not hasattr(mod, "to_quantized"):
            return False
        if ".switch_mlp." in path:
            l_idx = int(path.split(".layers.")[1].split(".")[0])
            if l_idx < 2:
                return {"group_size": 16, "bits": 4, "mode": "nvfp4"}
            return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
        return {"group_size": 64, "bits": 4, "mode": "affine"}

    nn.quantize(model, class_predicate=src_pred)
    # Wrap layer 0..1 experts in ScaledQuantizedSwitchLinear to match NVFP4 checkpoints
    for l_idx in (0, 1):
        sm = model.language_model.model.layers[l_idx].mlp.switch_mlp
        for pname in ("gate_proj", "up_proj", "down_proj"):
            sm[pname] = ScaledQuantizedSwitchLinear(
                sm[pname],
                mx.array([1.2, 0.8, 1.5, 0.9], dtype=mx.float32),
                "weight_scale_2",
            )
    mx.eval(model.parameters())

    src_weights = dict(tree_flatten(model.parameters()))
    src_cfg = copy.deepcopy(config)
    src_cfg["quantization"] = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        **{
            f"language_model.model.layers.{i}.mlp.switch_mlp.{p}": (
                {"group_size": 16, "bits": 4, "mode": "nvfp4"}
                if i < 2
                else {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            )
            for i in range(4)
            for p in ("gate_proj", "up_proj", "down_proj")
        },
    }
    src_cfg["quantization_config"] = src_cfg["quantization"]
    src_dir = tmp_path / "src_nvfp4"
    src_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(src_dir / "model.safetensors"), src_weights)
    save_config(src_cfg, src_dir / "config.json")

    out_with_vis = tmp_path / "out-6b-vis"
    out_text_only = tmp_path / "out-6b-text"
    export_inkling2_mixed(
        src_dir,
        out_with_vis,
        bits=6,
        group_size=64,
        sensitive_precision="bf16",
        strip_vision=False,
    )
    export_inkling2_mixed(
        src_dir,
        out_text_only,
        bits=6,
        group_size=64,
        sensitive_precision="bf16",
        strip_vision=True,
    )

    m_vis = load_model(out_with_vis)
    m_txt = load_model(out_text_only)
    assert m_txt.vision_tower is None
    assert m_vis.vision_tower is not None

    # No vision tensors saved in text-only checkpoint
    saved_txt = mx.load(str(out_text_only / "model.safetensors"))
    assert not any(k.startswith("vision_tower.") for k in saved_txt)

    # sconv.weight_proj restored from 4-bit to BF16 nn.Linear
    wp = m_txt.language_model.model.layers[1].self_attn.k_sconv.weight_proj
    assert type(wp) is nn.Linear and wp.weight.dtype == mx.bfloat16
    # All experts are now pure affine QuantizedSwitchLinear (unlocking FAST_MOE_VISIT)
    for lyr in m_txt.language_model.model.layers:
        for p in ("gate_proj", "up_proj", "down_proj"):
            proj = lyr.mlp.switch_mlp[p]
            assert type(proj) is QuantizedSwitchLinear
            assert proj.bits == 6 and proj.mode == "affine"

    ids = mx.array([[1, 5, 9, 2, 7, 3]])
    np.testing.assert_allclose(
        np.array(m_txt(ids).logits),
        np.array(m_vis(ids).logits),
        atol=1e-5,
    )
    with pytest.raises(ValueError, match="text-only"):
        m_txt.get_input_embeddings(ids, pixel_values=mx.zeros((1, 4, 4, 3)))


def test_stage_ollama_manifest_and_export_with_mtp(tmp_path):
    model, config = _build_mini_model()
    weights = dict(tree_flatten(model.parameters()))
    blobs = tmp_path / "ollama" / "blobs"
    manifest_dir = (
        tmp_path
        / "ollama"
        / "manifests"
        / "registry.ollama.ai"
        / "library"
        / "inkling-mini-test"
    )
    blobs.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # Convert a couple of keys to official upstream names (model.llm.* + model.visual.* + draft.*)
    official = {}
    for k, v in weights.items():
        if k.startswith("vision_tower."):
            official["model.visual." + k[len("vision_tower.") :]] = v
        elif k == "language_model.lm_head.weight":
            official["model.llm.unembed.weight"] = v
        elif k == "language_model.model.embed_tokens.weight":
            official["model.llm.embed.weight"] = v
        elif k == "language_model.model.embed_norm.weight":
            official["model.llm.embed_norm.weight"] = v
        elif k == "language_model.model.norm.weight":
            official["model.llm.norm.weight"] = v
        elif k == "language_model.model.final_input.query":
            official["model.llm.attn_res.output_query"] = v
        else:
            official[k] = v
    official["draft.fuse_weight"] = mx.zeros((2, 2), dtype=mx.bfloat16)

    layers = []
    for idx, (k, v) in enumerate(official.items()):
        digest = f"sha256:tensor{idx:04d}"
        blob_path = blobs / digest.replace(":", "-")
        tmp_sf = Path(str(blob_path) + ".safetensors")
        mx.save_safetensors(str(tmp_sf), {k: v})
        tmp_sf.rename(blob_path)
        layers.append(
            {
                "mediaType": "application/vnd.ollama.image.tensor",
                "digest": digest,
                "size": blob_path.stat().st_size,
                "name": k,
            }
        )

    cfg_blob = blobs / "sha256-config"
    cfg_blob.write_text(json.dumps(config), encoding="utf-8")
    layers.append(
        {
            "mediaType": "application/vnd.ollama.image.json",
            "digest": "sha256:config",
            "name": "config.json",
        }
    )

    tc_blob = blobs / "sha256-tc"
    tc_blob.write_text(json.dumps({"bos_token": "<s>"}), encoding="utf-8")
    layers.append(
        {
            "mediaType": "application/vnd.ollama.image.json",
            "digest": "sha256:tc",
            "name": "tokenizer_config.json",
        }
    )

    tpl_src = tmp_path / "chat_template.jinja"
    tpl_src.write_text("{{ messages }}", encoding="utf-8")

    (manifest_dir / "latest").write_text(
        json.dumps({"schemaVersion": 2, "layers": layers}), encoding="utf-8"
    )

    staged = stage_ollama_inkling2_checkpoint(
        "inkling-mini-test:latest",
        tmp_path / "staged",
        ollama_root=tmp_path / "ollama",
        strip_vision=True,
        include_mtp=True,
        chat_template_from=tpl_src,
    )
    assert (staged / "chat_template.jinja").read_text(
        encoding="utf-8"
    ) == "{{ messages }}"
    assert (staged / "mtp.safetensors").is_file()
    mtp_loaded = mx.load(str(staged / "mtp.safetensors"))
    assert "fuse_weight" in mtp_loaded and "draft.fuse_weight" not in mtp_loaded

    idx_data = json.loads(
        (staged / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert not any(k.startswith("model.visual.") for k in idx_data["weight_map"])

    out = tmp_path / "exported"
    res = export_inkling2_mixed(
        staged, out, bits=6, group_size=64, strip_vision=True, include_mtp=True
    )
    assert (out / "mtp.safetensors").is_file()
    assert res.strip_vision is True
    reloaded = load_model(out)
    assert reloaded.vision_tower is None


def test_6bit_beats_4bit_logprob_parity_on_mini_model(tmp_path):
    model, config = _build_mini_model(seed=19)
    src = _write_checkpoint(tmp_path / "src", model, config)
    out4 = tmp_path / "out4"
    out6 = tmp_path / "out6"
    export_inkling2_mixed(
        src, out4, bits=4, group_size=64, sensitive_precision="bf16", strip_vision=True
    )
    export_inkling2_mixed(
        src, out6, bits=6, group_size=64, sensitive_precision="bf16", strip_vision=True
    )

    m4 = load_model(out4)
    m6 = load_model(out6)
    ids = mx.array([[1, 7, 13, 29, 44, 5, 19, 88, 3, 12]])
    # Unquantized SwitchLinear (mx.gather_mm) on CPU requires float32.
    model.set_dtype(mx.float32)
    ref_logits = np.array(model.language_model(ids).logits[0].astype(mx.float32))
    l4 = np.array(m4.language_model(ids).logits[0].astype(mx.float32))
    l6 = np.array(m6.language_model(ids).logits[0].astype(mx.float32))

    def log_softmax(x):
        m = x.max(axis=-1, keepdims=True)
        s = x - m
        return s - np.log(np.exp(s).sum(axis=-1, keepdims=True))

    lp_ref = log_softmax(ref_logits)
    lp4 = log_softmax(l4)
    lp6 = log_softmax(l6)
    mae4 = float(np.abs(lp_ref - lp4).mean())
    mae6 = float(np.abs(lp_ref - lp6).mean())
    kl4 = float((np.exp(lp_ref) * (lp_ref - lp4)).sum(axis=-1).mean())
    kl6 = float((np.exp(lp_ref) * (lp_ref - lp6)).sum(axis=-1).mean())

    assert mae6 < mae4, f"Expected 6-bit MAE ({mae6}) < 4-bit MAE ({mae4})"
    assert kl6 < kl4, f"Expected 6-bit KL ({kl6}) < 4-bit KL ({kl4})"
