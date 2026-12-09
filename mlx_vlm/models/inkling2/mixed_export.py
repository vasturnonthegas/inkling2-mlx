"""Mixed-precision MLX export and Ollama zero-copy staging for Inkling 2 Mini.

Supports:
1. Zero-copy symlink staging from a local Ollama manifest (`inkling-2-mini:latest`)
   containing the official BF16 + NVFP4/MXFP8 upstream tensors and bundled DSpark draft.
2. Layer-by-layer streaming conversion to 4-bit or 6-bit affine MLX checkpoints with
   Taj's LoRA-sensitive modules (`sconv.weight_proj`, `loop_gate` controllers, and
   MoE `router`) protected in BF16/FP32 or 8-bit, plus optional vision-tower stripping
   (`--strip-vision`) for faster, smaller text-only serving.
"""

from __future__ import annotations

import dataclasses
import glob
import json
import os
import shutil
import struct
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map_with_path, tree_unflatten

from ...quant_utils import compute_bits_per_weight, get_total_parameters
from ...quantization.nvfp4 import ScaledQuantizedLinear, ScaledQuantizedSwitchLinear
from ...utils import (
    get_model_path,
    load_config,
    load_model,
    save_config,
    save_weights,
    skip_multimodal_module,
)
from ..switch_layers import QuantizedSwitchLinear, SwitchLinear

SUPPORTED_BASE_BITS = (4, 6, 8)
SUPPORTED_GROUP_SIZES = (32, 64, 128)
SUPPORTED_SENSITIVE_PRECISIONS = ("bf16", "8bit")
SUPPORTED_ROUTER_DTYPES = ("preserve", "bf16", "fp32")
SUPPORTED_EXPERT_QUANTS = ("affine", "preserve")


@dataclasses.dataclass
class ExportResult:
    output_path: Path
    source_path: Path
    bits: int
    group_size: int
    sensitive_precision: str
    router_dtype: str
    expert_quant: str
    strip_vision: bool
    bpw: float
    total_bytes: int
    total_parameters: int
    quantized_modules: int
    protected_counts: Dict[str, int]
    quant_breakdown: Dict[str, int]


def _copy_writable_file(src: Union[str, Path], dst: Union[str, Path]) -> Path:
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if dst_p.exists() and src_p.samefile(dst_p):
        return dst_p
    dst_p.unlink(missing_ok=True)
    shutil.copyfile(src_p, dst_p)
    return dst_p


def _find_cached_chat_template() -> Optional[Path]:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub_dir.is_dir():
        return None
    candidates = sorted(
        hub_dir.glob("models--*Inkling*/snapshots/*/chat_template.jinja")
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _resolve_ollama_manifest(
    model_ref: str,
    ollama_root: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Path]:
    """Resolve an Ollama tag or manifest path to ``(manifest_path, blobs_dir)``."""
    root = (
        Path(ollama_root).expanduser()
        if ollama_root
        else Path.home() / ".ollama" / "models"
    )
    ref_path = Path(model_ref).expanduser()
    if ref_path.is_file():
        # Infer blobs directory by walking up from .../manifests/...
        for parent in ref_path.parents:
            if (parent / "blobs").is_dir():
                return ref_path, parent / "blobs"
        blobs_dir = root / "blobs"
        if not blobs_dir.is_dir():
            raise FileNotFoundError(
                f"Ollama blobs directory not found near {ref_path} or {root}"
            )
        return ref_path, blobs_dir

    repo, _, tag = model_ref.partition(":")
    tag = tag or "latest"
    parts = [p for p in repo.split("/") if p]
    if len(parts) == 1:
        manifest_path = (
            root / "manifests" / "registry.ollama.ai" / "library" / parts[0] / tag
        )
    elif len(parts) == 2:
        manifest_path = (
            root / "manifests" / "registry.ollama.ai" / parts[0] / parts[1] / tag
        )
    else:
        manifest_path = root / "manifests" / Path(*parts) / tag
    blobs_dir = root / "blobs"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Ollama manifest not found: {manifest_path}")
    if not blobs_dir.is_dir():
        raise FileNotFoundError(f"Ollama blobs directory not found: {blobs_dir}")
    return manifest_path, blobs_dir


def _read_safetensors_header(path: Path) -> Dict[str, dict]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return header


def stage_ollama_inkling2_checkpoint(
    model_ref: str,
    staging_dir: Union[str, Path],
    *,
    ollama_root: Optional[Union[str, Path]] = None,
    strip_vision: bool = False,
    include_mtp: bool = False,
    chat_template_from: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
) -> Path:
    """Create a zero-copy symlinked HF-style checkpoint directory from an Ollama manifest."""
    manifest_path, blobs_dir = _resolve_ollama_manifest(
        model_ref, ollama_root=ollama_root
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_dir = Path(staging_dir).expanduser()
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Staging directory already exists: {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weight_map: Dict[str, str] = {}
    total_size = 0
    draft_blobs: List[Tuple[Path, List[str]]] = []
    shard_idx = 0

    for layer in manifest.get("layers", []):
        media_type = layer.get("mediaType", "")
        digest = layer["digest"].replace(":", "-")
        blob_path = blobs_dir / digest
        if not blob_path.is_file():
            raise FileNotFoundError(f"Missing Ollama blob {blob_path}")

        if media_type == "application/vnd.ollama.image.json" and (
            name := layer.get("name")
        ):
            if name == "config.json" and strip_vision:
                cfg = json.loads(blob_path.read_text(encoding="utf-8"))
                cfg.setdefault("vision_config", {})["skip_vision"] = True
                (out_dir / "config.json").write_text(
                    json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
                )
            else:
                _copy_writable_file(blob_path, out_dir / name)
        elif media_type == "application/vnd.ollama.image.license":
            _copy_writable_file(blob_path, out_dir / "LICENSE")
        elif media_type == "application/vnd.ollama.image.tensor":
            header = _read_safetensors_header(blob_path)
            tensor_keys = [k for k in header if k != "__metadata__"]
            if not tensor_keys:
                continue
            if all(k.startswith("draft.") for k in tensor_keys):
                if include_mtp:
                    draft_blobs.append((blob_path, tensor_keys))
                continue
            target_keys = [
                k
                for k in tensor_keys
                if not k.startswith("draft.")
                and not (strip_vision and k.startswith("model.visual."))
            ]
            if not target_keys:
                continue
            shard_name = f"shard-{shard_idx:05d}.safetensors"
            shard_idx += 1
            os.symlink(blob_path.resolve(), out_dir / shard_name)
            for key in target_keys:
                weight_map[key] = shard_name
                start, end = header[key]["data_offsets"]
                total_size += max(0, int(end) - int(start))

    if not weight_map:
        raise ValueError(
            f"No target safetensors found in Ollama manifest {manifest_path}"
        )

    index_payload = {
        "metadata": {"total_size": total_size},
        "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Ensure a chat_template.jinja is available if Ollama stripped it from tokenizer_config.json.
    if not (out_dir / "chat_template.jinja").exists():
        tc_path = out_dir / "tokenizer_config.json"
        has_embedded_template = False
        if tc_path.is_file():
            try:
                has_embedded_template = bool(
                    json.loads(tc_path.read_text(encoding="utf-8")).get("chat_template")
                )
            except (json.JSONDecodeError, OSError):
                pass
        if not has_embedded_template:
            template_src = None
            if chat_template_from is not None:
                p = Path(chat_template_from).expanduser()
                template_src = p / "chat_template.jinja" if p.is_dir() else p
            else:
                template_src = _find_cached_chat_template()
            if template_src is not None and template_src.is_file():
                _copy_writable_file(template_src, out_dir / "chat_template.jinja")

    if include_mtp and draft_blobs:
        mtp_tensors: Dict[str, mx.array] = {}
        for blob_path, _ in draft_blobs:
            loaded = mx.load(str(blob_path), format="safetensors")
            for k, v in loaded.items():
                if k.startswith("draft."):
                    mtp_tensors[k[len("draft.") :]] = v
        if mtp_tensors:
            mx.save_safetensors(str(out_dir / "mtp.safetensors"), mtp_tensors)
            del mtp_tensors
            mx.clear_cache()

    return out_dir


def classify_inkling_module(
    path: str,
    extra_sensitive: Sequence[str] = (),
) -> Optional[str]:
    """Classify an Inkling 2 path into a sensitive protection category or None.

    Matches Taj's LoRA exclusion / protection targets:
    - ``sconv.weight_proj``: dynamic short-conv weight projection on global layers
    - ``loop_gate``: cross-pass loop controllers & message queries
    - ``router``: MoE top-k routing weights & correction bias (never ``gate_proj``!)
    """
    if (
        path.endswith("sconv.weight_proj")
        or ".k_sconv.weight_proj" in path
        or ".v_sconv.weight_proj" in path
    ):
        return "sconv.weight_proj"

    if any(
        token in path
        for token in (
            ".controllers.",
            "_message_gate",
            "loop_gate",
            "message_queries",
            "middle_cycle_cross_pass",
        )
    ):
        return "loop_gate"

    # Guard against matching self_attn.gate_proj or switch_mlp.gate_proj!
    leaf = path.rsplit(".", 1)[-1]
    if (
        leaf in ("gate_weight", "e_score_correction_bias", "router", "moe_gate")
        or path.endswith((".mlp.gate", ".mlp.gate.weight", ".mlp.gate.bias"))
        or ".mlp.gate." in path
        or ".router." in path
        or "moe_gate" in path
    ):
        return "router"

    if extra_sensitive:
        for pat in extra_sensitive:
            if pat and (leaf == pat or path.endswith("." + pat) or pat in path):
                return "extra_sensitive"

    return None


def is_sensitive_inkling_module(
    path: str,
    extra_sensitive: Sequence[str] = (),
) -> bool:
    return classify_inkling_module(path, extra_sensitive=extra_sensitive) is not None


def build_inkling_mixed_quant_predicate(
    *,
    bits: int = 6,
    group_size: int = 64,
    sensitive_precision: str = "bf16",
    expert_quant: str = "affine",
    extra_sensitive: Sequence[str] = (),
) -> Callable[[str, nn.Module], Union[bool, dict]]:
    """Build a module-level mixed-precision predicate for Inkling 2 Mini."""
    if bits not in SUPPORTED_BASE_BITS:
        raise ValueError(
            f"Unsupported bits={bits}; expected one of {SUPPORTED_BASE_BITS}"
        )
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"Unsupported group_size={group_size}; expected one of {SUPPORTED_GROUP_SIZES}"
        )
    if sensitive_precision not in SUPPORTED_SENSITIVE_PRECISIONS:
        raise ValueError(
            f"Unsupported sensitive_precision={sensitive_precision!r}; expected one of {SUPPORTED_SENSITIVE_PRECISIONS}"
        )
    if expert_quant not in SUPPORTED_EXPERT_QUANTS:
        raise ValueError(
            f"Unsupported expert_quant={expert_quant!r}; expected one of {SUPPORTED_EXPERT_QUANTS}"
        )

    sensitive_group_size = min(64, group_size)

    def predicate(path: str, module: nn.Module) -> Union[bool, dict]:
        if skip_multimodal_module(path):
            return False
        if not (hasattr(module, "to_quantized") or hasattr(module, "scales")):
            return False

        if (
            expert_quant == "preserve"
            and ".switch_mlp." in path
            and hasattr(module, "scales")
        ):
            return {
                "group_size": int(module.group_size),
                "bits": int(module.bits),
                "mode": getattr(module, "mode", "affine"),
            }

        input_dims = module.weight.shape[-1]
        if hasattr(module, "bits"):
            input_dims = input_dims * 32 // int(module.bits)

        category = classify_inkling_module(path, extra_sensitive=extra_sensitive)
        if category is not None:
            if sensitive_precision == "bf16":
                return False
            # 8-bit affine for quantizable sensitive modules if input_dims permits.
            if input_dims % sensitive_group_size == 0:
                return {"group_size": sensitive_group_size, "bits": 8, "mode": "affine"}
            return False

        if input_dims % group_size != 0:
            return False
        return {"group_size": group_size, "bits": bits, "mode": "affine"}

    return predicate


def _dequantize_single_module(
    module: nn.Module, dtype: mx.Dtype = mx.bfloat16
) -> nn.Module:
    """Dequantize a single Linear / SwitchLinear / Embedding module into float."""
    bias = "bias" in module
    if isinstance(module, (QuantizedSwitchLinear, ScaledQuantizedSwitchLinear)):
        cls = SwitchLinear
        kwargs = {"bias": bias}
    elif isinstance(module, (nn.QuantizedLinear, ScaledQuantizedLinear)):
        cls = nn.Linear
        kwargs = {"bias": bias}
    elif isinstance(module, nn.QuantizedEmbedding):
        cls = nn.Embedding
        kwargs = {}
    else:
        return module

    weight = mx.dequantize(
        module.weight,
        module.scales,
        module.get("biases"),
        module.group_size,
        module.bits,
        getattr(module, "mode", "affine"),
    )
    if isinstance(module, ScaledQuantizedLinear):
        scale = module.global_scale.astype(mx.float32)
        weight = module.apply_scale(
            weight.astype(mx.float32),
            scale.reshape(scale.shape + (1,) * (weight.ndim - scale.ndim)),
        )
        if "pre_quant_scale" in module:
            weight = weight * mx.expand_dims(
                module.pre_quant_scale.astype(mx.float32), axis=-2
            )
    weight = weight.astype(dtype)
    args = weight.shape[::-1]
    restored = cls(*args, **kwargs)
    if bias:
        restored.bias = module.bias.astype(dtype)
    restored.weight = weight
    return restored


def _repack_module(
    module: nn.Module,
    target_spec: Union[bool, dict],
    *,
    base_spec: dict,
    float_dtype: mx.Dtype = mx.bfloat16,
) -> Optional[nn.Module]:
    """Convert one module to ``target_spec`` (False = BF16 float, dict = quantized).

    Returns a replacement module or ``None`` if no module replacement is needed.
    """
    is_quantized = hasattr(module, "scales") and hasattr(module, "bits")
    is_scaled = isinstance(module, (ScaledQuantizedLinear, ScaledQuantizedSwitchLinear))

    if target_spec is False:
        if not is_quantized:
            return None
        return _dequantize_single_module(module, dtype=float_dtype)

    spec = dict(base_spec) if target_spec is True else dict(target_spec)
    gs = int(spec["group_size"])
    b = int(spec["bits"])
    mode = str(spec.get("mode", "affine"))

    if (
        is_quantized
        and not is_scaled
        and int(module.group_size) == gs
        and int(module.bits) == b
        and getattr(module, "mode", "affine") == mode
    ):
        return None

    float_mod = (
        _dequantize_single_module(module, dtype=float_dtype) if is_quantized else module
    )
    if not hasattr(float_mod, "to_quantized"):
        return float_mod if is_quantized else None
    if is_quantized or not mx.issubdtype(float_mod.weight.dtype, mx.floating):
        pass
    elif float_mod.weight.dtype != float_dtype:
        float_mod.weight = float_mod.weight.astype(float_dtype)
    if "bias" in float_mod and mx.issubdtype(float_mod.bias.dtype, mx.floating):
        if float_mod.bias.dtype != float_dtype:
            float_mod.bias = float_mod.bias.astype(float_dtype)
    return float_mod.to_quantized(group_size=gs, bits=b, mode=mode)


def _cast_submodule_floats(
    submodule: nn.Module,
    prefix: str,
    model_cls,
    *,
    router_dtype: str,
    float_dtype: mx.Dtype = mx.bfloat16,
) -> None:
    """Cast non-quantized float parameters inside ``submodule`` in place."""
    quantized_prefixes = {
        f"{prefix}.{name}" if prefix else name
        for name, mod in submodule.named_modules()
        if hasattr(mod, "scales") and hasattr(mod, "bits")
    }
    cast_predicate = getattr(model_cls, "cast_predicate", lambda _: True)

    def _cast_leaf(rel_path: str, value):
        if not isinstance(value, mx.array) or not mx.issubdtype(
            value.dtype, mx.floating
        ):
            return value
        full_path = f"{prefix}.{rel_path}" if prefix else rel_path
        # Never cast weights/scales belonging to a Quantized module.
        mod_path = full_path.rsplit(".", 1)[0]
        if mod_path in quantized_prefixes:
            return value
        category = classify_inkling_module(full_path)
        if category == "router":
            if full_path.endswith("e_score_correction_bias"):
                return value.astype(mx.float32) if value.dtype != mx.float32 else value
            if router_dtype == "bf16":
                return value.astype(mx.bfloat16)
            if router_dtype == "fp32":
                return value.astype(mx.float32)
            return value
        if category == "loop_gate":
            # Preserve upstream FP32 on forget_weight/gain_weight/message_queries and BF16 on down_weight.
            return value
        if cast_predicate(full_path):
            return value.astype(float_dtype)
        return value

    submodule.update(tree_map_with_path(_cast_leaf, submodule.parameters()))


def _process_submodule(
    submodule: nn.Module,
    prefix: str,
    model_cls,
    predicate: Callable[[str, nn.Module], Union[bool, dict]],
    *,
    base_spec: dict,
    router_dtype: str,
    float_dtype: mx.Dtype = mx.bfloat16,
    skip_children: Iterable[str] = (),
) -> None:
    """Stream-convert one submodule (e.g., a single decoder layer) and free temps."""
    skip_set = set(skip_children)
    replacements = []
    for rel_name, mod in submodule.named_modules():
        if not rel_name:
            continue
        top = rel_name.split(".", 1)[0]
        if top in skip_set:
            continue
        if not (hasattr(mod, "to_quantized") or hasattr(mod, "scales")):
            continue
        full_path = f"{prefix}.{rel_name}" if prefix else rel_name
        target_spec = predicate(full_path, mod)
        replaced = _repack_module(
            mod, target_spec, base_spec=base_spec, float_dtype=float_dtype
        )
        if replaced is not None:
            replacements.append((rel_name, replaced))

    if replacements:
        submodule.update_modules(tree_unflatten(replacements))

    if skip_set:
        # Cast only direct / non-skipped child parameters without forcing skipped layers.
        for child_name, child in list(submodule.items()):
            if child_name in skip_set:
                continue
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Module):
                _cast_submodule_floats(
                    child,
                    child_prefix,
                    model_cls,
                    router_dtype=router_dtype,
                    float_dtype=float_dtype,
                )
            elif isinstance(child, list):
                for idx, item in enumerate(child):
                    if isinstance(item, nn.Module):
                        _cast_submodule_floats(
                            item,
                            f"{child_prefix}.{idx}",
                            model_cls,
                            router_dtype=router_dtype,
                            float_dtype=float_dtype,
                        )
            elif isinstance(child, mx.array) and mx.issubdtype(
                child.dtype, mx.floating
            ):
                if getattr(model_cls, "cast_predicate", lambda _: True)(child_prefix):
                    category = classify_inkling_module(child_prefix)
                    if category != "loop_gate" and category != "router":
                        submodule[child_name] = child.astype(float_dtype)
    else:
        _cast_submodule_floats(
            submodule,
            prefix,
            model_cls,
            router_dtype=router_dtype,
            float_dtype=float_dtype,
        )

    if skip_set:
        for child_name, child in submodule.items():
            if child_name not in skip_set:
                if isinstance(child, nn.Module):
                    mx.eval(child.parameters())
                elif isinstance(child, (mx.array, list, dict, tuple)):
                    mx.eval(child)
    else:
        mx.eval(submodule.parameters())
    mx.clear_cache()


def _fuse_adapters_if_present(model: nn.Module) -> None:
    from ...trainer.peft import (
        DoRAEmbedding,
        DoRALinear,
        LoRAEmbedding,
        LoRALinear,
        LoRASwitchLinear,
    )

    adapters = (
        LoRALinear,
        DoRALinear,
        LoRAEmbedding,
        DoRAEmbedding,
        LoRASwitchLinear,
    )
    replacements = [
        (name, layer.fuse(dequantize=True))
        for name, layer in model.named_modules()
        if isinstance(layer, adapters)
    ]
    if replacements:
        model.update_modules(tree_unflatten(replacements))
        mx.eval(model.parameters())
        mx.clear_cache()


def export_inkling2_mixed(
    model_path_or_repo: Union[str, Path],
    output_path: Union[str, Path],
    *,
    bits: int = 6,
    group_size: int = 64,
    sensitive_precision: str = "bf16",
    router_dtype: str = "preserve",
    expert_quant: str = "affine",
    strip_vision: bool = False,
    adapter_path: Optional[Union[str, Path]] = None,
    extra_sensitive: Sequence[str] = (),
    include_mtp: bool = False,
    overwrite: bool = False,
) -> ExportResult:
    """Export an Inkling 2 Mini checkpoint with mixed-precision protection."""
    if router_dtype not in SUPPORTED_ROUTER_DTYPES:
        raise ValueError(
            f"Unsupported router_dtype={router_dtype!r}; expected one of {SUPPORTED_ROUTER_DTYPES}"
        )

    source = get_model_path(str(model_path_or_repo))
    dest = Path(output_path).expanduser()
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {dest}")
        shutil.rmtree(dest)

    config = load_config(source)
    model = load_model(source, lazy=True)

    if adapter_path is not None:
        from ...trainer.peft.utils import apply_lora_layers

        model = apply_lora_layers(model, adapter_path)
        _fuse_adapters_if_present(model)

    if strip_vision:
        model.vision_tower = None
        config.setdefault("vision_config", {})["skip_vision"] = True
    else:
        config.setdefault("vision_config", {}).pop("skip_vision", None)

    predicate = build_inkling_mixed_quant_predicate(
        bits=bits,
        group_size=group_size,
        sensitive_precision=sensitive_precision,
        expert_quant=expert_quant,
        extra_sensitive=extra_sensitive,
    )
    base_spec = {"group_size": group_size, "bits": bits, "mode": "affine"}
    model_cls = type(model)

    # Stream one decoder layer at a time so temporary BF16 dequantizations never stack.
    lm_inner = model.language_model.model
    layers = lm_inner.layers
    for idx, layer in enumerate(layers):
        _process_submodule(
            layer,
            f"language_model.model.layers.{idx}",
            model_cls,
            predicate,
            base_spec=base_spec,
            router_dtype=router_dtype,
        )

    # Convert remaining text model modules (embed_tokens, norms, message_queries, final_input)
    _process_submodule(
        lm_inner,
        "language_model.model",
        model_cls,
        predicate,
        base_spec=base_spec,
        router_dtype=router_dtype,
        skip_children=("layers",),
    )

    # Convert lm_head
    _process_submodule(
        model.language_model,
        "language_model",
        model_cls,
        predicate,
        base_spec=base_spec,
        router_dtype=router_dtype,
        skip_children=("model",),
    )

    # Convert / cast vision tower if retained
    if model.vision_tower is not None:
        _process_submodule(
            model.vision_tower,
            "vision_tower",
            model_cls,
            predicate,
            base_spec=base_spec,
            router_dtype=router_dtype,
        )

    # Audit final model structure before save_weights(donate_weights=True) clears arrays.
    quant_breakdown: Dict[str, int] = {}
    protected_counts: Dict[str, int] = {
        "sconv.weight_proj": 0,
        "loop_gate": 0,
        "router": 0,
    }
    protected_tensors: Dict[str, int] = {
        "sconv.weight_proj": 0,
        "loop_gate": 0,
        "router": 0,
    }
    protected_bytes: Dict[str, int] = {
        "sconv.weight_proj": 0,
        "loop_gate": 0,
        "router": 0,
    }
    quantized_overrides: Dict[str, Union[bool, dict]] = {}
    quantized_modules = 0

    for name, mod in model.named_modules():
        if not name:
            continue
        cat = classify_inkling_module(name, extra_sensitive=extra_sensitive)
        if (
            hasattr(mod, "scales")
            and hasattr(mod, "bits")
            and hasattr(mod, "group_size")
        ):
            quantized_modules += 1
            spec = {
                "group_size": int(mod.group_size),
                "bits": int(mod.bits),
                "mode": getattr(mod, "mode", "affine"),
            }
            tag = f"{spec['mode']}_{spec['bits']}b_g{spec['group_size']}"
            quant_breakdown[tag] = quant_breakdown.get(tag, 0) + 1
            if spec != base_spec:
                quantized_overrides[name] = spec
            if cat in protected_counts:
                protected_counts[cat] += 1
        elif isinstance(mod, (nn.Linear, SwitchLinear, nn.Embedding)) or cat in (
            "router",
            "loop_gate",
        ):
            if cat is not None:
                protected_counts[cat] = protected_counts.get(cat, 0) + 1
            if hasattr(mod, "to_quantized") and not skip_multimodal_module(name):
                quantized_overrides[name] = False
                quant_breakdown["bf16_linear"] = (
                    quant_breakdown.get("bf16_linear", 0) + 1
                )

    flat_params = tree_flatten(model.parameters())
    for p_name, arr in flat_params:
        if not isinstance(arr, mx.array):
            continue
        cat = classify_inkling_module(p_name, extra_sensitive=extra_sensitive)
        if cat is not None:
            protected_tensors[cat] = protected_tensors.get(cat, 0) + 1
            protected_bytes[cat] = protected_bytes.get(cat, 0) + int(arr.nbytes)
    # Use tensor/parameter counts when the category has raw array leaves (e.g., router gate_weight)
    for cat_key in ("sconv.weight_proj", "loop_gate", "router"):
        if protected_counts[cat_key] == 0 and protected_tensors[cat_key] > 0:
            protected_counts[cat_key] = protected_tensors[cat_key]

    total_bytes = sum(v.nbytes for _, v in flat_params if isinstance(v, mx.array))
    total_params = int(get_total_parameters(model))
    bpw = float(compute_bits_per_weight(model))

    config.pop("quantization", None)
    config.pop("quantization_config", None)
    config.pop("lora", None)
    config["quantization"] = {**base_spec, **quantized_overrides}
    config["quantization_config"] = config["quantization"]
    config["inkling_mixed_export"] = {
        "base_bits": bits,
        "group_size": group_size,
        "sensitive_precision": sensitive_precision,
        "router_dtype": router_dtype,
        "expert_quant": expert_quant,
        "strip_vision": strip_vision,
        "extra_sensitive": list(extra_sensitive),
        "bpw": round(bpw, 4),
        "total_bytes": total_bytes,
        "total_parameters": total_params,
        "protected_counts": protected_counts,
        "protected_tensors": protected_tensors,
        "protected_bytes": protected_bytes,
        "quant_breakdown": quant_breakdown,
    }
    config["dtype"] = "bfloat16"
    if isinstance(config.get("text_config"), dict):
        config["text_config"]["torch_dtype"] = "bfloat16"

    save_weights(dest, model, donate_weights=True)
    mx.clear_cache()

    skip_sidecars = {
        "config.json",
        "model.safetensors.index.json",
        "hf_quant_config.json",
        "adapter_config.json",
    }
    if not include_mtp:
        skip_sidecars.add("mtp.safetensors")

    for pattern in ("*.json", "*.py", "*.txt", "*.jinja", "*.model", "*.tiktoken"):
        for asset in glob.glob(str(source / pattern)):
            asset_p = Path(asset)
            if asset_p.name not in skip_sidecars:
                _copy_writable_file(asset_p, dest / asset_p.name)

    if include_mtp and (source / "mtp.safetensors").is_file():
        _copy_writable_file(source / "mtp.safetensors", dest / "mtp.safetensors")

    if not (dest / "chat_template.jinja").exists():
        tc_path = dest / "tokenizer_config.json"
        has_tpl = False
        if tc_path.is_file():
            try:
                has_tpl = bool(
                    json.loads(tc_path.read_text(encoding="utf-8")).get("chat_template")
                )
            except (json.JSONDecodeError, OSError):
                pass
        if not has_tpl:
            tpl = _find_cached_chat_template()
            if tpl is not None:
                _copy_writable_file(tpl, dest / "chat_template.jinja")

    save_config(config, config_path=dest / "config.json")

    return ExportResult(
        output_path=dest,
        source_path=source,
        bits=bits,
        group_size=group_size,
        sensitive_precision=sensitive_precision,
        router_dtype=router_dtype,
        expert_quant=expert_quant,
        strip_vision=strip_vision,
        bpw=bpw,
        total_bytes=total_bytes,
        total_parameters=total_params,
        quantized_modules=quantized_modules,
        protected_counts=protected_counts,
        quant_breakdown=quant_breakdown,
    )
