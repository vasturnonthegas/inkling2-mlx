#!/usr/bin/env python3
"""Mixed-precision MLX exporter for Inkling 2 Mini.

Examples:
  # Stage zero-copy lossless reference from local Ollama manifest:
  .venv/bin/python scripts/export_inkling2_mixed.py \
      --from-ollama inkling-2-mini:latest --stage-only \
      --output /tmp/inkling2-ref-lossless --strip-vision --overwrite

  # Export 6-bit affine mixed-precision text-only checkpoint:
  .venv/bin/python scripts/export_inkling2_mixed.py \
      --from-ollama inkling-2-mini:latest \
      --output /tmp/inkling2-6bit-mixed \
      --bits 6 --group-size 64 --sensitive-precision bf16 --strip-vision --overwrite

  # Export 4-bit affine mixed-precision from HF repo or local snapshot:
  .venv/bin/python scripts/export_inkling2_mixed.py \
      --model mlx-community/Inkling-2-Mini-4bit \
      --output /tmp/inkling2-4bit-mixed \
      --bits 4 --group-size 64 --sensitive-precision bf16 --strip-vision --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_vlm.models.inkling2.mixed_export import (
    SUPPORTED_BASE_BITS,
    SUPPORTED_EXPERT_QUANTS,
    SUPPORTED_GROUP_SIZES,
    SUPPORTED_ROUTER_DTYPES,
    SUPPORTED_SENSITIVE_PRECISIONS,
    export_inkling2_mixed,
    stage_ollama_inkling2_checkpoint,
)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export a mixed-precision Inkling 2 Mini MLX checkpoint."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--model",
        "--hf-path",
        dest="model",
        type=str,
        help="Source HF repo ID or local MLX/HF checkpoint directory.",
    )
    src.add_argument(
        "--from-ollama",
        type=str,
        default=None,
        help="Source Ollama model tag (e.g. inkling-2-mini:latest) or manifest path.",
    )
    p.add_argument(
        "--output",
        "--mlx-path",
        dest="output",
        type=str,
        required=True,
        help="Destination directory for exported MLX checkpoint (or staged checkpoint with --stage-only).",
    )
    p.add_argument("--bits", type=int, choices=SUPPORTED_BASE_BITS, default=6)
    p.add_argument(
        "--group-size", type=int, choices=SUPPORTED_GROUP_SIZES, default=64
    )
    p.add_argument(
        "--sensitive-precision",
        choices=SUPPORTED_SENSITIVE_PRECISIONS,
        default="bf16",
        help="Precision for sconv.weight_proj, loop_gate controllers, and router (default: bf16).",
    )
    p.add_argument(
        "--router-dtype",
        choices=SUPPORTED_ROUTER_DTYPES,
        default="preserve",
        help="Float dtype handling for MoE router gate_weight (default: preserve).",
    )
    p.add_argument(
        "--expert-quant",
        choices=SUPPORTED_EXPERT_QUANTS,
        default="affine",
        help="Convert experts to affine quant (unlocks FAST_MOE_VISIT) or preserve source NVFP4/MXFP8.",
    )
    p.add_argument(
        "--strip-vision",
        "--text-only",
        dest="strip_vision",
        action="store_true",
        help="Strip vision_tower (~636 MB) and mark vision_config.skip_vision=true.",
    )
    p.add_argument(
        "--extra-sensitive",
        nargs="*",
        default=(),
        help="Optional extra module leaf names/suffixes to keep at sensitive precision (e.g. sink_proj).",
    )
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument(
        "--include-mtp",
        action="store_true",
        help="Include bundled DSpark mtp.safetensors when present in source/Ollama.",
    )
    p.add_argument(
        "--ollama-root",
        type=str,
        default=None,
        help="Override Ollama models directory (default: ~/.ollama/models).",
    )
    p.add_argument(
        "--chat-template-from",
        type=str,
        default=None,
        help="Optional path to chat_template.jinja or checkpoint containing it.",
    )
    p.add_argument(
        "--stage-dir",
        type=str,
        default=None,
        help="Optional persistent directory for Ollama symlink staging before export.",
    )
    p.add_argument(
        "--stage-only",
        action="store_true",
        help="With --from-ollama, only stage the zero-copy symlinked checkpoint to --output.",
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.stage_only:
        if not args.from_ollama:
            raise SystemExit("--stage-only requires --from-ollama")
        staged = stage_ollama_inkling2_checkpoint(
            args.from_ollama,
            args.output,
            ollama_root=args.ollama_root,
            strip_vision=args.strip_vision,
            include_mtp=args.include_mtp,
            chat_template_from=args.chat_template_from,
            overwrite=args.overwrite,
        )
        print(f"Staged zero-copy Ollama checkpoint -> {staged}")
        return 0

    tmp_ctx = None
    try:
        if args.from_ollama:
            if args.stage_dir:
                source_path = stage_ollama_inkling2_checkpoint(
                    args.from_ollama,
                    args.stage_dir,
                    ollama_root=args.ollama_root,
                    strip_vision=args.strip_vision,
                    include_mtp=args.include_mtp,
                    chat_template_from=args.chat_template_from,
                    overwrite=args.overwrite,
                )
            else:
                tmp_ctx = tempfile.TemporaryDirectory(prefix="inkling2_ollama_stage_")
                source_path = stage_ollama_inkling2_checkpoint(
                    args.from_ollama,
                    Path(tmp_ctx.name) / "staged",
                    ollama_root=args.ollama_root,
                    strip_vision=args.strip_vision,
                    include_mtp=args.include_mtp,
                    chat_template_from=args.chat_template_from,
                    overwrite=True,
                )
        else:
            source_path = args.model

        res = export_inkling2_mixed(
            source_path,
            args.output,
            bits=args.bits,
            group_size=args.group_size,
            sensitive_precision=args.sensitive_precision,
            router_dtype=args.router_dtype,
            expert_quant=args.expert_quant,
            strip_vision=args.strip_vision,
            adapter_path=args.adapter_path,
            extra_sensitive=args.extra_sensitive,
            include_mtp=args.include_mtp,
            overwrite=args.overwrite,
        )
        print(
            json.dumps(
                {
                    "output_path": str(res.output_path),
                    "bits": res.bits,
                    "group_size": res.group_size,
                    "sensitive_precision": res.sensitive_precision,
                    "expert_quant": res.expert_quant,
                    "strip_vision": res.strip_vision,
                    "bpw": round(res.bpw, 4),
                    "size_gb": round(res.total_bytes / 1e9, 3),
                    "size_gib": round(res.total_bytes / (1024**3), 3),
                    "protected_counts": res.protected_counts,
                    "quant_breakdown": res.quant_breakdown,
                },
                indent=2,
            )
        )
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
