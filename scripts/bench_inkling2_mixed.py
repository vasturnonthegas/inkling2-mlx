#!/usr/bin/env python3
"""Reproducible Apple Silicon M5 Max parity & speed suite for Inkling 2 Mini.

Compares 4-bit vs 6-bit mixed-precision MLX checkpoints against the lossless
reference on:
  - Checkpoint footprint, BPW, active/peak Metal memory, and sensitive-module audit
  - Exact full-vocab teacher-forced parity (logprob error, KL, Top-1/Top-5, PPL)
  - Solo decode tok/s, TTFT (ms), and prefill tok/s across 4 context workloads
  - 4 deterministic verifiable quality tasks (math, executable Python, JSON, logic)

Each model runs in its own isolated subprocess acquiring /tmp/m5_gpu_bench.lock
for the duration of that single model run and releasing it immediately on exit.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_vlm.models.inkling2 import language as inkling_lang
from mlx_vlm.models.inkling2.mixed_export import classify_inkling_module
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.quant_utils import compute_bits_per_weight, get_total_parameters
from mlx_vlm.utils import load

GPU_LOCK_DIR = Path(os.environ.get("M5_GPU_BENCH_LOCK", "/tmp/m5_gpu_bench.lock"))

# 8 diverse multi-domain passages (~550-650 tokens total) for teacher-forced parity.
PARITY_PASSAGES = [
    (
        "python_algo",
        "from __future__ import annotations\n"
        "from collections import deque\n\n"
        "def topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
        "    indegree = [0] * num_nodes\n"
        "    adj: list[list[int]] = [[] for _ in range(num_nodes)]\n"
        "    for src, dst in edges:\n"
        "        adj[src].append(dst)\n"
        "        indegree[dst] += 1\n"
        "    queue = deque(i for i, deg in enumerate(indegree) if deg == 0)\n"
        "    order: list[int] = []\n"
        "    while queue:\n"
        "        node = queue.popleft()\n"
        "        order.append(node)\n"
        "        for nxt in adj[node]:\n"
        "            indegree[nxt] -= 1\n"
        "            if indegree[nxt] == 0:\n"
        "                queue.append(nxt)\n"
        "    if len(order) != num_nodes:\n"
        "        raise ValueError('Graph contains a cycle')\n"
        "    return order\n",
    ),
    (
        "rust_ring",
        "use std::sync::atomic::{AtomicUsize, Ordering};\n\n"
        "pub struct SpscRing<T, const N: usize> {\n"
        "    buf: [Option<T>; N],\n"
        "    head: AtomicUsize,\n"
        "    tail: AtomicUsize,\n"
        "}\n\n"
        "// Acquire-Release pairs ensure initialized element writes happen-before\n"
        "// the consumer observes the incremented tail index on Apple Silicon.\n",
    ),
    (
        "tool_json",
        "<|start_header_id|>assistant<|end_header_id|>\n"
        '{"tool": "replace_in_file", "arguments": {"path": "mlx_vlm/models/inkling2/mixed_export.py", '
        '"target": "bits=4", "replacement": "bits=6", "verify_tests": true}}\n',
    ),
    (
        "math_proof",
        "Let X_1, ..., X_n be i.i.d. random variables with mean mu and finite variance sigma^2. "
        "By Chebyshev's inequality, for any epsilon > 0, P(|bar{X}_n - mu| >= epsilon) <= "
        "sigma^2 / (n * epsilon^2). When projecting top-k orthogonal expert outputs onto a "
        "subspace without L1 renormalization (alpha = 0), the expected L2 residual norm is minimized.\n",
    ),
    (
        "sql_query",
        "WITH ranked_runs AS (\n"
        "  SELECT model_id, quant_bits, AVG(decode_tps) AS median_tps,\n"
        "         ROW_NUMBER() OVER (PARTITION BY model_id ORDER BY kl_mean ASC) AS rn\n"
        "  FROM m5_benchmarks\n"
        "  WHERE peak_mem_gib <= 37.44 AND quality_passed = 4\n"
        "  GROUP BY model_id, quant_bits\n"
        ")\n"
        "SELECT model_id, quant_bits, median_tps FROM ranked_runs WHERE rn = 1;\n",
    ),
    (
        "metal_roofline",
        "On Apple M5 Max with 40 GPU cores and 506.5 GB/s sustained unified memory bandwidth, "
        "a 26B looped MoE with 3.4B active parameters reads roughly 1.7 GB per token at 4-bit "
        "and 2.55 GB at 6-bit. Because 48 sequential layer visits execute ~530 Metal kernel "
        "dispatches per token (~11.5 ms launch overhead), solo decode remains launch-bound.\n",
    ),
    (
        "debug_trace",
        "Traceback (most recent call last):\n"
        '  File "mlx_vlm/utils.py", line 804, in load_model_weights\n'
        "    model.load_weights(list(weights.items()), strict=strict)\n"
        "ValueError: Received parameters not in model: vision_tower.layers.0.self_attn.q_proj.weight\n"
        "Root cause: skip_vision=True disabled vision_tower instantiation without filtering keys.\n",
    ),
    (
        "logic_deduct",
        "Given four servers A, B, C, and D sharing a single 48 GiB unified memory budget: "
        "exactly one server may remain resident at any moment. Before starting Qwen4 on port 18080, "
        "the launcher must terminate Inkling on port 8080 and unload all Ollama models on 11434.\n",
    ),
]

QUALITY_TASKS = [
    {
        "id": "math_arith",
        "prompt": "Compute 37 * 48 + 129 - 85. Reply with ONLY the final integer.",
        "max_tokens": 256,
    },
    {
        "id": "code_python",
        "prompt": (
            "Write a Python function named `merge_intervals(intervals)` that merges "
            "overlapping closed `[start, end]` integer intervals and returns a sorted "
            "list of merged `[start, end]` lists. Reply with ONLY Python code."
        ),
        "max_tokens": 512,
    },
    {
        "id": "json_extract",
        "prompt": (
            "Extract the fields `host` (string), `port` (integer), and `tls` (boolean) "
            "from: 'Endpoint api.internal listens on port 8443 with TLS enabled.' "
            "Reply with ONLY a valid JSON object and nothing else."
        ),
        "max_tokens": 256,
    },
    {
        "id": "logic_deduction",
        "prompt": (
            "Alice is taller than Bob. Charlie is shorter than Bob. "
            "Dana is taller than Alice. Who is the second tallest? "
            "Reply with ONLY the single name."
        ),
        "max_tokens": 256,
    },
]


@contextlib.contextmanager
def acquire_gpu_lock(enabled: bool):
    if not enabled:
        yield
        return
    acquired = False
    while not acquired:
        try:
            GPU_LOCK_DIR.mkdir(parents=False, exist_ok=False)
            acquired = True
        except FileExistsError:
            time.sleep(3.0)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            GPU_LOCK_DIR.rmdir()


def _format_chat_prompt(processor, config, text: str) -> str:
    try:
        return apply_chat_template(
            processor,
            config,
            text,
            reasoning_effort="none",
        )
    except Exception:
        tokenizer = getattr(processor, "tokenizer", processor)
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return f"User: {text}\nAssistant:"


def _encode_text(processor, text: str) -> List[int]:
    tokenizer = getattr(processor, "tokenizer", processor)
    return list(tokenizer.encode(text, add_special_tokens=False))


def _decode_tokens(processor, token_ids: List[int]) -> str:
    tokenizer = getattr(processor, "tokenizer", processor)
    raw = tokenizer.decode(token_ids, skip_special_tokens=False)
    if "<|content_text|>" in raw:
        from mlx_vlm.server.inkling_channels import InklingChannelRewriter

        rewritten = InklingChannelRewriter(keep_tool_calls=False).feed(raw, final=True)
        rewritten = re.sub(r"<think>.*?</think>", "", rewritten, flags=re.DOTALL)
        return rewritten.strip()
    return tokenizer.decode(token_ids, skip_special_tokens=True).strip()


def _safetensors_disk_bytes(model_dir: Path) -> int:
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        shards = sorted(set((data.get("weight_map") or {}).values()))
        total = 0
        for shard in shards:
            p = model_dir / shard
            if p.exists():
                total += p.stat().st_size
        if total > 0:
            return total
    return sum(
        p.stat().st_size
        for p in model_dir.glob("*.safetensors")
        if p.name != "mtp.safetensors"
    )


def _audit_model(model) -> Dict[str, Any]:
    sconv_types: Dict[str, int] = {}
    router_dtypes: Dict[str, int] = {}
    loop_dtypes: Dict[str, int] = {}
    expert_formats: Dict[str, int] = {}
    moe_visit_ready = 0
    layers = model.language_model.model.layers

    for layer in layers:
        sm = layer.mlp.switch_mlp
        is_visit_ready = True
        for pname in ("gate_proj", "up_proj", "down_proj"):
            proj = sm[pname]
            cls_name = type(proj).__name__
            if hasattr(proj, "bits"):
                tag = f"{cls_name}({getattr(proj, 'mode', 'affine')}_{proj.bits}b_g{proj.group_size})"
            else:
                tag = f"{cls_name}({proj.weight.dtype})"
            expert_formats[tag] = expert_formats.get(tag, 0) + 1
            if type(proj) is not QuantizedSwitchLinear or any(
                k not in inkling_lang._MOE_VISIT_KEYS for k in proj
            ):
                is_visit_ready = False
        if is_visit_ready:
            moe_visit_ready += 1

        attn = layer.self_attn
        for conv_name in ("k_sconv", "v_sconv"):
            conv = attn.get(conv_name)
            if conv is not None and hasattr(conv, "weight_proj"):
                wp = conv.weight_proj
                if hasattr(wp, "bits"):
                    tag = f"{type(wp).__name__}({getattr(wp, 'mode', 'affine')}_{wp.bits}b)"
                else:
                    tag = f"{type(wp).__name__}({wp.weight.dtype})"
                sconv_types[tag] = sconv_types.get(tag, 0) + 1

    for name, arr in tree_flatten(model.parameters()):
        if not isinstance(arr, mx.array):
            continue
        cat = classify_inkling_module(name)
        if cat == "router":
            dt = str(arr.dtype)
            router_dtypes[dt] = router_dtypes.get(dt, 0) + 1
        elif cat == "loop_gate":
            dt = str(arr.dtype)
            loop_dtypes[dt] = loop_dtypes.get(dt, 0) + 1

    return {
        "vision_tower_present": model.vision_tower is not None,
        "num_layers": len(layers),
        "fast_moe_visit_layers": moe_visit_ready,
        "sconv_weight_proj": sconv_types,
        "router_dtypes": router_dtypes,
        "loop_gate_dtypes": loop_dtypes,
        "expert_formats": expert_formats,
    }


def _run_prefill_and_decode(
    lm,
    prompt_ids: List[int],
    decode_steps: int,
    prefill_step: int = 512,
) -> Tuple[float, float, float, List[int]]:
    """Run chunked prefill + greedy decode and return (ttft_ms, prefill_tps, decode_tps, out_ids)."""
    cache = lm.make_cache()
    arr = mx.array([prompt_ids], dtype=mx.int32)
    prompt_len = len(prompt_ids)

    mx.synchronize()
    t_start = time.perf_counter()
    logits = None
    for pos in range(0, prompt_len, prefill_step):
        chunk = arr[:, pos : min(prompt_len, pos + prefill_step)]
        logits = lm(chunk, cache=cache).logits
        mx.eval(logits)
    tok = mx.argmax(logits[:, -1], axis=-1)[:, None]
    mx.eval(tok)
    mx.synchronize()
    t_first = time.perf_counter()

    tok_refs = [tok]
    if decode_steps > 1:
        for _ in range(decode_steps - 1):
            out = lm(tok, cache=cache).logits
            tok = mx.argmax(out[:, -1], axis=-1)[:, None]
            mx.async_eval(tok)
            tok_refs.append(tok)
        mx.eval(tok)
        mx.synchronize()
    t_end = time.perf_counter()
    generated = [int(t[0, 0].item()) for t in tok_refs]

    del cache
    mx.clear_cache()

    ttft_s = t_first - t_start
    decode_s = max(1e-9, t_end - t_first)
    prefill_tps = prompt_len / max(1e-9, ttft_s)
    decode_tps = (decode_steps - 1) / decode_s if decode_steps > 1 else 0.0
    return ttft_s * 1000.0, prefill_tps, decode_tps, generated


def _grade_quality(task_id: str, text: str) -> Tuple[bool, str]:
    clean = text.strip()
    if task_id == "math_arith":
        nums = re.findall(r"-?\d+", clean.replace(",", ""))
        ok = bool(nums) and nums[-1] == "1820"
        return ok, f"got={clean[:80]!r}"

    if task_id == "code_python":
        code = clean
        m = re.search(r"```(?:python)?\s*(.*?)```", clean, flags=re.DOTALL)
        if m:
            code = m.group(1)
        ns: Dict[str, Any] = {}
        try:
            exec(code, ns)  # noqa: S102
            fn = ns["merge_intervals"]
            assert fn([]) == []
            assert fn([[5, 7]]) == [[5, 7]]
            assert fn([[1, 3], [2, 6], [8, 10], [15, 18]]) == [
                [1, 6],
                [8, 10],
                [15, 18],
            ]
            assert fn([[1, 4], [2, 3]]) == [[1, 4]]
            assert fn([[6, 8], [1, 9], [2, 4], [4, 7]]) == [[1, 9]]
            return True, "5/5 assertions passed"
        except Exception as exc:
            return False, f"exec/assert failed: {exc}"

    if task_id == "json_extract":
        raw = clean
        m = re.search(r"\{.*\}", clean, flags=re.DOTALL)
        if m:
            raw = m.group(0)
        try:
            obj = json.loads(raw)
            ok = (
                obj.get("host") == "api.internal"
                and obj.get("port") == 8443
                and obj.get("tls") is True
                and type(obj.get("port")) is int
                and type(obj.get("tls")) is bool
            )
            return ok, f"parsed={obj!r}"
        except Exception as exc:
            return False, f"json error: {exc}"

    if task_id == "logic_deduction":
        words = re.findall(r"[A-Za-z]+", clean)
        ok = bool(words) and words[-1].lower() == "alice"
        return ok, f"got={clean[:80]!r}"

    return False, "unknown task"


def _run_greedy_chat(
    lm, processor, config, user_prompt: str, max_tokens: int
) -> Tuple[str, List[int]]:
    formatted = _format_chat_prompt(processor, config, user_prompt)
    prompt_ids = _encode_text(processor, formatted)
    cache = lm.make_cache()
    arr = mx.array([prompt_ids], dtype=mx.int32)
    logits = None
    for pos in range(0, len(prompt_ids), 512):
        logits = lm(arr[:, pos : min(len(prompt_ids), pos + 512)], cache=cache).logits
        mx.eval(logits)
    tok = mx.argmax(logits[:, -1], axis=-1)[:, None]
    mx.eval(tok)

    eos = getattr(config, "eos_token_id", 200006)
    eos_set = set(eos if isinstance(eos, list) else [eos])
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_set.add(tokenizer.eos_token_id)

    out_ids: List[int] = []
    for _ in range(max_tokens):
        tid = int(tok[0, 0].item())
        if tid in eos_set:
            break
        out_ids.append(tid)
        logits = lm(tok, cache=cache).logits
        tok = mx.argmax(logits[:, -1], axis=-1)[:, None]
        mx.eval(tok)
    del cache
    mx.clear_cache()
    return _decode_tokens(processor, out_ids), out_ids


def _unload_resident_ollama() -> None:
    """Best-effort unload of any resident Ollama models so 48 GiB RAM does not contend."""
    import importlib.machinery
    import importlib.util

    sf_path = REPO_ROOT / "scripts" / "serve-fast"
    if not sf_path.is_file():
        return
    try:
        loader = importlib.machinery.SourceFileLoader("serve_fast_helper", str(sf_path))
        spec = importlib.util.spec_from_loader("serve_fast_helper", loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        mod.unload_ollama_models()
    except Exception:
        pass


def run_single_model(
    model_path: str,
    label: str,
    out_dir: Path,
    *,
    warmup: int = 2,
    iters: int = 3,
    decode_tokens: int = 128,
    use_gpu_lock: bool = False,
    skip_parity: bool = False,
    skip_quality: bool = False,
    unload_ollama: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with acquire_gpu_lock(use_gpu_lock):
        if unload_ollama:
            _unload_resident_ollama()
        mx.set_default_device(mx.gpu)
        wired_bytes = 0
        try:
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()

            t0 = time.perf_counter()
            model, processor = load(model_path)
            mx.eval(model.parameters())
            mx.synchronize()
            mx.clear_cache()
            load_s = time.perf_counter() - t0

            active_bytes = (
                int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
            )
            active_mem_gib = active_bytes / (1024**3)
            if active_bytes > 0 and hasattr(mx, "set_wired_limit"):
                info = mx.device_info() if hasattr(mx, "device_info") else {}
                rec_ws = int(info.get("max_recommended_working_set_size", 0) or 0)
                cap = (
                    min(active_bytes, int(rec_ws * 0.85))
                    if rec_ws > 0
                    else active_bytes
                )
                if cap > 0:
                    try:
                        mx.set_wired_limit(cap)
                        wired_bytes = cap
                    except Exception:
                        wired_bytes = 0
            return _benchmark_loaded_model(
                model,
                processor,
                model_path,
                label,
                out_dir,
                load_s=load_s,
                active_mem_gib=active_mem_gib,
                wired_bytes=wired_bytes,
                warmup=warmup,
                iters=iters,
                decode_tokens=decode_tokens,
                skip_parity=skip_parity,
                skip_quality=skip_quality,
            )
        finally:
            if wired_bytes > 0 and hasattr(mx, "set_wired_limit"):
                with contextlib.suppress(Exception):
                    mx.synchronize()
                    mx.set_wired_limit(0)


def _benchmark_loaded_model(
    model,
    processor,
    model_path: str,
    label: str,
    out_dir: Path,
    *,
    load_s: float,
    active_mem_gib: float,
    wired_bytes: int,
    warmup: int,
    iters: int,
    decode_tokens: int,
    skip_parity: bool,
    skip_quality: bool,
) -> Dict[str, Any]:
    bpw = float(compute_bits_per_weight(model))
    total_params = int(get_total_parameters(model))
    model_dir = Path(getattr(model, "model_path", model_path))
    disk_bytes = _safetensors_disk_bytes(model_dir) if model_dir.is_dir() else 0
    audit = _audit_model(model)

    lm = model.language_model
    cfg = model.config

    # 1. Exact full-vocab teacher-forced parity capture
    parity_meta: Dict[str, Any] = {}
    if not skip_parity:
        all_logits_f32: List[np.ndarray] = []
        all_target_ids: List[int] = []
        all_target_logprobs: List[float] = []
        passage_stats: List[Dict[str, Any]] = []

        for pid, text in PARITY_PASSAGES:
            ids = _encode_text(processor, text)
            assert len(ids) >= 8, f"Passage {pid} too short"
            inp = mx.array([ids], dtype=mx.int32)
            logits = lm(inp).logits[0, :-1].astype(mx.float32)
            mx.eval(logits)
            logits_np = np.array(logits)  # [L-1, V]
            max_l = logits_np.max(axis=-1, keepdims=True)
            shifted = logits_np - max_l
            log_z = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
            log_p = shifted - log_z
            targets = np.array(ids[1:], dtype=np.int64)
            t_lp = log_p[np.arange(len(targets)), targets]
            passage_stats.append(
                {
                    "id": pid,
                    "tokens": len(targets),
                    "mean_nll": float(-t_lp.mean()),
                }
            )
            all_logits_f32.append(logits_np)
            all_target_ids.extend(targets.tolist())
            all_target_logprobs.extend(t_lp.tolist())
            mx.clear_cache()

        concat_logits = np.concatenate(all_logits_f32, axis=0)
        logits_file = out_dir / f"tmp_{label}_logits.npy"
        np.save(logits_file, concat_logits)
        mean_nll = float(-np.mean(all_target_logprobs))
        parity_meta = {
            "num_positions": len(all_target_ids),
            "target_ids": all_target_ids,
            "target_logprobs": all_target_logprobs,
            "mean_nll": mean_nll,
            "ppl": float(math.exp(mean_nll)),
            "logits_file": str(logits_file),
            "passages": passage_stats,
        }
        del concat_logits, all_logits_f32
        gc.collect()

    # 2. Speed workloads (warmup + median of iters)
    chat_prompt = _format_chat_prompt(
        processor,
        cfg,
        "Explain in two crisp paragraphs why kernel launch overhead dominates "
        "solo decode of a 26B looped MoE on Apple Silicon.",
    )
    code_prompt = _format_chat_prompt(
        processor,
        cfg,
        "Write a production-ready Python LRU cache implementation using collections.OrderedDict "
        "supporting integer capacity validation, O(1) get(key) and put(key, value), a resize(new_capacity) "
        "method that evicts least-recently-used keys when shrinking, hit/miss statistics tracking, and "
        "thread-safe locking with threading.RLock. Include docstrings, type annotations, and a brief "
        "analysis of memory and time complexity per operation across all edge cases.",
    )
    base_fill = _encode_text(
        processor,
        "In Apple M5 Max unified memory architecture, the 40-core GPU shares "
        "high-bandwidth LPDDR5X memory with the CPU, allowing 26B active-sparse "
        "models to run at near-roofline efficiency once launch latency is reduced. ",
    )

    def repeat_to(length: int) -> List[int]:
        reps = (length + len(base_fill) - 1) // len(base_fill)
        return (base_fill * reps)[:length]

    workloads = [
        ("chat_short", _encode_text(processor, chat_prompt)),
        ("code_algo", _encode_text(processor, code_prompt)),
        ("ctx_1k", repeat_to(1024)),
        ("ctx_2k", repeat_to(2048)),
    ]

    for _, p_ids in workloads[:2]:
        for _ in range(warmup):
            _run_prefill_and_decode(lm, p_ids, min(16, decode_tokens))

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    speed_results: Dict[str, Any] = {}
    for wname, p_ids in workloads:
        for _ in range(1):
            _run_prefill_and_decode(lm, p_ids, 16)
        ttfts, prefills, decodes = [], [], []
        out_sample: List[int] = []
        for _ in range(iters):
            ttft_ms, prefill_tps, decode_tps, out_ids = _run_prefill_and_decode(
                lm, p_ids, decode_tokens
            )
            ttfts.append(ttft_ms)
            prefills.append(prefill_tps)
            decodes.append(decode_tps)
            out_sample = out_ids
        speed_results[wname] = {
            "prompt_tokens": len(p_ids),
            "decode_tokens": decode_tokens,
            "ttft_ms_median": round(statistics.median(ttfts), 2),
            "prefill_tps_median": round(statistics.median(prefills), 2),
            "decode_tps_median": round(statistics.median(decodes), 2),
            "decode_tps_runs": [round(x, 2) for x in decodes],
            "sample_prefix_ids": out_sample[:16],
        }

    # 3. 4 Verifiable quality tasks
    quality_results: List[Dict[str, Any]] = []
    passed = 0
    if not skip_quality:
        for task in QUALITY_TASKS:
            text, tok_ids = _run_greedy_chat(
                lm, processor, cfg, task["prompt"], task["max_tokens"]
            )
            ok, detail = _grade_quality(task["id"], text)
            if ok:
                passed += 1
            quality_results.append(
                {
                    "id": task["id"],
                    "passed": ok,
                    "detail": detail,
                    "token_ids": tok_ids,
                    "response": text,
                }
            )

    peak_mem_gib = (
        mx.get_peak_memory() / (1024**3) if hasattr(mx, "get_peak_memory") else 0.0
    )

    result = {
        "label": label,
        "model_path": str(model_path),
        "load_seconds": round(load_s, 3),
        "disk_bytes": disk_bytes,
        "disk_gb": round(disk_bytes / 1e9, 3),
        "disk_gib": round(disk_bytes / (1024**3), 3),
        "total_parameters": total_params,
        "bpw": round(bpw, 4),
        "active_mem_gib": round(active_mem_gib, 3),
        "wired_gib": round(wired_bytes / (1024**3), 3),
        "peak_mem_gib": round(peak_mem_gib, 3),
        "audit": audit,
        "speed": speed_results,
        "quality": {
            "passed": passed,
            "total": 0 if skip_quality else len(QUALITY_TASKS),
            "tasks": quality_results,
        },
        "parity": parity_meta,
    }
    (out_dir / f"result_{label}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def compute_exact_parity(ref_data: dict, cand_data: dict) -> Dict[str, Any]:
    """Compute exact full-vocab parity metrics on CPU from saved FP32 logits."""
    ref_p = ref_data.get("parity") or {}
    cand_p = cand_data.get("parity") or {}
    if not ref_p or not cand_p:
        return {}

    ref_file = Path(ref_p["logits_file"])
    cand_file = Path(cand_p["logits_file"])
    if not ref_file.is_file() or not cand_file.is_file():
        return {}

    ref_logits = np.load(ref_file, mmap_mode="r")
    cand_logits = np.load(cand_file, mmap_mode="r")
    if ref_logits.shape != cand_logits.shape:
        raise ValueError(
            f"Logits shape mismatch: ref={ref_logits.shape} vs cand={cand_logits.shape}"
        )

    n_rows = ref_logits.shape[0]
    target_ids = np.array(ref_p["target_ids"], dtype=np.int64)

    target_abs_diffs: List[np.ndarray] = []
    kls: List[np.ndarray] = []
    top1_matches = 0
    top5_overlaps = 0

    chunk = 64
    for start in range(0, n_rows, chunk):
        end = min(n_rows, start + chunk)
        rl = ref_logits[start:end].astype(np.float32)
        cl = cand_logits[start:end].astype(np.float32)

        r_logp = rl - (
            rl.max(axis=-1, keepdims=True)
            + np.log(
                np.exp(rl - rl.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)
            )
        )
        c_logp = cl - (
            cl.max(axis=-1, keepdims=True)
            + np.log(
                np.exp(cl - cl.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)
            )
        )
        r_prob = np.exp(r_logp)
        kl_row = (r_prob * (r_logp - c_logp)).sum(axis=-1)
        kl_row = np.maximum(kl_row, 0.0)
        kls.append(kl_row)

        rows_idx = np.arange(end - start)
        t_idx = target_ids[start:end]
        target_abs_diffs.append(
            np.abs(r_logp[rows_idx, t_idx] - c_logp[rows_idx, t_idx])
        )

        r_top1 = np.argmax(rl, axis=-1)
        c_top1 = np.argmax(cl, axis=-1)
        top1_matches += int((r_top1 == c_top1).sum())

        r_top5 = np.argpartition(rl, -5, axis=-1)[:, -5:]
        c_top5 = np.argpartition(cl, -5, axis=-1)[:, -5:]
        for i in range(end - start):
            top5_overlaps += len(set(r_top5[i].tolist()) & set(c_top5[i].tolist()))

    all_diffs = np.concatenate(target_abs_diffs)
    all_kls = np.concatenate(kls)
    ref_ppl = float(ref_p["ppl"])
    cand_ppl = float(cand_p["ppl"])
    delta_ppl_pct = ((cand_ppl - ref_ppl) / ref_ppl) * 100.0

    # Greedy token match on quality tasks
    ref_tasks = {t["id"]: t["token_ids"] for t in ref_data["quality"]["tasks"]}
    cand_tasks = {t["id"]: t["token_ids"] for t in cand_data["quality"]["tasks"]}
    first_tok_matches = sum(
        1
        for tid, r_ids in ref_tasks.items()
        if r_ids and cand_tasks.get(tid) and r_ids[0] == cand_tasks[tid][0]
    )

    return {
        "num_positions": n_rows,
        "target_logprob_mae": round(float(all_diffs.mean()), 6),
        "target_logprob_median_abs": round(float(np.median(all_diffs)), 6),
        "target_logprob_p95_abs": round(float(np.percentile(all_diffs, 95)), 6),
        "target_logprob_max_abs": round(float(all_diffs.max()), 6),
        "kl_mean": round(float(all_kls.mean()), 6),
        "kl_median": round(float(np.median(all_kls)), 6),
        "kl_p95": round(float(np.percentile(all_kls, 95)), 6),
        "kl_max": round(float(all_kls.max()), 6),
        "top1_agreement_pct": round(100.0 * top1_matches / n_rows, 2),
        "top5_overlap_pct": round(100.0 * top5_overlaps / (5.0 * n_rows), 2),
        "ref_ppl": round(ref_ppl, 4),
        "cand_ppl": round(cand_ppl, 4),
        "delta_ppl_pct": round(delta_ppl_pct, 4),
        "quality_first_token_match": f"{first_tok_matches}/{len(ref_tasks)}",
    }


def format_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        "# Inkling 2 Mini M5 Max Mixed-Precision Benchmark Report",
        "",
        "## Speed, Memory & Kernel Activation",
        "",
        "| Arm | Size (GB) | BPW | Peak RAM (GiB) | FAST_MOE_VISIT | chat_short tok/s (TTFT ms) | code_algo tok/s (TTFT ms) | ctx_1k tok/s (Prefill tok/s) | ctx_2k tok/s (Prefill tok/s) | Quality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for arm in summary["arms"]:
        sp = arm["speed"]
        vis = f"{arm['audit']['fast_moe_visit_layers']}/{arm['audit']['num_layers']}"
        q = f"{arm['quality']['passed']}/{arm['quality']['total']}"
        lines.append(
            f"| {arm['label']} | {arm['disk_gb']:.2f} | {arm['bpw']:.2f} | {arm['peak_mem_gib']:.2f} | {vis} | "
            f"{sp['chat_short']['decode_tps_median']:.1f} ({sp['chat_short']['ttft_ms_median']:.0f}) | "
            f"{sp['code_algo']['decode_tps_median']:.1f} ({sp['code_algo']['ttft_ms_median']:.0f}) | "
            f"{sp['ctx_1k']['decode_tps_median']:.1f} ({sp['ctx_1k']['prefill_tps_median']:.0f}) | "
            f"{sp['ctx_2k']['decode_tps_median']:.1f} ({sp['ctx_2k']['prefill_tps_median']:.0f}) | "
            f"{q} |"
        )

    lines.extend(
        [
            "",
            f"## Full-Vocab Teacher-Forced Parity vs `{summary['ref_label']}`",
            "",
            "| Arm | Target Logprob MAE | P95 | Max | Mean KL | Max KL | Top-1 Agree | Top-5 Overlap | PPL (Δ%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in summary["arms"]:
        p = arm.get("parity_vs_ref") or {}
        if not p:
            lines.append(
                f"| {arm['label']} | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.00% | 100.00% | {arm.get('parity', {}).get('ppl', 0):.4f} (0.00%) |"
            )
        else:
            lines.append(
                f"| {arm['label']} | {p['target_logprob_mae']:.6f} | {p['target_logprob_p95_abs']:.6f} | {p['target_logprob_max_abs']:.6f} | "
                f"{p['kl_mean']:.6f} | {p['kl_max']:.6f} | {p['top1_agreement_pct']:.2f}% | {p['top5_overlap_pct']:.2f}% | "
                f"{p['cand_ppl']:.4f} ({p['delta_ppl_pct']:+.2f}%) |"
            )
    return "\n".join(lines) + "\n"


def run_suite(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_spec: List[Tuple[str, str]] = []
    for item in args.suite:
        if "=" not in item:
            raise SystemExit(f"Expected LABEL=PATH for --suite, got {item!r}")
        lbl, path = item.split("=", 1)
        arms_spec.append((lbl, path))

    results: Dict[str, dict] = {}
    for lbl, path in arms_spec:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single-model",
            path,
            "--label",
            lbl,
            "--out-dir",
            str(out_dir),
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
            "--decode-tokens",
            str(args.decode_tokens),
        ]
        if args.use_gpu_lock:
            cmd.append("--use-gpu-lock")
        if args.skip_parity:
            cmd.append("--skip-parity")
        if args.skip_quality:
            cmd.append("--skip-quality")
        if args.unload_ollama:
            cmd.append("--unload-ollama")
        print(f"==> Running benchmark arm '{lbl}' ({path}) ...", flush=True)
        subprocess.run(cmd, check=True)
        res = json.loads((out_dir / f"result_{lbl}.json").read_text(encoding="utf-8"))
        results[lbl] = res

    ref_label = args.ref_label or arms_spec[0][0]
    ref_data = results[ref_label]
    ordered_arms = []
    for lbl, _ in arms_spec:
        arm = results[lbl]
        if lbl != ref_label and not args.skip_parity:
            arm["parity_vs_ref"] = compute_exact_parity(ref_data, arm)
            cand_npy = Path(arm["parity"].get("logits_file", ""))
            if not args.keep_logits and cand_npy.is_file():
                cand_npy.unlink(missing_ok=True)
        ordered_arms.append(arm)

    if not args.keep_logits and not args.skip_parity:
        ref_npy = Path(ref_data.get("parity", {}).get("logits_file", ""))
        if ref_npy.is_file():
            ref_npy.unlink(missing_ok=True)

    # Strip bulky raw target arrays before writing aggregate JSON
    compact_arms = []
    for arm in ordered_arms:
        c = dict(arm)
        if "parity" in c and c["parity"]:
            c["parity"] = {
                k: v
                for k, v in c["parity"].items()
                if k not in ("target_ids", "target_logprobs", "logits_file")
            }
        compact_arms.append(c)

    summary = {"ref_label": ref_label, "arms": compact_arms}
    json_out = Path(args.json_out) if args.json_out else out_dir / "bench_results.json"
    md_out = Path(args.md_out) if args.md_out else out_dir / "bench_results.md"
    json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_text = format_markdown_report(summary)
    md_out.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="M5 Max Inkling 2 Mini parity & speed suite"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--single-model", type=str, help="Run benchmark on a single model path"
    )
    mode.add_argument(
        "--suite",
        nargs="+",
        help="Run multiple LABEL=PATH arms sequentially in fresh subprocesses",
    )
    p.add_argument("--label", type=str, default="model")
    p.add_argument("--ref-label", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--json-out", type=str, default=None)
    p.add_argument("--md-out", type=str, default=None)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--use-gpu-lock", action="store_true")
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument("--skip-quality", action="store_true")
    p.add_argument("--unload-ollama", action="store_true")
    p.add_argument("--keep-logits", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.single_model:
        run_single_model(
            args.single_model,
            args.label,
            Path(args.out_dir),
            warmup=args.warmup,
            iters=args.iters,
            decode_tokens=args.decode_tokens,
            use_gpu_lock=args.use_gpu_lock,
            skip_parity=args.skip_parity,
            skip_quality=args.skip_quality,
            unload_ollama=args.unload_ollama,
        )
        return 0
    return run_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
