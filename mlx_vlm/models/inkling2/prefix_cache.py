"""Multi-session CoW prefix caching and tb160 sentence-boundary rollback for Inkling 2."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import mlx.core as mx

from ..cache import ArraysCache, CacheList, KVCache, RotatingKVCache
from .kv_cache import (
    InklingPagedCowSnapshot,
    InklingPagedKVCache,
    InklingQuantCowSnapshot,
    InklingQuantizedKVCache,
)

# Canonical Inkling channel token IDs (shared across Inkling 1 & Inkling 2 tokenizers).
INKLING_MESSAGE_USER = 200000
INKLING_MESSAGE_MODEL = 200001
INKLING_MESSAGE_SYSTEM = 200002
INKLING_MESSAGE_TOOL = 200003
INKLING_CONTENT_TEXT = 200004
INKLING_CONTENT_IMAGE = 200005
INKLING_CONTENT_END_SAMPLING = 200006
INKLING_CONTENT_THINKING = 200008
INKLING_END_MESSAGE = 200010
INKLING_BEGIN_OF_TEXT = 200028

DEFAULT_TB160_TRANSITION_IDS: Tuple[int, ...] = (
    INKLING_END_MESSAGE,
    INKLING_MESSAGE_MODEL,
    INKLING_CONTENT_TEXT,
)

_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "vs.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "sr.",
    "jr.",
    "etc.",
    "approx.",
    "fig.",
    "eq.",
)


def _eval_arrays(items: Iterable[Any]) -> None:
    arrs: List[mx.array] = []
    for item in items:
        if isinstance(item, mx.array):
            arrs.append(item)
        elif isinstance(item, (list, tuple)):
            for x in item:
                if isinstance(x, mx.array):
                    arrs.append(x)
    if arrs:
        mx.eval(*arrs)


def _view_or_none(arr: Optional[mx.array]) -> Optional[mx.array]:
    """Return a zero-byte slice view so MLX slice assignment triggers CoW."""
    return None if arr is None else arr[:]


@dataclass
class _LayerSnapshot:
    kv_kind: str
    kv_payload: Any
    sconv_arrays: Optional[List[Optional[mx.array]]] = None
    sconv_meta: Optional[Tuple[Any, ...]] = None


@dataclass
class InklingCacheSnapshot:
    """Complete snapshot of all 48 Inkling 2 visits (KV + RotatingKV + sconv)."""

    layers: Tuple[_LayerSnapshot, ...]
    offset: int
    cow: bool
    nbytes: int = 0


def _snapshot_kv(kv: Any, cow: bool) -> Tuple[str, Any]:
    if isinstance(kv, (InklingQuantizedKVCache, InklingPagedKVCache)):
        if cow:
            return ("cow_slab", kv.cow_snapshot())
        return ("inplace_slab", (id(kv), int(kv.offset)))

    if type(kv) is KVCache:
        if not cow:
            return ("inplace_kv", (id(kv), int(kv.offset)))
        if kv.keys is None or kv.offset == 0:
            return ("cow_kv", (None, None, 0))
        k_v = kv.keys[..., : kv.offset, :]
        v_v = kv.values[..., : kv.offset, :]
        return ("cow_kv", (k_v[:], v_v[:], int(kv.offset)))

    if isinstance(kv, RotatingKVCache):
        return (
            "rotating",
            (
                _view_or_none(kv.keys),
                _view_or_none(kv.values),
                kv.meta_state,
            ),
        )

    if hasattr(kv, "prefix_cache_snapshot"):
        return ("generic", kv.prefix_cache_snapshot())

    return ("state", (kv.state, getattr(kv, "meta_state", ())))


def _restore_kv(
    layer_slot: Any, idx: int, kind: str, payload: Any, *, in_cache_list: bool
):
    kv = layer_slot.caches[idx] if in_cache_list else layer_slot[idx]

    if kind == "cow_slab":
        if isinstance(payload, InklingQuantCowSnapshot):
            if not isinstance(kv, InklingQuantizedKVCache):
                kv = InklingQuantizedKVCache(
                    group_size=payload.group_size,
                    bits=payload.bits,
                )
            kv.restore_cow_snapshot(payload)
        elif isinstance(payload, InklingPagedCowSnapshot):
            if not isinstance(kv, InklingPagedKVCache):
                kv = InklingPagedKVCache()
            kv.restore_cow_snapshot(payload)
        if in_cache_list:
            if layer_slot.caches[idx] is not kv:
                caches_list = list(layer_slot.caches)
                caches_list[idx] = kv
                layer_slot.caches = tuple(caches_list)
        else:
            layer_slot[idx] = kv
        return

    if kind == "inplace_slab":
        cache_id, target_off = payload
        if (
            isinstance(kv, (InklingQuantizedKVCache, InklingPagedKVCache))
            and id(kv) == cache_id
            and kv.offset >= target_off
        ):
            if kv.offset > target_off:
                kv.trim(kv.offset - target_off)
            return
        raise ValueError(
            "In-session rollback snapshot can only be restored monotonically into the same slab cache; use cow=True for multi-session restore."
        )

    if kind == "inplace_kv":
        cache_id, target_off = payload
        if type(kv) is KVCache and id(kv) == cache_id and kv.offset >= target_off:
            if kv.offset > target_off:
                kv.trim(kv.offset - target_off)
            return
        raise ValueError(
            "In-session KVCache snapshot can only be restored monotonically into the same KVCache; use cow=True for multi-session restore."
        )

    if kind == "cow_kv":
        k_v, v_v, target_off = payload
        if type(kv) is not KVCache:
            kv = KVCache()
            if in_cache_list:
                caches_list = list(layer_slot.caches)
                caches_list[idx] = kv
                layer_slot.caches = tuple(caches_list)
            else:
                layer_slot[idx] = kv
        if k_v is None or target_off == 0:
            kv.keys = None
            kv.values = None
            kv.offset = 0
            kv._reserved_capacity = 0
        else:
            kv.keys = k_v[:]
            kv.values = v_v[:]
            kv.offset = int(target_off)
            kv._reserved_capacity = int(k_v.shape[2])
        return

    if kind == "rotating":
        k_v, v_v, meta = payload
        kv.keys = _view_or_none(k_v)
        kv.values = _view_or_none(v_v)
        kv.meta_state = meta
        return

    if kind == "generic":
        kv.prefix_cache_restore(payload)
        return

    state, meta = payload
    kv.state = state
    if meta:
        kv.meta_state = meta


def _cache_offset(cache: Sequence[Any]) -> int:
    for entry in cache:
        kv = entry.caches[0] if isinstance(entry, CacheList) else entry
        off = getattr(kv, "offset", None)
        if off is not None:
            return int(off)
    return 0


def _snapshot_nbytes(cache: Sequence[Any]) -> int:
    total = 0
    for entry in cache:
        nb = getattr(entry, "nbytes", None)
        if isinstance(nb, int):
            total += nb
    return total


def snapshot_inkling_cache(
    cache: Sequence[Any],
    *,
    cow: bool = False,
    evaluate: bool = True,
) -> InklingCacheSnapshot:
    """Capture a consistent snapshot across all KV, RotatingKV, and ``sconv`` caches.

    When ``cow=False`` (default, optimized for ``tb160`` sentence-boundary rollback),
    append-only global KV caches record only their integer offset for O(1) zero-copy
    ``trim()`` restoration without sealing/fragmenting slabs, while sliding
    ``RotatingKVCache`` and ``ArraysCache(4)`` ``sconv`` buffers retain MLX CoW views.

    When ``cow=True`` (optimized for ``InklingMultiSessionPrefixCache``), global KV
    tails are sealed into immutable CoW slabs so concurrent sessions share prefix
    slabs with zero extra memory allocation.
    """
    if evaluate and cow:
        arrs: List[mx.array] = []
        for entry in cache:
            st = getattr(entry, "state", None)
            if st is not None:
                arrs.append(st)
        if arrs:
            mx.eval(arrs)

    layer_snaps: List[_LayerSnapshot] = []
    for entry in cache:
        if isinstance(entry, CacheList):
            kv = entry.caches[0]
            kv_kind, kv_payload = _snapshot_kv(kv, cow)
            sconv_arrays: Optional[List[Optional[mx.array]]] = None
            sconv_meta: Optional[Tuple[Any, ...]] = None
            if len(entry.caches) > 1 and isinstance(entry.caches[1], ArraysCache):
                conv = entry.caches[1]
                sconv_arrays = [_view_or_none(a) for a in conv.cache]
                sconv_meta = (
                    _view_or_none(conv._left_padding),
                    int(conv._left_padding_advance),
                    _view_or_none(conv._lengths),
                    int(conv._lengths_advance),
                )
            layer_snaps.append(
                _LayerSnapshot(
                    kv_kind=kv_kind,
                    kv_payload=kv_payload,
                    sconv_arrays=sconv_arrays,
                    sconv_meta=sconv_meta,
                )
            )
        else:
            kv_kind, kv_payload = _snapshot_kv(entry, cow)
            layer_snaps.append(_LayerSnapshot(kv_kind=kv_kind, kv_payload=kv_payload))

    return InklingCacheSnapshot(
        layers=tuple(layer_snaps),
        offset=_cache_offset(cache),
        cow=cow,
        nbytes=_snapshot_nbytes(cache),
    )


def restore_inkling_cache(cache: Sequence[Any], snapshot: InklingCacheSnapshot) -> None:
    """Restore all 48 KV, RotatingKV, and ``ArraysCache`` ``sconv`` states."""
    if len(cache) != len(snapshot.layers):
        raise ValueError(
            f"Cache length mismatch: expected {len(snapshot.layers)}, got {len(cache)}"
        )

    mutable_cache = list(cache) if isinstance(cache, tuple) else cache
    for i, (entry, lsnap) in enumerate(zip(mutable_cache, snapshot.layers)):
        if isinstance(entry, CacheList):
            _restore_kv(entry, 0, lsnap.kv_kind, lsnap.kv_payload, in_cache_list=True)
            if (
                lsnap.sconv_arrays is not None
                and len(entry.caches) > 1
                and isinstance(entry.caches[1], ArraysCache)
            ):
                conv = entry.caches[1]
                for slot_idx, arr in enumerate(lsnap.sconv_arrays):
                    conv.cache[slot_idx] = _view_or_none(arr)
                if lsnap.sconv_meta is not None:
                    lp, lp_adv, lens, lens_adv = lsnap.sconv_meta
                    conv._left_padding = _view_or_none(lp)
                    conv._left_padding_advance = int(lp_adv)
                    conv._lengths = _view_or_none(lens)
                    conv._lengths_advance = int(lens_adv)
        else:
            _restore_kv(
                mutable_cache,
                i,
                lsnap.kv_kind,
                lsnap.kv_payload,
                in_cache_list=False,
            )


@dataclass
class _PrefixEntry:
    tokens: Tuple[int, ...]
    snapshot: InklingCacheSnapshot
    last_logits: Optional[mx.array]
    session_id: Optional[str]
    nbytes: int


class InklingMultiSessionPrefixCache:
    """Concurrent multi-session CoW prefix cache for Inkling 2 (KV + RotatingKV + sconv).

    Stores full CoW snapshots at prefix boundaries (shared system prompts,
    documents, chunk checkpoints, or previous conversation turns) and serves
    concurrent sessions without duplicating sealed global KV slabs or leaking
    sliding/``sconv`` mutations across sessions.
    """

    def __init__(
        self,
        *,
        max_entries: int = 32,
        max_bytes: Optional[int] = None,
    ):
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = None if max_bytes is None else max(1, int(max_bytes))
        self._entries: "OrderedDict[Tuple[int, ...], _PrefixEntry]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def total_bytes(self) -> int:
        """Approximate unique slab/buffer footprint referenced by stored entries."""
        seen_ids: set[int] = set()
        total = 0
        for entry in self._entries.values():
            for lsnap in entry.snapshot.layers:
                if lsnap.kv_kind == "cow_slab":
                    snap = lsnap.kv_payload
                    for slab in snap.slabs:
                        arr = getattr(slab, "packed", getattr(slab, "kv", None))
                        if arr is not None and id(arr) not in seen_ids:
                            seen_ids.add(id(arr))
                            total += slab.nbytes
                elif lsnap.kv_kind == "cow_kv":
                    k_v, v_v, _ = lsnap.kv_payload
                    for arr in (k_v, v_v):
                        if arr is not None and id(arr) not in seen_ids:
                            seen_ids.add(id(arr))
                            total += arr.nbytes
                elif lsnap.kv_kind == "rotating":
                    k_v, v_v, _ = lsnap.kv_payload
                    for arr in (k_v, v_v):
                        if arr is not None and id(arr) not in seen_ids:
                            seen_ids.add(id(arr))
                            total += arr.nbytes
                if lsnap.sconv_arrays:
                    for arr in lsnap.sconv_arrays:
                        if arr is not None and id(arr) not in seen_ids:
                            seen_ids.add(id(arr))
                            total += arr.nbytes
        return total

    def clear(self) -> None:
        self._entries.clear()

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        if self.max_bytes is not None:
            while len(self._entries) > 1 and self.total_bytes > self.max_bytes:
                self._entries.popitem(last=False)

    def store(
        self,
        token_ids: Sequence[int],
        cache: Sequence[Any],
        *,
        last_logits: Optional[mx.array] = None,
        session_id: Optional[str] = None,
    ) -> InklingCacheSnapshot:
        """Snapshot and register a token prefix under CoW semantics."""
        key = tuple(int(t) for t in token_ids)
        if not key:
            raise ValueError("Cannot store an empty token prefix")
        if last_logits is not None:
            mx.eval(last_logits)
        snap = snapshot_inkling_cache(cache, cow=True, evaluate=True)
        entry = _PrefixEntry(
            tokens=key,
            snapshot=snap,
            last_logits=None if last_logits is None else last_logits[:],
            session_id=session_id,
            nbytes=snap.nbytes,
        )
        if key in self._entries:
            self._entries.pop(key)
        self._entries[key] = entry
        self._evict_if_needed()
        return snap

    def lookup(
        self,
        token_ids: Sequence[int],
        dst_cache: Sequence[Any],
        *,
        min_prefix_tokens: int = 1,
        allow_exact: bool = False,
    ) -> Tuple[int, Optional[mx.array]]:
        """Restore the longest stored CoW prefix matching ``token_ids``.

        Returns ``(matched_len, optional_last_logits)``. When ``allow_exact`` is
        False (default), leaves at least 1 suffix token unless an entry with
        ``last_logits`` matches the exact prompt.
        """
        query = tuple(int(t) for t in token_ids)
        qlen = len(query)
        best_entry: Optional[_PrefixEntry] = None
        best_len = 0

        for key, entry in self._entries.items():
            klen = len(key)
            if klen < min_prefix_tokens or klen > qlen:
                continue
            if klen == qlen and not allow_exact and entry.last_logits is None:
                continue
            if klen > best_len and query[:klen] == key:
                best_entry = entry
                best_len = klen

        if best_entry is None:
            self.misses += 1
            return 0, None

        self.hits += 1
        self._entries.move_to_end(best_entry.tokens)
        restore_inkling_cache(dst_cache, best_entry.snapshot)
        logits = (
            None
            if best_entry.last_logits is None or best_len != qlen
            else best_entry.last_logits
        )
        return best_len, logits

    def fork_session(
        self,
        src_cache: Sequence[Any],
        dst_cache: Sequence[Any],
        token_ids: Optional[Sequence[int]] = None,
    ) -> InklingCacheSnapshot:
        """Create an isolated zero-copy CoW fork from ``src_cache`` into ``dst_cache``."""
        snap = (
            self.store(token_ids, src_cache)
            if token_ids
            else snapshot_inkling_cache(src_cache, cow=True, evaluate=True)
        )
        restore_inkling_cache(dst_cache, snap)
        return snap

    def prefill_with_cache(
        self,
        model: Any,
        token_ids: Sequence[int],
        cache: Optional[Sequence[Any]] = None,
        *,
        chunk_size: int = 2048,
        store_prefix: bool = True,
        checkpoint_chunks: bool = True,
        make_cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[mx.array, List[Any], int]:
        """Prefill ``token_ids`` reusing any longest-matching CoW prefix snapshot.

        Returns ``(last_logits, cache, matched_len)`` where ``last_logits`` has
        shape ``[1, 1, vocab_size]``.
        """
        ids = [int(t) for t in token_ids]
        if not ids:
            raise ValueError("token_ids must be non-empty")

        lm = model.language_model if hasattr(model, "language_model") else model
        if cache is None:
            cache = lm.make_cache(**(make_cache_kwargs or {}))

        matched_len, cached_logits = self.lookup(ids, cache)
        if matched_len == len(ids) and cached_logits is not None:
            return cached_logits, list(cache), matched_len

        remaining = ids[matched_len:]
        pos = matched_len
        step = max(1, int(chunk_size))
        logits = cached_logits

        while remaining:
            take = min(step, len(remaining))
            is_last = take == len(remaining)
            chunk = mx.array([remaining[:take]], dtype=mx.int32)
            out = lm(chunk, cache=cache, logits_to_keep=1)
            logits = out.logits[:, -1:, :] if hasattr(out, "logits") else out[:, -1:, :]
            pos += take
            remaining = remaining[take:]

            if not is_last:
                _eval_arrays([c.state for c in cache])
                if checkpoint_chunks:
                    self.store(ids[:pos], cache)
            else:
                mx.eval(logits, *[c.state for c in cache])
                if store_prefix:
                    self.store(ids, cache, last_logits=logits)

        return logits, list(cache), matched_len


def _ends_with_abbreviation(text: str) -> bool:
    low = text.rstrip(" \t\r\n\"')]*").lower()
    return any(
        low.endswith(abbr)
        and (len(low) == len(abbr) or not low[-len(abbr) - 1].isalnum())
        for abbr in _ABBREVIATIONS
    )


def is_sentence_boundary_piece(
    piece: str,
    recent_text: str = "",
) -> bool:
    """Return True when the decoded token piece cleanly closes a sentence or paragraph."""
    if not piece:
        return False
    if "\n\n" in piece or "\r\n\r\n" in piece:
        return True

    stripped = piece.rstrip(" \t\r\n\"')]*`")
    if not stripped:
        return False

    last_ch = stripped[-1]
    if last_ch in ("!", "?", "。", "！", "？"):
        return True

    if last_ch == ".":
        if len(stripped) >= 2 and stripped[-2] == ".":
            return False  # ellipsis "..."
        if _ends_with_abbreviation(recent_text):
            return False
        # Avoid breaking mid-decimal like "3." -> "14", while catching ".\n"
        has_eol = "\n" in piece[piece.rfind(".") :]
        if has_eol:
            return True
        # Inspect preceding character in recent_text right before the '.'
        dot_idx = recent_text.rfind(".")
        prev_ch = recent_text[dot_idx - 1] if dot_idx > 0 else ""
        if prev_ch.isdigit():
            return False
        return True

    return False


class InklingTB160Controller:
    """Sentence-boundary rollback controller for Inkling ``thinking_budget`` (tb160).

    Tracks Inkling's thinking channel (``<|content_thinking|>`` .. ``<|end_message|>``),
    captures an O(1) snapshot at each completed sentence boundary while thinking, and
    if ``thinking_budget`` expires mid-sentence, cleanly restores all KV caches and
    ``ArraysCache(4)`` ``sconv`` buffers back to the latest sentence boundary before
    forwarding ``<|end_message|><|message_model|><|content_text|>``.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        thinking_budget: int = 160,
        start_token_id: int = INKLING_CONTENT_THINKING,
        end_token_id: int = INKLING_END_MESSAGE,
        transition_ids: Sequence[int] = DEFAULT_TB160_TRANSITION_IDS,
    ):
        self.tokenizer = tokenizer
        self.thinking_budget = int(thinking_budget)
        self.start_token_id = int(start_token_id)
        self.end_token_id = int(end_token_id)
        self.transition_ids = tuple(int(t) for t in transition_ids)

        self.in_thinking = False
        self.finished_thinking = False
        self.thinking_tokens = 0
        self.thinking_start_len = 0

        self.committed_thinking_ids: List[int] = []
        self.pending_thinking_ids: List[int] = []
        self.recent_text = ""

        self.sentence_snapshot: Optional[InklingCacheSnapshot] = None
        self.rollback_count = 0
        self.rolled_back_tokens = 0

    def observe_prompt(self, prompt_ids: Sequence[int]) -> None:
        """Inspect prompt tokens to detect an already-open ``<|content_thinking|>`` channel."""
        for tid in reversed(prompt_ids):
            t = int(tid)
            if t == self.start_token_id:
                self.in_thinking = True
                return
            if t == self.end_token_id:
                return

    def _decode_piece(self, token_id: int) -> str:
        try:
            return self.tokenizer.decode([int(token_id)], skip_special_tokens=False)
        except Exception:
            return ""

    def step(
        self,
        token_id: int,
        cache: Sequence[Any],
    ) -> str:
        """Advance state after ``token_id`` has just been committed into ``cache``.

        Returns one of ``"normal"``, ``"sentence_boundary"``, ``"closed"``,
        or ``"budget_exceeded"``.
        """
        tid = int(token_id)
        if self.finished_thinking:
            return "normal"

        if not self.in_thinking:
            if tid == self.start_token_id:
                self.in_thinking = True
                self.thinking_tokens = 0
                self.committed_thinking_ids.clear()
                self.pending_thinking_ids.clear()
                self.recent_text = ""
                # Fallback snapshot at thinking channel start (in case first sentence overflows)
                self.sentence_snapshot = snapshot_inkling_cache(
                    cache, cow=False, evaluate=False
                )
            return "normal"

        if tid == self.end_token_id:
            self.in_thinking = False
            self.finished_thinking = True
            self.committed_thinking_ids.extend(self.pending_thinking_ids)
            self.pending_thinking_ids.clear()
            self.sentence_snapshot = None
            return "closed"

        self.thinking_tokens += 1
        self.pending_thinking_ids.append(tid)
        piece = self._decode_piece(tid)
        self.recent_text = (self.recent_text + piece)[-128:]

        if self.thinking_tokens >= self.thinking_budget:
            # If the exact budget token ALSO closes a sentence, keep it!
            if is_sentence_boundary_piece(piece, self.recent_text):
                self.committed_thinking_ids.extend(self.pending_thinking_ids)
                self.pending_thinking_ids.clear()
                self.sentence_snapshot = snapshot_inkling_cache(
                    cache, cow=False, evaluate=False
                )
            return "budget_exceeded"

        if is_sentence_boundary_piece(piece, self.recent_text):
            self.committed_thinking_ids.extend(self.pending_thinking_ids)
            self.pending_thinking_ids.clear()
            self.sentence_snapshot = snapshot_inkling_cache(
                cache, cow=False, evaluate=False
            )
            return "sentence_boundary"

        return "normal"

    def rollback_and_transition(
        self,
        model: Any,
        cache: Sequence[Any],
    ) -> Tuple[bool, int, Tuple[int, ...], mx.array]:
        """Roll back pending mid-sentence tokens and forward ``transition_ids``.

        Returns ``(rolled_back, discarded_count, transition_ids, next_logits)``.
        """
        lm = model.language_model if hasattr(model, "language_model") else model
        discarded = 0
        rolled_back = False

        if (
            self.sentence_snapshot is not None
            and len(self.committed_thinking_ids) > 0
            and len(self.pending_thinking_ids) > 0
        ):
            restore_inkling_cache(cache, self.sentence_snapshot)
            discarded = len(self.pending_thinking_ids)
            self.pending_thinking_ids.clear()
            self.rolled_back_tokens += discarded
            self.rollback_count += 1
            rolled_back = True
        else:
            # Single sentence exceeded budget without an internal period; close cleanly in place.
            self.committed_thinking_ids.extend(self.pending_thinking_ids)
            self.pending_thinking_ids.clear()

        self.in_thinking = False
        self.finished_thinking = True
        self.sentence_snapshot = None

        trans = mx.array([list(self.transition_ids)], dtype=mx.int32)
        out = lm(trans, cache=cache, logits_to_keep=1)
        logits = out.logits[:, -1:, :] if hasattr(out, "logits") else out[:, -1:, :]
        mx.eval(logits)
        return rolled_back, discarded, self.transition_ids, logits


@dataclass
class TB160GenerationOutput:
    prompt_ids: List[int]
    generated_ids: List[int]
    kept_thinking_ids: List[int]
    transition_ids: Tuple[int, ...]
    answer_ids: List[int]
    thinking_tokens_emitted: int
    thinking_tokens_rolled_back: int
    rolled_back: bool
    rollback_offset: Optional[int]
    ttft_s: float
    prompt_tps: float
    generation_tps: float
    peak_memory_gb: float
    cache: List[Any]
    post_rollback_logits: Optional[mx.array] = None


def _sample_next_id(
    logits: mx.array,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
) -> int:
    row = logits[:, -1, :] if logits.ndim == 3 else logits
    if sampler is not None:
        logprobs = row - mx.logsumexp(row, axis=-1, keepdims=True)
        tok = sampler(logprobs)
        mx.eval(tok)
        return int(tok.item())
    tok = mx.argmax(row, axis=-1)
    mx.eval(tok)
    return int(tok.item())


def generate_with_tb160(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    *,
    cache: Optional[List[Any]] = None,
    thinking_budget: int = 160,
    max_tokens: int = 512,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
    prefill_step_size: int = 2048,
    prefix_cache: Optional[InklingMultiSessionPrefixCache] = None,
    transition_ids: Sequence[int] = DEFAULT_TB160_TRANSITION_IDS,
    stop_token_ids: Optional[Sequence[int]] = None,
    make_cache_kwargs: Optional[Dict[str, Any]] = None,
) -> TB160GenerationOutput:
    """Run Inkling 2 generation with exact ``tb160`` sentence-boundary KV+sconv rollback.

    Note that each sampled token ``y_t`` is forwarded through ``language_model`` ONLY
    after ``controller.step(y_{t-1}, cache)`` has checked for ``budget_exceeded``,
    ensuring zero lookahead KV/sconv desync when rolling back to ``t_sent``.
    """
    lm = model.language_model if hasattr(model, "language_model") else model
    p_ids = [int(t) for t in prompt_ids]
    stops = set(
        stop_token_ids
        if stop_token_ids is not None
        else (
            (
                tokenizer.eos_token_id
                if getattr(tokenizer, "eos_token_id", None) is not None
                else INKLING_CONTENT_END_SAMPLING
            ),
        )
    )

    if cache is None:
        cache = lm.make_cache(**(make_cache_kwargs or {}))

    mx.reset_peak_memory()
    t0 = time.perf_counter()

    if prefix_cache is not None:
        logits, cache, matched = prefix_cache.prefill_with_cache(
            model,
            p_ids,
            cache=cache,
            chunk_size=prefill_step_size,
            make_cache_kwargs=make_cache_kwargs,
        )
        prefill_n = max(1, len(p_ids) - matched)
    else:
        matched = 0
        prefill_n = len(p_ids)
        pos = 0
        logits = None
        step = max(1, int(prefill_step_size))
        while pos < len(p_ids):
            take = min(step, len(p_ids) - pos)
            chunk = mx.array([p_ids[pos : pos + take]], dtype=mx.int32)
            out = lm(chunk, cache=cache, logits_to_keep=1)
            logits = out.logits[:, -1:, :] if hasattr(out, "logits") else out[:, -1:, :]
            pos += take
            mx.eval(logits, *[c.state for c in cache])

    first_tok = _sample_next_id(logits, sampler)
    ttft_s = time.perf_counter() - t0
    prompt_tps = prefill_n / max(1e-9, ttft_s)

    ctrl = InklingTB160Controller(
        tokenizer,
        thinking_budget=thinking_budget,
        transition_ids=transition_ids,
    )
    ctrl.observe_prompt(p_ids)

    generated: List[int] = []
    post_rollback_logits: Optional[mx.array] = None
    rollback_offset: Optional[int] = None
    t_gen0 = time.perf_counter()

    cur_tok = first_tok
    while len(generated) < max_tokens:
        if cur_tok in stops:
            generated.append(cur_tok)
            break

        # Forward cur_tok cleanly (cache offset is now exactly at end of cur_tok)
        out = lm(mx.array([[cur_tok]], dtype=mx.int32), cache=cache, logits_to_keep=1)
        next_logits = (
            out.logits[:, -1:, :] if hasattr(out, "logits") else out[:, -1:, :]
        )
        mx.eval(next_logits)
        generated.append(cur_tok)

        status = ctrl.step(cur_tok, cache)
        if status == "budget_exceeded":
            rolled_back, discarded, trans, rb_logits = ctrl.rollback_and_transition(
                model, cache
            )
            post_rollback_logits = rb_logits
            if discarded > 0:
                generated = generated[:-discarded]
            rollback_offset = len(p_ids) + len(generated)
            generated.extend(trans)
            cur_tok = _sample_next_id(rb_logits, sampler)
            continue

        cur_tok = _sample_next_id(next_logits, sampler)

    mx.eval(*[c.state for c in cache])
    gen_elapsed = max(1e-9, time.perf_counter() - t_gen0)

    # Split kept prefix (including pre-thinking / kept thinking), transition, and answer
    if ctrl.finished_thinking and rollback_offset is not None:
        pre_trans_len = rollback_offset - len(p_ids)
        kept_thinking = list(ctrl.committed_thinking_ids)
        applied_trans = tuple(
            generated[pre_trans_len : pre_trans_len + len(transition_ids)]
        )
        answer_ids = generated[pre_trans_len + len(transition_ids) :]
    else:
        kept_thinking = list(ctrl.committed_thinking_ids)
        applied_trans = ()
        answer_ids = []

    return TB160GenerationOutput(
        prompt_ids=p_ids,
        generated_ids=generated,
        kept_thinking_ids=kept_thinking,
        transition_ids=applied_trans,
        answer_ids=answer_ids,
        thinking_tokens_emitted=ctrl.thinking_tokens,
        thinking_tokens_rolled_back=ctrl.rolled_back_tokens,
        rolled_back=ctrl.rollback_count > 0,
        rollback_offset=rollback_offset,
        ttft_s=ttft_s,
        prompt_tps=prompt_tps,
        generation_tps=len(generated) / gen_elapsed,
        peak_memory_gb=mx.get_peak_memory() / 1e9,
        cache=cache,
        post_rollback_logits=post_rollback_logits,
    )
