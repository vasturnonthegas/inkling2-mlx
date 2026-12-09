"""Zero-copy slab KV caches and Metal 4 TensorOps Affine8/4 attention for Inkling 2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

import mlx.core as mx

from ..cache import CacheMemory, _BaseCache
from ..inkling.language import banded_additive_mask

_MPP_HEADER = (
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace mpp::tensor_ops;\n"
)

_SUPPORTED_BITS = (4, 8)
_SUPPORTED_GROUP_SIZES = (32, 64, 128)
_SUPPORTED_HEAD_DIMS = (32, 64, 128)

_METAL_OK: List[bool] = []
_NAX_OK: List[bool] = []

_QUANT_PREFILL_NAX_KERNELS: dict[bool, Any] = {}
_QUANT_DECODE_SPLITK_KERNELS: dict[bool, Any] = {}
_QUANT_REDUCE_KERNEL: List[Any] = []
_META_CACHE: dict[Tuple[int, ...], mx.array] = {}
_FLOAT_SCALAR_CACHE: dict[Tuple[float, ...], mx.array] = {}


def _gpu_ok() -> bool:
    if not _METAL_OK:
        _METAL_OK.append(bool(mx.metal.is_available()))
    return _METAL_OK[0] and mx.default_device() == mx.gpu


def _nax_ok() -> bool:
    """True when running on Apple M5 / Metal 4 TensorOps (applegpu_g17+)."""
    if not _gpu_ok():
        return False
    if not _NAX_OK:
        try:
            arch = str(mx.device_info().get("architecture", ""))
            gen_str = arch.removeprefix("applegpu_g")
            gen_digits = "".join(ch for ch in gen_str if ch.isdigit())
            _NAX_OK.append(bool(gen_digits) and int(gen_digits) >= 17)
        except Exception:
            _NAX_OK.append(False)
    return _NAX_OK[0]


def _align_up(value: int, step: int) -> int:
    if step <= 1:
        return int(value)
    return ((int(value) + step - 1) // step) * step


def _meta_array(*values: int) -> mx.array:
    key = tuple(int(v) for v in values)
    arr = _META_CACHE.get(key)
    if arr is None:
        if len(_META_CACHE) > 8192:
            _META_CACHE.clear()
        arr = mx.array(key, mx.int32)
        _META_CACHE[key] = arr
    return arr


def _scalar_f32_array(*values: float) -> mx.array:
    key = tuple(float(v) for v in values)
    arr = _FLOAT_SCALAR_CACHE.get(key)
    if arr is None:
        if len(_FLOAT_SCALAR_CACHE) > 256:
            _FLOAT_SCALAR_CACHE.clear()
        arr = mx.array(key, mx.float32)
        _FLOAT_SCALAR_CACHE[key] = arr
    return arr


@dataclass(frozen=True)
class _QuantSlab:
    """Immutable view over one sealed quantized K+V slab.

    K and V are stacked along axis 1 (``[B, 2 * H_kv, length, ...]``) so
    every token update needs only one ``mx.quantize`` dispatch and each
    sealed prefix shares its underlying Metal buffer zero-copy across CoW
    snapshots.
    """

    packed: mx.array
    scales: mx.array
    biases: mx.array
    length: int

    def slice_prefix(self, length: int) -> "_QuantSlab":
        if length == self.length:
            return self
        return _QuantSlab(
            packed=self.packed[:, :, :length, :],
            scales=self.scales[:, :, :length, :],
            biases=self.biases[:, :, :length, :],
            length=length,
        )

    @property
    def nbytes(self) -> int:
        return self.packed.nbytes + self.scales.nbytes + self.biases.nbytes


@dataclass(frozen=True)
class _KVSlab:
    """Immutable view over one sealed BF16/FP16 K+V slab."""

    kv: mx.array  # [B, 2 * H_kv, length, D]
    length: int

    def slice_prefix(self, length: int) -> "_KVSlab":
        if length == self.length:
            return self
        return _KVSlab(kv=self.kv[:, :, :length, :], length=length)

    @property
    def nbytes(self) -> int:
        return self.kv.nbytes


@dataclass(frozen=True)
class InklingQuantCowSnapshot:
    """Copy-on-write snapshot of an :class:`InklingQuantizedKVCache`."""

    slabs: Tuple[_QuantSlab, ...]
    offset: int
    group_size: int
    bits: int


@dataclass(frozen=True)
class InklingPagedCowSnapshot:
    """Copy-on-write snapshot of an :class:`InklingPagedKVCache`."""

    slabs: Tuple[_KVSlab, ...]
    offset: int


class InklingQuantizedKVCache(_BaseCache):
    """Zero-copy multi-slab Affine8 / Affine4 KV cache for Inkling 2 global layers.

    K and V are quantized together in a single ``mx.quantize`` call and written
    in-place into pre-allocated slabs. When a slab fills, it is sealed as a
    zero-copy view and a fresh tail slab is allocated — existing sealed prefix
    bytes are never copied during growth from 0 to 245K+ tokens, and CoW
    snapshots share immutable sealed prefix slabs across sessions at zero RAM
    cost.
    """

    step = 256

    def __init__(
        self,
        group_size: int = 64,
        bits: int = 8,
        initial_slab_tokens: int = 4096,
        max_slab_tokens: int = 65536,
    ):
        group_size = int(group_size)
        bits = int(bits)
        if bits not in _SUPPORTED_BITS:
            raise ValueError(
                f"InklingQuantizedKVCache supports bits in {_SUPPORTED_BITS}, got {bits}"
            )
        if group_size not in _SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"InklingQuantizedKVCache supports group_size in {_SUPPORTED_GROUP_SIZES}, got {group_size}"
            )
        self.group_size = group_size
        self.bits = bits
        self.initial_slab_tokens = max(
            self.step, _align_up(initial_slab_tokens, self.step)
        )
        self.max_slab_tokens = max(
            self.initial_slab_tokens, _align_up(max_slab_tokens, self.step)
        )
        self.offset = 0
        self._sealed: List[_QuantSlab] = []
        self._tail_packed: Optional[mx.array] = None
        self._tail_scales: Optional[mx.array] = None
        self._tail_biases: Optional[mx.array] = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False
        self._reserved_capacity = 0
        self._batch_size = 0
        self._n_kv_heads = 0
        self._head_dim = 0
        self._scale_dtype = mx.bfloat16

    def memory_profile(self, token_count: int) -> CacheMemory:
        size = self.nbytes
        if self.offset <= 0:
            bytes_per_tok = 0.0
        else:
            bytes_per_tok = size / max(1, self.offset)
        return CacheMemory(
            source_bytes=size,
            bytes_per_token=bytes_per_tok,
            step=self.step,
        )

    def _allocate_tail(
        self,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        scale_dtype,
        capacity: int,
    ) -> None:
        packed_dim = head_dim * self.bits // 32
        groups = head_dim // self.group_size
        kv_heads2 = 2 * n_kv_heads
        self._tail_packed = mx.zeros(
            (batch_size, kv_heads2, capacity, packed_dim), dtype=mx.uint32
        )
        self._tail_scales = mx.zeros(
            (batch_size, kv_heads2, capacity, groups), dtype=scale_dtype
        )
        self._tail_biases = mx.zeros(
            (batch_size, kv_heads2, capacity, groups), dtype=scale_dtype
        )
        self._tail_len = 0
        self._tail_cap = capacity
        self._tail_shared = False
        self._batch_size = batch_size
        self._n_kv_heads = n_kv_heads
        self._head_dim = head_dim
        self._scale_dtype = scale_dtype

    def _seal_tail(self) -> None:
        if self._tail_packed is not None and self._tail_len > 0:
            self._sealed.append(
                _QuantSlab(
                    packed=self._tail_packed[:, :, : self._tail_len, :],
                    scales=self._tail_scales[:, :, : self._tail_len, :],
                    biases=self._tail_biases[:, :, : self._tail_len, :],
                    length=self._tail_len,
                )
            )
        self._tail_packed = None
        self._tail_scales = None
        self._tail_biases = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False

    def reserve(
        self,
        min_capacity: int,
        *,
        batch_size: int = 1,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        dtype=None,
    ) -> Tuple[mx.array, ...]:
        needed = max(self.offset, int(min_capacity))
        self._reserved_capacity = max(
            self._reserved_capacity, _align_up(needed, self.step)
        )
        remaining = max(0, needed - self.offset)
        if remaining == 0:
            return ()
        if self._tail_packed is not None and not self._tail_shared:
            if self._tail_len + remaining <= self._tail_cap:
                return ()
            # If the cache has no data written to the tail yet, replace with
            # a larger single tail without touching sealed slabs.
            if self._tail_len == 0:
                cap = min(
                    self.max_slab_tokens,
                    max(self.initial_slab_tokens, _align_up(remaining, self.step)),
                )
                self._allocate_tail(
                    self._batch_size,
                    self._n_kv_heads,
                    self._head_dim,
                    self._scale_dtype,
                    cap,
                )
                return (self._tail_packed, self._tail_scales, self._tail_biases)
            return ()
        if (
            self._tail_packed is None
            and not self._sealed
            and n_kv_heads is not None
            and head_dim is not None
            and dtype is not None
        ):
            cap = min(
                self.max_slab_tokens,
                max(self.initial_slab_tokens, _align_up(needed, self.step)),
            )
            self._allocate_tail(batch_size, n_kv_heads, head_dim, dtype, cap)
            return (self._tail_packed, self._tail_scales, self._tail_biases)
        return ()

    def prefix_cache_reserve(self, min_capacity_tokens: int):
        return self.reserve(min_capacity_tokens)

    def _next_slab_capacity(self, needed: int) -> int:
        if self._tail_cap > 0:
            target = max(self._tail_cap * 2, needed)
        elif self._reserved_capacity > self.offset:
            target = max(self._reserved_capacity - self.offset, needed)
        else:
            target = max(self.initial_slab_tokens, needed)
        target = _align_up(target, self.step)
        return min(self.max_slab_tokens, max(target, _align_up(needed, self.step)))

    def _append_quantized(
        self, q_packed: mx.array, q_scales: mx.array, q_biases: mx.array
    ) -> None:
        batch_size, kv_heads2, num_steps, _ = q_packed.shape
        n_kv_heads = kv_heads2 // 2
        head_dim = q_scales.shape[-1] * self.group_size
        pos = 0
        while pos < num_steps:
            if self._tail_packed is None or self._tail_shared:
                if self._tail_shared:
                    self._seal_tail()
                cap = self._next_slab_capacity(num_steps - pos)
                self._allocate_tail(
                    batch_size, n_kv_heads, head_dim, q_scales.dtype, cap
                )
            avail = self._tail_cap - self._tail_len
            if avail <= 0:
                self._seal_tail()
                cap = self._next_slab_capacity(num_steps - pos)
                self._allocate_tail(
                    batch_size, n_kv_heads, head_dim, q_scales.dtype, cap
                )
                avail = self._tail_cap
            take = min(avail, num_steps - pos)
            dst_start = self._tail_len
            dst_end = dst_start + take
            self._tail_packed[:, :, dst_start:dst_end, :] = q_packed[
                :, :, pos : pos + take, :
            ]
            self._tail_scales[:, :, dst_start:dst_end, :] = q_scales[
                :, :, pos : pos + take, :
            ]
            self._tail_biases[:, :, dst_start:dst_end, :] = q_biases[
                :, :, pos : pos + take, :
            ]
            self._tail_len = dst_end
            pos += take
        self.offset += num_steps

    def update(self, keys: mx.array, values: mx.array) -> int:
        """Quantize ``keys`` and ``values`` together and append without copying old slabs."""
        kv_cat = mx.concatenate([keys, values], axis=1)
        q_packed, q_scales, q_biases = mx.quantize(
            kv_cat, group_size=self.group_size, bits=self.bits, mode="affine"
        )
        self._append_quantized(q_packed, q_scales, q_biases)
        return self.offset

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        self.update(keys, values)
        return self.active_slabs()

    def active_slabs(self) -> List[_QuantSlab]:
        slabs = list(self._sealed)
        if self._tail_packed is not None and self._tail_len > 0:
            slabs.append(
                _QuantSlab(
                    packed=self._tail_packed[:, :, : self._tail_len, :],
                    scales=self._tail_scales[:, :, : self._tail_len, :],
                    biases=self._tail_biases[:, :, : self._tail_len, :],
                    length=self._tail_len,
                )
            )
        return slabs

    def cow_snapshot(self) -> InklingQuantCowSnapshot:
        """Return a zero-copy CoW snapshot sharing all sealed prefix slabs."""
        if self._tail_packed is not None and self._tail_len > 0:
            self._seal_tail()
        return InklingQuantCowSnapshot(
            slabs=tuple(self._sealed),
            offset=self.offset,
            group_size=self.group_size,
            bits=self.bits,
        )

    def restore_cow_snapshot(self, snapshot: InklingQuantCowSnapshot) -> None:
        """Restore a CoW snapshot without copying sealed prefix slabs."""
        self.group_size = int(snapshot.group_size)
        self.bits = int(snapshot.bits)
        self._sealed = list(snapshot.slabs)
        self.offset = int(snapshot.offset)
        self._tail_packed = None
        self._tail_scales = None
        self._tail_biases = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False
        if self._sealed:
            last = self._sealed[-1]
            self._batch_size = int(last.packed.shape[0])
            self._n_kv_heads = int(last.packed.shape[1]) // 2
            self._head_dim = int(last.scales.shape[-1]) * self.group_size
            self._scale_dtype = last.scales.dtype

    def trim(self, n: int) -> int:
        drop = min(self.offset, max(0, int(n)))
        if drop == 0:
            return 0
        rem = drop
        if self._tail_len > 0:
            take = min(rem, self._tail_len)
            self._tail_len -= take
            rem -= take
            if self._tail_len == 0:
                self._tail_shared = False
        while rem > 0 and self._sealed:
            last = self._sealed.pop()
            if rem < last.length:
                self._sealed.append(last.slice_prefix(last.length - rem))
                rem = 0
            else:
                rem -= last.length
        self.offset -= drop
        return drop

    def is_trimmable(self) -> bool:
        return True

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        total = 0
        seen: set[int] = set()
        for slab in self._sealed:
            for arr in (slab.packed, slab.scales, slab.biases):
                if id(arr) not in seen:
                    seen.add(id(arr))
                    total += arr.nbytes
        if self._tail_packed is not None:
            for arr in (self._tail_packed, self._tail_scales, self._tail_biases):
                if id(arr) not in seen:
                    seen.add(id(arr))
                    total += arr.nbytes
        return total

    def _packed_kv_tuples(self):
        slabs = self.active_slabs()
        if not slabs:
            return None, None
        if len(slabs) == 1:
            s = slabs[0]
            h = self._n_kv_heads or int(s.packed.shape[1]) // 2
            k_tup = (s.packed[:, :h], s.scales[:, :h], s.biases[:, :h])
            v_tup = (s.packed[:, h:], s.scales[:, h:], s.biases[:, h:])
            return k_tup, v_tup
        h = self._n_kv_heads or int(slabs[0].packed.shape[1]) // 2
        packed = mx.concatenate([s.packed for s in slabs], axis=2)
        scales = mx.concatenate([s.scales for s in slabs], axis=2)
        biases = mx.concatenate([s.biases for s in slabs], axis=2)
        return (
            (packed[:, :h], scales[:, :h], biases[:, :h]),
            (packed[:, h:], scales[:, h:], biases[:, h:]),
        )

    @property
    def state(self):
        slabs = self.active_slabs()
        return [(s.packed, s.scales, s.biases) for s in slabs]

    @state.setter
    def state(self, v):
        self._sealed = []
        self._tail_packed = None
        self._tail_scales = None
        self._tail_biases = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False
        self.offset = 0
        if not v:
            return
        for packed, scales, biases in v:
            length = int(packed.shape[2])
            if length <= 0:
                continue
            self._sealed.append(
                _QuantSlab(packed=packed, scales=scales, biases=biases, length=length)
            )
            self.offset += length
            self._batch_size = int(packed.shape[0])
            self._n_kv_heads = int(packed.shape[1]) // 2
            self._head_dim = int(scales.shape[-1]) * self.group_size
            self._scale_dtype = scales.dtype

    @property
    def meta_state(self):
        return (
            str(self.offset),
            str(self.group_size),
            str(self.bits),
            str(self.initial_slab_tokens),
            str(self.max_slab_tokens),
        )

    @meta_state.setter
    def meta_state(self, v):
        vals = [int(x) for x in v]
        self.offset, self.group_size, self.bits = vals[:3]
        self.initial_slab_tokens = vals[3] if len(vals) > 3 else 4096
        self.max_slab_tokens = vals[4] if len(vals) > 4 else 65536

    @classmethod
    def from_state(cls, state, meta_state):
        vals = [int(x) for x in meta_state]
        obj = cls(
            group_size=vals[1],
            bits=vals[2],
            initial_slab_tokens=vals[3] if len(vals) > 3 else 4096,
            max_slab_tokens=vals[4] if len(vals) > 4 else 65536,
        )
        obj.state = state
        obj.meta_state = meta_state
        return obj

    def prefix_cache_snapshot(self):
        return {
            "state": self.state,
            "meta_state": self.meta_state,
        }

    def prefix_cache_restore(self, snapshot):
        vals = [int(x) for x in snapshot["meta_state"]]
        self.__init__(
            group_size=vals[1],
            bits=vals[2],
            initial_slab_tokens=vals[3] if len(vals) > 3 else 4096,
            max_slab_tokens=vals[4] if len(vals) > 4 else 65536,
        )
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def dequantize_kv(self) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        """Dequantize all active slabs into dense ``[B, H_kv, S, D]`` arrays."""
        if self.offset == 0:
            return None, None
        slabs = self.active_slabs()
        h = self._n_kv_heads or int(slabs[0].packed.shape[1]) // 2
        deq_parts = [
            mx.dequantize(
                mx.contiguous(s.packed),
                mx.contiguous(s.scales),
                mx.contiguous(s.biases),
                group_size=self.group_size,
                bits=self.bits,
                mode="affine",
            )
            for s in slabs
        ]
        full = (
            deq_parts[0] if len(deq_parts) == 1 else mx.concatenate(deq_parts, axis=2)
        )
        return full[:, :h], full[:, h:]

    def dequantize_for_apc(self):
        return self.dequantize_kv()

    @classmethod
    def from_kv_cache(
        cls, kv_cache, group_size: int = 64, bits: int = 8
    ) -> "InklingQuantizedKVCache":
        out = cls(group_size=group_size, bits=bits)
        if kv_cache is None or kv_cache.empty():
            return out
        k, v = kv_cache.state
        if k is not None and k.shape[2] > 0:
            out.update(k, v)
        return out


class InklingPagedKVCache(_BaseCache):
    """Zero-copy multi-slab BF16/FP16 KV cache for Inkling 2 global layers."""

    step = 256

    def __init__(
        self,
        initial_slab_tokens: int = 4096,
        max_slab_tokens: int = 65536,
    ):
        self.initial_slab_tokens = max(
            self.step, _align_up(initial_slab_tokens, self.step)
        )
        self.max_slab_tokens = max(
            self.initial_slab_tokens, _align_up(max_slab_tokens, self.step)
        )
        self.offset = 0
        self._sealed: List[_KVSlab] = []
        self._tail_kv: Optional[mx.array] = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False
        self._reserved_capacity = 0
        self._batch_size = 0
        self._n_kv_heads = 0
        self._head_dim = 0
        self._dtype = mx.bfloat16

    def memory_profile(self, token_count: int) -> CacheMemory:
        size = self.nbytes
        bytes_per_tok = size / max(1, self.offset) if self.offset > 0 else 0.0
        return CacheMemory(
            source_bytes=size, bytes_per_token=bytes_per_tok, step=self.step
        )

    def _allocate_tail(
        self, batch_size: int, n_kv_heads: int, head_dim: int, dtype, capacity: int
    ) -> None:
        self._tail_kv = mx.zeros(
            (batch_size, 2 * n_kv_heads, capacity, head_dim), dtype=dtype
        )
        self._tail_len = 0
        self._tail_cap = capacity
        self._tail_shared = False
        self._batch_size = batch_size
        self._n_kv_heads = n_kv_heads
        self._head_dim = head_dim
        self._dtype = dtype

    def _seal_tail(self) -> None:
        if self._tail_kv is not None and self._tail_len > 0:
            self._sealed.append(
                _KVSlab(
                    kv=self._tail_kv[:, :, : self._tail_len, :], length=self._tail_len
                )
            )
        self._tail_kv = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False

    def reserve(
        self,
        min_capacity: int,
        *,
        batch_size: int = 1,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        dtype=None,
    ) -> Tuple[mx.array, ...]:
        needed = max(self.offset, int(min_capacity))
        self._reserved_capacity = max(
            self._reserved_capacity, _align_up(needed, self.step)
        )
        remaining = max(0, needed - self.offset)
        if remaining == 0:
            return ()
        if self._tail_kv is not None and not self._tail_shared:
            if self._tail_len + remaining <= self._tail_cap:
                return ()
            if self._tail_len == 0:
                cap = min(
                    self.max_slab_tokens,
                    max(self.initial_slab_tokens, _align_up(remaining, self.step)),
                )
                self._allocate_tail(
                    self._batch_size, self._n_kv_heads, self._head_dim, self._dtype, cap
                )
                return (self._tail_kv,)
            return ()
        if (
            self._tail_kv is None
            and not self._sealed
            and n_kv_heads is not None
            and head_dim is not None
            and dtype is not None
        ):
            cap = min(
                self.max_slab_tokens,
                max(self.initial_slab_tokens, _align_up(needed, self.step)),
            )
            self._allocate_tail(batch_size, n_kv_heads, head_dim, dtype, cap)
            return (self._tail_kv,)
        return ()

    def prefix_cache_reserve(self, min_capacity_tokens: int):
        return self.reserve(min_capacity_tokens)

    def _next_slab_capacity(self, needed: int) -> int:
        if self._tail_cap > 0:
            target = max(self._tail_cap * 2, needed)
        elif self._reserved_capacity > self.offset:
            target = max(self._reserved_capacity - self.offset, needed)
        else:
            target = max(self.initial_slab_tokens, needed)
        target = _align_up(target, self.step)
        return min(self.max_slab_tokens, max(target, _align_up(needed, self.step)))

    def update(self, keys: mx.array, values: mx.array) -> int:
        batch_size, n_kv_heads, num_steps, head_dim = keys.shape
        kv_cat = mx.concatenate([keys, values], axis=1)
        pos = 0
        while pos < num_steps:
            if self._tail_kv is None or self._tail_shared:
                if self._tail_shared:
                    self._seal_tail()
                cap = self._next_slab_capacity(num_steps - pos)
                self._allocate_tail(batch_size, n_kv_heads, head_dim, keys.dtype, cap)
            avail = self._tail_cap - self._tail_len
            if avail <= 0:
                self._seal_tail()
                cap = self._next_slab_capacity(num_steps - pos)
                self._allocate_tail(batch_size, n_kv_heads, head_dim, keys.dtype, cap)
                avail = self._tail_cap
            take = min(avail, num_steps - pos)
            dst_start = self._tail_len
            dst_end = dst_start + take
            self._tail_kv[:, :, dst_start:dst_end, :] = kv_cat[
                :, :, pos : pos + take, :
            ]
            self._tail_len = dst_end
            pos += take
        self.offset += num_steps
        return self.offset

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        self.update(keys, values)
        return self.kv_arrays()

    def active_slabs(self) -> List[_KVSlab]:
        slabs = list(self._sealed)
        if self._tail_kv is not None and self._tail_len > 0:
            slabs.append(
                _KVSlab(
                    kv=self._tail_kv[:, :, : self._tail_len, :], length=self._tail_len
                )
            )
        return slabs

    def kv_arrays(self) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        slabs = self.active_slabs()
        if not slabs:
            return None, None
        h = self._n_kv_heads or int(slabs[0].kv.shape[1]) // 2
        full = (
            slabs[0].kv
            if len(slabs) == 1
            else mx.concatenate([s.kv for s in slabs], axis=2)
        )
        return full[:, :h], full[:, h:]

    def cow_snapshot(self) -> InklingPagedCowSnapshot:
        if self._tail_kv is not None and self._tail_len > 0:
            self._seal_tail()
        return InklingPagedCowSnapshot(slabs=tuple(self._sealed), offset=self.offset)

    def restore_cow_snapshot(self, snapshot: InklingPagedCowSnapshot) -> None:
        self._sealed = list(snapshot.slabs)
        self.offset = int(snapshot.offset)
        self._tail_kv = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False
        if self._sealed:
            last = self._sealed[-1]
            self._batch_size = int(last.kv.shape[0])
            self._n_kv_heads = int(last.kv.shape[1]) // 2
            self._head_dim = int(last.kv.shape[3])
            self._dtype = last.kv.dtype

    def trim(self, n: int) -> int:
        drop = min(self.offset, max(0, int(n)))
        if drop == 0:
            return 0
        rem = drop
        if self._tail_len > 0:
            take = min(rem, self._tail_len)
            self._tail_len -= take
            rem -= take
            if self._tail_len == 0:
                self._tail_shared = False
        while rem > 0 and self._sealed:
            last = self._sealed.pop()
            if rem < last.length:
                self._sealed.append(last.slice_prefix(last.length - rem))
                rem = 0
            else:
                rem -= last.length
        self.offset -= drop
        return drop

    def is_trimmable(self) -> bool:
        return True

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        total = 0
        seen: set[int] = set()
        for slab in self._sealed:
            if id(slab.kv) not in seen:
                seen.add(id(slab.kv))
                total += slab.kv.nbytes
        if self._tail_kv is not None and id(self._tail_kv) not in seen:
            total += self._tail_kv.nbytes
        return total

    def to_quantized(
        self, group_size: int = 64, bits: int = 4
    ) -> InklingQuantizedKVCache:
        qcache = InklingQuantizedKVCache(
            group_size=group_size,
            bits=bits,
            initial_slab_tokens=self.initial_slab_tokens,
            max_slab_tokens=self.max_slab_tokens,
        )
        for slab in self.active_slabs():
            qp, qs, qb = mx.quantize(
                mx.contiguous(slab.kv), group_size=group_size, bits=bits, mode="affine"
            )
            qcache._append_quantized(qp, qs, qb)
        return qcache

    @property
    def state(self):
        return [s.kv for s in self.active_slabs()]

    @state.setter
    def state(self, v):
        self._sealed = []
        self._tail_kv = None
        self._tail_len = 0
        self._tail_cap = 0
        self._tail_shared = False
        self.offset = 0
        if not v:
            return
        for kv in v:
            length = int(kv.shape[2])
            if length <= 0:
                continue
            self._sealed.append(_KVSlab(kv=kv, length=length))
            self.offset += length
            self._batch_size = int(kv.shape[0])
            self._n_kv_heads = int(kv.shape[1]) // 2
            self._head_dim = int(kv.shape[3])
            self._dtype = kv.dtype

    @property
    def meta_state(self):
        return (
            str(self.offset),
            str(self.initial_slab_tokens),
            str(self.max_slab_tokens),
        )

    @meta_state.setter
    def meta_state(self, v):
        vals = [int(x) for x in v]
        self.offset = vals[0]
        self.initial_slab_tokens = vals[1] if len(vals) > 1 else 4096
        self.max_slab_tokens = vals[2] if len(vals) > 2 else 65536

    @classmethod
    def from_state(cls, state, meta_state):
        vals = [int(x) for x in meta_state]
        obj = cls(
            initial_slab_tokens=vals[1] if len(vals) > 1 else 4096,
            max_slab_tokens=vals[2] if len(vals) > 2 else 65536,
        )
        obj.state = state
        obj.meta_state = meta_state
        return obj

    def prefix_cache_snapshot(self):
        return {"state": self.state, "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot):
        vals = [int(x) for x in snapshot["meta_state"]]
        self.__init__(
            initial_slab_tokens=vals[1] if len(vals) > 1 else 4096,
            max_slab_tokens=vals[2] if len(vals) > 2 else 65536,
        )
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]


# ---------------------------------------------------------------------------
# Metal 4 mpp::tensor_ops Prefill Kernel (Affine8 / Affine4 / BF16 zero-mask)
# ---------------------------------------------------------------------------

_NAX_PREFILL_SRC = r"""
    constexpr int kU = 16;
    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int TK = 2;
    constexpr int TD = HEAD_DIM / kU;
    constexpr int LD_SH = HEAD_DIM + 8;
    constexpr int GROUPS = HEAD_DIM / GS;
    constexpr int NT = 32 * G;

    const int B = q_shape[0];
    const int HQ = q_shape[1];
    const int LQ = q_shape[2];
    const int HKV = HQ / G;

    const int total_S = meta[0];
    const int slab_start = meta[1];
    const int slab_len = meta[2];
    const int sliding = meta[3];

    const int q_blk = (int)threadgroup_position_in_grid.x;
    const int kv_h = (int)threadgroup_position_in_grid.y;
    const int b = (int)threadgroup_position_in_grid.z;
    const int q_base = q_blk * BQ;
    if (b >= B || kv_h >= HKV || q_base >= LQ) return;

    const int sg = (int)simdgroup_index_in_threadgroup;
    const int lane = (int)thread_index_in_simdgroup;
    const int tid = sg * 32 + lane;
    const int h_q = kv_h * G + sg;

    const short qid = (short)(lane >> 2);
    const short sm = (short)((qid & 4) | ((lane >> 1) & 3));
    const short sn = (short)(((qid & 2) | (lane & 1)) * 4);

    // Log2 scale matching MLX steel_attention_nax.h
    const float scale2 = sc_arr[0] * 1.44269504089f;

    // Load Q [16, HEAD_DIM] into per-simdgroup registers once
    vec<T, 8> q_reg[TD];
    const size_t q_head_off = (size_t)b * q_strides[0] + (size_t)h_q * q_strides[1];
    for (int id = 0; id < TD; ++id) {
        const int col0 = id * kU + (int)sn;
        for (int ii = 0; ii < 2; ++ii) {
            const int qr = q_base + ii * 8 + (int)sm;
            if (qr < LQ) {
                const size_t q_row_off = q_head_off + (size_t)qr * q_strides[2];
                for (int jj = 0; jj < 4; ++jj) {
                    q_reg[id][ii * 4 + jj] = T(float(q[q_row_off + (size_t)(col0 + jj) * q_strides[3]]) * scale2);
                }
            } else {
                for (int jj = 0; jj < 4; ++jj) q_reg[id][ii * 4 + jj] = T(0);
            }
        }
    }

    // Stage r [G, 16, D_REL] for fused 1024-band relative bias (0 DRAM mask!)
    threadgroup float r_sh[G][16][D_REL];
    for (int idx = lane; idx < 16 * D_REL; idx += 32) {
        int qr_local = idx / D_REL;
        int dr = idx % D_REL;
        int qr = q_base + qr_local;
        float rv = 0.0f;
        if (qr < LQ) {
            rv = float(r[(size_t)b * r_strides[0] + (size_t)qr * r_strides[1]
                         + (size_t)h_q * r_strides[2] + (size_t)dr * r_strides[3]]);
        }
        r_sh[sg][qr_local][dr] = rv;
    }

    // Shared staging tile for dequantized K or V [32, HEAD_DIM] (padded LD_SH)
    threadgroup T kv_sh[BK * LD_SH];

    // Online softmax accumulators (Otile in float registers)
    vec<float, 8> o_reg[TD];
    for (int id = 0; id < TD; ++id) o_reg[id] = vec<float, 8>(0.0f);

    float max_s[2];
    float sum_s[2];
    if (APPLY_SINK) {
        for (int ii = 0; ii < 2; ++ii) {
            int qr = q_base + ii * 8 + (int)sm;
            if (qr < LQ) {
                float sv = float(sinks[(size_t)b * sinks_strides[0]
                                       + (size_t)qr * sinks_strides[1]
                                       + (size_t)h_q * sinks_strides[2]]);
                max_s[ii] = sv * 1.44269504089f;
                sum_s[ii] = 1.0f;
            } else {
                max_s[ii] = -1e30f;
                sum_s[ii] = 0.0f;
            }
        }
    } else {
        max_s[0] = -1e30f; max_s[1] = -1e30f;
        sum_s[0] = 0.0f;   sum_s[1] = 0.0f;
    }

    const int q_min_abs = (total_S - LQ) + q_base;
    const int q_max_abs = (total_S - LQ) + min(LQ, q_base + BQ) - 1;
    // Causal upper bound in this slab: key <= q_max_abs
    int k_hi = min(slab_len, max(0, q_max_abs - slab_start + 1));
    int k_lo = 0;
    if (sliding > 0) {
        int min_k_abs = max(0, q_min_abs - sliding + 1);
        k_lo = max(0, min_k_abs - slab_start);
    }
    const int kb_start = k_lo / BK;
    const int kb_end = (k_hi + BK - 1) / BK;

    const size_t k_pk_base = (size_t)b * pk_strides[0] + (size_t)kv_h * pk_strides[1];
    const size_t v_pk_base = (size_t)b * pk_strides[0] + (size_t)(kv_h + HKV) * pk_strides[1];
    const size_t k_sc_base = (size_t)b * sc_strides[0] + (size_t)kv_h * sc_strides[1];
    const size_t v_sc_base = (size_t)b * sc_strides[0] + (size_t)(kv_h + HKV) * sc_strides[1];
    const size_t k_bi_base = (size_t)b * bi_strides[0] + (size_t)kv_h * bi_strides[1];
    const size_t v_bi_base = (size_t)b * bi_strides[0] + (size_t)(kv_h + HKV) * bi_strides[1];

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> qk_op;
    matmul2d<desc_pv, execution_simdgroup> pv_op;

    const int q0_abs = (total_S - LQ) + q_base + (int)sm;
    const int q1_abs = q0_abs + 8;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int k_tile_off = kb * BK;

        // 1) Cooperatively dequantize K tile [32, HEAD_DIM] into kv_sh
        if (BITS == 8) {
            constexpr int WPT = HEAD_DIM / 4; // 32 uint32 words per row
            for (int idx = tid; idx < BK * WPT; idx += NT) {
                int kt = idx / WPT;
                int w = idx % WPT;
                int k_slab = k_tile_off + kt;
                int d0 = w * 4;
                if (k_slab < slab_len) {
                    int g = d0 / GS;
                    uint word = pk[k_pk_base + (size_t)k_slab * pk_strides[2] + (size_t)w * pk_strides[3]];
                    float scv = float(sc[k_sc_base + (size_t)k_slab * sc_strides[2] + (size_t)g * sc_strides[3]]);
                    float biv = float(bi[k_bi_base + (size_t)k_slab * bi_strides[2] + (size_t)g * bi_strides[3]]);
                    threadgroup T* dst = kv_sh + kt * LD_SH + d0;
                    dst[0] = T(scv * float(word & 0xFFu) + biv);
                    dst[1] = T(scv * float((word >> 8) & 0xFFu) + biv);
                    dst[2] = T(scv * float((word >> 16) & 0xFFu) + biv);
                    dst[3] = T(scv * float((word >> 24) & 0xFFu) + biv);
                } else {
                    threadgroup T* dst = kv_sh + kt * LD_SH + d0;
                    dst[0] = T(0); dst[1] = T(0); dst[2] = T(0); dst[3] = T(0);
                }
            }
        } else if (BITS == 4) {
            constexpr int WPT = HEAD_DIM / 8; // 16 uint32 words per row
            for (int idx = tid; idx < BK * WPT; idx += NT) {
                int kt = idx / WPT;
                int w = idx % WPT;
                int k_slab = k_tile_off + kt;
                int d0 = w * 8;
                threadgroup T* dst = kv_sh + kt * LD_SH + d0;
                if (k_slab < slab_len) {
                    int g = d0 / GS;
                    uint word = pk[k_pk_base + (size_t)k_slab * pk_strides[2] + (size_t)w * pk_strides[3]];
                    float scv = float(sc[k_sc_base + (size_t)k_slab * sc_strides[2] + (size_t)g * sc_strides[3]]);
                    float biv = float(bi[k_bi_base + (size_t)k_slab * bi_strides[2] + (size_t)g * bi_strides[3]]);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        dst[c] = T(scv * float((word >> (4 * c)) & 0xFu) + biv);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) dst[c] = T(0);
                }
            }
        } else {
            // BF16 direct copy from stacked [B, 2*HKV, slab_len, HEAD_DIM]
            constexpr int PPT = HEAD_DIM / 4; // 32 chunks of 4 bfloat16s
            for (int idx = tid; idx < BK * PPT; idx += NT) {
                int kt = idx / PPT;
                int p = idx % PPT;
                int k_slab = k_tile_off + kt;
                int d0 = p * 4;
                threadgroup T* dst = kv_sh + kt * LD_SH + d0;
                if (k_slab < slab_len) {
                    const size_t k_row = k_sc_base + (size_t)k_slab * sc_strides[2] + (size_t)d0 * sc_strides[3];
                    dst[0] = sc[k_row + (size_t)0 * sc_strides[3]];
                    dst[1] = sc[k_row + (size_t)1 * sc_strides[3]];
                    dst[2] = sc[k_row + (size_t)2 * sc_strides[3]];
                    dst[3] = sc[k_row + (size_t)3 * sc_strides[3]];
                } else {
                    dst[0] = T(0); dst[1] = T(0); dst[2] = T(0); dst[3] = T(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) S = Q @ K^T via Metal 4 mpp::tensor_ops::matmul2d (16x32)
        auto ct_a = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto ct_b = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto ct_s = qk_op.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
        for (int i = 0; i < 16; ++i) ct_s[i] = 0.0f;

        for (int id = 0; id < TD; ++id) {
            const int d0 = id * kU + (int)sn;
            for (int i = 0; i < 8; ++i) ct_a[i] = q_reg[id][i];
            for (int ii = 0; ii < 2; ++ii) {
                const int kt0 = ii * 8 + (int)sm;
                const int kt1 = 16 + kt0;
                for (int jj = 0; jj < 4; ++jj) {
                    ct_b[ii * 4 + jj] = kv_sh[kt0 * LD_SH + d0 + jj];
                    ct_b[8 + ii * 4 + jj] = kv_sh[kt1 * LD_SH + d0 + jj];
                }
            }
            qk_op.run(ct_a, ct_b, ct_s);
        }

        // 3) Fused causal + sliding + 1024-band relative bias (skipped when dist >= REL_EXTENT!)
        const int k_tile_max_abs = slab_start + min(slab_len - 1, k_tile_off + BK - 1);
        const bool all_far = (k_tile_off + BK <= slab_len)
            && (sliding == 0)
            && ((q_min_abs - k_tile_max_abs) >= REL_EXTENT);

        if (!all_far) {
            for (int ik = 0; ik < TK; ++ik) {
                for (int ii = 0; ii < 2; ++ii) {
                    int qr_local = ii * 8 + (int)sm;
                    int q_abs = (ii == 0) ? q0_abs : q1_abs;
                    for (int jj = 0; jj < 4; ++jj) {
                        int k_slab = k_tile_off + ik * kU + (int)sn + jj;
                        int k_abs = slab_start + k_slab;
                        int dist = q_abs - k_abs;
                        int loc = ik * 8 + ii * 4 + jj;
                        if (k_slab >= slab_len || dist < 0 || (sliding > 0 && dist >= sliding)) {
                            ct_s[loc] = -1e30f;
                        } else if (dist < REL_EXTENT) {
                            float rb = 0.0f;
                            for (int dr = 0; dr < D_REL; ++dr) {
                                rb += r_sh[sg][qr_local][dr]
                                    * float(rel_proj[(size_t)dr * rel_proj_strides[0]
                                                     + (size_t)dist * rel_proj_strides[1]]);
                            }
                            ct_s[loc] += 1.44269504089f * float(T(rb));
                        }
                    }
                }
            }
        }

        // 4) Online softmax across [0..31] key columns
        float row_max[2];
        for (int ii = 0; ii < 2; ++ii) {
            float m = max_s[ii];
            for (int ik = 0; ik < TK; ++ik) {
                int base = ik * 8 + ii * 4;
                m = max(m, max(max(ct_s[base + 0], ct_s[base + 1]),
                               max(ct_s[base + 2], ct_s[base + 3])));
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            row_max[ii] = m;
        }

        float row_sum[2];
        float factor[2];
        for (int ii = 0; ii < 2; ++ii) {
            bool any_valid = (row_max[ii] > -1e20f);
            float m = row_max[ii];
            float f = any_valid ? fast::exp2(max_s[ii] - m) : 1.0f;
            factor[ii] = f;
            if (any_valid) max_s[ii] = m;
            float ps = 0.0f;
            if (any_valid) {
                for (int ik = 0; ik < TK; ++ik) {
                    int base = ik * 8 + ii * 4;
                    for (int jj = 0; jj < 4; ++jj) {
                        float e = fast::exp2(ct_s[base + jj] - m);
                        ct_s[base + jj] = e;
                        ps += e;
                    }
                }
                ps += simd_shuffle_xor(ps, ushort(1));
                ps += simd_shuffle_xor(ps, ushort(8));
                sum_s[ii] = sum_s[ii] * f + ps;
            } else {
                for (int ik = 0; ik < TK; ++ik) {
                    int base = ik * 8 + ii * 4;
                    for (int jj = 0; jj < 4; ++jj) ct_s[base + jj] = 0.0f;
                }
            }
            row_sum[ii] = sum_s[ii];
            for (int id = 0; id < TD; ++id) {
                for (int jj = 0; jj < 4; ++jj) o_reg[id][ii * 4 + jj] *= f;
            }
        }
        (void)row_sum;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5) Cooperatively dequantize V tile [32, HEAD_DIM] into kv_sh
        if (BITS == 8) {
            constexpr int WPT = HEAD_DIM / 4;
            for (int idx = tid; idx < BK * WPT; idx += NT) {
                int kt = idx / WPT;
                int w = idx % WPT;
                int k_slab = k_tile_off + kt;
                int d0 = w * 4;
                threadgroup T* dst = kv_sh + kt * LD_SH + d0;
                if (k_slab < slab_len) {
                    int g = d0 / GS;
                    uint word = pk[v_pk_base + (size_t)k_slab * pk_strides[2] + (size_t)w * pk_strides[3]];
                    float scv = float(sc[v_sc_base + (size_t)k_slab * sc_strides[2] + (size_t)g * sc_strides[3]]);
                    float biv = float(bi[v_bi_base + (size_t)k_slab * bi_strides[2] + (size_t)g * bi_strides[3]]);
                    dst[0] = T(scv * float(word & 0xFFu) + biv);
                    dst[1] = T(scv * float((word >> 8) & 0xFFu) + biv);
                    dst[2] = T(scv * float((word >> 16) & 0xFFu) + biv);
                    dst[3] = T(scv * float((word >> 24) & 0xFFu) + biv);
                } else {
                    dst[0] = T(0); dst[1] = T(0); dst[2] = T(0); dst[3] = T(0);
                }
            }
        } else if (BITS == 4) {
            constexpr int WPT = HEAD_DIM / 8;
            for (int idx = tid; idx < BK * WPT; idx += NT) {
                int kt = idx / WPT;
                int w = idx % WPT;
                int k_slab = k_tile_off + kt;
                int d0 = w * 8;
                threadgroup T* dst = kv_sh + kt * LD_SH + d0;
                if (k_slab < slab_len) {
                    int g = d0 / GS;
                    uint word = pk[v_pk_base + (size_t)k_slab * pk_strides[2] + (size_t)w * pk_strides[3]];
                    float scv = float(sc[v_sc_base + (size_t)k_slab * sc_strides[2] + (size_t)g * sc_strides[3]]);
                    float biv = float(bi[v_bi_base + (size_t)k_slab * bi_strides[2] + (size_t)g * bi_strides[3]]);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        dst[c] = T(scv * float((word >> (4 * c)) & 0xFu) + biv);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) dst[c] = T(0);
                }
            }
        } else {
            // BF16 direct copy from V input (`bi` [B, HKV, slab_len, HEAD_DIM])
            constexpr int PPT = HEAD_DIM / 4;
            for (int idx = tid; idx < BK * PPT; idx += NT) {
                int kt = idx / PPT;
                int p = idx % PPT;
                int k_slab = k_tile_off + kt;
                int d0 = p * 4;
                threadgroup T* dst = kv_sh + kt * LD_SH + d0;
                if (k_slab < slab_len) {
                    const size_t v_row = k_bi_base + (size_t)k_slab * bi_strides[2] + (size_t)d0 * bi_strides[3];
                    dst[0] = bi[v_row + (size_t)0 * bi_strides[3]];
                    dst[1] = bi[v_row + (size_t)1 * bi_strides[3]];
                    dst[2] = bi[v_row + (size_t)2 * bi_strides[3]];
                    dst[3] = bi[v_row + (size_t)3 * bi_strides[3]];
                } else {
                    dst[0] = T(0); dst[1] = T(0); dst[2] = T(0); dst[3] = T(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6) O += P @ V via Metal 4 mpp::tensor_ops::matmul2d (float P * T V -> float O)
        auto ct_p = pv_op.template get_left_input_cooperative_tensor<float, T, float>();
        auto ct_v = pv_op.template get_right_input_cooperative_tensor<float, T, float>();
        auto ct_o = pv_op.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(ct_p)>, remove_addrspace_t<decltype(ct_v)>, float>();

        for (int id = 0; id < TD; id += 2) {
            for (int i = 0; i < 8; ++i) {
                ct_o[i] = o_reg[id][i];
                ct_o[8 + i] = o_reg[id + 1][i];
            }
            for (int ik = 0; ik < TK; ++ik) {
                for (int i = 0; i < 8; ++i) ct_p[i] = ct_s[ik * 8 + i];
                const int d0 = id * kU + (int)sn;
                const int d1 = (id + 1) * kU + (int)sn;
                for (int ii = 0; ii < 2; ++ii) {
                    const int kt = ik * kU + ii * 8 + (int)sm;
                    for (int jj = 0; jj < 4; ++jj) {
                        ct_v[ii * 4 + jj] = kv_sh[kt * LD_SH + d0 + jj];
                        ct_v[8 + ii * 4 + jj] = kv_sh[kt * LD_SH + d1 + jj];
                    }
                }
                pv_op.run(ct_p, ct_v, ct_o);
            }
            for (int i = 0; i < 8; ++i) {
                o_reg[id][i] = ct_o[i];
                o_reg[id + 1][i] = ct_o[8 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7) Write output [B, HQ, LQ, HEAD_DIM]
    @EPILOGUE@
"""

_NAX_PREFILL_EPILOGUE_PARTIAL = r"""
    if ((int)sn == 0) {
        for (int ii = 0; ii < 2; ++ii) {
            int qr = q_base + ii * 8 + (int)sm;
            if (qr < LQ) {
                size_t m_idx = ((size_t)b * HQ + h_q) * LQ + qr;
                maxs[m_idx] = (sum_s[ii] > 0.0f) ? (max_s[ii] * 0.69314718056f) : -INFINITY;
                sums[m_idx] = sum_s[ii];
            }
        }
    }
    const size_t o_head = ((size_t)b * HQ + h_q) * LQ;
    for (int id = 0; id < TD; ++id) {
        const int col0 = id * kU + (int)sn;
        for (int ii = 0; ii < 2; ++ii) {
            int qr = q_base + ii * 8 + (int)sm;
            if (qr < LQ) {
                size_t row_off = (o_head + qr) * HEAD_DIM + col0;
                for (int jj = 0; jj < 4; ++jj) out_f32[row_off + jj] = o_reg[id][ii * 4 + jj];
            }
        }
    }
"""

_NAX_PREFILL_EPILOGUE_SINGLE = r"""
    const size_t o_head = ((size_t)b * HQ + h_q) * LQ;
    for (int ii = 0; ii < 2; ++ii) {
        int qr = q_base + ii * 8 + (int)sm;
        if (qr < LQ) {
            float inv = (sum_s[ii] > 0.0f) ? (1.0f / sum_s[ii]) : 0.0f;
            size_t row_off = (o_head + qr) * HEAD_DIM;
            for (int id = 0; id < TD; ++id) {
                const int col0 = id * kU + (int)sn;
                for (int jj = 0; jj < 4; ++jj) {
                    out_t[row_off + col0 + jj] = T(o_reg[id][ii * 4 + jj] * inv);
                }
            }
        }
    }
"""

_SPLITK_DECODE_SRC = r"""
    constexpr int D_PER_LANE = HEAD_DIM / 32;
    const int B = q_shape[0];
    const int HQ = q_shape[1];
    const int LQ = q_shape[2];
    const int HKV = HQ / G;

    const int kv_h = (int)threadgroup_position_in_grid.x;
    const int q_idx = (int)threadgroup_position_in_grid.y;
    const int split = (int)threadgroup_position_in_grid.z / B;
    const int b = (int)threadgroup_position_in_grid.z % B;
    const int lane = (int)thread_index_in_simdgroup;

    const int total_S = meta[0];
    const int slab_start = meta[1];
    const int slab_len = meta[2];
    const int sliding = meta[3];
    const int n_splits = meta[4];
    if (kv_h >= HKV || q_idx >= LQ || split >= n_splits || b >= B) return;

    const float scale = sc_arr[0];
    const float rth = sc_arr[1];
    const int q_abs = (total_S - LQ) + q_idx;

    // Load Q vectors for all G GQA heads sharing kv_h
    float qv[G][D_PER_LANE];
    float q_lsum[G];
    const int d0 = lane * D_PER_LANE;
    for (int g_idx = 0; g_idx < G; ++g_idx) {
        int h_q = kv_h * G + g_idx;
        const size_t q_off = (size_t)b * q_strides[0] + (size_t)h_q * q_strides[1] + (size_t)q_idx * q_strides[2];
        float s = 0.0f;
        for (int j = 0; j < D_PER_LANE; ++j) {
            float v = float(q[q_off + (size_t)(d0 + j) * q_strides[3]]) * scale;
            qv[g_idx][j] = v;
            s += v;
        }
        q_lsum[g_idx] = s;
    }

    // Load or clip r [G, D_REL] into lane registers (lanes 0..D_REL-1)
    float r_reg[G];
    for (int g_idx = 0; g_idx < G; ++g_idx) {
        int h_q = kv_h * G + g_idx;
        float rv = 0.0f;
        if (lane < D_REL) {
            rv = float(r[(size_t)b * r_strides[0] + (size_t)q_idx * r_strides[1]
                         + (size_t)h_q * r_strides[2] + (size_t)lane * r_strides[3]]);
            @RAW_R_SCALE@
        }
        @RAW_R_CLIP@
        r_reg[g_idx] = rv;
    }

    // Compute active key bounds within this slab for split
    int valid_lo = 0;
    if (sliding > 0) valid_lo = max(0, q_abs - sliding + 1 - slab_start);
    int valid_hi = min(slab_len, max(0, q_abs - slab_start + 1));
    int span = max(0, valid_hi - valid_lo);
    int chunk = (span + n_splits - 1) / n_splits;
    int t_start = valid_lo + split * chunk;
    int t_end = min(valid_hi, t_start + chunk);

    float max_s[G];
    float sum_s[G];
    float o_acc[G][D_PER_LANE];
    for (int g_idx = 0; g_idx < G; ++g_idx) {
        max_s[g_idx] = -1e30f;
        sum_s[g_idx] = 0.0f;
        for (int j = 0; j < D_PER_LANE; ++j) o_acc[g_idx][j] = 0.0f;
    }

    const int grp = d0 / GS;
    const size_t k_pk_base = (size_t)b * pk_strides[0] + (size_t)kv_h * pk_strides[1];
    const size_t v_pk_base = (size_t)b * pk_strides[0] + (size_t)(kv_h + HKV) * pk_strides[1];
    const size_t k_sc_base = (size_t)b * sc_strides[0] + (size_t)kv_h * sc_strides[1];
    const size_t v_sc_base = (size_t)b * sc_strides[0] + (size_t)(kv_h + HKV) * sc_strides[1];
    const size_t k_bi_base = (size_t)b * bi_strides[0] + (size_t)kv_h * bi_strides[1];
    const size_t v_bi_base = (size_t)b * bi_strides[0] + (size_t)(kv_h + HKV) * bi_strides[1];

    for (int t = t_start; t < t_end; ++t) {
        float ks = 1.0f;
        float kb = 0.0f;
        float vs = 1.0f;
        float vb = 0.0f;
        float kc[D_PER_LANE];
        float vc[D_PER_LANE];
        if (BITS == 16) {
            const size_t k_off = k_sc_base + (size_t)t * sc_strides[2];
            const size_t v_off = k_bi_base + (size_t)t * bi_strides[2];
            for (int j = 0; j < D_PER_LANE; ++j) {
                kc[j] = float(sc[k_off + (size_t)(d0 + j) * sc_strides[3]]);
                vc[j] = float(bi[v_off + (size_t)(d0 + j) * bi_strides[3]]);
            }
        } else {
            ks = float(sc[k_sc_base + (size_t)t * sc_strides[2] + (size_t)grp * sc_strides[3]]);
            kb = float(bi[k_bi_base + (size_t)t * bi_strides[2] + (size_t)grp * bi_strides[3]]);
            vs = float(sc[v_sc_base + (size_t)t * sc_strides[2] + (size_t)grp * sc_strides[3]]);
            vb = float(bi[v_bi_base + (size_t)t * bi_strides[2] + (size_t)grp * bi_strides[3]]);
            if (BITS == 8) {
                // D_PER_LANE == 4 for D=128, 2 for D=64, 1 for D=32
                if (D_PER_LANE == 4) {
                    uint kw = pk[k_pk_base + (size_t)t * pk_strides[2] + (size_t)lane * pk_strides[3]];
                    uint vw = pk[v_pk_base + (size_t)t * pk_strides[2] + (size_t)lane * pk_strides[3]];
                    for (int j = 0; j < 4; ++j) {
                        kc[j] = float((kw >> (8 * j)) & 0xFFu);
                        vc[j] = float((vw >> (8 * j)) & 0xFFu);
                    }
                } else {
                    for (int j = 0; j < D_PER_LANE; ++j) {
                        int elem = d0 + j;
                        uint kw = pk[k_pk_base + (size_t)t * pk_strides[2] + (size_t)(elem >> 2) * pk_strides[3]];
                        uint vw = pk[v_pk_base + (size_t)t * pk_strides[2] + (size_t)(elem >> 2) * pk_strides[3]];
                        kc[j] = float((kw >> (8 * (elem & 3))) & 0xFFu);
                        vc[j] = float((vw >> (8 * (elem & 3))) & 0xFFu);
                    }
                }
            } else {
                // BITS == 4: 8 nibbles per uint32
                if (D_PER_LANE == 4) {
                    uint kw = pk[k_pk_base + (size_t)t * pk_strides[2] + (size_t)(lane >> 1) * pk_strides[3]];
                    uint vw = pk[v_pk_base + (size_t)t * pk_strides[2] + (size_t)(lane >> 1) * pk_strides[3]];
                    int sh0 = (lane & 1) * 16;
                    for (int j = 0; j < 4; ++j) {
                        kc[j] = float((kw >> (sh0 + 4 * j)) & 0xFu);
                        vc[j] = float((vw >> (sh0 + 4 * j)) & 0xFu);
                    }
                } else {
                    for (int j = 0; j < D_PER_LANE; ++j) {
                        int elem = d0 + j;
                        uint kw = pk[k_pk_base + (size_t)t * pk_strides[2] + (size_t)(elem >> 3) * pk_strides[3]];
                        uint vw = pk[v_pk_base + (size_t)t * pk_strides[2] + (size_t)(elem >> 3) * pk_strides[3]];
                        kc[j] = float((kw >> (4 * (elem & 7))) & 0xFu);
                        vc[j] = float((vw >> (4 * (elem & 7))) & 0xFu);
                    }
                }
            }
        }

        int k_abs = slab_start + t;
        int dist = q_abs - k_abs;
        bool in_rel = (dist < REL_EXTENT);

        for (int g_idx = 0; g_idx < G; ++g_idx) {
            float dot_q = 0.0f;
            for (int j = 0; j < D_PER_LANE; ++j) dot_q += qv[g_idx][j] * kc[j];
            float score = simd_sum(ks * dot_q + kb * q_lsum[g_idx]);
            if (in_rel) {
                float rp_v = (lane < D_REL)
                    ? float(rel_proj[(size_t)lane * rel_proj_strides[0]
                                     + (size_t)dist * rel_proj_strides[1]])
                    : 0.0f;
                float rb = simd_sum(r_reg[g_idx] * rp_v);
                score += float(T(rb));
            }
            float nm = max(max_s[g_idx], score);
            float f = (sum_s[g_idx] > 0.0f) ? fast::exp(max_s[g_idx] - nm) : 0.0f;
            float e = fast::exp(score - nm);
            max_s[g_idx] = nm;
            sum_s[g_idx] = sum_s[g_idx] * f + e;
            float ws = e * vs;
            float wb = e * vb;
            for (int j = 0; j < D_PER_LANE; ++j) {
                o_acc[g_idx][j] = o_acc[g_idx][j] * f + ws * vc[j] + wb;
            }
        }
    }

    // Write partial outputs [B, HQ, LQ, n_splits, HEAD_DIM] and [B, HQ, LQ, n_splits]
    for (int g_idx = 0; g_idx < G; ++g_idx) {
        int h_q = kv_h * G + g_idx;
        size_t sp_idx = (((size_t)b * HQ + h_q) * LQ + q_idx) * n_splits + split;
        if (lane == 0) {
            maxs[sp_idx] = (sum_s[g_idx] > 0.0f) ? max_s[g_idx] : -INFINITY;
            sums[sp_idx] = sum_s[g_idx];
        }
        size_t o_off = sp_idx * HEAD_DIM + d0;
        for (int j = 0; j < D_PER_LANE; ++j) {
            out_part[o_off + j] = o_acc[g_idx][j];
        }
    }
"""

_REDUCE_SRC = r"""
    constexpr int D_PER_LANE = HEAD_DIM / 32;
    const int B = out_part_shape[0];
    const int HQ = out_part_shape[1];
    const int LQ = out_part_shape[2];
    const int N_SPLITS = out_part_shape[3];

    const int lane = (int)thread_index_in_simdgroup;
    const int h_q = (int)threadgroup_position_in_grid.x;
    const int q_idx = (int)threadgroup_position_in_grid.y;
    const int b = (int)threadgroup_position_in_grid.z;
    if (b >= B || h_q >= HQ || q_idx >= LQ) return;

    const size_t base = ((size_t)b * HQ + h_q) * LQ + q_idx;
    const size_t meta_base = base * N_SPLITS;
    float global_max = float(sinks[(size_t)b * sinks_strides[0]
                                   + (size_t)q_idx * sinks_strides[1]
                                   + (size_t)h_q * sinks_strides[2]]);
    for (int s = 0; s < N_SPLITS; ++s) {
        if (sums[meta_base + s] > 0.0f) {
            global_max = max(global_max, maxs[meta_base + s]);
        }
    }

    float total_sum = fast::exp(
        float(sinks[(size_t)b * sinks_strides[0]
                    + (size_t)q_idx * sinks_strides[1]
                    + (size_t)h_q * sinks_strides[2]]) - global_max);
    float acc[D_PER_LANE];
    for (int j = 0; j < D_PER_LANE; ++j) acc[j] = 0.0f;

    const int d0 = lane * D_PER_LANE;
    for (int s = 0; s < N_SPLITS; ++s) {
        float ls = sums[meta_base + s];
        if (ls > 0.0f) {
            float w = fast::exp(maxs[meta_base + s] - global_max);
            total_sum += ls * w;
            const size_t o_off = (meta_base + s) * HEAD_DIM + d0;
            for (int j = 0; j < D_PER_LANE; ++j) {
                acc[j] += out_part[o_off + j] * w;
            }
        }
    }

    const float inv = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    const size_t out_off = base * HEAD_DIM + d0;
    for (int j = 0; j < D_PER_LANE; ++j) {
        out[out_off + j] = T(acc[j] * inv);
    }
"""


def _prefill_nax_kernel(write_lse: bool):
    key = bool(write_lse)
    kernel = _QUANT_PREFILL_NAX_KERNELS.get(key)
    if kernel is None:
        epilogue = (
            _NAX_PREFILL_EPILOGUE_PARTIAL if key else _NAX_PREFILL_EPILOGUE_SINGLE
        )
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_quant_sdpa_prefill_nax_{int(key)}",
            input_names=[
                "q",
                "pk",
                "sc",
                "bi",
                "r",
                "rel_proj",
                "sinks",
                "meta",
                "sc_arr",
            ],
            output_names=["out_f32", "maxs", "sums"] if key else ["out_t"],
            header=_MPP_HEADER,
            source=_NAX_PREFILL_SRC.replace("@EPILOGUE@", epilogue),
            ensure_row_contiguous=False,
        )
        _QUANT_PREFILL_NAX_KERNELS[key] = kernel
    return kernel


def _decode_splitk_kernel(raw_r: bool):
    key = bool(raw_r)
    kernel = _QUANT_DECODE_SPLITK_KERNELS.get(key)
    if kernel is None:
        inputs = ["q", "pk", "sc", "bi", "r", "rel_proj", "meta", "sc_arr"]
        if key:
            inputs.append("rscale")
            raw_scale = "rv *= float(rscale[(size_t)h_q * rscale_strides[0] + (size_t)lane * rscale_strides[1]]);"
            raw_clip = (
                "float ss = simd_sum(rv * rv);\n"
                "        float f = metal::min(metal::precise::divide(rth, metal::precise::sqrt(ss) + 1e-6f), 1.0f);\n"
                "        rv = float(T(rv * f));"
            )
        else:
            raw_scale = ""
            raw_clip = ""
        src = _SPLITK_DECODE_SRC.replace("@RAW_R_SCALE@", raw_scale).replace(
            "@RAW_R_CLIP@", raw_clip
        )
        kernel = mx.fast.metal_kernel(
            name=f"inkling2_quant_sdpa_decode_splitk_{int(key)}",
            input_names=inputs,
            output_names=["out_part", "maxs", "sums"],
            source=src,
            ensure_row_contiguous=False,
        )
        _QUANT_DECODE_SPLITK_KERNELS[key] = kernel
    return kernel


def _reduce_kernel():
    if not _QUANT_REDUCE_KERNEL:
        _QUANT_REDUCE_KERNEL.append(
            mx.fast.metal_kernel(
                name="inkling2_quant_sdpa_reduce",
                input_names=["out_part", "maxs", "sums", "sinks"],
                output_names=["out"],
                source=_REDUCE_SRC,
                ensure_row_contiguous=False,
            )
        )
    return _QUANT_REDUCE_KERNEL[0]


def _choose_decode_splits(total_S: int, n_kv_heads: int, lq: int, batch: int) -> int:
    if total_S < 512:
        return 1
    if total_S < 2048:
        target = 8
    elif total_S < 8192:
        target = 16
    elif total_S < 32768:
        target = 32
    else:
        target = 64
    # Keep total threadgroups comfortably bounded on small batch/head counts
    while target > 1 and n_kv_heads * lq * batch * target > 1024:
        target //= 2
    return max(1, target)


def _quant_attention_cpu_fallback(
    q: mx.array,
    cache: InklingQuantizedKVCache,
    r: mx.array,
    rel_proj: mx.array,
    sinks: mx.array,
    scale: float,
    sliding: int,
    rel_extent: int,
) -> mx.array:
    k, v = cache.dequantize_kv()
    B, _, LQ, D = q.shape
    H_kv = k.shape[1]
    S = k.shape[2]
    mask = banded_additive_mask(
        r,
        rel_proj.astype(q.dtype),
        S - LQ,
        S,
        sliding,
        rel_extent,
        shape_ref=k,
    )
    sinks_col = sinks.transpose(0, 2, 1)[..., None]
    mask = mx.concatenate([mask, sinks_col], axis=-1)
    zero_k = mx.zeros((B, H_kv, 1, D), k.dtype)
    zero_v = mx.zeros((B, H_kv, 1, D), v.dtype)
    k = mx.concatenate([k, zero_k], axis=2)
    v = mx.concatenate([v, zero_v], axis=2)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def inkling2_quant_sdpa(
    q: mx.array,
    cache: InklingQuantizedKVCache,
    r: mx.array,
    rel_proj: mx.array,
    sinks: mx.array,
    scale: float,
    sliding: int,
    rel_extent: int,
    *,
    raw_r: Optional[mx.array] = None,
    rel_scale: Optional[mx.array] = None,
    rel_threshold: float = 8.0,
) -> mx.array:
    """Fused quantized attention over :class:`InklingQuantizedKVCache` slabs.

    - Prefill (``L_q >= 8``) on M5 Max runs the Metal 4 ``mpp::tensor_ops``
      tiled FlashAttention kernel with fused causal + 1024-band relative bias +
      sinks (0-byte mask allocation).
    - Decode / check rows (``L_q < 8``) run the 2-pass Split-K GQA kernel
      with fused ``raw_r`` L2-clip, relative bias, and sink combination.
    - Non-GPU environments fall back cleanly to exact dequantized reference SDPA.
    """
    B, HQ, LQ, D = q.shape
    slabs = cache.active_slabs()
    if not slabs:
        raise ValueError("InklingQuantizedKVCache is empty during attention")
    H_kv = int(slabs[0].packed.shape[1]) // 2
    G = HQ // H_kv
    D_REL = int(r.shape[-1])
    total_S = cache.offset

    if (
        not _gpu_ok()
        or D not in _SUPPORTED_HEAD_DIMS
        or HQ % H_kv != 0
        or G > 8
        or D_REL > 32
        or q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return _quant_attention_cpu_fallback(
            q, cache, r, rel_proj, sinks, scale, sliding, rel_extent
        )

    rel_proj_t = rel_proj.astype(q.dtype)
    sinks_t = sinks.astype(q.dtype)

    # Prefill path using Metal 4 mpp::tensor_ops when L_q >= 8 and NAX available
    if LQ >= 8 and _nax_ok() and len(slabs) >= 1:
        num_slabs = len(slabs)
        write_lse = num_slabs > 1
        kernel = _prefill_nax_kernel(write_lse)
        sc_arr = _scalar_f32_array(float(scale))
        n_qblk = (LQ + 15) // 16
        tpl = [
            ("T", q.dtype),
            ("G", G),
            ("HEAD_DIM", D),
            ("BITS", cache.bits),
            ("GS", cache.group_size),
            ("D_REL", D_REL),
            ("REL_EXTENT", int(rel_extent)),
            ("APPLY_SINK", int(not write_lse)),
        ]
        if not write_lse:
            slab = slabs[0]
            meta = _meta_array(total_S, 0, slab.length, int(sliding))
            return kernel(
                inputs=[
                    q,
                    slab.packed,
                    slab.scales,
                    slab.biases,
                    r,
                    rel_proj_t,
                    sinks_t,
                    meta,
                    sc_arr,
                ],
                template=tpl,
                grid=(n_qblk * 32 * G, H_kv, B),
                threadgroup=(32 * G, 1, 1),
                output_shapes=[(B, HQ, LQ, D)],
                output_dtypes=[q.dtype],
            )[0]

        out_parts, max_parts, sum_parts = [], [], []
        slab_start = 0
        for slab in slabs:
            meta = _meta_array(total_S, slab_start, slab.length, int(sliding))
            o_p, m_p, s_p = kernel(
                inputs=[
                    q,
                    slab.packed,
                    slab.scales,
                    slab.biases,
                    r,
                    rel_proj_t,
                    sinks_t,
                    meta,
                    sc_arr,
                ],
                template=tpl,
                grid=(n_qblk * 32 * G, H_kv, B),
                threadgroup=(32 * G, 1, 1),
                output_shapes=[(B, HQ, LQ, D), (B, HQ, LQ), (B, HQ, LQ)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            out_parts.append(o_p[:, :, :, None, :])
            max_parts.append(m_p[:, :, :, None])
            sum_parts.append(s_p[:, :, :, None])
            slab_start += slab.length
        o_cat = mx.concatenate(out_parts, axis=3)
        m_cat = mx.concatenate(max_parts, axis=3)
        s_cat = mx.concatenate(sum_parts, axis=3)
        return _reduce_kernel()(
            inputs=[o_cat, m_cat, s_cat, sinks_t],
            template=[("T", q.dtype), ("HEAD_DIM", D)],
            grid=(HQ * 32, LQ, B),
            threadgroup=(32, 1, 1),
            output_shapes=[(B, HQ, LQ, D)],
            output_dtypes=[q.dtype],
        )[0]

    # Decode / check rows (and non-NAX GPU prefill fallback) via 2-pass Split-K
    slab_specs = [(s.length, s.packed, s.scales, s.biases) for s in slabs]
    return _run_splitk_decode(
        q,
        slab_specs,
        H_kv,
        r,
        rel_proj_t,
        sinks_t,
        scale,
        sliding,
        rel_extent,
        total_S,
        bits=cache.bits,
        group_size=cache.group_size,
        raw_r=raw_r,
        rel_scale=rel_scale,
        rel_threshold=rel_threshold,
    )


def _normalize_bf16_slabs(
    kv_slabs: Sequence[Union[mx.array, Tuple[mx.array, mx.array]]],
    q_dtype,
    HQ: int,
    D_REL: int,
) -> Optional[Tuple[List[Tuple[mx.array, mx.array]], int]]:
    first = kv_slabs[0]
    if isinstance(first, tuple):
        H_kv = int(first[0].shape[1])
        pairs: List[Tuple[mx.array, mx.array]] = list(kv_slabs)  # type: ignore[arg-type]
    else:
        H_kv = int(first.shape[1]) // 2
        pairs = [(kv[:, :H_kv], kv[:, H_kv:]) for kv in kv_slabs]  # type: ignore[index]
    if H_kv <= 0 or HQ % H_kv != 0 or HQ // H_kv > 8 or D_REL > 32:
        return None
    if pairs[0][0].dtype != q_dtype or pairs[0][1].dtype != q_dtype:
        return None
    return pairs, H_kv


def _run_splitk_decode(
    q: mx.array,
    slab_specs: Sequence[Tuple[int, mx.array, mx.array, mx.array]],
    H_kv: int,
    r: mx.array,
    rel_proj_t: mx.array,
    sinks_t: mx.array,
    scale: float,
    sliding: int,
    rel_extent: int,
    total_S: int,
    *,
    bits: int,
    group_size: int,
    raw_r: Optional[mx.array],
    rel_scale: Optional[mx.array],
    rel_threshold: float,
) -> mx.array:
    B, HQ, LQ, D = q.shape
    G = HQ // H_kv
    use_raw_r = raw_r is not None and rel_scale is not None
    r_in = raw_r if use_raw_r else r
    sc_arr = _scalar_f32_array(float(scale), float(rel_threshold))
    split_kernel = _decode_splitk_kernel(use_raw_r)
    tpl = [
        ("T", q.dtype),
        ("G", G),
        ("HEAD_DIM", D),
        ("BITS", bits),
        ("GS", group_size),
        ("D_REL", int(r.shape[-1])),
        ("REL_EXTENT", int(rel_extent)),
    ]
    total_budget = _choose_decode_splits(total_S, H_kv, LQ, B)
    out_parts, max_parts, sum_parts = [], [], []
    slab_start = 0
    for slen, pk, sc, bi in slab_specs:
        n_splits = max(1, (total_budget * slen + total_S - 1) // max(1, total_S))
        meta = _meta_array(total_S, slab_start, slen, int(sliding), n_splits)
        k_inputs = [q, pk, sc, bi, r_in, rel_proj_t, meta, sc_arr]
        if use_raw_r:
            k_inputs.append(rel_scale)
        o_p, m_p, s_p = split_kernel(
            inputs=k_inputs,
            template=tpl,
            grid=(H_kv * 32, LQ, n_splits * B),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (B, HQ, LQ, n_splits, D),
                (B, HQ, LQ, n_splits),
                (B, HQ, LQ, n_splits),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        out_parts.append(o_p)
        max_parts.append(m_p)
        sum_parts.append(s_p)
        slab_start += slen

    o_cat = out_parts[0] if len(out_parts) == 1 else mx.concatenate(out_parts, axis=3)
    m_cat = max_parts[0] if len(max_parts) == 1 else mx.concatenate(max_parts, axis=3)
    s_cat = sum_parts[0] if len(sum_parts) == 1 else mx.concatenate(sum_parts, axis=3)
    return _reduce_kernel()(
        inputs=[o_cat, m_cat, s_cat, sinks_t],
        template=[("T", q.dtype), ("HEAD_DIM", D)],
        grid=(HQ * 32, LQ, B),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, HQ, LQ, D)],
        output_dtypes=[q.dtype],
    )[0]


def inkling2_bf16_sdpa_splitk(
    q: mx.array,
    kv_slabs: Sequence[Union[mx.array, Tuple[mx.array, mx.array]]],
    r: mx.array,
    rel_proj: mx.array,
    sinks: mx.array,
    scale: float,
    sliding: int,
    rel_extent: int,
    total_S: int,
    *,
    raw_r: Optional[mx.array] = None,
    rel_scale: Optional[mx.array] = None,
    rel_threshold: float = 8.0,
) -> Optional[mx.array]:
    """Zero-copy Split-K decode attention across multi-slab BF16/FP16 caches."""
    B, HQ, LQ, D = q.shape
    if (
        not _gpu_ok()
        or not kv_slabs
        or D not in _SUPPORTED_HEAD_DIMS
        or q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    norm = _normalize_bf16_slabs(kv_slabs, q.dtype, HQ, int(r.shape[-1]))
    if norm is None:
        return None
    pairs, H_kv = norm
    dummy_u32 = mx.zeros((1, 1, 1, 1), dtype=mx.uint32)
    slab_specs = [(int(kv[0].shape[2]), dummy_u32, kv[0], kv[1]) for kv in pairs]
    return _run_splitk_decode(
        q,
        slab_specs,
        H_kv,
        r,
        rel_proj.astype(q.dtype),
        sinks.astype(q.dtype),
        scale,
        sliding,
        rel_extent,
        total_S,
        bits=16,
        group_size=1,
        raw_r=raw_r,
        rel_scale=rel_scale,
        rel_threshold=rel_threshold,
    )


def inkling2_bf16_sdpa_nax(
    q: mx.array,
    kv_slabs: Sequence[Union[mx.array, Tuple[mx.array, mx.array]]],
    r: mx.array,
    rel_proj: mx.array,
    sinks: mx.array,
    scale: float,
    sliding: int,
    rel_extent: int,
    total_S: int,
) -> Optional[mx.array]:
    """Zero-mask Metal 4 ``mpp::tensor_ops`` prefill attention over BF16 K+V slabs.

    Accepts either ``(k_view, v_view)`` pairs (zero-copy for both ``KVCache`` and
    ``InklingPagedKVCache``) or stacked ``[B, 2*H_kv, S_slab, D]`` arrays.
    Eliminates multi-GB ``[B, H, L_q, S + 1]`` mask allocations on long global
    prefill chunks (64K–245K). Returns ``None`` if NAX does not apply.
    """
    B, HQ, LQ, D = q.shape
    if (
        not _nax_ok()
        or LQ < 8
        or not kv_slabs
        or D not in _SUPPORTED_HEAD_DIMS
        or q.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    norm = _normalize_bf16_slabs(kv_slabs, q.dtype, HQ, int(r.shape[-1]))
    if norm is None:
        return None
    pairs, H_kv = norm
    G = HQ // H_kv

    num_slabs = len(pairs)
    write_lse = num_slabs > 1
    kernel = _prefill_nax_kernel(write_lse)
    sc_arr = _scalar_f32_array(float(scale))
    rel_proj_t = rel_proj.astype(q.dtype)
    sinks_t = sinks.astype(q.dtype)
    n_qblk = (LQ + 15) // 16
    tpl = [
        ("T", q.dtype),
        ("G", G),
        ("HEAD_DIM", D),
        ("BITS", 16),
        ("GS", 1),
        ("D_REL", int(r.shape[-1])),
        ("REL_EXTENT", int(rel_extent)),
        ("APPLY_SINK", int(not write_lse)),
    ]
    dummy_u32 = mx.zeros((1, 1, 1, 1), dtype=mx.uint32)
    if not write_lse:
        k_view, v_view = pairs[0]
        meta = _meta_array(total_S, 0, int(k_view.shape[2]), int(sliding))
        return kernel(
            inputs=[q, dummy_u32, k_view, v_view, r, rel_proj_t, sinks_t, meta, sc_arr],
            template=tpl,
            grid=(n_qblk * 32 * G, H_kv, B),
            threadgroup=(32 * G, 1, 1),
            output_shapes=[(B, HQ, LQ, D)],
            output_dtypes=[q.dtype],
        )[0]

    out_parts, max_parts, sum_parts = [], [], []
    slab_start = 0
    for k_view, v_view in pairs:
        slen = int(k_view.shape[2])
        meta = _meta_array(total_S, slab_start, slen, int(sliding))
        o_p, m_p, s_p = kernel(
            inputs=[q, dummy_u32, k_view, v_view, r, rel_proj_t, sinks_t, meta, sc_arr],
            template=tpl,
            grid=(n_qblk * 32 * G, H_kv, B),
            threadgroup=(32 * G, 1, 1),
            output_shapes=[(B, HQ, LQ, D), (B, HQ, LQ), (B, HQ, LQ)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        out_parts.append(o_p[:, :, :, None, :])
        max_parts.append(m_p[:, :, :, None])
        sum_parts.append(s_p[:, :, :, None])
        slab_start += slen
    o_cat = mx.concatenate(out_parts, axis=3)
    m_cat = mx.concatenate(max_parts, axis=3)
    s_cat = mx.concatenate(sum_parts, axis=3)
    return _reduce_kernel()(
        inputs=[o_cat, m_cat, s_cat, sinks_t],
        template=[("T", q.dtype), ("HEAD_DIM", D)],
        grid=(HQ * 32, LQ, B),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, HQ, LQ, D)],
        output_dtypes=[q.dtype],
    )[0]
