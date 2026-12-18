"""Inverse RoPE and two MXFP8 output projections for Ascend 950."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack


HEAD_DIM = 512
HEADS_PER_GROUP = 8
ROPE_DIM = 64
K1 = HEAD_DIM * HEADS_PER_GROUP
N1 = 1024
N2 = 5120
MX = 32
SUPPORTED_GROUPS = (1, 2, 8)
FP8_C0 = 32
L1_BYTES = 512 * 1024
L0_AB_BYTES = 64 * 1024
L0C_ELEMENTS = 64 * 1024
W2_PREFETCH_PANELS = 2
FP8 = tla.Float8E4M3FN
E8 = tla.Float8E8M0
BF16 = tla.BFloat16
F32 = tla.Float32
RNE = tla.params.RoundMode.CAST_RINT
EVEN = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
ODD = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
TO_BF16 = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ZERO,
    round_mode=RNE,
    sat_mode=tla.params.SatMode.NOSAT,
)
TO_BF16_ODD = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ONE,
    round_mode=RNE,
    sat_mode=tla.params.SatMode.NOSAT,
)
QUANT_FP8 = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ZERO, round_mode=RNE, sat_mode=tla.params.SatMode.SAT
)
QUANT_FP8_ODD = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ONE, round_mode=RNE, sat_mode=tla.params.SatMode.SAT
)
LOAD_INTERLEAVED_BF16 = tla.params.NormalLoadParams(
    load_dist=tla.params.LoadDist.DIST_DINTLV_B16,
    post_mode=tla.params.PostMode.POST_MODE_UPDATE,
)
LOAD_INTERLEAVED_F32 = tla.params.NormalLoadParams(
    load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
    post_mode=tla.params.PostMode.POST_MODE_UPDATE,
)
PACK_FP8 = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B16)
STORE_SCALE = tla.params.UnalignStoreParams()


@dataclass(frozen=True)
class Tiles:
    rows: int
    m: int
    m_tiles: int
    groups: int
    n1: int
    n2: int
    k1: int
    k2: int
    l0k: int
    rope_rows: int
    rope_heads: int
    x_slabs: int = 2
    resident_scales: bool = True
    balance_first: bool = False
    l0k2: int = 128
    bf16_epilogue: bool = True
    x_wave: bool = False
    resident_a_scales1: bool = False
    resident_a_scales2: bool = False
    l1_slots1: int = 2
    l1_slots2: int = 2
    overlap_projections: bool = False
    large_m_prefix: bool = False
    row_pipeline: bool = False
    group_prefix_32: bool = False
    row_pipeline_32: bool = False
    prefix_bands: tuple[int, ...] = ()
    suffix_bands: tuple[int, ...] = ()
    balanced_large: bool = False
    bypass_raw_x: bool = False
    local_x: bool = False
    paired_quant: bool = False
    early_input_groups: int = 0
    early_w2: bool = False
    group_major_x: bool = False


@tla.jit
def _row(ptr, m, n, stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(m, n), tla.make_stride(stride, 1))
    )


@tla.jit
def _col(ptr, m, n, stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(m, n), tla.make_stride(1, stride),
                             layoutTag=tla.arch.ColumnMajor)
    )


@tla.jit
def _tile(ptr, m, n, tag):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((m, n), ptr.dtype, tag))


@tla.jit
def _sub(tensor, r, c, m, n):
    return tla.get_tile(tensor, tla.make_coord(r, c), tla.make_shape(m, n))


@tla.jit
def _valid_rows(total, start, cap: tla.Constexpr[int]):
    valid = total - start
    if valid < 0:
        valid = tla.as_numeric(0)
    if valid > cap:
        valid = tla.as_numeric(cap)
    return valid


@tla.jit
def _pack_bf16(even, odd):
    lo = even.to(BF16, TO_BF16).bitcast(tla.UInt16)
    hi = odd.to(BF16, TO_BF16_ODD).bitcast(tla.UInt16)
    return tla.bitwise_or(lo, hi).bitcast(BF16)


@tla.jit
def _mx128(x, group_index, q, sc):
    """Quantize four consecutive 32-value BF16 groups from one SIMD register."""
    abs_mask = tla.full(0x7FFF, dtype=tla.UInt16)
    absolute = tla.bitwise_and(x.bitcast(tla.UInt16), abs_mask)
    even, odd = tla.deinterleave(absolute, absolute)
    paired = tla.max(even, odd)
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
    maximum = paired.reduce(tla.ReductionOp.MAX, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
    exponent = tla.shift_right(maximum, 7)
    emax = tla.full(8, dtype=tla.UInt16)
    scale = tla.sub(tla.max(exponent, emax), emax)
    inverse = tla.sub(tla.full(254, dtype=tla.UInt16), scale)
    inverse = tla.shift_left(tla.gather(inverse, group_index), 7)
    # Scaling by a power of two is exact within the FP8 conversion range.
    scaled = tla.mul(x, inverse.bitcast(BF16))
    packed = scaled.to(FP8, QUANT_FP8).bitcast(tla.UInt8)
    q.store(packed, params=PACK_FP8)
    nan_scale = tla.full(255, dtype=tla.UInt16)
    nan = tla.cmp(maximum, tla.full(0x7F80, dtype=tla.UInt16), "gt")
    scale = tla.where(nan, nan_scale, scale)
    scale_bytes, _ = tla.deinterleave(scale.bitcast(tla.UInt8), scale.bitcast(tla.UInt8))
    sc.store(scale_bytes, params=STORE_SCALE)


@tla.jit
def _mx256_scale(even, odd):
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
    maximum = tla.max(even, odd).reduce(tla.ReductionOp.MAX,
                                       mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
    exponent = tla.shift_right(maximum, 7)
    emax = tla.full(8, dtype=tla.UInt16)
    scale = tla.sub(tla.max(exponent, emax), emax)
    inverse = tla.shift_left(tla.sub(tla.full(254, dtype=tla.UInt16), scale), 7)
    return maximum, scale, inverse


@tla.jit
def _mx256_values(x0, x1, groups0, groups1):
    # Each 32-byte reduction block covers 32 input values after folding pairs.
    abs_mask = tla.full(0x7FFF, dtype=tla.UInt16)
    abs0 = tla.bitwise_and(x0.bitcast(tla.UInt16), abs_mask)
    abs1 = tla.bitwise_and(x1.bitcast(tla.UInt16), abs_mask)
    even, odd = tla.deinterleave(abs0, abs1)
    maximum, scale, inverse = _mx256_scale(even, odd)
    scaled0 = tla.mul(x0, tla.gather(inverse, groups0).bitcast(BF16))
    scaled1 = tla.mul(x1, tla.gather(inverse, groups1).bitcast(BF16))
    return (scaled0.to(FP8, QUANT_FP8).bitcast(tla.UInt8),
            scaled1.to(FP8, QUANT_FP8).bitcast(tla.UInt8), maximum, scale)


@tla.jit
def _mx_scale_bytes(maximum, scale):
    nan = tla.cmp(maximum, tla.full(0x7F80, dtype=tla.UInt16), "gt")
    scale = tla.where(nan, tla.full(255, dtype=tla.UInt16), scale)
    scale_bytes, _ = tla.deinterleave(scale.bitcast(tla.UInt8), scale.bitcast(tla.UInt8))
    return scale_bytes


@tla.jit
def _mx256(x0, x1, groups0, groups1, q0, q1, sc):
    first, second, maximum, scale = _mx256_values(x0, x1, groups0, groups1)
    q0.store(first, params=PACK_FP8)
    q1.store(second, params=PACK_FP8)
    sc.store(_mx_scale_bytes(maximum, scale), params=STORE_SCALE)


@tla.jit
def _linear(ptr, extent):
    return tla.make_tensor(ptr, tla.make_layout(tla.make_shape(extent), tla.make_stride(1)))


@tla.jit
def _mx256_interleaved(even, odd, groups, payload, scales):
    # Each lane holds one even and one odd activation in the same MX group.
    abs_mask = tla.full(0x7FFF, dtype=tla.UInt16)
    abs_even = tla.bitwise_and(even.bitcast(tla.UInt16), abs_mask)
    abs_odd = tla.bitwise_and(odd.bitcast(tla.UInt16), abs_mask)
    maximum, scale, inverse = _mx256_scale(abs_even, abs_odd)
    gain = tla.gather(inverse, groups).bitcast(BF16)
    q_even = tla.mul(even, gain).to(FP8, QUANT_FP8).bitcast(tla.UInt8)
    q_odd = tla.mul(odd, gain).to(FP8, QUANT_FP8_ODD).bitcast(tla.UInt8)
    payload.store(tla.bitwise_or(q_even, q_odd))
    scales.store(_mx_scale_bytes(maximum, scale), params=STORE_SCALE)


@tla.jit
def _quantize_activations(src, payload, scales, count: tla.Constexpr[int],
                          paired: tla.Constexpr[bool] = False):
    x = _row(src, 1, count, count)
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt8), 1, count, count)
    sc = _row(tla.recast_ptr(scales, dtype=tla.UInt8), 1, count // MX, count // MX)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(tla.UInt16)
        group = tla.shift_right(lanes, 5)
        if tla.const_expr(paired):
            groups = tla.shift_right(lanes, 4)
            end = count // 256 * 256
            src_window = _linear(src, 256)
            for j in tla.range(0, end, 256):
                pair, src_window = src_window.load(params=LOAD_INTERLEAVED_BF16)
                _mx256_interleaved(pair[0], pair[1], groups, _sub(q, 0, j, 1, 256),
                                   _sub(sc, 0, j // MX, 1, 8))
            if tla.const_expr(end != count):
                _mx128(_sub(x, 0, end, 1, 128).load(), group,
                       _sub(q, 0, end, 1, 128), _sub(sc, 0, end // MX, 1, 4))
        else:
            for j in tla.range(0, count, 128):
                _mx128(_sub(x, 0, j, 1, 128).load(), group,
                       _sub(q, 0, j, 1, 128), _sub(sc, 0, j // MX, 1, 4))


@tla.jit
def _a_scales(ptr, m, n, pitch):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape((1, m), (2, n // 2)),
                             tla.make_stride((1, pitch), (1, 2)),
                             layoutTag=tla.arch.RowMajorMxScaleA,
                             origin_shape=tla.make_shape(m, n))
    )


@tla.jit
def _b_scales(ptr, k, n, pitch):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape((2, k // 2), (1, n)),
                             tla.make_stride((1, 2), (1, pitch)),
                             layoutTag=tla.arch.ColMajorMxScaleB,
                             origin_shape=tla.make_shape(k, n))
    )


@tla.jit
def _store_scales(gm, ub, row, col, rows, cols, stride):
    target = tla.recast_ptr(gm + row * stride + col, dtype=tla.UInt8)
    source = tla.recast_ptr(ub, dtype=tla.UInt8)
    tla.copy(_row(target, rows, cols, stride), _row(source, rows, cols, cols),
             tla.params.CopyUbToGmParams(compact=True))


@tla.jit
def _rope_ub(x, sine, cosine, rows, heads: tla.Constexpr[int]):
    with tla.vec.func(mode="simd"):
        for r in tla.range(rows):
            sin_v = _sub(sine, r, 0, 1, 64).load()
            cos_v = _sub(cosine, r, 0, 1, 64).load()
            s, _ = tla.deinterleave(sin_v, sin_v)
            c, _ = tla.deinterleave(cos_v, cos_v)
            for h in tla.range_constexpr(heads):
                tail = _sub(x, r, (h + 1) * HEAD_DIM - 64, 1, 64)
                ab = tail.load()
                a = ab.to(F32, EVEN)
                b = ab.to(F32, ODD)
                re = tla.add(tla.mul(a, c), tla.mul(b, s))
                im = tla.sub(tla.mul(b, c), tla.mul(a, s))
                tail.store(_pack_bf16(re, im))


@tla.jit
def _zero_x_tail(x, valid, rows: tla.Constexpr[int], width: tla.Constexpr[int]):
    with tla.vec.func(mode="simd"):
        zeros = tla.full(0, dtype=BF16)
        for row in tla.range(valid, rows):
            for col in tla.range(0, width, 128):
                _sub(x, row, col, 1, 128).store(zeros)


@tla.jit
def _zero_quantized(payload, scales, count: tla.Constexpr[int]):
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt8), 1, count, count)
    sc = _row(tla.recast_ptr(scales, dtype=tla.UInt8), 1, count // MX, count // MX)
    with tla.vec.func(mode="simd"):
        zeros = tla.full(0, dtype=tla.UInt8)
        for i in tla.range(0, count, 256):
            _sub(q, 0, i, 1, 256).store(zeros)
        for j in tla.range_constexpr(0, count // MX, 256):
            width = min(256, count // MX - j)
            mask, _ = tla.update_mask(width, dtype=tla.UInt8)
            _sub(sc, 0, j, 1, width).store(zeros, mask=mask)


@tla.jit
def _prepare_x(x, sin, cos, aq, asc, scratch, points: tla.Constexpr[Tiles],
               slab: tla.Constexpr[int], wave: tla.Constexpr[int],
               first_group: tla.Constexpr[int], group_count: tla.Constexpr[int]):
    rows = points.rope_rows
    if tla.const_expr(points.prefix_bands):
        bands = points.prefix_bands if first_group == 0 else points.suffix_bands
        band_heads = bands[slab]
        heads = min(band_heads, points.rope_heads)
        width = heads * HEAD_DIM
        slab_offset = sum(bands[:slab]) * HEAD_DIM
        col_tiles = band_heads // heads
    else:
        heads = points.rope_heads
        width = heads * HEAD_DIM
        slab_width = K1 // points.x_slabs
        slab_offset = slab * slab_width
        col_tiles = slab_width // width
    # Four-row batches fit a single pass over both slots. The same group
    # count in each slab and half keeps the row assigned to each slot fixed.
    reuse_angles = (points.balance_first and points.early_input_groups == 0 and 60 <= points.rows <= 112
                    and (slab > 0 or first_group > 0))
    groups = group_count * col_tiles
    elems = rows * width
    capacity = rows * points.rope_heads * HEAD_DIM
    wave_height = points.m if points.x_wave else points.m * points.m_tiles
    row_batches = wave_height // rows
    vec = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    vecs = tla.arch.block_num() * 2
    original = tla.recast_ptr(scratch, dtype=BF16)
    sine = tla.recast_ptr(scratch + 4 * capacity, dtype=F32)
    cosine = tla.recast_ptr(scratch + 4 * capacity + 512 * rows, dtype=F32)
    payload = tla.recast_ptr(scratch + 4 * capacity + 1024 * rows, dtype=FP8)
    scales = tla.recast_ptr(scratch + 6 * capacity + 1024 * rows, dtype=E8)
    in_mutexes = [tla.mutex("rope_input", id=0), tla.mutex("rope_input", id=1)]
    out_mutexes = [tla.mutex("rope_output", id=2), tla.mutex("rope_output", id=3)]
    for first in tla.range(vec, row_batches * groups, 2 * vecs):
        for slot in tla.range_constexpr(2):
            task = first + slot * vecs
            if task < row_batches * groups:
                r = wave * wave_height + task // groups * rows
                group = first_group + task % groups // col_tiles
                c = group * K1 + slab_offset + task % col_tiles * width
                valid = _valid_rows(points.rows, r, rows)
                src = _row(original + slot * capacity, rows, width, width)
                s = _row(sine + slot * rows * 64, rows, 64, 64)
                co = _row(cosine + slot * rows * 64, rows, 64, 64)
                q = _row(payload + slot * capacity, rows, width, width)
                sc = _row(scales + slot * capacity // MX, rows, width // MX, width // MX)
                in_mutexes[slot].lock(pipe=tla.pipes.MTE2)
                if valid > 0:
                    if tla.const_expr(points.bypass_raw_x):
                        tla.copy(_sub(src, 0, 0, valid, width), _sub(x, r, c, valid, width),
                                 cache_policy=tla.params.CachePolicy.DISABLE)
                    else:
                        tla.copy(_sub(src, 0, 0, valid, width), _sub(x, r, c, valid, width))
                    if tla.const_expr(not reuse_angles):
                        tla.copy(_sub(s, 0, 0, valid, 64), _sub(sin, r, 0, valid, 64))
                        tla.copy(_sub(co, 0, 0, valid, 64), _sub(cos, r, 0, valid, 64))
                in_mutexes[slot].unlock(pipe=tla.pipes.MTE2)

                in_mutexes[slot].lock(pipe=tla.pipes.VECTOR)
                out_mutexes[slot].lock(pipe=tla.pipes.VECTOR)
                if tla.const_expr(points.rows == points.m * points.m_tiles):
                    _rope_ub(src, s, co, rows, heads)
                    _quantize_activations(src.ptr, q.ptr, sc.ptr, elems, points.paired_quant)
                else:
                    if valid == 0:
                        _zero_quantized(q.ptr, sc.ptr, elems)
                    else:
                        _zero_x_tail(src, valid, rows, width)
                        _rope_ub(src, s, co, valid, heads)
                        _quantize_activations(src.ptr, q.ptr, sc.ptr, elems, points.paired_quant)
                out_mutexes[slot].unlock(pipe=tla.pipes.VECTOR)
                in_mutexes[slot].unlock(pipe=tla.pipes.VECTOR)

                out_mutexes[slot].lock(pipe=tla.pipes.MTE3)
                if tla.const_expr(points.group_major_x):
                    # Keep the activation rows of each W1 group contiguous.
                    group_row = group * points.m * points.m_tiles + r
                    col = c % K1
                    tla.copy(_row(aq.ptr + group_row * K1 + col, rows, width, K1), q)
                    _store_scales(asc.ptr, sc.ptr, group_row, col // MX, rows, width // MX, K1 // MX)
                else:
                    tla.copy(_sub(aq, r, c, rows, width), q)
                    _store_scales(asc.ptr, sc.ptr, r, c // MX, rows, width // MX,
                                  points.groups * K1 // MX)
                out_mutexes[slot].unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _prepare_local_x(x, sin, cos, l1, scratch, group, ready,
                     bands: tla.Constexpr[tuple]):
    # Each vector pair produces the X consumed by its own Cube.
    capacity = max(bands) // 2 * HEAD_DIM
    raw = tla.recast_ptr(scratch, dtype=BF16)
    sine = _row(tla.recast_ptr(scratch + 2 * capacity, dtype=F32), 1, 64, 64)
    cosine = _row(tla.recast_ptr(scratch + 2 * capacity + 256, dtype=F32), 1, 64, 64)
    payload = tla.recast_ptr(scratch + 2 * capacity + 512, dtype=FP8)
    scales = tla.recast_ptr(scratch + 3 * capacity + 512, dtype=E8)
    packed = tla.recast_ptr(scratch + 3 * capacity + 768, dtype=E8)
    local_a = _tile(tla.recast_ptr(l1, dtype=FP8), 1, K1, tla.arch.zN)
    local_scale = _tile(tla.recast_ptr(l1 + 16 * K1, dtype=E8), 1, K1 // MX, tla.arch.zZMxScale)
    source_slot = tla.mutex("private_x_load", id=0)
    result_slot = tla.mutex("private_x_write", id=2)
    sub = tla.arch.sub_block_idx()
    for band in tla.range_constexpr(len(bands)):
        heads = bands[band] // 2
        width = heads * HEAD_DIM
        col = sum(bands[:band]) * HEAD_DIM + sub * width
        source = _row(raw, 1, width, width)
        source_slot.lock(pipe=tla.pipes.MTE2)
        tla.copy(source, _sub(x, 0, group * K1 + col, 1, width))
        if tla.const_expr(band == 0):
            tla.copy(sine, _sub(sin, 0, 0, 1, 64))
            tla.copy(cosine, _sub(cos, 0, 0, 1, 64))
        source_slot.unlock(pipe=tla.pipes.MTE2)
        source_slot.lock(pipe=tla.pipes.VECTOR)
        result_slot.lock(pipe=tla.pipes.VECTOR)
        _rope_ub(source, sine, cosine, 1, heads)
        _quantize_activations(raw, payload, scales, width)
        count = width // MX
        # Each scale pair occupies the first row of a padded 16-row L1 block.
        source_pairs = _row(tla.recast_ptr(scales, dtype=tla.UInt16), 1, 128, 128)
        packed_pairs = _row(tla.recast_ptr(packed, dtype=tla.UInt16), 1, count * 8, count * 8)
        with tla.vec.func(mode="simd"):
            positions = tla.shift_left(tla.arange(dtype=tla.Int16).bitcast(tla.UInt16), 4)
            mask, _ = tla.update_mask(count // 2, dtype=tla.UInt16)
            tla.scatter(packed_pairs, source_pairs.load(), positions, mask=mask)
        result_slot.unlock(pipe=tla.pipes.VECTOR)
        source_slot.unlock(pipe=tla.pipes.VECTOR)
        result_slot.lock(pipe=tla.pipes.MTE3)
        tla.copy(_sub(local_a, 0, col, 1, width), _row(payload, 1, width, width))
        tla.copy(_sub(local_scale, 0, col // MX, 1, count), _tile(packed, 1, count, tla.arch.zZMxScale))
        result_slot.unlock(pipe=tla.pipes.MTE3)
        tla.cross_core_set_flag(ready[band], tla.pipes.MTE3)


@tla.jit
def _quantize_local_batch(src, payload, scales, rows: tla.Constexpr[int], width: tla.Constexpr[int]):
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt16), 1, rows * width // 2, rows * width // 2)
    scale_pairs = _row(tla.recast_ptr(scales, dtype=tla.UInt16), 1, rows * width // (2 * MX),
                       rows * width // (2 * MX))
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(tla.UInt16)
        groups = tla.shift_right(lanes, 5)
        group_hi = tla.add(groups, tla.full(4, dtype=tla.UInt16))
        # Scatter two FP8 values per lane into a C0 column block. Scale
        # pairs use separate groups of 16 rows in the ZZM layout.
        blocks = tla.mul(tla.shift_right(lanes, 4), tla.full(rows * 16, dtype=tla.UInt16))
        offsets = tla.add(blocks, tla.bitwise_and(lanes, tla.full(15, dtype=tla.UInt16)))
        scale_offsets = tla.mul(lanes, tla.full(16, dtype=tla.UInt16))
        mask_payload = tla.create_mask(pattern=tla.mask.VL64, dtype=tla.UInt16)
        mask_pairs = tla.create_mask(pattern=tla.mask.VL4, dtype=tla.UInt16)
        for row in tla.range(rows):
            row_offset = tla.full(tla.cast(row * 16, tla.Int16), dtype=tla.Int16).bitcast(tla.UInt16)
            scale_row = tla.full(tla.cast(row % 16, tla.Int16), dtype=tla.Int16).bitcast(tla.UInt16)
            row_q = tla.add(offsets, row_offset)
            row_sc = tla.add(scale_offsets, scale_row)
            for c in tla.range(0, width, 256):
                x0 = _sub(src, row, c, 1, 128).load()
                x1 = _sub(src, row, c + 128, 1, 128).load()
                q0, q1, maximum, scale = _mx256_values(x0, x1, groups, group_hi)
                q0, _ = tla.deinterleave(q0, q0)
                q1, _ = tla.deinterleave(q1, q1)
                out = c * rows // 2
                tla.scatter(_sub(q, 0, out, 1, rows * 64), q0.bitcast(tla.UInt16),
                            row_q, mask=mask_payload)
                tla.scatter(_sub(q, 0, out + rows * 64, 1, rows * 64), q1.bitcast(tla.UInt16),
                            row_q, mask=mask_payload)
                pairs_per_row = width // (2 * MX)
                scale_block = row // 16 * pairs_per_row * 16
                tla.scatter(_sub(scale_pairs, 0, scale_block + c * 16 // (2 * MX), 1, 64),
                            _mx_scale_bytes(maximum, scale).bitcast(tla.UInt16), row_sc, mask=mask_pairs)


@tla.jit
def _prepare_batch_local_x(x, sin, cos, l1, scratch, group, ready, p: tla.Constexpr[Tiles]):
    rows = p.m
    bands = p.suffix_bands
    capacity = rows * max(bands) // 2 * HEAD_DIM
    original = tla.recast_ptr(scratch, dtype=BF16)
    sine = _row(tla.recast_ptr(scratch + 4 * capacity, dtype=F32), rows, 64, 64)
    cosine = _row(tla.recast_ptr(scratch + 4 * capacity + 256 * rows, dtype=F32), rows, 64, 64)
    output = tla.recast_ptr(scratch + 4 * capacity + 512 * rows, dtype=FP8)
    scales = tla.recast_ptr(scratch + 6 * capacity + 512 * rows, dtype=E8)
    local_a = _tile(tla.recast_ptr(l1, dtype=FP8), rows, K1, tla.arch.zN)
    local_scale = _tile(tla.recast_ptr(l1 + rows * K1, dtype=E8), rows, K1 // MX, tla.arch.zZMxScale)
    reads = (tla.mutex("local_batch_read", id=0), tla.mutex("local_batch_read", id=1))
    writes = (tla.mutex("local_batch_wrote", id=2), tla.mutex("local_batch_wrote", id=3))
    sub = tla.arch.sub_block_idx()
    for band in tla.range_constexpr(len(bands)):
        slot = band % 2
        read = reads[slot]
        wrote = writes[slot]
        payload = output + slot * capacity
        scale = scales + slot * capacity // MX
        heads = bands[band] // 2
        width = heads * HEAD_DIM
        col = sum(bands[:band]) * HEAD_DIM + sub * width
        src = _row(original + slot * capacity, rows, width, width)
        read.lock(pipe=tla.pipes.MTE2)
        tla.copy(_sub(src, 0, 0, p.rows, width), _sub(x, 0, group * K1 + col, p.rows, width))
        if tla.const_expr(band == 0):
            tla.copy(_sub(sine, 0, 0, p.rows, 64), sin)
            tla.copy(_sub(cosine, 0, 0, p.rows, 64), cos)
        read.unlock(pipe=tla.pipes.MTE2)
        read.lock(pipe=tla.pipes.VECTOR)
        wrote.lock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(p.rows < rows):
            _zero_x_tail(src, p.rows, rows, width)
        _rope_ub(src, sine, cosine, p.rows, heads)
        _quantize_local_batch(src, payload, scale, rows, width)
        wrote.unlock(pipe=tla.pipes.VECTOR)
        read.unlock(pipe=tla.pipes.VECTOR)
        wrote.lock(pipe=tla.pipes.MTE3)
        tla.copy(_sub(local_a, 0, col, rows, width), _tile(payload, rows, width, tla.arch.zN))
        tla.copy(_sub(local_scale, 0, col // MX, rows, width // MX),
                 _tile(scale, rows, width // MX, tla.arch.zZMxScale))
        wrote.unlock(pipe=tla.pipes.MTE3)
        tla.cross_core_set_flag(ready[band], tla.pipes.MTE3)


@tla.jit
def _l1_specs(m, n, k, panel, resident_scales, resident_a=False, max_slots=2):
    slots = min(max_slots, k // panel)
    padded = (m + 15) // 16 * 16
    b_bytes = slots * n * panel
    sb_bytes = n * (k if resident_scales else slots * panel) // MX
    whole_a_bytes = padded * k
    whole_sa_bytes = ((whole_a_bytes // MX + 511) // 512) * 512
    keep_a = m <= 32 and whole_a_bytes + b_bytes + whole_sa_bytes + sb_bytes <= L1_BYTES
    a_k = k if keep_a else slots * panel
    a_bytes = padded * a_k
    sa_bytes = whole_sa_bytes if resident_a else ((a_bytes // MX + 511) // 512) * 512
    return slots, padded, keep_a, a_bytes, b_bytes, sa_bytes, sb_bytes


@tla.jit
def _l1_bytes(m, n, k, panel, resident_scales, resident_a=False, max_slots=2):
    _, _, _, a, b, sa, sb = _l1_specs(m, n, k, panel, resident_scales, resident_a, max_slots)
    return a + b + sa + sb


@tla.jit
def _load_panel(a, sa, b, sb, lwa, lwas, lwb, lwbs, available, loaded,
                ready_flags, first, seq,
                m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
                pitch: tla.Constexpr[int], panel: tla.Constexpr[int],
                keep_a: tla.Constexpr[bool], resident_scales: tla.Constexpr[bool],
                resident_a: tla.Constexpr[bool], prefix_k: tla.Constexpr[int],
                input_bands: tla.Constexpr[tuple] = (),
                weight_ready: tla.Constexpr[bool] = False,
                bypass_weights: tla.Constexpr[bool] = False, local_input: tla.Constexpr[bool] = False,
                wait_for_rows: tla.Constexpr[bool] = False,
                packed_a: tla.Constexpr[bool] = False, acc_free=None,
                 preload_all: tla.Constexpr[bool] = False):
    sk = panel // MX
    tla.wait_flag(available)
    if tla.const_expr(not weight_ready):
        tla.copy(lwb, _col(b + seq * panel, panel, n, k),
                 cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
        if tla.const_expr(not resident_scales):
            tla.copy(lwbs, _b_scales(sb + seq * sk, sk, n, k // MX))
    gates = (2 if prefix_k else 1) if wait_for_rows else len(ready_flags)
    first_part = prefix_k if prefix_k > 0 else k // gates
    if first:
        for gate in tla.range_constexpr(len(ready_flags)):
            if tla.const_expr(wait_for_rows):
                # Each row slab contributes one flag per K part.
                gate_k = (gate % gates) * first_part
            else:
                gate_k = HEAD_DIM * sum(input_bands[:gate]) if input_bands else gate * first_part
            if seq == gate_k // panel:
                tla.cross_core_wait_flag(ready_flags[gate], tla.pipes.MTE2)
    if tla.const_expr(keep_a and not local_input):
        if tla.const_expr(input_bands):
            for band in tla.range_constexpr(len(input_bands)):
                start = HEAD_DIM * sum(input_bands[:band])
                size = HEAD_DIM * input_bands[band]
                if seq == start // panel:
                    tla.copy(_sub(lwa, 0, start, m, size), _row(a + start, m, size, pitch))
                    tla.copy(_sub(lwas, 0, start // MX, m, size // MX),
                             _a_scales(sa + start // MX, m, size // MX, pitch // MX))
        elif tla.const_expr(gates == 1):
            if seq == 0:
                tla.copy(lwa, _row(a, m, k, pitch))
                tla.copy(lwas, _a_scales(sa, m, k // MX, pitch // MX))
        else:
            region_k = k // gates
            if seq % (region_k // panel) == 0:
                if tla.const_expr(packed_a):
                    tla.copy(_sub(lwa, 0, seq * panel, m, region_k),
                             _tile(a + seq * panel * m, m, region_k, tla.arch.zN))
                else:
                    tla.copy(_sub(lwa, 0, seq * panel, m, region_k),
                             _row(a + seq * panel, m, region_k, pitch))
                tla.copy(_sub(lwas, 0, seq * sk, m, region_k // MX),
                         _a_scales(sa + seq * sk, m, region_k // MX, pitch // MX))
    elif tla.const_expr(not local_input):
        if tla.const_expr(packed_a):
            tla.copy(lwa, _tile(a + seq * panel * m, m, panel, tla.arch.zN))
        else:
            tla.copy(lwa, _row(a + seq * panel, m, panel, pitch))
        if tla.const_expr(resident_a):
            # The resident scales can be loaded as each part becomes ready.
            if tla.const_expr(input_bands):
                for band in tla.range_constexpr(len(input_bands)):
                    start = HEAD_DIM * sum(input_bands[:band])
                    size = HEAD_DIM * input_bands[band]
                    if seq == start // panel:
                        tla.copy(_sub(lwas, 0, start // MX, m, size // MX),
                                 _a_scales(sa + start // MX, m, size // MX, pitch // MX))
            elif tla.const_expr(prefix_k > 0):
                for part in tla.range_constexpr(2):
                    start = part * prefix_k
                    size = prefix_k if part == 0 else k - prefix_k
                    if seq == start // panel:
                        tla.copy(_sub(lwas, 0, start // MX, m, size // MX),
                                 _a_scales(sa + start // MX, m, size // MX, pitch // MX))
            else:
                if seq % (first_part // panel) == 0:
                    tla.copy(_sub(lwas, 0, seq * sk, m, first_part // MX),
                             _a_scales(sa + seq * sk, m, first_part // MX, pitch // MX))
        else:
            tla.copy(lwas, _a_scales(sa + seq * sk, m, sk, pitch // MX))
    tla.set_flag(loaded)


@tla.jit
def _preload_second(l1, work):
    """Load W2 weights into the L1 space left free by W1."""
    w, col, kind, widths, k, panel, spaces, slots, limit, bypass, active = work
    for variant in tla.range_constexpr(len(widths)):
        if active and kind == variant:
            n = widths[variant]
            count = min(limit, slots, spaces[variant] // (n * panel))
            start = L1_BYTES - n * panel * count
            dst = tla.recast_ptr(l1 + start, dtype=FP8)
            for index in tla.range_constexpr(count):
                first = index * panel
                tla.copy(_tile(dst + first * n, panel, n, tla.arch.nZ),
                         _col(w + col * k + first, panel, n, k),
                         cache_policy=tla.params.CachePolicy.DISABLE if bypass else None)


@tla.jit
def _mx_gemm(out, a, sa, b, sb, buffers, flags, ready_flags, first,
             m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
             pitch: tla.Constexpr[int], panel: tla.Constexpr[int], inner: tla.Constexpr[int],
             l0_slots: tla.Constexpr[int], resident_scales: tla.Constexpr[bool],
             unit_sync: tla.Constexpr[bool], resident_a: tla.Constexpr[bool],
             max_l1_slots: tla.Constexpr[int] = 2, prefix_k: tla.Constexpr[int] = 0,
             input_bands: tla.Constexpr[tuple] = (), preload_weights: tla.Constexpr[bool] = False,
             bypass_weights: tla.Constexpr[bool] = False, next_weights=(),
             seeded: tla.Constexpr[int] = 0, local_input: tla.Constexpr[bool] = False,
             preload_limit: tla.Constexpr[int] = 2, wait_for_rows: tla.Constexpr[bool] = False,
             cached_scales=False, retained_panels: tla.Constexpr[int] = 0,
             fill_retained: tla.Constexpr[bool] = False,
             packed_a: tla.Constexpr[bool] = False,
             seed_retained: tla.Constexpr[bool] = False, acc_free=None):
    l1, a0, b0 = buffers
    l1_slots, padded_m, keep_a, a_bytes, b_bytes, sa_bytes, _ = _l1_specs(
        m, n, k, panel, resident_scales, resident_a, max_l1_slots
    )
    a1 = tla.recast_ptr(l1, dtype=FP8)
    b1 = a1 + a_bytes + (sa_bytes if local_input else 0)
    seed_bytes = seeded * panel * n
    upper_b = tla.recast_ptr(l1 + (L1_BYTES - seed_bytes), dtype=FP8) if seeded else b1
    # Keep the prefetched panels at their existing addresses when W2 starts.
    sa1 = tla.recast_ptr(a1 + a_bytes if local_input else b1 + (b_bytes - seed_bytes), dtype=E8)
    sb1 = tla.recast_ptr(b1 + b_bytes, dtype=E8) if local_input else sa1 + sa_bytes
    av1, rd1, av0, rd0 = flags
    sk = panel // MX
    step = inner // MX
    if tla.const_expr(keep_a):
        a_tiles = [_tile(a1, m, k, tla.arch.zN)] * l1_slots
    else:
        a_tiles = [_tile(a1 + slot * padded_m * panel, m, panel, tla.arch.zN)
                   for slot in tla.range_constexpr(l1_slots)]
    if tla.const_expr(keep_a or resident_a):
        sa_tiles = [_tile(sa1, m, k // MX, tla.arch.zZMxScale)] * l1_slots
    else:
        sa_tiles = [_tile(sa1 + slot * padded_m * sk, m, sk, tla.arch.zZMxScale)
                    for slot in tla.range_constexpr(l1_slots)]
    b_tiles = [_tile(upper_b + slot * panel * n if slot < seeded else b1 + (slot - seeded) * panel * n,
                     panel, n, tla.arch.nZ)
               for slot in tla.range_constexpr(l1_slots)]
    if tla.const_expr(retained_panels):
        offset = L1_BYTES - retained_panels * n * panel
        retained_ptr = tla.recast_ptr(l1 + offset, dtype=FP8)
        head_b = [_tile(retained_ptr + slot * n * panel, panel, n, tla.arch.nZ)
                  for slot in tla.range_constexpr(retained_panels)]
    else:
        head_b = []
    if tla.const_expr(seed_retained and retained_panels):
        if first and not cached_scales:
            for retained_slot in tla.range_constexpr(retained_panels):
                tla.copy(
                    head_b[retained_slot],
                    _col(b + retained_slot * panel, panel, n, k),
                    cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None,
                )
    if tla.const_expr(resident_scales):
        whole_scale = _tile(sb1, k // MX, n, tla.arch.nNMxScale)
        sb_tiles = [whole_scale] * l1_slots
        if not cached_scales:
            tla.copy(whole_scale, _b_scales(sb, k // MX, n, k // MX))
    else:
        sb_tiles = [_tile(sb1 + slot * sk * n, sk, n, tla.arch.nNMxScale)
                    for slot in tla.range_constexpr(l1_slots)]
    for init_slot in tla.range_constexpr(l0_slots):
        tla.set_flag(av0[init_slot])
    # Queue weight panels before the input readiness wait.
    initial_panels = min(l1_slots, preload_limit) if preload_weights else 0
    for warm_slot in tla.range_constexpr(seeded, initial_panels):
        if tla.const_expr(warm_slot >= retained_panels or fill_retained):
            tile = head_b[warm_slot] if warm_slot < retained_panels else b_tiles[warm_slot]
            tla.copy(tile, _col(b + warm_slot * panel, panel, n, k),
                     cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
        if tla.const_expr(not resident_scales):
            tla.copy(sb_tiles[warm_slot], _b_scales(sb + warm_slot * sk, sk, n, k // MX))
    for load_slot in tla.range_constexpr(l1_slots):
        tla.set_flag(av1[load_slot])
        _load_panel(a, sa, b, sb, a_tiles[load_slot], sa_tiles[load_slot],
                    b_tiles[load_slot], sb_tiles[load_slot], av1[load_slot], rd1[load_slot],
                    ready_flags, first, load_slot, m, n, k, pitch, panel, keep_a,
                    resident_scales, resident_a, prefix_k, input_bands,
                    load_slot < max(initial_panels, seeded, 0 if fill_retained else retained_panels), bypass_weights, local_input,
                    wait_for_rows, packed_a)

    panels = k // panel
    remainder = panels % l1_slots
    # The final round can consume fewer panels than the L1 ring holds.
    # The immutable head panels are only used during the first ring traversal.
    for section in tla.range_constexpr(2 if retained_panels else 1):
        fixed_prefix = retained_panels > 0 and section == 0
        start_panel = l1_slots if section else 0
        stop_panel = l1_slots if fixed_prefix else panels
        for base in tla.range(start_panel, stop_panel, l1_slots):
            for slot in tla.range_constexpr(l1_slots):
                panel_id = slot if fixed_prefix else base + slot
                current_b = head_b[slot] if fixed_prefix and slot < retained_panels else b_tiles[slot]
                if remainder == 0 or panel_id < panels:
                    tla.wait_flag(rd1[slot])
                    for i in tla.range_constexpr(panel // inner):
                        lane = i % l0_slots
                        lhs = _tile(a0 + lane * padded_m * inner, m, inner, tla.arch.zN)
                        rhs = _tile(b0 + lane * inner * n, inner, n, tla.arch.nZ)
                        ak = panel_id * panel + i * inner if keep_a else i * inner
                        ask = panel_id * sk + i * step if keep_a or resident_a else i * step
                        bsk = panel_id * sk + i * step if resident_scales else i * step
                        tla.wait_flag(av0[lane])
                        tla.copy(lhs, _sub(a_tiles[slot], 0, ak, m, inner),
                                 scale=_sub(sa_tiles[slot], 0, ask, m, step))
                        tla.copy(rhs, _sub(current_b, i * inner, 0, inner, n),
                                 scale=_sub(sb_tiles[slot], bsk, 0, step, n))
                        if i + 1 == panel // inner:
                            tla.set_flag(av1[slot])
                        tla.set_flag(rd0[lane])
                        tla.wait_flag(rd0[lane])
                        init = base == 0 if i == 0 and slot == 0 else False
                        final = i + 1 == panel // inner and slot + 1 == l1_slots
                        if tla.const_expr(unit_sync):
                            if tla.const_expr(remainder):
                                final = i + 1 == panel // inner and panel_id == panels - 1
                                unit = 3 if final else 2
                            else:
                                unit = 3 if final and base == panels - l1_slots else 2
                        else:
                            unit = 0
                        if tla.const_expr(acc_free is not None):
                            if init:
                                tla.wait_flag(acc_free)
                        tla.mmad_mx(out, lhs, rhs, init_c=init, unit_flag=unit)
                        tla.set_flag(av0[lane])
                    reload_panel = panel_id + l1_slots if remainder else base + l1_slots
                    if reload_panel < panels:
                        _load_panel(a, sa, b, sb, a_tiles[slot], sa_tiles[slot], b_tiles[slot],
                                    sb_tiles[slot], av1[slot], rd1[slot], ready_flags, first,
                                    panel_id + l1_slots, m, n, k, pitch, panel, keep_a,
                                    resident_scales, resident_a, prefix_k, input_bands, False, bypass_weights,
                                    local_input, wait_for_rows, packed_a)
                        if tla.const_expr(len(next_weights)):
                            if panel_id + l1_slots == panels - 1:
                                _preload_second(l1, next_weights)

    for exit_l1 in tla.range_constexpr(l1_slots):
        tla.wait_flag(av1[exit_l1])
    for exit_slot in tla.range_constexpr(l0_slots):
        tla.wait_flag(av0[exit_slot])


@tla.jit
def _quantize_projection(raw, payload, scales, count: tla.Constexpr[int],
                         paired: tla.Constexpr[bool]):
    src = _row(raw, 1, count, count)
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt8), 1, count, count)
    sc = _row(tla.recast_ptr(scales, dtype=tla.UInt8), 1, count // MX, count // MX)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(tla.UInt16)
        group = tla.shift_right(lanes, 5)
        if tla.const_expr(paired):
            groups1 = tla.add(group, tla.full(4, dtype=tla.UInt16))
            end = count // 256 * 256
            in_window = _linear(raw, 128)
            for j in tla.range(0, end, 256):
                pair0, in_window = in_window.load(params=LOAD_INTERLEAVED_F32)
                pair1, in_window = in_window.load(params=LOAD_INTERLEAVED_F32)
                x0 = _pack_bf16(pair0[0], pair0[1])
                x1 = _pack_bf16(pair1[0], pair1[1])
                _mx256(x0, x1, group, groups1,
                       _sub(q, 0, j, 1, 128), _sub(q, 0, j + 128, 1, 128), _sub(sc, 0, j // MX, 1, 8))
            if tla.const_expr(end != count):
                lo = _sub(src, 0, end, 1, 64).load()
                hi = _sub(src, 0, end + 64, 1, 64).load()
                even, odd = tla.deinterleave(lo, hi)
                _mx128(_pack_bf16(even, odd), group, _sub(q, 0, end, 1, 128),
                       _sub(sc, 0, end // MX, 1, 4))
        else:
            for j in tla.range(0, count, 128):
                lo = _sub(src, 0, j, 1, 64).load()
                hi = _sub(src, 0, j + 64, 1, 64).load()
                even, odd = tla.deinterleave(lo, hi)
                x = _pack_bf16(even, odd)
                _mx128(x, group, _sub(q, 0, j, 1, 128), _sub(sc, 0, j // MX, 1, 4))


@tla.jit
def _publish(flag, async_wait: tla.Constexpr[bool], active=True):
    if tla.const_expr(async_wait):
        # Keep the rendezvous and publication ordered on the writeback pipe.
        tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE3)
    else:
        tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.ALL)
    if active:
        tla.cross_core_set_flag(flag, tla.pipes.MTE3)


@tla.jit
def _first_coords(task, per_m: tla.Constexpr[int], widths: tla.Constexpr[tuple],
                   p: tla.Constexpr[Tiles]):
    r = task // per_m * p.m
    i = task % per_m
    if tla.const_expr(p.balanced_large):
        # Over the two group parts, only cores 12 through 15 get two wide tiles.
        index = i % 28
        wide_tiles_first = i >= 28
        group_offset = 0 if i < 28 else 4
        g = group_offset + index // 4
        c = index % 4 * widths[0]
        kind = tla.as_numeric(0)
        if wide_tiles_first:
            if index >= 16:
                g = group_offset + (index - 16) // 3
                c = 4 * widths[0] + (index - 16) % 3 * widths[1]
                kind = tla.as_numeric(1)
        else:
            g = group_offset + index // 3
            c = 4 * widths[0] + index % 3 * widths[1]
            kind = tla.as_numeric(1)
            if index >= 12:
                g = group_offset + (index - 12) // 4
                c = (index - 12) % 4 * widths[0]
                kind = tla.as_numeric(0)
    elif tla.const_expr(p.early_w2):
        # Cores 20–27 stop after the four prefix groups.
        g = i // 2
        c = 640 + i % 2 * 96
        kind = tla.as_numeric(0)
        if i >= 8:
            g = i - 8
            c = tla.as_numeric(512)
            kind = tla.as_numeric(1)
        if i >= 12:
            g = (i - 12) // 2
            c = 832 + (i - 12) % 2 * 96
            kind = tla.as_numeric(0)
        if i >= 20:
            g = (i - 20) // 2
            c = (i - 20) % 2 * 256
            kind = tla.as_numeric(4)
        if i >= 28:
            j = i - 28
            g = 4 + j // 2
            c = j % 2 * 224
            kind = tla.as_numeric(3)
            if j >= 8:
                g = 4 + (j - 8) // 3
                c = 448 + (j - 8) % 3 * 192
                kind = tla.as_numeric(2)
    elif tla.const_expr(p.large_m_prefix):
        # Every core processes one tile of the first four groups. The last
        # four cores have no second tile and can start the output GEMM early.
        g = i // 2
        c = i % 2 * widths[0]
        kind = tla.as_numeric(0)
        if i >= 8:
            g = (i - 8) // 5
            c = 2 * widths[0] + (i - 8) % 5 * widths[1]
            kind = tla.as_numeric(1)
        if i >= 28:
            g = 4 + (i - 28) // 2
            c = 4 * widths[0] + (i - 28) % 2 * widths[1]
            kind = tla.as_numeric(1)
        if i >= 36:
            g = 4 + (i - 36) // 4
            c = (i - 36) % 4 * widths[0]
            kind = tla.as_numeric(0)
    elif tla.const_expr(p.row_pipeline and not p.row_pipeline_32):
        g = i // 4
        c = i % 4 * widths[0]
        kind = tla.as_numeric(0)
    elif tla.const_expr(p.overlap_projections):
        # The first four groups publish a contiguous prefix for the second GEMM.
        g = i // 4
        c = i % 4 * widths[0]
        kind = tla.as_numeric(0)
        if i >= 16:
            g = 4 + (i - 16) // 3
            c = (i - 16) % 3 * widths[1]
            kind = tla.as_numeric(1)
        if i >= 28:
            g = i - 24
            c = tla.as_numeric(3 * widths[1])
            kind = tla.as_numeric(2)
    elif tla.const_expr(p.balance_first):
        # Use smaller tiles for the first four groups so their portion of Y
        # is ready while the last four groups are still computing.
        g = i // 4
        c = i % 4 * widths[2]
        kind = tla.as_numeric(2)
        if i >= 16:
            g = 4 + (i - 16) // 3
            c = (i - 16) % 3 * widths[0]
            kind = 1 if (i - 16) % 3 == 2 else 0
    else:
        tiles_per_group = per_m // p.groups
        g = i // tiles_per_group
        c = i % tiles_per_group * widths[0]
        if tla.const_expr(len(widths) == 2):
            kind = 1 if i % tiles_per_group == tiles_per_group - 1 else 0
        else:
            kind = tla.as_numeric(0)
    return r, g, g * N1 + c, kind


@tla.jit
def _write_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, r, c,
             rows: tla.Constexpr[int], cols: tla.Constexpr[int], stride: tla.Constexpr[int],
             bf16_fixpipe: tla.Constexpr[bool], paired: tla.Constexpr[bool],
             packed_rows: tla.Constexpr[int] = 0):
    if tla.const_expr(bf16_fixpipe):
        count = rows * cols
        rounded = (count + 127) // 128 * 128
        if tla.const_expr(rounded != count):
            tail = _row(ub_acc + count, 1, rounded - count, rounded - count)
            with tla.vec.func(mode="simd"):
                mask, _ = tla.update_mask(rounded - count, dtype=BF16)
                tail.store(tla.full(0, dtype=BF16), mask=mask)
        _quantize_activations(ub_acc, f8, e8, rounded, paired)
    else:
        _quantize_projection(ub_acc, f8, e8, rows * cols, paired)
    tla.cross_core_set_flag(ub_free, tla.pipes.VECTOR)
    tla.set_flag(dma)
    tla.wait_flag(dma)
    if tla.const_expr(packed_rows):
        # Match the W2 L1 layout so its GM load can copy whole FP8 blocks.
        for col in tla.range(0, cols, FP8_C0):
            dst = yq.ptr + (c + col) * packed_rows + r * FP8_C0
            tla.copy(_row(dst, rows, FP8_C0, FP8_C0), _row(f8 + col, rows, FP8_C0, cols))
    else:
        tla.copy(_row(yq.ptr + r * stride + c, rows, cols, stride), _row(f8, rows, cols, cols))
    _store_scales(ysc.ptr, e8, r, c // MX, rows, cols // MX, stride // MX)
    tla.set_flag(written)


@tla.jit
def _project_intermediate(acc, ub_acc, a, sa, w, s, bufs, flags, ready,
                          ub_free, complete, first, reuse_ub, n_col, m: tla.Constexpr[int],
                          n: tla.Constexpr[int], p: tla.Constexpr[Tiles],
                          l0_slots: tla.Constexpr[int], bf16_fixpipe: tla.Constexpr[bool],
                          input_bands: tla.Constexpr[tuple] = (), next_weights=(),
                          cached_scales=False,
                          retain_weights: tla.Constexpr[bool] = False,
                          seed_retained: tla.Constexpr[bool] = False, acc_free=None):
    result = _tile(acc, m, n, tla.arch.L0Clayout)
    warm_w1 = p.balance_first and 33 <= p.rows <= 128
    tall_tile = p.balanced_large and p.rows >= 305
    warm_first_band = (tall_tile or p.early_w2) and input_bands == p.prefix_bands
    stream_last_groups = tall_tile and input_bands == p.suffix_bands
    warm_medium = p.balance_first and 129 <= p.rows <= 176
    preload = (warm_w1 or warm_medium or warm_first_band or p.overlap_projections
               or (p.local_x and m > 1) or p.row_pipeline
               or (p.rows >= 256 and p.group_major_x) or p.row_pipeline_32 or p.group_prefix_32)
    preload_limit = (p.l1_slots1 if warm_w1 or warm_first_band or p.overlap_projections
                     or (warm_medium and p.rows <= 144) or (p.row_pipeline_32 and p.x_wave) or p.group_prefix_32 else 2)
    input_pitch = K1 if p.local_x or p.group_major_x else p.groups * K1
    if tla.const_expr(retain_weights):
        used = _l1_bytes(m, n, K1, p.k1, p.resident_scales,
                         p.resident_a_scales1, p.l1_slots1)
        retained_panels = min(p.l1_slots1, (L1_BYTES - used) // (n * p.k1))
    else:
        retained_panels = 0
    _mx_gemm(result, a, sa, w.ptr + n_col * K1, s.ptr + n_col * K1 // MX,
             bufs, flags, ready, first, m, n, K1, input_pitch,
             p.k1, p.l0k, l0_slots, p.resident_scales, not bf16_fixpipe,
             p.resident_a_scales1, p.l1_slots1, 0, input_bands,
             preload, stream_last_groups or (p.row_pipeline_32 and p.rows >= 512), next_weights,
             local_input=p.local_x, preload_limit=preload_limit,
             cached_scales=cached_scales, retained_panels=retained_panels,
             seed_retained=seed_retained, acc_free=acc_free)
    if reuse_ub:
        tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
    if tla.const_expr(m == 1):
        tla.set_flag(complete)
        tla.wait_flag(complete)
        tla.copy(_row(ub_acc, 1, n, n), result, tla.params.CopyL0C2DstParams())
    elif tla.const_expr(bf16_fixpipe):
        half = m // 2
        dst = _row(ub_acc, half, n, n)
        tla.set_flag(complete)
        tla.wait_flag(complete)
        tla.copy(dst, _sub(result, 0, 0, half, n), tla.params.CopyL0C2DstParams(
            l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0
        ))
        tla.copy(dst, _sub(result, half, 0, half, n), tla.params.CopyL0C2DstParams(
            l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1
        ))
    else:
        split = tla.params.CopyL0C2DstParams(
            unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M
        )
        tla.copy(_row(ub_acc, m, n, n), result, split)


class AttentionEpilogue:
    """Fused inverse RoPE, MX quantization, and two grouped MX GEMMs."""

    def __init__(self, tiles: Tiles):
        self.tiles = tiles

    @tla.jit
    def __call__(self, x, sin, cos, w1, s1, w2, s2, aq, asc, yq, ysc, out):
        self.kernel(x, sin, cos, w1, s1, w2, s2, aq, asc, yq, ysc, out)

    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel(self, x: tla.Tensor, sin: tla.Tensor, cos: tla.Tensor,
               w1: tla.Tensor, s1: tla.Tensor, w2: tla.Tensor, s2: tla.Tensor,
               aq: tla.Tensor, asc: tla.Tensor, yq: tla.Tensor, ysc: tla.Tensor,
               out: tla.Tensor):
        p = self.tiles
        m = p.m
        split_middle = p.early_input_groups > 0
        early_x_groups = p.early_input_groups if split_middle else p.groups // 2
        half = m // 2
        n1 = p.n1
        n2 = p.n2
        wide_rows = p.row_pipeline and not p.row_pipeline_32
        warm_output = wide_rows or p.row_pipeline_32 or p.group_prefix_32 or (p.balance_first and 48 <= p.rows <= 144)
        # Eight cores cover W2 columns for both slabs with one weight scan each.
        full_row_output = wide_rows and m >= 192
        row_y_parts = 2 if full_row_output else 1
        row_y_prefix = 4 * N1 if full_row_output else 0
        short_grouped = p.balance_first and 1 < p.rows <= 32
        medium_grouped = p.balance_first and 129 <= p.rows <= 176
        single_row = p.local_x and m == 1
        local_batch = p.local_x and not single_row
        packed_y = ((p.balance_first and 2 <= p.rows <= 176)
                    or (p.overlap_projections and m <= 192))
        grouped_input = (p.group_prefix_32 or p.large_m_prefix or p.overlap_projections
                         or (short_grouped and not local_batch) or medium_grouped
                         or (p.balance_first and 48 <= p.rows <= 128))
        k2 = p.groups * N1
        width = p.groups * K1
        if tla.const_expr(p.balanced_large):
            tiles1 = 56
            widths = (160,128)
            count2 = 28
            widths2 = (160,176,192)
        elif tla.const_expr(p.early_w2):
            tiles1 = 48
            widths = (96, 128, 192, 224, 256)
            count2 = 28
            widths2 = (160, 192, 208)
        elif tla.const_expr(p.large_m_prefix):
            tiles1 = 52
            widths = (192, 128)
            count2 = 28
            widths2 = (176, n2)
        elif tla.const_expr(wide_rows):
            tiles1 = (N1 // n1) * p.groups
            widths = (n1,)
            count2 = 24
            widths2 = (n2, 192, 208)
        elif tla.const_expr(p.overlap_projections):
            tiles1 = 4 * p.groups
            widths = (256, n1, N1 - 3 * n1)
            count2 = 28
            widths2 = (128, n2)
        elif tla.const_expr(p.balance_first):
            tiles1 = 28
            widths = (352, 320, 256)
            count2 = 28
            widths2 = (192, 160) if local_batch or (grouped_input and not medium_grouped) else (192, 176, 160)
        else:
            tiles1 = p.groups * ((N1 + n1 - 1) // n1)
            widths = (n1, N1 % n1) if N1 % n1 else (n1,)
            count2 = (N2 + n2 - 1) // n2
            widths2 = (n2, N2 % n2) if N2 % n2 else (n2,)
        if tla.const_expr(single_row):
            widths2 = (208, 192, 160)
        ep_elems = (n1 + 127) // 128 * 128 if m == 1 else half * n1
        bf16_fixpipe = m == 1 or (p.bf16_epilogue and m % 32 == 0)
        accumulator_bytes = ep_elems * (2 if bf16_fixpipe else 4)
        l1_bytes = max(
            _l1_bytes(m, n1, K1, p.k1, p.resident_scales, p.resident_a_scales1, p.l1_slots1),
            _l1_bytes(m, n2, k2, p.k2, p.resident_scales, p.resident_a_scales2, p.l1_slots2),
        )
        if tla.const_expr(short_grouped and m == 32):
            # A narrower tile can fit the entire activation in L1 and need more space.
            for l1_first_kind in tla.range_constexpr(len(widths)):
                l1_bytes = max(l1_bytes, _l1_bytes(m, widths[l1_first_kind], K1, p.k1, p.resident_scales,
                                                   p.resident_a_scales1, p.l1_slots1))
            for l1_second_kind in tla.range_constexpr(len(widths2)):
                l1_bytes = max(l1_bytes, _l1_bytes(m, widths2[l1_second_kind], k2, p.k2, p.resident_scales,
                                                   p.resident_a_scales2, p.l1_slots2))
        if tla.const_expr(full_row_output):
            l1_bytes = L1_BYTES
            full_m, full_n = p.m_tiles * m, 128
            full_l1 = _l1_bytes(full_m, full_n, k2, p.k2, True, True)
            l1_bytes = max(l1_bytes, full_l1)
        if tla.const_expr(single_row):
            narrow_slack = L1_BYTES - _l1_bytes(m, 256, K1, p.k1, p.resident_scales,
                                                p.resident_a_scales1, p.l1_slots1)
            wide_slack = L1_BYTES - _l1_bytes(m, n1, K1, p.k1, p.resident_scales,
                                              p.resident_a_scales1, p.l1_slots1)
            prefetch_slack = (narrow_slack, narrow_slack, wide_slack)
            prefetch_limit = 3
        elif tla.const_expr(p.balanced_large or p.early_w2 or
                            (p.group_prefix_32 and p.rows >= 48)):
            free_after_w1 = L1_BYTES - _l1_bytes(m, n1, K1, p.k1, p.resident_scales,
                                                 p.resident_a_scales1, p.l1_slots1)
            prefetch_slack = (free_after_w1,) * len(widths2)
            prefetch_limit = 3 if p.rows == 192 else W2_PREFETCH_PANELS
        else:
            prefetch_slack = (0,) * len(widths2)
            prefetch_limit = 0
        max_n = max(n1, n2)
        padded_m = (m + 15) // 16 * 16
        l0_slots1 = min(2, L0_AB_BYTES // (padded_m * p.l0k), L0_AB_BYTES // (n1 * p.l0k))
        l0_slots2 = min(2, L0_AB_BYTES // (padded_m * p.l0k2), L0_AB_BYTES // (n2 * p.l0k2))
        rope_elems = p.rope_rows * p.rope_heads * HEAD_DIM
        rope_bytes = 6 * rope_elems + 1024 * p.rope_rows + 2 * rope_elems // MX
        if tla.const_expr(local_batch):
            capacity = m * max(p.suffix_bands) // 2 * HEAD_DIM
            rope_bytes = 6 * capacity + 512 * m + 2 * capacity // MX
        quant_bytes = accumulator_bytes + ep_elems + ep_elems // MX
        separate_scratch = p.x_wave or grouped_input or local_batch
        scratch_bytes = rope_bytes if separate_scratch else max(rope_bytes, quant_bytes)
        scratch = tla.allocate(scratch_bytes, tla.UInt8, tla.AddressSpace.ub, 256)
        if tla.const_expr(separate_scratch):
            # Fixpipe can write Y while the vectors are still preparing X.
            scratch_y = tla.allocate(quant_bytes, tla.UInt8, tla.AddressSpace.ub, 256)
        else:
            scratch_y = scratch
        ub_acc = tla.recast_ptr(scratch_y, dtype=BF16 if bf16_fixpipe else F32)
        waves = p.m_tiles if p.x_wave else 1
        tasks_per_wave = tiles1 if p.x_wave else p.m_tiles * tiles1
        # Cross-core flag ids are capped at 16 per mode. Long rows reuse a bounded
        # ring of activation/output flags instead of one flag per wave (each id's
        # counter holds up to 15 pending sets, and ring slots stay far below that).
        ring_x = 4 if waves > 4 else waves
        ready_x = [[tla.cross_flag(f"activation_wave_{wave}_slab_{slab}")
                    for slab in tla.range_constexpr(p.x_slabs)]
                   for wave in tla.range_constexpr(ring_x)]
        if tla.const_expr(grouped_input):
            ready_x_prefix = [tla.cross_flag(f"activation_prefix_slab_{slab}")
                              for slab in tla.range_constexpr(p.x_slabs)]
        else:
            ready_x_prefix = ready_x[0]
        if tla.const_expr(wide_rows):
            # The first two input groups feed the cores that also take a W1 tail.
            ready_x_prefix_by_row = [
                [tla.cross_flag(f"row_{wave}_prefix_{slab}") for slab in tla.range_constexpr(p.x_slabs)]
                for wave in tla.range_constexpr(ring_x)
            ]
        publish_prefix = grouped_input or p.balance_first
        async_publish = (p.overlap_projections or p.large_m_prefix or p.row_pipeline
                         or p.group_prefix_32 or short_grouped or medium_grouped
                         or (p.balance_first and 60 <= p.rows <= 112) or split_middle)
        short_y_prefix = (grouped_input and p.balance_first
                          and (80 <= m <= 112 or medium_grouped and m <= 144))
        prefix_k = early_x_groups * N1 if split_middle else (3 * N1 if short_y_prefix else 0)
        if tla.const_expr(split_middle):
            # Each early group emits four contiguous 256-column W1 tiles.
            prefix_tasks = 4 * early_x_groups
        elif tla.const_expr(p.group_prefix_32):
            prefix_tasks = tiles1 // 2
        elif tla.const_expr(short_y_prefix):
            prefix_tasks = 12
        else:
            prefix_tasks = 28 if p.large_m_prefix else 16
        y_parts = p.m_tiles * row_y_parts if p.row_pipeline else (2 if publish_prefix else 1)
        ring_y = 4 if y_parts > 4 else y_parts
        ready_y = [tla.cross_flag(f"projection_part_{part}")
                   for part in tla.range_constexpr(ring_y)]
        drained = tla.cross_flag("gemm1_drained")
        ub_free = tla.cross_flag("gemm1_ub_free")
        core = tla.arch.block_idx()
        cores = tla.arch.block_num()
        l1 = tla.allocate(L1_BYTES if (
            p.balanced_large or single_row or p.early_w2
            or p.group_prefix_32
            or (p.rows >= 256 and p.group_major_x) or p.row_pipeline_32
        ) else l1_bytes,
                          tla.UInt8, tla.AddressSpace.l1, 1024)
        stagger_vec = p.row_pipeline_32 and p.x_wave and not grouped_input and not wide_rows and y_parts == waves
        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
            if tla.const_expr(p.local_x):
                _, local_group, _, unused_kind = _first_coords(core, tiles1, widths, p)
                if tla.const_expr(single_row):
                    _prepare_local_x(x, sin, cos, l1, scratch, local_group, ready_x[0], p.suffix_bands)
                else:
                    _prepare_batch_local_x(x, sin, cos, l1, scratch, local_group, ready_x[0], p)
            elif tla.const_expr(wide_rows):
                for x_wave in tla.range_constexpr(waves):
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, x_wave, 0, 2)
                        _publish(ready_x_prefix_by_row[x_wave % ring_x][slab_id], async_publish, core < 8)
                        _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, x_wave, 2, 6)
                        _publish(ready_x[x_wave % ring_x][slab_id], async_publish, core >= 8 or core // 4 == x_wave)
            elif tla.const_expr(p.large_m_prefix or p.group_prefix_32):
                if tla.const_expr(p.group_prefix_32 and p.rows == 256):
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, 0, 0, p.groups // 2)
                        _publish(ready_x_prefix[slab_id], async_publish)
                        _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, 0, p.groups // 2, p.groups // 2)
                        _publish(ready_x[0][slab_id], async_publish)
                else:
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, 0, 0, p.groups // 2)
                        _publish(ready_x_prefix[slab_id], async_publish)
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, 0, p.groups // 2, p.groups // 2)
                        _publish(ready_x[0][slab_id], async_publish)
            else:
                for x_wave in tla.range_constexpr(1 if stagger_vec else waves):
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        if tla.const_expr(grouped_input):
                            # Feed the groups that publish the first half of the Y reduction first.
                            _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, x_wave, 0, early_x_groups)
                            _publish(ready_x_prefix[slab_id], async_publish)
                            _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, x_wave, early_x_groups, p.groups - early_x_groups)
                        else:
                            _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, x_wave, 0, p.groups)
                        _publish(ready_x[x_wave % ring_x][slab_id], async_publish)

            f8 = tla.recast_ptr(scratch_y + accumulator_bytes, dtype=FP8)
            e8 = tla.recast_ptr(scratch_y + accumulator_bytes + ep_elems, dtype=E8)
            sub = tla.arch.sub_block_idx()
            dma = tla.flag("projection_produced", tla.pipes.VECTOR, tla.pipes.MTE3)
            written = tla.flag("projection_written", tla.pipes.MTE3, tla.pipes.VECTOR)
            tla.set_flag(written)
            for part in tla.range_constexpr(y_parts):
                if tla.const_expr(stagger_vec and part + 1 < waves):
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _prepare_x(x, sin, cos, aq, asc, scratch, p, slab_id, part + 1, 0, p.groups)
                        _publish(ready_x[(part + 1) % ring_x][slab_id], async_publish)
                first_wave = part // row_y_parts if p.row_pipeline else 0
                last_wave = first_wave + 1 if p.row_pipeline else waves
                for y_wave in tla.range_constexpr(first_wave, last_wave):
                    vector_first = (core + cores - 4 * y_wave) % cores if wide_rows else core
                    for slot in tla.range(vector_first, tasks_per_wave, cores):
                        # Keep the main tiles on the same cores and rotate the four tail tiles.
                        vec_local = core if wide_rows and slot == vector_first else slot
                        vec_task = y_wave * tasks_per_wave + vec_local
                        active = not publish_prefix or ((part == 0 and vec_task < prefix_tasks)
                                                        or (part == 1 and vec_task >= prefix_tasks))
                        if tla.const_expr(full_row_output):
                            active = (vec_local < 4 * (row_y_prefix // N1)) == (part % row_y_parts == 0)
                        if active:
                            vr, unused_group, vc, vec_kind = _first_coords(vec_task, tiles1, widths, p)
                            tla.cross_core_wait_flag(drained, tla.pipes.VECTOR)
                            tla.wait_flag(written)
                            if tla.const_expr(m == 1):
                                if sub != 0:
                                    tla.cross_core_set_flag(ub_free, tla.pipes.VECTOR)
                                    tla.set_flag(written)
                            if m != 1 or sub == 0:
                                vec_rows = 1 if m == 1 else half
                                for vec_variant in tla.range_constexpr(len(widths)):
                                    if len(widths) == 1 or vec_kind == vec_variant:
                                        _write_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written,
                                                 vr + sub * half, vc, vec_rows, widths[vec_variant],
                                                 k2, bf16_fixpipe, p.paired_quant, m if packed_y else 0)
                if tla.const_expr(part + 1 == y_parts):
                    tla.wait_flag(written)
                if tla.const_expr(wide_rows):
                    _publish(ready_y[part % ring_y], async_publish, full_row_output or core >= 8 or core // 4 == part)
                else:
                    _publish(ready_y[part % ring_y], async_publish)

        with tla.cube():
            a0 = tla.allocate(padded_m * max(l0_slots1 * p.l0k, l0_slots2 * p.l0k2),
                              FP8, tla.AddressSpace.l0a, 1024)
            b0 = tla.allocate(max(l0_slots1 * n1 * p.l0k, l0_slots2 * n2 * p.l0k2),
                              FP8, tla.AddressSpace.l0b, 1024)
            acc = tla.allocate(padded_m * max_n, F32, tla.AddressSpace.l0c, 1024)
            bufs = (l1, a0, b0)
            av1 = [tla.flag(f"l1_free_{i}", tla.pipes.MTE1, tla.pipes.MTE2)
                   for i in tla.range_constexpr(max(p.l1_slots1, p.l1_slots2))]
            rd1 = [tla.flag(f"l1_ready_{i}", tla.pipes.MTE2, tla.pipes.MTE1)
                   for i in tla.range_constexpr(max(p.l1_slots1, p.l1_slots2))]
            av0 = [tla.flag("l0_free_even", tla.pipes.CUBE, tla.pipes.MTE1),
                   tla.flag("l0_free_odd", tla.pipes.CUBE, tla.pipes.MTE1)]
            rd0 = [tla.flag("l0_ready_even", tla.pipes.MTE1, tla.pipes.CUBE),
                   tla.flag("l0_ready_odd", tla.pipes.MTE1, tla.pipes.CUBE)]
            flags = (av1, rd1, av0, rd0)
            acc_free = tla.flag("fixpipe_done", tla.pipes.FIX, tla.pipes.CUBE)
            first_complete = tla.flag("gemm1_complete", tla.pipes.CUBE, tla.pipes.FIX)
            tla.set_flag(acc_free)
            retain_long_w1 = p.m_tiles >= 2 and p.group_major_x
            for a_wave in tla.range_constexpr(waves):
                if core >= tasks_per_wave:
                    for idle_slab in tla.range_constexpr(p.x_slabs):
                        tla.cross_core_wait_flag(ready_x[a_wave % ring_x][idle_slab], tla.pipes.MTE2)
                cube_first = (core + cores - 4 * a_wave) % cores if wide_rows else core
                for slot in tla.range(cube_first, tasks_per_wave, cores):
                    first_local = core if wide_rows and slot == cube_first else slot
                    first_task = a_wave * tasks_per_wave + first_local
                    r, g, c, cube_kind = _first_coords(first_task, tiles1, widths, p)
                    if tla.const_expr(p.local_x):
                        x_offset = tla.as_numeric(0)
                    elif tla.const_expr(p.group_major_x):
                        x_offset = (g * p.m * p.m_tiles + r) * K1
                    else:
                        x_offset = r * width + g * K1
                    aquant = aq.ptr + x_offset
                    ascale = asc.ptr + x_offset // MX
                    if tla.const_expr(wide_rows):
                        reuse_scales = False
                        if tla.const_expr(a_wave > 0 and full_row_output):
                            # Cores 0 through 3 replaced these scales when they processed the tail in wave 0.
                            reuse_scales = core >= 4 and slot == cube_first
                        if g < 2:
                            _project_intermediate(acc, ub_acc, aquant, ascale, w1, s1, bufs, flags,
                                                  ready_x_prefix_by_row[a_wave % ring_x], ub_free, first_complete,
                                                  tla.as_numeric(True), first_task != core,
                                                  c, m, n1, p, l0_slots1, bf16_fixpipe, cached_scales=reuse_scales, acc_free=acc_free)
                        else:
                            _project_intermediate(acc, ub_acc, aquant, ascale, w1, s1, bufs, flags,
                                                  ready_x[a_wave % ring_x], ub_free, first_complete,
                                                  tla.as_numeric(True), first_task != core,
                                                  c, m, n1, p, l0_slots1, bf16_fixpipe, cached_scales=reuse_scales, acc_free=acc_free)
                    elif tla.const_expr(p.large_m_prefix or p.group_prefix_32):
                        for group_part in tla.range_constexpr(2):
                            if (first_local < prefix_tasks) == (group_part == 0):
                                part_ready = ready_x_prefix if group_part == 0 else ready_x[a_wave % ring_x]
                                band_layout = p.prefix_bands if group_part == 0 else p.suffix_bands
                                group_start = 0 if group_part == 0 else prefix_tasks
                                group_first = tla.as_numeric(True) if p.large_m_prefix else first_local < group_start + cores
                                if tla.const_expr((p.balanced_large and group_part == 1) or p.early_w2):
                                    next_col, next_kind = _output_coords(core, widths2, p)
                                    final_w1 = first_local + cores >= tasks_per_wave if p.early_w2 else True
                                    next_weights = (w2.ptr, next_col, next_kind, widths2, k2, p.k2,
                                                    prefetch_slack, p.l1_slots2, prefetch_limit, True, final_w1)
                                else:
                                    next_weights = ()
                                for cube_variant in tla.range_constexpr(len(widths)):
                                    if cube_kind == cube_variant:
                                        _project_intermediate(acc, ub_acc, aquant, ascale, w1, s1, bufs, flags,
                                                              part_ready, ub_free, first_complete,
                                                              group_first, first_task != core, c, m,
                                                              widths[cube_variant], p, l0_slots1, bf16_fixpipe,
                                                              band_layout, next_weights, acc_free=acc_free)
                    else:
                        for cube_variant in tla.range_constexpr(len(widths)):
                            if tla.const_expr(len(widths) == 1):
                                _project_intermediate(acc, ub_acc, aquant, ascale, w1, s1, bufs, flags,
                                                      ready_x[a_wave % ring_x], ub_free, first_complete,
                                                      slot == cube_first, first_task != core,
                                                      c, m, widths[cube_variant], p, l0_slots1,
                                                      bf16_fixpipe, p.prefix_bands, acc_free=acc_free,
                                                      cached_scales=(retain_long_w1
                                                                     and first_task != core),
                                                      retain_weights=retain_long_w1,
                                                      seed_retained=retain_long_w1)
                            elif cube_kind == cube_variant:
                                for side in tla.range_constexpr(2 if split_middle else 1):
                                    if not split_middle or (g < early_x_groups) == (side == 0):
                                        prefix_variant = 2 if p.balance_first else 0
                                        prefix_group = side == 0 if split_middle else grouped_input and cube_variant == prefix_variant
                                        ready_group = ready_x_prefix if prefix_group else ready_x[a_wave % ring_x]
                                        bands = p.prefix_bands if prefix_group else p.suffix_bands
                                        first_for_group = p.overlap_projections or first_local == core
                                        if tla.const_expr(single_row):
                                            next_col, next_kind = _output_coords(core, widths2, p)
                                            next_weights = (w2.ptr, next_col, next_kind, widths2, k2, p.k2,
                                                            prefetch_slack, p.l1_slots2, prefetch_limit, False, True)
                                        else:
                                            next_weights = ()
                                        _project_intermediate(acc, ub_acc, aquant, ascale, w1, s1, bufs, flags,
                                                              ready_group, ub_free, first_complete,
                                                              first_for_group, first_task != core, c, m, widths[cube_variant], p,
                                                              l0_slots1, bf16_fixpipe, bands, next_weights, acc_free=acc_free,
                                                              cached_scales=False,
                                                              retain_weights=retain_long_w1)
                    tla.cross_core_set_flag(drained, tla.pipes.FIX)
                    tla.set_flag(acc_free)
            if not p.row_pipeline and not p.group_prefix_32 and p.x_wave and core < tasks_per_wave:
                tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)

            if tla.const_expr(p.group_prefix_32 and p.rows >= 48):
                next_col, next_kind = _output_coords(core, widths2, p)
                _preload_second(
                    l1,
                    (w2.ptr, next_col, next_kind, widths2, k2, p.k2,
                     prefetch_slack, p.l1_slots2, prefetch_limit, False, True),
                )
            if core >= p.m_tiles * count2:
                tla.cross_core_wait_flag(ready_y[0], tla.pipes.MTE2)
            for out_wave in tla.range_constexpr(p.m_tiles if p.row_pipeline else 1):
                # Leave L2 capacity for X and Y when W2 streams the widest row tiles.
                bypass_weights = (p.large_m_prefix or (False)
                                  or (p.group_prefix_32 and p.rows > 240 and p.rows != 256))
                ready_out = ([ready_y[(out_wave * row_y_parts + part) % ring_y]
                              for part in tla.range_constexpr(row_y_parts)]
                             if p.row_pipeline else ready_y)
                stage_prefix = row_y_prefix if full_row_output else prefix_k
                work = count2 if p.row_pipeline else p.m_tiles * count2
                first_output = core
                if tla.const_expr(p.row_pipeline_32):
                    # Spread remainder tiles across different cores in each row slab.
                    remainder = count2 % cores
                    first_output = (core + (out_wave + 1) * remainder) % cores
                elif tla.const_expr(wide_rows):
                    # The cores with a W1 tail take one wide W2 tile across both slabs.
                    if core >= 8:
                        first_output = core - 4
                    elif not full_row_output and core // 4 == out_wave:
                        first_output = core % 4
                    else:
                        first_output = work
                for second_task in tla.range(first_output, work, cores):
                    yr = (out_wave if p.row_pipeline else second_task // count2) * m
                    tile_index = second_task % count2
                    yc, kind = _output_coords(tile_index, widths2, p)
                    valid = m if p.row_pipeline_32 else _valid_rows(p.rows, yr, m)
                    y = yq.ptr + yr * k2
                    ys = ysc.ptr + yr * k2 // MX
                    reuse_scales = False
                    if tla.const_expr(full_row_output and out_wave > 0):
                        # Here the narrow tiles on cores 8 and above keep the same W2 columns.
                        reuse_scales = core >= 8
                    if tla.const_expr(p.row_pipeline_32 and out_wave > 0 and count2 == 32):
                        reuse_scales = True
                    for out_variant in tla.range_constexpr(len(widths2)):
                        if len(widths2) == 1 or kind == out_variant:
                            _project_out(acc, out, y, ys, w2, s2, bufs, flags, ready_out, first_complete,
                                         second_task == first_output, yr, yc, valid, m, widths2[out_variant], k2,
                                         p.k2, p.l0k2, l0_slots2, p.resident_scales, p.resident_a_scales2,
                                         p.l1_slots2, stage_prefix, warm_output, bypass_weights,
                                         min(prefetch_limit, p.l1_slots2,
                                             prefetch_slack[out_variant] // (widths2[out_variant] * p.k2)),
                                         cached_scales=reuse_scales,
                                         retain_weights=((full_row_output and out_variant > 0) or (p.row_pipeline_32 and count2 == 32)),
                                         fill_retained=out_wave == 0, packed_a=packed_y, acc_free=acc_free,
                                         preload_all=p.group_prefix_32)
                    tla.set_flag(acc_free)
            if tla.const_expr(full_row_output):
                # The cores with a W1 tail cover both row slabs using one narrower W2 tile.
                if core < 8:
                    tla.wait_flag(acc_free)
                    _project_out(acc, out, yq.ptr, ysc.ptr, w2, s2, bufs, flags, ready_y, first_complete,
                                 tla.as_numeric(True), 0, core * full_n, p.rows, full_m, full_n, k2,
                                 p.k2, 64, 2, True, True, 2, row_y_prefix, True, True, 0, wait_for_rows=True)
                    tla.set_flag(acc_free)
            tla.wait_flag(acc_free)
            if (p.row_pipeline or p.group_prefix_32 or not p.x_wave) and core < tasks_per_wave:
                tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
            if tla.const_expr(p.large_m_prefix):
                prefix_only_start = 20 if p.early_w2 else 24
                if not p.balanced_large and core >= prefix_only_start:
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        tla.cross_core_wait_flag(ready_x[0][slab_id], tla.pipes.MTE2)
            elif tla.const_expr(p.group_prefix_32):
                for slab_id in tla.range_constexpr(p.x_slabs):
                    if core >= prefix_tasks:
                        tla.cross_core_wait_flag(ready_x_prefix[slab_id], tla.pipes.MTE2)
                    elif core + cores >= tasks_per_wave:
                        tla.cross_core_wait_flag(ready_x[0][slab_id], tla.pipes.MTE2)
            elif tla.const_expr(grouped_input):
                # With tail tiles, the first four cores already consumed both groups.
                first_prefix_only_core = 0 if p.balance_first else 4
                for slab_id in tla.range_constexpr(p.x_slabs):
                    if core >= 4 * early_x_groups:
                        tla.cross_core_wait_flag(ready_x_prefix[slab_id], tla.pipes.MTE2)
                    elif core >= first_prefix_only_core:
                        tla.cross_core_wait_flag(ready_x[0][slab_id], tla.pipes.MTE2)


@tla.jit
def _output_coords(i, widths: tla.Constexpr[tuple], p: tla.Constexpr[Tiles]):
    if tla.const_expr(p.local_x and p.m == 1):
        wide, middle, narrow = widths
        lead = i * wide
        mid = 8 * wide + (i - 8) * middle
        tail = 8 * (wide + middle) + (i - 16) * narrow
        c = lead if i < 8 else (mid if i < 16 else tail)
        kind = 0 if i < 8 else (1 if i < 16 else 2)
    elif tla.const_expr(p.balanced_large):
        narrow, middle, wide = widths
        c = i * wide
        kind = tla.as_numeric(2)
        if i >= 4:
            c = 4 * wide + (i - 4) * middle
            kind = tla.as_numeric(1)
        if i >= 12:
            c = 4 * wide + 8 * middle + (i - 12) * narrow
            kind = tla.as_numeric(0)
        if i >= 16:
            c = 4 * wide + 8 * middle + 4 * narrow + (i - 16) * wide
            kind = tla.as_numeric(2)
    elif tla.const_expr(p.early_w2):
        c = i * 160
        kind = tla.as_numeric(0)
        if i >= 12:
            c = 1920 + (i - 12) * 192
            kind = tla.as_numeric(1)
        if i >= 20:
            c = 3456 + (i - 20) * 208
            kind = tla.as_numeric(2)
    elif tla.const_expr(p.large_m_prefix):
        short, wide = widths
        extra = (N2 - 24 * short - 4 * wide) // (wide - short)
        extra_tiles = i if i < extra else extra
        front = i * short + extra_tiles * (wide - short)
        c = front if i < 24 else N2 - 4 * wide + (i - 24) * wide
        kind = 1 if i < extra or i >= 24 else 0
    elif tla.const_expr(p.row_pipeline and not p.row_pipeline_32):
        wide, short, middle = widths
        kind = 0 if i < 4 else (1 if i < 8 else 2)
        c = (i * wide if i < 4 else
             4 * wide + (i - 4) * short if i < 8 else
             4 * wide + 4 * short + (i - 8) * middle)
    elif tla.const_expr(p.overlap_projections):
        # Cores with a first-projection tail take fewer output columns.
        c = i * widths[0] if i < 4 else 4 * widths[0] + (i - 4) * widths[1]
        kind = 0 if i < 4 else 1
    elif tla.const_expr(p.balance_first):
        front = i * widths[0]
        middle = 16 * widths[0] + (i - 16) * widths[1]
        tail_width = widths[0] if len(widths) == 2 else widths[2]
        tail_kind = 0 if len(widths) == 2 else 2
        back = 16 * widths[0] + 8 * widths[1] + (i - 24) * tail_width
        c = front if i < 16 else (middle if i < 24 else back)
        kind = 0 if i < 16 else (1 if i < 24 else tail_kind)
    else:
        c = i * widths[0]
        kind = 1 if len(widths) == 2 and c + widths[0] > N2 else 0
    return c, kind


@tla.jit
def _project_out(acc, out, a, sa, w, s, bufs, flags, ready, complete, first, r, c, valid,
                 m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
                 panel: tla.Constexpr[int], inner: tla.Constexpr[int], l0_slots: tla.Constexpr[int],
                 resident_scales: tla.Constexpr[bool], resident_a: tla.Constexpr[bool],
                 l1_slots: tla.Constexpr[int], prefix_k: tla.Constexpr[int],
                 preload_weights: tla.Constexpr[bool], bypass_weights: tla.Constexpr[bool],
                 seeded: tla.Constexpr[int], wait_for_rows: tla.Constexpr[bool] = False,
                 cached_scales=False, retain_weights: tla.Constexpr[bool] = False,
                 fill_retained: tla.Constexpr[bool] = False,
                 packed_a: tla.Constexpr[bool] = False, acc_free=None,
                 preload_all: tla.Constexpr[bool] = False):
    result = _tile(acc, m, n, tla.arch.L0Clayout)
    if tla.const_expr(retain_weights):
        used = _l1_bytes(m, n, k, panel, resident_scales, resident_a, l1_slots)
        retained_panels = min(l1_slots, (L1_BYTES - used) // (n * panel))
    else:
        retained_panels = 0
    warm_panels = (l1_slots if preload_all else max(2, retained_panels)) if preload_weights else 2
    if tla.const_expr(prefix_k > 0 and 80 <= m <= 144):
        warm_panels = 5 if m == 80 else 4
    _mx_gemm(result, a, sa, w.ptr + c * k, s.ptr + c * k // MX,
             bufs, flags, ready, first, m, n, k, k, panel, inner, l0_slots,
             resident_scales, m != 1, resident_a, l1_slots, prefix_k, (), preload_weights,
             bypass_weights, (), seeded=seeded, wait_for_rows=wait_for_rows, cached_scales=cached_scales,
             retained_panels=retained_panels, fill_retained=fill_retained, packed_a=packed_a,
              preload_limit=warm_panels, acc_free=acc_free)
    if tla.const_expr(m == 1):
        tla.set_flag(complete)
        tla.wait_flag(complete)
    if valid > 0:
        tla.copy(_sub(out, r, c, valid, n), _sub(result, 0, 0, valid, n),
                 tla.params.CopyL0C2DstParams(unit_flag=0 if m == 1 else 3))


@lru_cache(maxsize=16)
def _cores(device):
    return int(torch_npu.npu.get_device_properties(device).cube_core_num)


@lru_cache(maxsize=128)
def _tiles(t, groups, cores):
    group8_on_32 = groups == 8 and cores == 32
    bypass_raw_x = groups == 8 and (
        (cores in (28, 32) and 128 <= t <= 512) or (cores == 28 and 65 <= t <= 128)
        or (cores == 32 and t >= 528)
    )
    short_bands = (1, 3, 4) if 1 < t <= 16 else ((2, 6) if 16 < t <= 32 else ())
    if group8_on_32 and t == 1:
        return Tiles(t, 1, 1, groups, 256, 160, 512, 256, 64, 1, 2,
                     x_slabs=1, l1_slots2=4)
    if group8_on_32 and short_bands:
        m = (t + 15) // 16 * 16
        rope_rows, rope_heads = (1, 4) if m == 16 else (2, 3)
        return Tiles(t, m, 1, groups, 256, 160, 256, 256, 128, rope_rows, rope_heads,
                     x_slabs=len(short_bands), l1_slots1=4, l1_slots2=4, group_prefix_32=True,
                     prefix_bands=short_bands, suffix_bands=short_bands,
                     paired_quant=t == 32)
    if groups == 8 and cores == 28 and t == 1:
        bands = (2, 2, 4)
        return Tiles(t, 1, 1, groups, 352, 208, 256, 256, 64, 1, 2,
                     x_slabs=len(bands), balance_first=True, resident_a_scales1=True,
                     resident_a_scales2=True, l1_slots1=3, l1_slots2=5,
                     prefix_bands=bands, suffix_bands=bands, local_x=True)
    if groups == 8 and cores == 28 and 2 <= t <= 32:
        # The activation tile stays in each Cube's own L1.
        local_m = 16 if t <= 16 else 32
        bands = (2, 2, 4) if local_m == 16 else (2, 2, 2, 2)
        return Tiles(t, local_m, 1, groups, 352, 192, 256, 256, 64, 1, 2,
                     x_slabs=len(bands), balance_first=True, resident_a_scales1=True,
                     l1_slots1=4 if local_m == 16 else 3, l1_slots2=4,
                     prefix_bands=bands, suffix_bands=bands, local_x=True)
    if groups == 8 and cores == 28 and t <= 176:
        # The widest first projection tile reaches the L0C limit above M=176.
        m = (t + 15) // 16 * 16
        middle_rows = 65 <= t <= 112
        # Queue four shorter W1 panels before waiting for the first input band.
        panel1 = 512 if m <= 112 and not middle_rows else 256
        panel2 = 256
        l1_slots2 = 4
        rope_rows = 1 if t <= 16 else (2 if t <= 32 or 48 <= t <= 144 else 4)
        if 60 <= t <= 128:
            rope_rows = 4
        rope_heads = 3 if 16 < t <= 32 else 4
        # Warm the first projection with a short K band while quantization continues.
        x_slabs = len(short_bands) if short_bands else 2
        if short_bands:
            panel1 = 256
        l1_slots1 = 4 if short_bands or middle_rows else 2
        resident_a_scales1 = m > 32 and _l1_bytes(m, 352, K1, panel1, True, True, l1_slots1) <= L1_BYTES
        resident_a_scales2 = m > 32 and _l1_bytes(m, 192, groups * N1, panel2, True, True, l1_slots2) <= L1_BYTES
        if 144 <= m <= 176 and panel1 == 256:
            if _l1_bytes(m, 352, K1, panel1, True, resident_a_scales1, 3) <= L1_BYTES:
                l1_slots1 = 3
        if 32 <= m <= 64 or m == 128:
            # These tiles have room to retain more of W1 and W2's K panels.
            panel1 = 256
            l1_slots1 = 3 if m == 128 else 4
            l1_slots2 = 5
            resident_a_scales1 = _l1_bytes(m, 352, K1, panel1, True, True, l1_slots1) <= L1_BYTES
            resident_a_scales2 = _l1_bytes(m, 192, groups * N1, panel2, True, True, l1_slots2) <= L1_BYTES
        if middle_rows:
            # Hold more W2 K panels when the padded rows leave room.
            l1_slots2 = 6
            while _l1_bytes(m, 192, groups * N1, panel2, True, True, l1_slots2) > L1_BYTES:
                l1_slots2 -= 1
            resident_a_scales2 = True
        if 129 <= t <= 144 and _l1_bytes(m, 192, groups * N1, panel2, True, True, 5) <= L1_BYTES:
            l1_slots2 = 5
            resident_a_scales2 = True
        if middle_rows and m == 112:
            # Three W1 panels leave room for the complete activation scales.
            l1_slots1 = 3
            resident_a_scales1 = True
        return Tiles(t, m, 1, groups, 352, 192, panel1, panel2,
                     64, rope_rows, rope_heads, x_slabs=x_slabs, balance_first=True,
                     resident_a_scales1=resident_a_scales1, resident_a_scales2=resident_a_scales2,
                     l1_slots1=l1_slots1, l1_slots2=l1_slots2, prefix_bands=short_bands,
                     suffix_bands=short_bands, bypass_raw_x=bypass_raw_x,
                     paired_quant=m >= 96 or middle_rows,
                     early_input_groups=3 if 48 <= t <= 64 or 113 <= t <= 144 else 0,
                     group_major_x=48 <= t <= 64 or t >= 113)
    overlap_projections = groups == 8 and cores == 28 and 176 < t <= 224
    large_m_prefix = groups == 8 and cores == 28 and 240 < t <= 336
    early_w2 = large_m_prefix and t <= 256
    balanced_large = large_m_prefix and (256 < t <= 272 or 304 < t <= 320)
    row_pipeline = groups == 8 and (
        (cores == 28 and 336 < t <= 512)
        or (cores == 32 and t >= 256)
    )
    wide_rows = row_pipeline and cores == 28
    n1 = 160
    if overlap_projections:
        n1 = 320 if t <= 192 else 288
    elif large_m_prefix:
        n1 = 256 if early_w2 else (160 if balanced_large else 192)
    elif wide_rows:
        n1 = 256
    elif groups == 8 and cores == 32:
        # Keep one first-projection tile per Cube per row slab for long rows.
        n1 = 256
    n2 = 256 if wide_rows else (192 if cores <= 28 else 160)
    if early_w2:
        n2 = 208
    elif large_m_prefix and not balanced_large and 256 < t <= 288:
        n2 = 224
    row_cap = 224 if (group8_on_32 and 528 <= t <= 672) else (128 if (group8_on_32 and t == 256) else min(336, (L0C_ELEMENTS // max(n1, n2) // 16) * 16))
    m_tiles = (t + row_cap - 1) // row_cap
    m = ((t + 16 * m_tiles - 1) // (16 * m_tiles)) * 16
    long_32 = group8_on_32 and t > 512
    panel1 = 256 if large_m_prefix or row_pipeline or long_32 else (1024 if m <= 80 else 512)
    panel2 = 1024 if m <= (64 if cores == 32 else 32) else 512
    while _l1_bytes(m, n1, K1, panel1, True) > L1_BYTES:
        panel1 //= 2
    while _l1_bytes(m, n2, groups * N1, panel2, True) > L1_BYTES:
        panel2 //= 2
    if groups == 8 and (m >= 256 or overlap_projections and t > 208) and panel2 > 256:
        # A shorter K panel leaves room for the full second-projection A scales.
        panel2 = 256
    if row_pipeline and _l1_bytes(m, n2, groups * N1, panel2, True, True) > L1_BYTES:
        panel2 = 256
    if wide_rows:
        panel2 = 256
    if long_32:
        # Some three-row waves pad to M=240, where the 512-element W2 panel
        # cannot fit three slots. Keep the whole-panel ring at 256.
        panel2 = 256
    l1_slots2 = 3 if wide_rows else 2
    if group8_on_32 and 256 <= t <= 672:
        panel2 = 256
        l1_slots2 = 4 if _l1_bytes(m, n2, groups * N1, 256, True, True, 4) <= L1_BYTES else 3
    elif group8_on_32 and (t == 256 or t >= 512):
        l1_slots2 = 3
    short_32 = group8_on_32 and 48 <= t <= 240
    if short_32:
        panel2 = 256
        l1_slots2 = 6
        while l1_slots2 > 2 and _l1_bytes(m, n2, groups * N1, 256, True, True, l1_slots2) > L1_BYTES:
            l1_slots2 -= 1
    # keep l1_slots2 up to 6 for short_32
    if overlap_projections and _l1_bytes(
            m, n2, groups * N1, 256, True, True, 4) <= L1_BYTES:
        panel2 = 256
        l1_slots2 = 4
    if overlap_projections and l1_slots2 < 3 and _l1_bytes(
            m, n2, groups * N1, 256, True, True, 3) <= L1_BYTES:
        panel2 = 256
        l1_slots2 = 3
    x_slabs = 1 if t <= 32 else (4 if (group8_on_32 and row_pipeline and m_tiles == 2) else 2)
    inner2 = 128 if m <= 256 else 64
    inner1 = 64 if overlap_projections else inner2
    resident_a_scales1 = groups == 8 and m > 32 and _l1_bytes(m, n1, K1, panel1, True, True) <= L1_BYTES
    resident_a_scales2 = groups == 8 and m > 32 and _l1_bytes(
        m, n2, groups * N1, panel2, True, True, l1_slots2
    ) <= L1_BYTES
    if group8_on_32 and 48 <= t <= 240:
        panel1 = 256
        l1_slots1 = 3 if t == 192 else (4 if _l1_bytes(m, n1, K1, 256, True, m > 32, 4) <= L1_BYTES else 3)
    else:
        l1_slots1 = 3 if (group8_on_32 and row_pipeline and m_tiles >= 3) else (4 if row_pipeline or long_32 else 2)
    if (long_32 or (group8_on_32 and row_pipeline)) and _l1_bytes(
            m, n1, K1, panel1, True, resident_a_scales1, l1_slots1) > L1_BYTES:
        l1_slots1 = 3
    if wide_rows and _l1_bytes(m, n1, K1, panel1, True, resident_a_scales1, l1_slots1) > L1_BYTES:
        l1_slots1 = 3
    if (groups == 8 and cores == 28 and m >= 256 and panel1 == 512
            and _l1_bytes(m, n1, K1, 256, True, resident_a_scales1, 4) <= L1_BYTES):
        # Four shorter panels overlap more GM loads within the same L1 allocation.
        panel1 = 256
        l1_slots1 = 4
    if large_m_prefix or overlap_projections:
        if _l1_bytes(m, n1, K1, panel1, True, resident_a_scales1, 3) <= L1_BYTES:
            l1_slots1 = 3
    if large_m_prefix:
        if _l1_bytes(m, n2, groups * N1, panel2, True, resident_a_scales2, 3) <= L1_BYTES:
            l1_slots2 = 3
    group_prefix_32 = group8_on_32 and 48 <= t <= 240
    rope_rows = 1 if t <= 16 else ((4 if t >= 64 else 2) if group_prefix_32 else (8 if ((group8_on_32 and row_pipeline and m_tiles == 2) or early_w2) else 4))
    if group8_on_32 and t > 672:
        # Long rows have enough vector slack for wider activation batches.
        # T=704..768 favors eight rows; T>=800 favors sixteen.
        rope_rows = 4
    if large_m_prefix:
        x_slabs = 3
    prefix_bands = ((2, 2, 4) if early_w2 else (2, 3, 3)) if large_m_prefix else ((1, 1, 2, 4) if (group8_on_32 and row_pipeline and m_tiles == 2 and m >= 224) else ())
    suffix_bands = (4, 2, 2) if large_m_prefix else ((1, 1, 2, 4) if (group8_on_32 and row_pipeline and m_tiles == 2 and m >= 224) else ())
    rope_heads = 2 if t <= 16 or (group8_on_32 and row_pipeline and m_tiles == 2) else 4
    return Tiles(t, m, m_tiles, groups, n1, n2, panel1, panel2, inner1,
                 rope_rows, rope_heads,
                 x_slabs=x_slabs, l0k2=inner2, x_wave=groups == 8 and m_tiles >= 2,
                 resident_a_scales1=resident_a_scales1, resident_a_scales2=resident_a_scales2,
                 l1_slots1=l1_slots1, l1_slots2=l1_slots2, overlap_projections=overlap_projections,
                 large_m_prefix=large_m_prefix, row_pipeline=row_pipeline, group_prefix_32=group_prefix_32,
                 row_pipeline_32=group8_on_32 and row_pipeline,
                 prefix_bands=prefix_bands, suffix_bands=suffix_bands,
                 balanced_large=balanced_large, bypass_raw_x=bypass_raw_x,
                 paired_quant=(overlap_projections or early_w2
                               or (wide_rows and m >= 192)
                               or (group_prefix_32 and t == 256)
                               or (group_prefix_32 and t >= 48)
                               or (group8_on_32 and t >= 256)), early_w2=early_w2,
                 group_major_x=(balanced_large or early_w2
                                or (wide_rows and m >= 192) or (group8_on_32 and row_pipeline)))


_ARTIFACT_CACHE_MAX = 32
_ARTIFACTS: OrderedDict[tuple[str, int, Tiles], object] = OrderedDict()
_ARTIFACT_LOCK = Lock()
_WORKSPACE_CACHE_MAX = 8
_WORKSPACES: OrderedDict[tuple[str, int, int, int], tuple] = OrderedDict()


def _bind(tensor, tag=tla.arch.RowMajor, shape=None, dtype=None):
    if dtype is not None:
        tensor = tensor.view(torch.uint8)
    return from_dlpack(tensor, layout_tag=tag, origin_shape=shape, element_type=dtype)


def _workspace(device, padded, width, k2):
    """Return bounded, shape-keyed scratch and its reusable TLA bindings.

    Scratch buffers are kernel-private and never returned to the caller. The
    output is deliberately excluded because caching it would alias successive
    results. Caller-owned inputs are also never cached: a DLPack binding owns
    its source tensor and would otherwise delay that tensor's release.
    """
    key = (str(device), padded, width, k2)
    cached = _WORKSPACES.get(key)
    if cached is not None:
        _WORKSPACES.move_to_end(key)
        return cached

    aq = torch.empty((padded, width), dtype=torch.uint8, device=device)
    asc = torch.empty((padded, width // MX), dtype=torch.uint8, device=device)
    yq = torch.empty((padded, k2), dtype=torch.uint8, device=device)
    ysc = torch.empty((padded, k2 // MX), dtype=torch.uint8, device=device)
    cached = (
        aq,
        asc,
        yq,
        ysc,
        _bind(aq, dtype=FP8),
        _bind(asc, dtype=E8),
        _bind(yq, dtype=FP8),
        _bind(ysc, dtype=E8),
    )
    _WORKSPACES[key] = cached
    while len(_WORKSPACES) > _WORKSPACE_CACHE_MAX:
        _WORKSPACES.popitem(last=False)
    return cached


def _artifact(device, cores, tiles, tensors):
    key = (str(device), cores, tiles)
    artifact = _ARTIFACTS.get(key)
    if artifact is not None:
        _ARTIFACTS.move_to_end(key)
        return artifact
    with _ARTIFACT_LOCK:
        artifact = _ARTIFACTS.get(key)
        if artifact is None:
            artifact = tla.compile(
                AttentionEpilogue(tiles), *tensors, options="--npu-arch 3510"
            )
            _ARTIFACTS[key] = artifact
            while len(_ARTIFACTS) > _ARTIFACT_CACHE_MAX:
                _ARTIFACTS.popitem(last=False)
        else:
            _ARTIFACTS.move_to_end(key)
        return artifact


def run(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
    """Apply the two projections to contiguous ND inputs and return BF16 [T, 5120].

    Works unchanged in eager execution and inside ``torch.npu.graph`` capture:
    every call validates the inputs, takes the cached scratch/compiled artifact,
    allocates a fresh output and launches on the current stream. No separate
    prepare step is required; a warm-up call before capture only populates the
    artifact cache so that compilation does not happen while capturing.
    """
    t, heads, head_dim = x.shape
    groups = heads // HEADS_PER_GROUP
    k2 = groups * N1
    width = groups * K1
    if groups not in SUPPORTED_GROUPS or (heads, head_dim) != (
        groups * HEADS_PER_GROUP,
        HEAD_DIM,
    ):
        raise ValueError("Expected 8 heads per group, with 1, 2, or 8 groups and 512 lanes per head")
    if not x.is_npu or x.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 NPU activations")
    if woa.dtype not in (torch.float8_e4m3fn, torch.uint8) or wob.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError("Expected E4M3FN weights or their raw byte representation")
    scale_types = (torch.float8_e8m0fnu, torch.uint8)
    if descale_woa.dtype not in scale_types or descale_wob.dtype not in scale_types:
        raise ValueError("Expected E8M0 scales or their raw byte representation")
    if rope_sin.dtype != torch.float32 or rope_cos.dtype != torch.float32:
        raise ValueError("Expected FP32 sine and cosine")
    inputs = (x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
    if any(a.device != x.device or not a.is_contiguous() for a in inputs):
        raise ValueError("Expected contiguous inputs on the same NPU")
    grouped_woa_shape = (groups, N1, K1)
    flat_woa_shape = (k2, K1)
    if (woa.shape not in (grouped_woa_shape, flat_woa_shape) or wob.shape != (N2, k2)
            or descale_woa.numel() != k2 * K1 // MX or descale_wob.numel() != N2 * k2 // MX
            or rope_sin.shape != (t, ROPE_DIM)
            or rope_cos.shape != (t, ROPE_DIM)):
        raise ValueError("Unexpected weight, MX scale, or RoPE dimensions")
    if not t:
        return torch.empty((t, N2), dtype=torch.bfloat16, device=x.device)
    cores = _cores(x.device)
    p = _tiles(t, groups, cores)
    padded = p.m * p.m_tiles
    # Use full height Fixpipe stores for the two-row-tile schedule on 32 cores.
    out_rows = padded if p.row_pipeline_32 else t
    out = torch.empty((out_rows, N2), dtype=torch.bfloat16, device=x.device)
    aq, asc, yq, ysc, aq_tensor, asc_tensor, yq_tensor, ysc_tensor = _workspace(
        x.device, padded, width, k2
    )
    tensors = (
        _bind(x.view(t, width)), _bind(rope_sin), _bind(rope_cos),
        _bind(woa.view(k2, K1), tla.arch.ColumnMajor, (K1, k2), FP8),
        _bind(descale_woa.view(k2, K1 // MX), dtype=E8),
        _bind(wob, tla.arch.ColumnMajor, (k2, N2), FP8),
        _bind(descale_wob.view(N2, k2 // MX), dtype=E8),
        aq_tensor, asc_tensor, yq_tensor, ysc_tensor, _bind(out),
    )
    art = _artifact(x.device, cores, p, tensors)
    if art is not None:
        art(*tensors, block_num=cores)
    return out[:t] if out_rows != t else out
