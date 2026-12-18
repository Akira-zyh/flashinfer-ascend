"""CATLASS 2.3.0 implementation of the fixed Ascend 950 attention prologue."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
import struct
from threading import Lock
from weakref import ref

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack

from flashinfer.operators.attention.attn_prologue.operator import KV_CACHE_ROW_BYTES, valid_kv_cache_shape

from .runner import _submit_raw


@tla.jit
def _ub_row(pointer, width):
    return tla.make_tensor(pointer, tla.make_layout(tla.make_shape(1, width), tla.make_stride(width, 1)))


@tla.jit
def _row_window(tensor, row, column, width):
    return tla.get_tile(tensor, tla.make_coord(row, column), tla.make_shape(1, width))


@tla.jit
def _dense_gm_row(tensor, row, column, width):
    # Scalar row offset keeps all line DMA operands in the same physical rank.
    return _ub_row(tensor.ptr + row * tensor.origin_shape[1] + column, width)


@tla.jit
def _read_bf16(tensor, offset):
    fragment = _row_window(tensor, 0, offset, 64)
    unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
    return fragment.load(unpack).to(tla.Float32, tla.params.CastParams())


@tla.jit
def _as_bf16(values):
    return values.to(
        tla.BFloat16, tla.params.CastParams(
            round_mode=tla.params.RoundMode.CAST_RINT,
            sat_mode=tla.params.SatMode.NOSAT,
        )
    )


@tla.jit
def _quantize_chunk(values, output):
    """Quantize the two adjacent groups in a full FP32 register."""
    all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    first_group = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
    magnitude = tla.abs(values)
    lo = tla.full(magnitude.reduce(tla.ReductionOp.MAX, mask=first_group), tla.Float32)
    hi = tla.full(
        tla.where(first_group, tla.full(0.0, tla.Float32), magnitude).reduce(
            tla.ReductionOp.MAX, mask=all_lanes
        ),
        tla.Float32,
    )
    lo = tla.mul(tla.max(lo, 1e-4), 1.0 / 448.0)
    hi = tla.mul(tla.max(hi, 1e-4), 1.0 / 448.0)
    exp_lo = tla.shift_right(tla.add(lo.bitcast(tla.Int32), 0x7FFFFF), 23)
    exp_hi = tla.shift_right(tla.add(hi.bitcast(tla.Int32), 0x7FFFFF), 23)

    exponent = tla.where(first_group, exp_lo, exp_hi)
    inv_scale = tla.shift_left(tla.sub(tla.full(254, tla.Int32), exponent), 23).bitcast(tla.Float32)
    scaled = tla.max(tla.min(tla.mul(values, inv_scale), 448.0), -448.0)
    payload = scaled.to(
        tla.Float8E4M3FN,
        tla.params.CastParams(
            sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT
        ),
    )
    output.store(payload, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32))
    return exp_lo, exp_hi


@tla.jit
def _put_word(tensor, index, word):
    _row_window(tensor, 0, index, 1).store(word, tla.params.UnalignStoreParams())


@tla.jit
def _pack_mx_words(scratch, output):
    tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    packed = scratch.load().bitcast(tla.UInt16)
    output.store(packed, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32))


@tla.jit
def _use_instruction_saturation():
    tla.arch.set_ctrl(
        tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API)
    )


@tla.jit
def _prefetch(a, b, sa, sb, a_l1, b_l1, sa_l1, sb_l1, a_mutex, b_mutex, mt, nt, kt, bm, bn, bk,
              packed: tla.Constexpr[bool] = False):
    scale_k = bk // 32
    a_mutex.lock(pipe=tla.pipes.MTE2)
    tla.copy(a_l1, tla.tile_view(a, tla.make_shape(bm, bk), tla.make_coord(mt, kt)))
    tla.copy(sa_l1, tla.tile_view(sa, tla.make_shape(bm, scale_k), tla.make_coord(mt, kt)))
    a_mutex.unlock(pipe=tla.pipes.MTE2)
    _copy_weight(b, sb, b_l1, sb_l1, b_mutex, nt, kt, bn, bk, packed)


@tla.jit
def _copy_weight(b, sb, b_l1, sb_l1, b_mutex, nt, kt, bn, bk, packed: tla.Constexpr[bool] = False):
    b_mutex.lock(pipe=tla.pipes.MTE2)
    if tla.const_expr(packed):
        panel = tla.make_tensor(b.ptr + (nt * 5120 + kt * bk) * bn,
                                tla.make_layout_with_tag((bk, bn), tla.Float8E4M3FN, tla.arch.nZ))
        tla.copy(b_l1, panel)
    else:
        tla.copy(b_l1, tla.tile_view(b, tla.make_shape(bk, bn), tla.make_coord(kt, nt)))
    tla.copy(sb_l1, tla.tile_view(sb, tla.make_shape(bk // 32, bn), tla.make_coord(kt, nt)))
    b_mutex.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _load_l0(a_l0, b_l0, a_l1, b_l1, sa_l1, sb_l1, am, bm, rows, cols, sk, a_sub, b_sub):
    sa = tla.tile_view(sa_l1, tla.make_shape(rows, sk // 32), tla.make_coord(0, a_sub))
    sb = tla.tile_view(sb_l1, tla.make_shape(sk // 32, cols), tla.make_coord(b_sub, 0))
    am.lock(pipe=tla.pipes.MTE1)
    bm.lock(pipe=tla.pipes.MTE1)
    tla.copy(a_l0, tla.tile_view(a_l1, tla.make_shape(rows, sk), tla.make_coord(0, a_sub)), scale=sa)
    tla.copy(b_l0, tla.tile_view(b_l1, tla.make_shape(sk, cols), tla.make_coord(b_sub, 0)), scale=sb)
    am.unlock(pipe=tla.pipes.MTE1)
    bm.unlock(pipe=tla.pipes.MTE1)


@tla.jit
def _multiply_pair(c_l0, a_l0, b_l0, am, bm, initialize, unit_flag):
    am.lock(pipe=tla.pipes.CUBE)
    bm.lock(pipe=tla.pipes.CUBE)
    tla.mmad_mx(c_l0, a_l0, b_l0, init_c=initialize, unit_flag=unit_flag)
    am.unlock(pipe=tla.pipes.CUBE)
    bm.unlock(pipe=tla.pipes.CUBE)


@tla.jit
def _projection_gates():
    return (
        tla.mutex("projection_l1_0", id=0),
        tla.mutex("projection_l1_1", id=1),
        tla.mutex("projection_l1_2", id=2),
        tla.mutex("projection_l1_3", id=3),
        tla.mutex("projection_l0_a0", id=4),
        tla.mutex("projection_l0_b0", id=5),
        tla.mutex("projection_l0_a1", id=6),
        tla.mutex("projection_l0_b1", id=7),
    )


@tla.jit
def _mx_matmul_buffered(a, b, sa, sb, dst, mt, nt, bm, bn, bk, sk, steps, c_ptr, workspace, gates,
                        packed: tla.Constexpr[bool] = False):
    """Full-K L0C accumulation in projection buffers owned by the caller."""
    n = dst.origin_shape[1]
    m = dst.origin_shape[0]
    fp8, e8m0 = tla.Float8E4M3FN, tla.Float8E8M0
    data, scales, pa0, pa1, pb0, pb1 = workspace
    am0, bm0, am1, bm1, aa0, bb0, aa1, bb1 = gates
    a0, a1 = data, data + bm * bk
    b0 = data + 2 * bm * bk
    b1 = b0 + bk * bn
    a_scale_pitch = ((bm * (bk // 32) + 511) // 512) * 512
    b_scale_pitch = (((bk // 32) * bn + 511) // 512) * 512
    sa0, sa1 = scales, scales + a_scale_pitch
    sb0 = scales + 2 * a_scale_pitch
    sb1 = sb0 + b_scale_pitch

    la = tla.make_layout_with_tag((m, bk), fp8, tla.arch.zN)
    lb = tla.make_layout_with_tag((bk, n), fp8, tla.arch.nZ)
    lsa = tla.make_layout_with_tag((m, bk // 32), e8m0, tla.arch.zZMxScale)
    lsb = tla.make_layout_with_tag((bk // 32, n), e8m0, tla.arch.nNMxScale)
    al0 = tla.make_tensor(a0, la)
    al1 = tla.make_tensor(a1, la)
    bl0 = tla.make_tensor(b0, lb)
    bl1 = tla.make_tensor(b1, lb)
    sal0 = tla.make_tensor(sa0, lsa)
    sal1 = tla.make_tensor(sa1, lsa)
    sbl0 = tla.make_tensor(sb0, lsb)
    sbl1 = tla.make_tensor(sb1, lsb)
    l0a_layout = tla.make_layout_with_tag((m, sk), fp8, tla.arch.zN)
    l0b_layout = tla.make_layout_with_tag((sk, n), fp8, tla.arch.nZ)
    l0c = tla.make_tensor_like(c_ptr, dst)

    _prefetch(a, b, sa, sb, al0, bl0, sal0, sbl0, am0, bm0, mt, nt, 0, bm, bn, bk, packed)
    for kt in tla.range(steps):
        phase = kt % 2
        if phase == 0:
            am0.lock(pipe=tla.pipes.MTE1)
            bm0.lock(pipe=tla.pipes.MTE1)
            if kt + 1 < steps:
                _prefetch(a, b, sa, sb, al1, bl1, sal1, sbl1, am1, bm1, mt, nt, kt + 1, bm, bn, bk, packed)
        else:
            am1.lock(pipe=tla.pipes.MTE1)
            bm1.lock(pipe=tla.pipes.MTE1)
            if kt + 1 < steps:
                _prefetch(a, b, sa, sb, al0, bl0, sal0, sbl0, am0, bm0, mt, nt, kt + 1, bm, bn, bk, packed)

        # These handles carry MX metadata from the scaled copy to MMAD.
        a_lo = tla.make_tensor(pa0, l0a_layout)
        a_hi = tla.make_tensor(pa1, l0a_layout)
        b_lo = tla.make_tensor(pb0, l0b_layout)
        b_hi = tla.make_tensor(pb1, l0b_layout)
        at = tla.make_tensor(a0 if phase == 0 else a1, la)
        bt = tla.make_tensor(b0 if phase == 0 else b1, lb)
        sat = tla.make_tensor(sa0 if phase == 0 else sa1, lsa)
        sbt = tla.make_tensor(sb0 if phase == 0 else sb1, lsb)
        for pair in tla.range_constexpr(bk // sk // 2):
            lo, hi = 2 * pair, 2 * pair + 1
            _load_l0(a_lo, b_lo, at, bt, sat, sbt, aa0, bb0, m, n, sk, lo, lo)
            _load_l0(a_hi, b_hi, at, bt, sat, sbt, aa1, bb1, m, n, sk, hi, hi)
            _multiply_pair(l0c, a_lo, b_lo, aa0, bb0, kt == 0 and pair == 0, 0b10)
            unit_flag = 0b11 if kt + 1 == steps and hi + 1 == bk // sk else 0b10
            _multiply_pair(l0c, a_hi, b_hi, aa1, bb1, False, unit_flag)

        if phase == 0:
            am0.unlock(pipe=tla.pipes.MTE1)
            bm0.unlock(pipe=tla.pipes.MTE1)
        else:
            am1.unlock(pipe=tla.pipes.MTE1)
            bm1.unlock(pipe=tla.pipes.MTE1)
    return l0c


@tla.jit
def _rms_scale(source, parts):
    squares = tla.full(0.0, tla.Float32)
    for chunk in tla.range(parts):
        values = _read_bf16(source, chunk * 64)
        squares = tla.add(squares, tla.mul(values, values))
    all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    total = tla.full(squares.reduce(tla.ReductionOp.ADD, mask=all_lanes), tla.Float32)
    return tla.div(tla.full(1.0, tla.Float32), tla.sqrt(tla.add(tla.mul(total, 1.0 / (parts * 64)), 1e-6)))


@tla.extern(source=r"""
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void attn_q_rope_rows(uint64_t accum_addr, uint64_t output_addr,
                      uint64_t sine_addr, uint64_t cosine_addr,
                      int32_t rows, int32_t columns) {
    auto accum = reinterpret_cast<__ubuf__ float *>(accum_addr);
    auto output = reinterpret_cast<__ubuf__ bfloat16_t *>(output_addr);
    auto sine = reinterpret_cast<__ubuf__ float *>(sine_addr);
    auto cosine = reinterpret_cast<__ubuf__ float *>(cosine_addr);
    constexpr int32_t rope_width = 64;
    constexpr auto even_lanes = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    const vector_bool all = asc_create_mask_b32(PAT_ALL);
    // B32 packing selects the BF16 value in each 32-bit group.
    const int32_t tail = columns - rope_width;
    for (int32_t row = 0; row < rows; ++row) {
        auto src = accum + row * columns;
        auto dst = output + row * columns;
        for (int32_t col = 0; col < tail; col += rope_width) {
            vector_float plain;
            asc_loadalign(plain, src + col);
            vsts(asc_float2bfloat16_rn(plain, all, even_lanes), dst + col, 0, PK_B32, all);
        }
        vector_float values, sin_row, cos_row;
        asc_loadalign(values, src + tail);
        asc_loadalign(sin_row, sine + row * rope_width);
        asc_loadalign(cos_row, cosine + row * rope_width);
        // Preserve the model's BF16 boundary before rotation.
        values = asc_bfloat162float(asc_float2bfloat16_rn(values, all, even_lanes), all, even_lanes);
        vector_float even, odd, quarter_turn, unused;
        asc_deintlv(even, odd, values, values);
        asc_intlv(quarter_turn, unused, asc_neg(odd, all), even);
        vector_float rotated = asc_fma(quarter_turn, sin_row, asc_mul(values, cos_row, all), all);
        vsts(asc_float2bfloat16_rn(rotated, all, even_lanes), dst + tail, 0, PK_B32, all);
    }
}
""")
def attn_q_rope_rows(
    accum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    sine: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cosine: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    rows: tla.Int32,
    columns: tla.Int32,
) -> None: ...


@tla.extern(source=r"""
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void attn_qr_rms_norm(uint64_t input_addr, uint64_t weight_addr, uint64_t output_addr) {
    auto input = reinterpret_cast<__ubuf__ bfloat16_t *>(input_addr);
    auto weight = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr);
    auto output = reinterpret_cast<__ubuf__ bfloat16_t *>(output_addr);
    constexpr auto even_lanes = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    const vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float squares = asc_duplicate_scalar(0.0f, all);
    for (int32_t col = 0; col < 1280; col += 64) {
        vector_float value = asc_bfloat162float(asc_loadalign_unpack(input + col), all, even_lanes);
        squares = asc_add(squares, asc_mul(value, value, all), all);
    }
    const vector_float total = asc_duplicate(asc_reduce_sum(squares, all), all);
    const vector_float mean = asc_add(
        asc_mul(total, asc_duplicate_scalar(1.0f / 1280.0f, all), all),
        asc_duplicate_scalar(1e-6f, all), all);
    const vector_float inv_rms = asc_div(asc_duplicate_scalar(1.0f, all), asc_sqrt(mean, all), all);
    for (int32_t col = 0; col < 1280; col += 64) {
        vector_float value = asc_bfloat162float(asc_loadalign_unpack(input + col), all, even_lanes);
        const vector_float gamma = asc_bfloat162float(asc_loadalign_unpack(weight + col), all, even_lanes);
        value = asc_mul(asc_mul(value, inv_rms, all), gamma, all);
        vsts(asc_float2bfloat16_rn(value, all, even_lanes), output + col, 0, PK_B32, all);
    }
}
""")
def attn_qr_rms_norm(
    input: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    gamma: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _rope(values, sine, cosine):
    even, odd = tla.deinterleave(values, values)
    sin_even, sin_odd = tla.deinterleave(sine, sine)
    cos_even, cos_odd = tla.deinterleave(cosine, cosine)
    rotated_even = tla.sub(tla.mul(even, cos_even), tla.mul(odd, sin_even))
    rotated_odd = tla.add(tla.mul(odd, cos_odd), tla.mul(even, sin_odd))
    low, _ = tla.interleave(rotated_even, rotated_odd)
    return low


@tla.jit
def _normalized(input_row, weights, inv_rms, offset):
    values = _read_bf16(input_row, offset)
    gamma = _read_bf16(weights, offset)
    return tla.mul(tla.mul(values, inv_rms), gamma)


@tla.jit
def _normalize_quantize_qr_row(source, weights, normalized, payload, scratch):
    inv_rms = _rms_scale(source, 20)
    for chunk in tla.range(20):
        offset = chunk * 64
        value = _as_bf16(_normalized(source, weights, inv_rms, offset))
        _row_window(normalized, 0, offset, 64).store(
            value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        )
        widened = value.to(tla.Float32, tla.params.CastParams())
        lo, hi = _quantize_chunk(widened, _row_window(payload, 0, offset, 64))
        _put_word(scratch, chunk, tla.bitwise_or(lo, tla.shift_left(hi, 8)))


@tla.jit
def _finish_first_vector_range(
    projections: tla.Tensor, gamma_qr: tla.Tensor, gamma_kv: tla.Tensor,
    sin: tla.Tensor, cos: tla.Tensor, indices: tla.Tensor,
    qr: tla.Tensor, qr8: tla.Tensor, sqr: tla.Tensor, cache: tla.Tensor,
    first_row, count, worker, workers, loading, writing,
    native_qr: tla.Constexpr[bool] = False,
):
    # O(T*(1280+512)). Each task owns a full QR or KV row; cache slots are unique.
    src_ptr = tla.allocate(1280, tla.BFloat16, tla.AddressSpace.ub, 32)
    gamma_ptr = tla.allocate(1280, tla.BFloat16, tla.AddressSpace.ub, 32)
    qr_ub = _ub_row(tla.allocate(1280, tla.BFloat16, tla.AddressSpace.ub, 32), 1280)
    cb_ptr = tla.allocate(1280, tla.Float8E4M3FN, tla.AddressSpace.ub, 32)
    scale_words_ptr = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 32)
    scale_ub = _ub_row(tla.allocate(32, tla.UInt16, tla.AddressSpace.ub, 32), 20)
    sine = _ub_row(tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32), 64)
    cosine = _ub_row(tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32), 64)
    _use_instruction_saturation()
    capacity = tla.Int64(cache.origin_shape[0])
    for task in tla.range(worker, 2 * count, workers):
        row = first_row + task // 2
        if task % 2 == 0:
            source = _ub_row(src_ptr, 1280)
            weights = _ub_row(gamma_ptr, 1280)
            payload = _ub_row(cb_ptr, 1280)
            scratch = _ub_row(scale_words_ptr, 20)

            loading.lock(pipe=tla.pipes.MTE2)
            tla.copy(source, _dense_gm_row(projections, row, 0, 1280))
            tla.copy(weights, _ub_row(gamma_qr.ptr, 1280))
            loading.unlock(pipe=tla.pipes.MTE2)
            loading.lock(pipe=tla.pipes.VECTOR)
            writing.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                if tla.const_expr(native_qr):
                    attn_qr_rms_norm(src_ptr, gamma_ptr, qr_ub.ptr)
                    tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                    for chunk in tla.range(20):
                        offset = chunk * 64
                        widened = _read_bf16(qr_ub, offset)
                        lo, hi = _quantize_chunk(widened, _row_window(payload, 0, offset, 64))
                        _put_word(scratch, chunk, tla.bitwise_or(lo, tla.shift_left(hi, 8)))
                else:
                    _normalize_quantize_qr_row(source, weights, qr_ub, payload, scratch)
                _pack_mx_words(scratch, scale_ub)
            writing.unlock(pipe=tla.pipes.VECTOR)
            loading.unlock(pipe=tla.pipes.VECTOR)

            writing.lock(pipe=tla.pipes.MTE3)
            tla.copy(_dense_gm_row(qr, row, 0, 1280), qr_ub)
            tla.copy(_dense_gm_row(qr8, row, 0, 1280), payload)
            tla.copy(_dense_gm_row(sqr, row, 0, 20), scale_ub)
            writing.unlock(pipe=tla.pipes.MTE3)
        else:
            slot = indices[row]
            nonnegative = slot >= tla.Int64(0)
            below_capacity = slot < capacity
            if nonnegative and below_capacity:
                source = _ub_row(src_ptr, 512)
                weights = _ub_row(gamma_ptr, 512)
                cache_row = _ub_row(cb_ptr, KV_CACHE_ROW_BYTES)
                scratch = _ub_row(scale_words_ptr, 8)
                scales = _ub_row(tla.recast_ptr(cb_ptr + 512, dtype=tla.UInt16), 8)

                loading.lock(pipe=tla.pipes.MTE2)
                tla.copy(source, _dense_gm_row(projections, row, 1280, 512))
                tla.copy(weights, _ub_row(gamma_kv.ptr, 512))
                tla.copy(sine, _dense_gm_row(sin, row, 0, 64))
                tla.copy(cosine, _dense_gm_row(cos, row, 0, 64))
                loading.unlock(pipe=tla.pipes.MTE2)
                loading.lock(pipe=tla.pipes.VECTOR)
                writing.lock(pipe=tla.pipes.VECTOR)
                with tla.vec.func(mode="simd"):
                    inv_rms = _rms_scale(source, 8)
                    for chunk in tla.range(8):
                        offset = chunk * 64
                        values = _as_bf16(_normalized(source, weights, inv_rms, offset)).to(
                            tla.Float32, tla.params.CastParams()
                        )
                        if chunk == 7:
                            values = _as_bf16(_rope(values, sine.load(), cosine.load())).to(
                                tla.Float32, tla.params.CastParams()
                            )
                        lo, hi = _quantize_chunk(values, _row_window(cache_row, 0, offset, 64))
                        word = tla.bitwise_or(lo, tla.shift_left(hi, 8))
                        _put_word(scratch, chunk, word)
                    _pack_mx_words(scratch, scales)
                writing.unlock(pipe=tla.pipes.VECTOR)
                loading.unlock(pipe=tla.pipes.VECTOR)

                writing.lock(pipe=tla.pipes.MTE3)
                out = _ub_row(cache.ptr + slot * tla.Int64(KV_CACHE_ROW_BYTES), KV_CACHE_ROW_BYTES)
                tla.copy(out, cache_row)
                writing.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _clear_qr_padding(qr8, scales, tokens, worker, writing):
    row = tokens + worker
    if row < qr8.origin_shape[0]:
        backing = tla.allocate(320, tla.UInt32, tla.AddressSpace.ub, 32)
        writing.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            zeros = tla.full(0, tla.UInt32)
            for part in tla.range_constexpr(5):
                _ub_row(backing + part * 64, 64).store(zeros)
        writing.unlock(pipe=tla.pipes.VECTOR)
        writing.lock(pipe=tla.pipes.MTE3)
        data = _ub_row(tla.recast_ptr(backing, dtype=tla.Float8E4M3FN), 1280)
        e8m0_pairs = _ub_row(tla.recast_ptr(backing, dtype=tla.UInt16), 20)
        tla.copy(_dense_gm_row(qr8, row, 0, 1280), data)
        tla.copy(_dense_gm_row(scales, row, 0, 20), e8m0_pairs)
        writing.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _write_q_tile(dst, tile, nt, half_accum, exchange, acc_mutex, unit_flag=0b11):
    acc_mutex.lock(pipe=tla.pipes.FIX)
    if nt % 2 == 0:
        tla.copy(dst, tile, tla.params.CopyL0C2DstParams(unit_flag=unit_flag))
    else:
        tla.cross_core_wait_flag(exchange, tla.pipes.FIX)
        ub_view = tla.make_tensor_like(half_accum, tile, tla.arch.RowMajor)
        tla.copy(
            ub_view, tile,
            tla.params.CopyL0C2DstParams(unit_flag=unit_flag, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.cross_core_set_flag(exchange, tla.pipes.FIX)
    acc_mutex.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _apply_rope_tile(q, sin, cos, half_accum, half_q, sin_ptr, cos_ptr,
                     exchange, table_mutex, output_mutex, mt, nt, m, bm, bn, sub, tokens):
    block_row = mt * bm
    leftover = m - block_row
    half = (bm if leftover > bm else leftover) // 2
    start = block_row + sub * half
    available = tokens - start
    live = half if available > half else available
    tla.cross_core_wait_flag(exchange, tla.pipes.VECTOR)
    if live > 0:
        table_layout = tla.make_layout(tla.make_shape(live, 64), tla.make_stride(64, 1))
        sine = tla.make_tensor(sin_ptr, table_layout)
        cosine = tla.make_tensor(cos_ptr, table_layout)
        tile_layout = tla.make_layout(tla.make_shape(live, bn), tla.make_stride(bn, 1))
        dst = tla.make_tensor(half_q, tile_layout)
        table_mutex.lock(pipe=tla.pipes.MTE2)
        tla.copy(sine, tla.get_tile(sin, tla.make_coord(start, 0), tla.make_shape(live, 64)))
        tla.copy(cosine, tla.get_tile(cos, tla.make_coord(start, 0), tla.make_shape(live, 64)))
        table_mutex.unlock(pipe=tla.pipes.MTE2)

        table_mutex.lock(pipe=tla.pipes.VECTOR)
        output_mutex.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            attn_q_rope_rows(half_accum, half_q, sin_ptr, cos_ptr, tla.Int32(live), tla.Int32(bn))
        output_mutex.unlock(pipe=tla.pipes.VECTOR)
        table_mutex.unlock(pipe=tla.pipes.VECTOR)

        output_mutex.lock(pipe=tla.pipes.MTE3)
        out = tla.get_tile(q, tla.make_coord(start, nt * bn), tla.make_shape(live, bn))
        tla.copy(out, dst)
        output_mutex.unlock(pipe=tla.pipes.MTE3)
    tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)


@tla.extern(source=r"""
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void attn_q_rope_bf16(uint64_t output_addr, uint64_t sine_addr, uint64_t cosine_addr,
                      int32_t rows, int32_t columns) {
    auto output = reinterpret_cast<__ubuf__ bfloat16_t *>(output_addr);
    auto sine = reinterpret_cast<__ubuf__ float *>(sine_addr);
    auto cosine = reinterpret_cast<__ubuf__ float *>(cosine_addr);
    constexpr auto even_lanes = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    const vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (int32_t row = 0; row < rows; ++row) {
        auto dst = output + row * columns + columns - 64;
        vector_float values = asc_bfloat162float(asc_loadalign_unpack(dst), all, even_lanes);
        vector_float sin_row, cos_row;
        asc_loadalign(sin_row, sine + row * 64);
        asc_loadalign(cos_row, cosine + row * 64);
        vector_float even, odd, quarter_turn, unused;
        asc_deintlv(even, odd, values, values);
        asc_intlv(quarter_turn, unused, asc_neg(odd, all), even);
        vector_float rotated = asc_fma(quarter_turn, sin_row, asc_mul(values, cos_row, all), all);
        vsts(asc_float2bfloat16_rn(rotated, all, even_lanes), dst, 0, PK_B32, all);
    }
}
""")
def attn_q_rope_bf16(
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    sine: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cosine: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    rows: tla.Int32,
    columns: tla.Int32,
) -> None: ...


@tla.jit
def _write_q_bf16_to_vector(tile, pointer, ready, free, unit_flag=0b11, aiv: tla.Constexpr[int] = 0):
    tla.cross_core_wait_flag(free, tla.pipes.FIX, aiv_id=aiv)
    ub = tla.make_tensor_like(pointer, tile, tla.arch.RowMajor)
    mode = tla.params.L0C2UBMode.NO_SPLIT_VEC_0 if aiv == 0 else tla.params.L0C2UBMode.NO_SPLIT_VEC_1
    tla.copy(ub, tile, tla.params.CopyL0C2DstParams(
        unit_flag=unit_flag, l0c2ub_mode=mode,
    ))
    tla.cross_core_set_flag(ready, tla.pipes.FIX, aiv_id=aiv)


@tla.jit
def _rotate_q_bf16(q, sine, cosine, buffer, ready, free, output_mutex, column, bn, tokens,
                   row=0, aiv: tla.Constexpr[int] = 0, tail: tla.Constexpr[bool] = False):
    tla.cross_core_wait_flag(ready, tla.pipes.VECTOR, aiv_id=aiv)
    if not tail or tokens > 0:
        output_mutex.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            attn_q_rope_bf16(buffer, sine, cosine, tla.Int32(tokens), tla.Int32(bn))
        output_mutex.unlock(pipe=tla.pipes.VECTOR)
        output_mutex.lock(pipe=tla.pipes.MTE3)
        shape = tla.make_shape(tokens, bn)
        ub = tla.make_tensor(buffer, tla.make_layout(shape, tla.make_stride(bn, 1)))
        tla.copy(tla.get_tile(q, tla.make_coord(row, column), shape), ub,
                 cache_policy=tla.params.CachePolicy.DISABLE)
        output_mutex.unlock(pipe=tla.pipes.MTE3)
    tla.cross_core_set_flag(free, tla.pipes.MTE3, aiv_id=aiv)


@tla.jit
def _rope_row_bounds(mt, m, bm, sub, tokens):
    block_row = mt * bm
    leftover = m - block_row
    half = (bm if leftover > bm else leftover) // 2
    start = block_row + sub * half
    available = tokens - start
    live = half if available > half else available
    return start, live


@tla.jit
def _load_rope_tables(sin, cos, sin_ptr, cos_ptr, start, live):
    if live > 0:
        shape = tla.make_shape(live, 64)
        coord = tla.make_coord(start, 0)
        layout = tla.make_layout(shape, tla.make_stride(64, 1))
        tla.copy(tla.make_tensor(sin_ptr, layout), tla.get_tile(sin, coord, shape))
        tla.copy(tla.make_tensor(cos_ptr, layout), tla.get_tile(cos, coord, shape))


@tla.jit
def _apply_dt_paired_rope(q, sin, cos, sin_ptr, cos_ptr, buffer, ready, free, table_mutex,
                         output_mutex, block, blocks: tla.Constexpr[int], cols: tla.Constexpr[int], bm, bn,
                         aiv: tla.Constexpr[int], valid_tokens=None, reverse: tla.Constexpr[bool] = False):
    # A padded tile still consumes and returns all Cube credits.
    row = aiv * bm
    live = bm
    if tla.const_expr(valid_tokens is not None):
        remaining = valid_tokens - row
        live = bm if remaining > bm else remaining
    tla.cross_core_set_flag(free, tla.pipes.MTE3, aiv_id=aiv)
    table_mutex.lock(pipe=tla.pipes.MTE2)
    _load_rope_tables(sin, cos, sin_ptr, cos_ptr, row, live)
    table_mutex.unlock(pipe=tla.pipes.MTE2)
    table_mutex.lock(pipe=tla.pipes.VECTOR)
    columns = _dt_columns_for_block(block, blocks, cols)
    for wave in tla.range(columns):
        nt = block + ((columns - 1 - wave) if reverse else wave) * blocks
        _rotate_q_bf16(q, sin_ptr, cos_ptr, buffer, ready, free, output_mutex, nt * bn, bn, live, row, aiv,
                       valid_tokens is not None)
    table_mutex.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _dt_columns_for_block(block, blocks: tla.Constexpr[int], cols: tla.Constexpr[int]):
    columns = cols // blocks
    if tla.const_expr(cols % blocks != 0):
        columns += tla.Int32(block < cols % blocks)
    return columns


@tla.jit
def _apply_cached_rope_tile(q, half_accum, half_q, sin_ptr, cos_ptr,
                     exchange, output_mutex, nt, bn, start, live):
    tla.cross_core_wait_flag(exchange, tla.pipes.VECTOR)
    if live > 0:
        shape = tla.make_shape(live, bn)
        layout = tla.make_layout(shape, tla.make_stride(bn, 1))
        dst = tla.make_tensor(half_q, layout)
        output_mutex.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            attn_q_rope_rows(half_accum, half_q, sin_ptr, cos_ptr, tla.Int32(live), tla.Int32(bn))
        output_mutex.unlock(pipe=tla.pipes.VECTOR)

        output_mutex.lock(pipe=tla.pipes.MTE3)
        out = tla.get_tile(q, tla.make_coord(start, nt * bn), shape)
        tla.copy(out, dst)
        output_mutex.unlock(pipe=tla.pipes.MTE3)
    tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)


@tla.jit
def _prefetch_packed_qb(weight, scale, panel, panel_scale, layout, mutex, nt, kt, bn, bk):
    offset = (nt * 1280 + kt * bk) * bn
    gm = tla.make_tensor(weight.ptr + offset, layout)
    scale_tile = tla.tile_view(scale, tla.make_shape(bk // 32, bn), tla.make_coord(kt, nt))
    mutex.lock(pipe=tla.pipes.MTE2)
    tla.copy(panel, gm)
    tla.copy(panel_scale, scale_tile)
    mutex.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _project_first_matrix(x, weight, sx, scale, projections,
                          bm, bk, sk, steps, accum, workspace, gates, acc_mutex,
                          tile_n: tla.Constexpr[int] = 64, packed: tla.Constexpr[bool] = False):
    block = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    columns = 1792 // tile_n
    tasks = ((projections.origin_shape[0] + bm - 1) // bm) * columns
    for task in tla.range(block, tasks, blocks):
        mt, nt = task // columns, task % columns
        projected = tla.tile_view(projections, tla.make_shape(bm, tile_n), tla.make_coord(mt, nt))
        acc_mutex.lock(pipe=tla.pipes.CUBE)
        first = _mx_matmul_buffered(
            x, weight, sx, scale, projected, mt, nt, bm, tile_n, bk, sk, steps,
            accum, workspace, gates, packed,
        )
        acc_mutex.unlock(pipe=tla.pipes.CUBE)
        acc_mutex.lock(pipe=tla.pipes.FIX)
        tla.copy(projected, first, tla.params.CopyL0C2DstParams(unit_flag=0b11))
        acc_mutex.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _qb_tail_position(block):
    # The last eight heads use one aligned tail tile per Cube. The physical order
    # is defined by _pack_small_qb; column always refers to the logical Q output.
    rope = block < 16 and block % 2 == 1
    direct = block - min(block, 16) // 2
    column = 28672 + 3 * direct * 512
    offset = (28672 + direct * 128) * 1280
    wide = (rope and (block == 1 or block == 7)) or (not rope and direct >= 14)
    if rope:
        head = block // 2
        if head == 0 or head == 3:
            column = 28672 + head * 512 + 320
            offset = (28672 + 20 * 128 + (6 + head // 3) * 192) * 1280
        else:
            index = head - 1 - (1 if head > 3 else 0)
            column = 28672 + head * 512 + 384
            offset = (28672 + (14 + index) * 128) * 1280
    elif direct < 2:
        column = 28672 + 3 * direct * 512
        offset = (28672 + direct * 128) * 1280
    elif direct < 14:
        index = direct - 2
        group = index // 3
        head = 2 if group == 0 else group + 4
        column = 28672 + head * 512 + (index % 3) * 128
        offset = (28672 + direct * 128) * 1280
    elif direct < 16:
        index = direct - 14
        column = 28672 + 3 * index * 512 + 128
        offset = (28672 + 20 * 128 + index * 192) * 1280
    else:
        index = direct - 16
        column = 28672 + (1 + 3 * (index // 2)) * 512 + (index % 2) * 192
        offset = (28672 + 20 * 128 + (2 + index) * 192) * 1280
    return column, offset, wide, rope


@tla.jit
def _prefetch_qb_tail(weight, sw, weight_ptr, scale_ptr, gate, column, offset,
                      first_k, panels: tla.Constexpr[int], width: tla.Constexpr[int]):
    layout = tla.make_layout_with_tag((256, width), tla.Float8E4M3FN, tla.arch.nZ)
    scale_layout = tla.make_layout_with_tag((8, width), tla.Float8E8M0, tla.arch.nNMxScale)
    gate.lock(pipe=tla.pipes.MTE2)
    for part in tla.range_constexpr(panels):
        tile = tla.make_tensor(weight_ptr + part * 256 * width, layout)
        scales = tla.make_tensor(scale_ptr + part * 8 * width, scale_layout)
        gm = tla.make_tensor(weight.ptr + offset + (first_k + part) * 256 * width, layout)
        gm_scales = tla.tile_view(sw, tla.make_shape(8, width),
                                  tla.make_coord(first_k + part, column // width))
        tla.copy(tile, gm)
        tla.copy(scales, gm_scales)
    gate.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _project_qb_tail(a, sa, q, first_column, weight_ptr, scale_ptr, weight_slots, accum, acc_mutex,
                     pa0, pa1, pb0, pb1, aa0, aa1, bb0, bb1,
                     width: tla.Constexpr[int], sk: tla.Constexpr[int]):
    m = 96
    fp8 = tla.Float8E4M3FN
    dst = tla.tile_view(q, tla.make_shape(128, width), tla.make_coord(0, first_column // width))
    tile = tla.make_tensor(accum, tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout))
    b_layout = tla.make_layout_with_tag((256, width), fp8, tla.arch.nZ)
    sb_layout = tla.make_layout_with_tag((8, width), tla.Float8E8M0, tla.arch.nNMxScale)
    a_layout = tla.make_layout_with_tag((m, sk), fp8, tla.arch.zN)
    b0_layout = tla.make_layout_with_tag((sk, width), fp8, tla.arch.nZ)
    acc_mutex.lock(pipe=tla.pipes.CUBE)
    for kt in tla.range_constexpr(5):
        if tla.const_expr(kt == 0):
            data_offset = 4 * 256 * 256
            scale_offset = 4 * 8 * 256
            gate = weight_slots[4]
        elif tla.const_expr(kt < 3):
            data_offset = 256 * 512 + (kt - 1) * 256 * width
            scale_offset = 8 * 512 + (kt - 1) * 8 * width
            gate = weight_slots[1]
        else:
            data_offset = (kt - 3) * 256 * width
            scale_offset = (kt - 3) * 8 * width
            gate = weight_slots[0]
        if tla.const_expr(kt == 0 or kt == 1 or kt == 3):
            gate.lock(pipe=tla.pipes.MTE1)
        b = tla.make_tensor(weight_ptr + data_offset, b_layout)
        sb = tla.make_tensor(scale_ptr + scale_offset, sb_layout)
        for part in tla.range_constexpr(256 // sk):
            ka = kt * (256 // sk) + part
            if tla.const_expr(ka % 2 == 0):
                ap, bp, am, bm = pa0, pb0, aa0, bb0
            else:
                ap, bp, am, bm = pa1, pb1, aa1, bb1
            al = tla.make_tensor(ap, a_layout)
            bl = tla.make_tensor(bp, b0_layout)
            _load_l0(al, bl, a, b, sa, sb, am, bm, m, width, sk, ka, part)
            last = 0b11 if ka + 1 == 1280 // sk else 0b10
            _multiply_pair(tile, al, bl, am, bm, ka == 0, last)
        if tla.const_expr(kt == 0 or kt == 2 or kt == 4):
            gate.unlock(pipe=tla.pipes.MTE1)
    acc_mutex.unlock(pipe=tla.pipes.CUBE)
    return dst, tile


@tla.jit
def _store_qb_tail(dst, tile, rotate, rope, ready, free, mutex):
    mutex.lock(pipe=tla.pipes.FIX)
    if rotate:
        _write_q_bf16_to_vector(tile, rope, ready, free)
    else:
        tla.copy(dst, tile, tla.params.CopyL0C2DstParams(unit_flag=0b11),
                 cache_policy=tla.params.CachePolicy.DISABLE)
    mutex.unlock(pipe=tla.pipes.FIX)


_QB_NATIVE_CUBE = r"""
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void attn_load_qr_l0(uint64_t destination, uint64_t payload, uint64_t scales, int32_t step) {
    auto dst = reinterpret_cast<__ca__ fp8_e4m3fn_t *>(destination);
    auto src = reinterpret_cast<__cbuf__ fp8_e4m3fn_t *>(payload);
    auto scale = reinterpret_cast<__cbuf__ fp8_e8m0_t *>(scales);
    constexpr int rows = 96 / 16;
    asc_copy_l12l0a(dst, src, 0, step * 4, rows, 4, rows, rows);
    asc_copy_l12l0a_mx(destination / 16, scale, 0, step * 2, rows, 2, 20, 2);
}

extern "C" __aicore__ __attribute__((always_inline))
void attn_load_qb_l0(uint64_t destination, uint64_t payload, uint64_t scales, int32_t step, int32_t half) {
    auto dst = reinterpret_cast<__cb__ fp8_e4m3fn_t *>(destination);
    auto src = reinterpret_cast<__cbuf__ fp8_e4m3fn_t *>(payload);
    auto scale = reinterpret_cast<__cbuf__ fp8_e8m0_t *>(scales);
    constexpr int columns = 256 / 16;
    asc_copy_l12l0b(dst, src, half * columns, step * 4, columns, 4, 32, columns);
    asc_copy_l12l0b_mx(destination / 16, scale, half * columns, step * 2, columns, 2, 4, 2);
}

extern "C" __aicore__ __attribute__((always_inline))
void attn_mmad_qb_l0(uint64_t accum, uint64_t qr, uint64_t weight, int32_t initialize) {
    auto c = reinterpret_cast<__cc__ float *>(accum);
    auto a = reinterpret_cast<__ca__ fp8_e4m3fn_t *>(qr);
    auto b = reinterpret_cast<__cb__ fp8_e4m3fn_t *>(weight);
    asc_mmad_mx(c, a, b, 96, 128, 256, asc_unit_flag_mode::DISABLE, true, false, initialize != 0);
}
"""


@tla.extern(source=_QB_NATIVE_CUBE)
def attn_load_qr_l0(
    dst: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    payload: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    scale: tla.Pointer[tla.Float8E8M0, tla.AddressSpace.l1],
    step: tla.Int32,
) -> None: ...


@tla.extern(source=_QB_NATIVE_CUBE)
def attn_load_qb_l0(
    dst: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    payload: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    scale: tla.Pointer[tla.Float8E8M0, tla.AddressSpace.l1],
    step: tla.Int32,
    half: tla.Int32,
) -> None: ...


@tla.extern(source=_QB_NATIVE_CUBE)
def attn_mmad_qb_l0(
    dst: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    qr: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    weight: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    initialize: tla.Int32,
) -> None: ...


@tla.jit
def _project_qb_head_pair(q, a, sa, weight, sw, head, blocks, weight_ptr, scale_ptr,
                          accum, acc_mutex, pa0, pa1, pb0, pb1, aa0, aa1, bb0, bb1,
                          weight_slots, tail_column, tail_offset, tail_wide, wave: tla.Constexpr[int]):
    rows = 96
    fp8 = tla.Float8E4M3FN
    dst0 = tla.tile_view(q, tla.make_shape(128, 256), tla.make_coord(0, 2 * head))
    c_layout = tla.make_layout_with_tag((rows, 256), tla.Float32, tla.arch.L0Clayout)
    c0 = tla.make_tensor(accum, c_layout)
    c1 = tla.make_tensor(accum + 128 * 256, c_layout)
    l1_b = tla.make_layout_with_tag((256, 512), fp8, tla.arch.nZ)
    l1_sb = tla.make_layout_with_tag((8, 512), tla.Float8E8M0, tla.arch.nNMxScale)
    acc_mutex.lock(pipe=tla.pipes.CUBE)
    for kt in tla.range_constexpr(5):
        slot = kt % 2
        gate = weight_slots[slot]
        panel = tla.make_tensor(weight_ptr + slot * 256 * 512, l1_b)
        scales = tla.make_tensor(scale_ptr + slot * 8 * 512, l1_sb)
        gate.lock(pipe=tla.pipes.MTE1)
        for part in tla.range_constexpr(2):
            if tla.const_expr(part == 0):
                a_l0 = pa0
                a_gate = aa0
            else:
                a_l0 = pa1
                a_gate = aa1
            k = 2 * kt + part
            a_gate.lock(pipe=tla.pipes.MTE1)
            attn_load_qr_l0(a_l0, a.ptr, sa.ptr, tla.Int32(k))
            a_gate.unlock(pipe=tla.pipes.MTE1)
            a_gate.lock(pipe=tla.pipes.CUBE)
            for half in tla.range_constexpr(2):
                if tla.const_expr(half == 0):
                    b_l0, b_gate, tile = pb0, bb0, c0
                else:
                    b_l0, b_gate, tile = pb1, bb1, c1
                b_gate.lock(pipe=tla.pipes.MTE1)
                attn_load_qb_l0(b_l0, panel.ptr, scales.ptr, tla.Int32(part), tla.Int32(half))
                b_gate.unlock(pipe=tla.pipes.MTE1)
                b_gate.lock(pipe=tla.pipes.CUBE)
                attn_mmad_qb_l0(tile.ptr, a_l0, b_l0, tla.Int32(1 if kt == 0 and part == 0 else 0))
                b_gate.unlock(pipe=tla.pipes.CUBE)
            a_gate.unlock(pipe=tla.pipes.CUBE)
        gate.unlock(pipe=tla.pipes.MTE1)
        if tla.const_expr(kt + 2 < 5):
            _prefetch_packed_qb(weight, sw, panel, scales, l1_b, gate, head, kt + 2, 512, 256)
        elif tla.const_expr(wave == 0):
            _prefetch_packed_qb(weight, sw, panel, scales, l1_b, gate, head + blocks, slot, 512, 256)
        else:
            start_k = 1 if kt == 3 else 3
            tail_ptr = weight_ptr + slot * 256 * 512
            tail_scale = scale_ptr + slot * 8 * 512
            if tail_wide:
                _prefetch_qb_tail(weight, sw, tail_ptr, tail_scale, gate, tail_column, tail_offset, start_k, 2, 192)
            else:
                _prefetch_qb_tail(weight, sw, tail_ptr, tail_scale, gate, tail_column, tail_offset, start_k, 2, 128)
    acc_mutex.unlock(pipe=tla.pipes.CUBE)
    return dst0, c0, c1


@tla.kernel(core_ratio=tla.arch.C1V2)
def _attn_prologue_small(
    x: tla.Tensor, first_weight: tla.Tensor, sx: tla.Tensor, first_scale: tla.Tensor,
    qr8: tla.Tensor, weight: tla.Tensor, sqr: tla.Tensor, sw: tla.Tensor,
    sin: tla.Tensor, cos: tla.Tensor, q: tla.Tensor,
    projections: tla.Tensor, gamma_qr: tla.Tensor, gamma_kv: tla.Tensor,
    indices: tla.Tensor, qr: tla.Tensor, sqr_output: tla.Tensor, cache: tla.Tensor,
    bf16_rope: tla.Constexpr[bool],
):
    # Each phase owns the same on-chip workspace after the preceding phase publishes its output.
    bm, bn, bk, sk = 128, 256, 256, 128
    cols, steps = 128, 5
    m = q.origin_shape[0]
    fp8, e8m0 = tla.Float8E4M3FN, tla.Float8E8M0
    a_ptr = tla.allocate(bm * 1280 + 1280 * bn, fp8, tla.AddressSpace.l1, 512)
    sa_ptr = tla.allocate(bm * 40 + 40 * bn, e8m0, tla.AddressSpace.l1, 512)
    weight_ptr = a_ptr + bm * 1280
    scale_ptr = sa_ptr + bm * 40
    pa0 = tla.allocate(bm * 256, fp8, tla.AddressSpace.l0a, 1024)
    pa1 = tla.allocate(bm * 256, fp8, tla.AddressSpace.l0a, 1024)
    pb0 = tla.allocate(sk * bn, fp8, tla.AddressSpace.l0b, 1024)
    pb1 = tla.allocate(sk * bn, fp8, tla.AddressSpace.l0b, 1024)
    accum = tla.allocate((2 if bf16_rope else 1) * bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)
    if tla.const_expr(bf16_rope):
        rope0 = tla.allocate(bm * bn, tla.BFloat16, tla.AddressSpace.ub, 32)
        rope1 = tla.allocate(bm * bn, tla.BFloat16, tla.AddressSpace.ub, 32)
        sin_ptr = tla.allocate(bm * 64, tla.Float32, tla.AddressSpace.ub, 32)
        cos_ptr = tla.allocate(bm * 64, tla.Float32, tla.AddressSpace.ub, 32)
    else:
        half_accum = tla.allocate((bm // 2) * bn, tla.Float32, tla.AddressSpace.ub, 32)
        half_q = tla.allocate((bm // 2) * bn, tla.BFloat16, tla.AddressSpace.ub, 32)
        sin_ptr = tla.allocate((bm // 2) * 64, tla.Float32, tla.AddressSpace.ub, 32)
        cos_ptr = tla.allocate((bm // 2) * 64, tla.Float32, tla.AddressSpace.ub, 32)

    first_gates = _projection_gates()
    held_a, first_b, second_b, third_b, aa0, bb0, aa1, bb1 = first_gates
    weight_slots = (
        first_b,
        second_b,
        third_b,
        tla.mutex("qb_weight_3", id=9),
        tla.mutex("qb_weight_4", id=10),
    )
    acc_mutex = tla.mutex("l0_c", id=8)
    table_mutex = tla.mutex("rope_table", id=2)
    output_mutex = tla.mutex("rope_output", id=3)
    if tla.const_expr(bf16_rope):
        projections_all = tla.cross_flag("first_projection_collective", mode=0)
        projections_ready = tla.cross_flag("first_projection_ready", mode=2)
        l1_reuse = tla.mutex("first_projection_l1_release", id=11)
        ready0 = tla.cross_flag("rope_0_ready", mode=4)
        ready1 = tla.cross_flag("rope_1_ready", mode=4)
        free0 = tla.cross_flag("rope_0_free", mode=4)
        free1 = tla.cross_flag("rope_1_free", mode=4)
    else:
        exchange = tla.cross_flag("q_rope_exchange")

    with tla.cube():
        block = tla.arch.block_idx()
        blocks = tla.arch.block_num()
        first_workspace = (a_ptr, sa_ptr, pa0, pa1, pb0, pb1)
        if m <= 96:
            _project_first_matrix(
                x, first_weight, sx, first_scale, projections,
                96, 1280, 320, 4, accum, first_workspace, first_gates, acc_mutex,
            )
        else:
            _project_first_matrix(
                x, first_weight, sx, first_scale, projections,
                bm, 512, 256, 10, accum, first_workspace, first_gates, acc_mutex,
            )

        if tla.const_expr(bf16_rope):
            # Last QA loads on MTE1 release a local buffer. The GM publication has its own FIX dependency.
            l1_reuse.lock(pipe=tla.pipes.MTE1)
            l1_reuse.unlock(pipe=tla.pipes.MTE1)
            tla.cross_core_set_flag(projections_all, tla.pipes.FIX)
            tla.cross_core_wait_flag(projections_all, tla.pipes.FIX)
            tla.cross_core_set_flag(projections_ready, tla.pipes.FIX)
            tail_column, tail_offset, tail_wide, tail_rope = _qb_tail_position(block)
            # The first projection leaves this high L1 slot free for the tail seed.
            tail_ptr = weight_ptr + 4 * 256 * 256
            tail_scale = scale_ptr + 4 * 8 * 256
            if tail_wide:
                _prefetch_qb_tail(weight, sw, tail_ptr, tail_scale, weight_slots[4], tail_column, tail_offset, 0, 1, 192)
            else:
                _prefetch_qb_tail(weight, sw, tail_ptr, tail_scale, weight_slots[4], tail_column, tail_offset, 0, 1, 128)
            l1_reuse.lock(pipe=tla.pipes.MTE2)
            lb = tla.make_layout_with_tag((bk, 512), fp8, tla.arch.nZ)
            lsb = tla.make_layout_with_tag((bk // 32, 512), e8m0, tla.arch.nNMxScale)
            for kt in tla.range_constexpr(2):
                panel = tla.make_tensor(weight_ptr + kt * (bk * 512), lb)
                panel_scale = tla.make_tensor(scale_ptr + kt * (bk // 32 * 512), lsb)
                _prefetch_packed_qb(weight, sw, panel, panel_scale, lb, weight_slots[kt], block, kt, 512, bk)
            l1_reuse.unlock(pipe=tla.pipes.MTE2)
        else:
            tla.sync_all()
            lb = tla.make_layout_with_tag((bk, bn), fp8, tla.arch.nZ)
            lsb = tla.make_layout_with_tag((bk // 32, bn), e8m0, tla.arch.nNMxScale)
            for kt in tla.range_constexpr(steps):
                panel = tla.make_tensor(weight_ptr + kt * (bk * bn), lb)
                panel_scale = tla.make_tensor(scale_ptr + kt * (bk // 32 * bn), lsb)
                _prefetch_packed_qb(weight, sw, panel, panel_scale, lb, weight_slots[kt], block, kt, bn, bk)

        tla.sync_all()
        if tla.const_expr(bf16_rope):
            gm_a = tla.tile_view(qr8, tla.make_shape(96, 1280), tla.make_coord(0, 0))
            gm_sa = tla.tile_view(sqr, tla.make_shape(96, 40), tla.make_coord(0, 0))
            a = tla.make_tensor(a_ptr, tla.make_layout_with_tag((96, 1280), fp8, tla.arch.zN))
            sa = tla.make_tensor(sa_ptr, tla.make_layout_with_tag((96, 40), e8m0, tla.arch.zZMxScale))
        else:
            gm_a = tla.tile_view(qr8, tla.make_shape(bm, 1280), tla.make_coord(0, 0))
            gm_sa = tla.tile_view(sqr, tla.make_shape(bm, 40), tla.make_coord(0, 0))
            a = tla.make_tensor_like(a_ptr, gm_a, tla.arch.zN)
            sa = tla.make_tensor_like(sa_ptr, gm_sa, tla.arch.zZMxScale)
        held_a.lock(pipe=tla.pipes.MTE2)
        tla.copy(a, gm_a)
        tla.copy(sa, gm_sa)
        held_a.unlock(pipe=tla.pipes.MTE2)
        held_a.lock(pipe=tla.pipes.MTE1)
        if tla.const_expr(bf16_rope):
            for wave in tla.range_constexpr(2):
                head = block + wave * blocks
                dst, c0, c1 = _project_qb_head_pair(
                    q, a, sa, weight, sw, head, blocks, weight_ptr, scale_ptr,
                    accum, acc_mutex, pa0, pa1, pb0, pb1, aa0, aa1, bb0, bb1,
                    weight_slots, tail_column, tail_offset, tail_wide, wave,
                )
                acc_mutex.lock(pipe=tla.pipes.FIX)
                tla.copy(dst, c0, cache_policy=tla.params.CachePolicy.DISABLE)
                if tla.const_expr(wave == 0):
                    _write_q_bf16_to_vector(c1, rope0, ready0, free0, 0)
                else:
                    _write_q_bf16_to_vector(c1, rope1, ready1, free1, 0)
                acc_mutex.unlock(pipe=tla.pipes.FIX)
            if tail_wide:
                dst_tail, tile_tail = _project_qb_tail(
                    a, sa, q, tail_column, weight_ptr, scale_ptr, weight_slots,
                    accum, acc_mutex, pa0, pa1, pb0, pb1, aa0, aa1, bb0, bb1, 192, 128,
                )
                _store_qb_tail(dst_tail, tile_tail, tail_rope, rope0, ready0, free0, acc_mutex)
            else:
                dst_tail, tile_tail = _project_qb_tail(
                    a, sa, q, tail_column, weight_ptr, scale_ptr, weight_slots,
                    accum, acc_mutex, pa0, pa1, pb0, pb1, aa0, aa1, bb0, bb1, 128, 256,
                )
                _store_qb_tail(dst_tail, tile_tail, tail_rope, rope0, ready0, free0, acc_mutex)
        else:
            lb = tla.make_layout_with_tag((bk, bn), fp8, tla.arch.nZ)
            lsb = tla.make_layout_with_tag((bk // 32, bn), e8m0, tla.arch.nNMxScale)
            l0a_layout = tla.make_layout_with_tag((m, sk), fp8, tla.arch.zN)
            l0b_layout = tla.make_layout_with_tag((sk, bn), fp8, tla.arch.nZ)
            for nt in tla.range(block, cols, blocks):
                dst = tla.tile_view(q, tla.make_shape(bm, bn), tla.make_coord(0, nt))
                l0c = tla.make_tensor_like(accum, dst)
                next_nt = nt + blocks
                acc_mutex.lock(pipe=tla.pipes.CUBE)
                for kt in tla.range_constexpr(steps):
                    panel = tla.make_tensor(weight_ptr + kt * (bk * bn), lb)
                    panel_scale = tla.make_tensor(scale_ptr + kt * (bk // 32 * bn), lsb)
                    gate = weight_slots[kt]
                    a_lo = tla.make_tensor(pa0, l0a_layout)
                    a_hi = tla.make_tensor(pa1, l0a_layout)
                    b_lo = tla.make_tensor(pb0, l0b_layout)
                    b_hi = tla.make_tensor(pb1, l0b_layout)
                    gate.lock(pipe=tla.pipes.MTE1)
                    _load_l0(a_lo, b_lo, a, panel, sa, panel_scale, aa0, bb0, m, bn, sk, 2 * kt, 0)
                    _load_l0(a_hi, b_hi, a, panel, sa, panel_scale, aa1, bb1, m, bn, sk, 2 * kt + 1, 1)
                    gate.unlock(pipe=tla.pipes.MTE1)
                    if next_nt < cols:
                        _prefetch_packed_qb(weight, sw, panel, panel_scale, lb, gate, next_nt, kt, bn, bk)
                    _multiply_pair(l0c, a_lo, b_lo, aa0, bb0, kt == 0, 0b10)
                    last = 0b11 if kt + 1 == steps else 0b10
                    _multiply_pair(l0c, a_hi, b_hi, aa1, bb1, False, last)
                acc_mutex.unlock(pipe=tla.pipes.CUBE)
                _write_q_tile(dst, l0c, nt, half_accum, exchange, acc_mutex)
        held_a.unlock(pipe=tla.pipes.MTE1)

    with tla.vector():
        if tla.const_expr(bf16_rope):
            tla.cross_core_wait_flag(projections_ready, tla.pipes.MTE2)
        else:
            tla.sync_all()
        vector_block = tla.arch.block_idx()
        vector_blocks = tla.arch.block_num()
        sub = tla.arch.sub_block_idx()
        tokens = sin.origin_shape[0]
        worker = vector_block * 2 + sub
        loading = tla.mutex("norm_input", id=0)
        writing = tla.mutex("norm_output", id=1)
        _finish_first_vector_range(
            projections, gamma_qr, gamma_kv, sin, cos, indices, qr, qr8, sqr_output, cache,
            0, tokens, 2 * worker, 4 * vector_blocks, loading, writing,
        )
        _clear_qr_padding(qr8, sqr_output, tokens, worker, writing)
        # Publish the quantized QR before QB. The fixed 96-row schedule gives
        # KV to sub-block 1; the other schedule gives KV to even block pairs.
        tla.sync_all()
        if (sub == 1 if bf16_rope else vector_block % 2 == 0):
            kv_worker = vector_block if bf16_rope else vector_block // 2 * 2 + sub
            _finish_first_vector_range(
                projections, gamma_qr, gamma_kv, sin, cos, indices, qr, qr8, sqr_output, cache,
                0, tokens, 2 * kv_worker + 1, 2 * vector_blocks, loading, writing,
            )
        elif tla.const_expr(bf16_rope):
            if sub == 0:
                tla.cross_core_set_flag(free0, tla.pipes.MTE3, aiv_id=0)
                tla.cross_core_set_flag(free1, tla.pipes.MTE3, aiv_id=0)
                table_shape = tla.make_shape(tokens, 64)
                table_layout = tla.make_layout(table_shape, tla.make_stride(64, 1))
                table_mutex.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor(sin_ptr, table_layout), tla.get_tile(sin, tla.make_coord(0, 0), table_shape))
                tla.copy(tla.make_tensor(cos_ptr, table_layout), tla.get_tile(cos, tla.make_coord(0, 0), table_shape))
                table_mutex.unlock(pipe=tla.pipes.MTE2)
                table_mutex.lock(pipe=tla.pipes.VECTOR)
                column = (2 * vector_block + 1) * bn
                _rotate_q_bf16(q, sin_ptr, cos_ptr, rope0, ready0, free0, output_mutex, column, bn, tokens)
                column = (2 * (vector_block + vector_blocks) + 1) * bn
                _rotate_q_bf16(q, sin_ptr, cos_ptr, rope1, ready1, free1, output_mutex, column, bn, tokens)
                if vector_block < 16 and vector_block % 2 == 1:
                    head = vector_block // 2
                    if head == 0 or head == 3:
                        column = 28672 + head * 512 + 320
                        _rotate_q_bf16(q, sin_ptr, cos_ptr, rope0, ready0, free0, output_mutex, column, 192, tokens)
                    else:
                        column = 28672 + head * 512 + 384
                        _rotate_q_bf16(q, sin_ptr, cos_ptr, rope0, ready0, free0, output_mutex, column, 128, tokens)
                table_mutex.unlock(pipe=tla.pipes.VECTOR)
        else:
            tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
            for nt in tla.range(vector_block, cols, vector_blocks):
                _apply_rope_tile(
                    q, sin, cos, half_accum, half_q, sin_ptr, cos_ptr, exchange, table_mutex,
                    output_mutex, 0, nt, m, bm, bn, sub, tokens,
                )


@tla.kernel(core_ratio=tla.arch.C1V2)
def _attn_prologue_paired(
    x: tla.Tensor, first_weight: tla.Tensor, sx: tla.Tensor, first_scale: tla.Tensor,
    qr8: tla.Tensor, weight: tla.Tensor, sqr: tla.Tensor, sw: tla.Tensor,
    sin: tla.Tensor, cos: tla.Tensor, q: tla.Tensor,
    projections: tla.Tensor, gamma_qr: tla.Tensor, gamma_kv: tla.Tensor,
    indices: tla.Tensor, qr: tla.Tensor, sqr_output: tla.Tensor, cache: tla.Tensor,
):
    # Each B panel serves one pair of M tiles, with a single tile in the final partial pair.
    bm, bn, bk, sk = 128, 256, 256, 128
    cols, steps = 128, 5
    m = q.origin_shape[0]
    groups = (m + 2 * bm - 1) // (2 * bm)
    fp8, e8m0 = tla.Float8E4M3FN, tla.Float8E8M0
    a_bytes = 2 * bm * 1280
    a_scale_bytes = 2 * bm * 40
    l1_bytes = a_bytes + 2 * bk * bn
    l1_scales = a_scale_bytes + 2 * (bk // 32) * bn
    a_ptr = tla.allocate(l1_bytes, fp8, tla.AddressSpace.l1, 512)
    sa_ptr = tla.allocate(l1_scales, e8m0, tla.AddressSpace.l1, 512)
    b_ptr = a_ptr + a_bytes
    sb_ptr = sa_ptr + a_scale_bytes
    a0_l0_ptr = tla.allocate(2 * bm * sk, fp8, tla.AddressSpace.l0a, 1024)
    a1_l0_ptr = tla.allocate(2 * bm * sk, fp8, tla.AddressSpace.l0a, 1024)
    b_l0_ptr = tla.allocate(2 * sk * bn, fp8, tla.AddressSpace.l0b, 1024)
    accum = tla.allocate(2 * bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)
    half_accum = tla.allocate((bm // 2) * bn, tla.Float32, tla.AddressSpace.ub, 32)
    half_accum_next = tla.allocate((bm // 2) * bn, tla.Float32, tla.AddressSpace.ub, 32)
    half_q = tla.allocate((bm // 2) * bn, tla.BFloat16, tla.AddressSpace.ub, 32)
    rope_rows = bm // 2
    sin_ptr = tla.allocate(rope_rows * 64, tla.Float32, tla.AddressSpace.ub, 32)
    cos_ptr = tla.allocate(rope_rows * 64, tla.Float32, tla.AddressSpace.ub, 32)
    sin_ptr_next = tla.allocate(rope_rows * 64, tla.Float32, tla.AddressSpace.ub, 32)
    cos_ptr_next = tla.allocate(rope_rows * 64, tla.Float32, tla.AddressSpace.ub, 32)

    gates = _projection_gates()
    held_a, weight0, _, weight1, a0_gate0, b_gate0, a0_gate1, b_gate1 = gates
    weight_slots = (weight0, weight1)
    a0_slots = (a0_gate0, a0_gate1)
    a1_slots = (tla.mutex("paired_a1_l0_0", id=9), tla.mutex("paired_a1_l0_1", id=10))
    b_slots = (b_gate0, b_gate1)
    acc_mutex = tla.mutex("paired_c", id=8)
    table_mutex = tla.mutex("rope_table", id=2)
    output_mutex = tla.mutex("rope_output", id=3)
    exchange = tla.cross_flag("q_rope_exchange", mode=2)
    exchange_next = tla.cross_flag("paired_rope_exchange", mode=2)
    block = tla.arch.block_idx()
    blocks = tla.arch.block_num()

    with tla.cube():
        first_workspace = (a_ptr, sa_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, b_l0_ptr + sk * bn)
        if m <= 192:
            _project_first_matrix(
                x, first_weight, sx, first_scale, projections,
                96, 1280, 320, 4, accum, first_workspace, gates, acc_mutex,
            )
        else:
            _project_first_matrix(
                x, first_weight, sx, first_scale, projections,
                bm, 512, 256, 10, accum, first_workspace, gates, acc_mutex,
            )

        tla.sync_all()
        lb = tla.make_layout_with_tag((bk, bn), fp8, tla.arch.nZ)
        lsb = tla.make_layout_with_tag((bk // 32, bn), e8m0, tla.arch.nNMxScale)
        first_b = tla.make_tensor(b_ptr, lb)
        first_sb = tla.make_tensor(sb_ptr, lsb)
        _prefetch_packed_qb(weight, sw, first_b, first_sb, lb, weight_slots[0], block, 0, bn, bk)
        tla.sync_all()

        for group in tla.range(groups):
            first_mt = 2 * group
            has_second = (first_mt + 1) * bm < m
            second_mt = first_mt + (1 if has_second else 0)
            gm_a0 = tla.tile_view(qr8, tla.make_shape(bm, 1280), tla.make_coord(first_mt, 0))
            gm_a1 = tla.tile_view(qr8, tla.make_shape(bm, 1280), tla.make_coord(second_mt, 0))
            gm_sa0 = tla.tile_view(sqr, tla.make_shape(bm, 40), tla.make_coord(first_mt, 0))
            gm_sa1 = tla.tile_view(sqr, tla.make_shape(bm, 40), tla.make_coord(second_mt, 0))
            a0 = tla.make_tensor_like(a_ptr, gm_a0, tla.arch.zN)
            a1 = tla.make_tensor_like(a_ptr + bm * 1280, gm_a1, tla.arch.zN)
            sa0 = tla.make_tensor_like(sa_ptr, gm_sa0, tla.arch.zZMxScale)
            sa1 = tla.make_tensor_like(sa_ptr + bm * 40, gm_sa1, tla.arch.zZMxScale)
            held_a.lock(pipe=tla.pipes.MTE2)
            tla.copy(a0, gm_a0)
            if has_second:
                tla.copy(a1, gm_a1)
            tla.copy(sa0, gm_sa0)
            if has_second:
                tla.copy(sa1, gm_sa1)
            held_a.unlock(pipe=tla.pipes.MTE2)
            held_a.lock(pipe=tla.pipes.MTE1)

            rows0, rows1 = a0.origin_shape[0], a1.origin_shape[0]
            la0 = tla.make_layout_with_tag((rows0, sk), fp8, tla.arch.zN)
            la1 = tla.make_layout_with_tag((rows1, sk), fp8, tla.arch.zN)
            l0b_layout = tla.make_layout_with_tag((sk, bn), fp8, tla.arch.nZ)
            for nt in tla.range(block, cols, blocks):
                dst0 = tla.tile_view(q, tla.make_shape(bm, bn), tla.make_coord(first_mt, nt))
                dst1 = tla.tile_view(q, tla.make_shape(bm, bn), tla.make_coord(second_mt, nt))
                c0 = tla.make_tensor_like(accum, dst0)
                c1 = tla.make_tensor_like(accum + bm * bn, dst1)
                if nt != block or group != 0:
                    _prefetch_packed_qb(weight, sw, first_b, first_sb, lb, weight_slots[0], nt, 0, bn, bk)
                acc_mutex.lock(pipe=tla.pipes.CUBE)
                for kt in tla.range_constexpr(steps):
                    current = kt % 2
                    panel = tla.make_tensor(b_ptr + current * bk * bn, lb)
                    panel_scale = tla.make_tensor(sb_ptr + current * (bk // 32) * bn, lsb)
                    if tla.const_expr(kt + 1 < steps):
                        next_slot = 1 - current
                        next_panel = tla.make_tensor(b_ptr + next_slot * bk * bn, lb)
                        next_scale = tla.make_tensor(sb_ptr + next_slot * (bk // 32) * bn, lsb)
                        _prefetch_packed_qb(
                            weight, sw, next_panel, next_scale, lb, weight_slots[next_slot], nt, kt + 1, bn, bk,
                        )
                    gate = weight_slots[current]
                    gate.lock(pipe=tla.pipes.MTE1)
                    for part in tla.range_constexpr(2):
                        sa_sub = 2 * kt + part
                        a0_l0 = tla.make_tensor(a0_l0_ptr + part * bm * sk, la0)
                        a1_l0 = tla.make_tensor(a1_l0_ptr + part * bm * sk, la1)
                        b_l0 = tla.make_tensor(b_l0_ptr + part * sk * bn, l0b_layout)
                        a0_gate, a1_gate, b_gate = a0_slots[part], a1_slots[part], b_slots[part]
                        _load_l0(
                            a0_l0, b_l0, a0, panel, sa0, panel_scale, a0_gate, b_gate, rows0, bn, sk, sa_sub, part,
                        )
                        if has_second:
                            a1_gate.lock(pipe=tla.pipes.MTE1)
                            tla.copy(
                                a1_l0, tla.tile_view(a1, tla.make_shape(rows1, sk), tla.make_coord(0, sa_sub)),
                                scale=tla.tile_view(sa1, tla.make_shape(rows1, sk // 32), tla.make_coord(0, sa_sub)),
                            )
                            a1_gate.unlock(pipe=tla.pipes.MTE1)
                        initialize = kt == 0 and part == 0
                        b_gate.lock(pipe=tla.pipes.CUBE)
                        a0_gate.lock(pipe=tla.pipes.CUBE)
                        tla.mmad_mx(c0, a0_l0, b_l0, init_c=initialize, unit_flag=0)
                        a0_gate.unlock(pipe=tla.pipes.CUBE)
                        if has_second:
                            a1_gate.lock(pipe=tla.pipes.CUBE)
                            tla.mmad_mx(c1, a1_l0, b_l0, init_c=initialize, unit_flag=0)
                            a1_gate.unlock(pipe=tla.pipes.CUBE)
                        b_gate.unlock(pipe=tla.pipes.CUBE)
                    gate.unlock(pipe=tla.pipes.MTE1)
                acc_mutex.unlock(pipe=tla.pipes.CUBE)
                _write_q_tile(dst0, c0, nt, half_accum, exchange, acc_mutex, 0)
                if has_second:
                    _write_q_tile(dst1, c1, nt, half_accum_next, exchange_next, acc_mutex, 0)
            held_a.unlock(pipe=tla.pipes.MTE1)

    with tla.vector():
        tla.sync_all()
        sub = tla.arch.sub_block_idx()
        tokens = sin.origin_shape[0]
        worker = block * 2 + sub
        loading = tla.mutex("norm_input", id=0)
        writing = tla.mutex("norm_output", id=1)
        _finish_first_vector_range(
            projections, gamma_qr, gamma_kv, sin, cos, indices, qr, qr8, sqr_output, cache,
            0, tokens, 2 * worker, 4 * blocks, loading, writing, True,
        )
        _clear_qr_padding(qr8, sqr_output, tokens, worker, writing)
        tla.sync_all()
        if block % 2 == 0:
            kv_worker = block // 2 * 2 + sub
            _finish_first_vector_range(
                projections, gamma_qr, gamma_kv, sin, cos, indices, qr, qr8, sqr_output, cache,
                0, tokens, 2 * kv_worker + 1, 2 * blocks, loading, writing,
            )
        else:
            tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
            tla.cross_core_set_flag(exchange_next, tla.pipes.VECTOR)
            for group in tla.range(groups):
                first_mt = 2 * group
                has_second = (first_mt + 1) * bm < m
                start, live = _rope_row_bounds(first_mt, m, bm, sub, tokens)
                second_mt = first_mt + (1 if has_second else 0)
                start_next, live_next = _rope_row_bounds(second_mt, m, bm, sub, tokens)
                table_mutex.lock(pipe=tla.pipes.MTE2)
                _load_rope_tables(sin, cos, sin_ptr, cos_ptr, start, live)
                if has_second:
                    _load_rope_tables(sin, cos, sin_ptr_next, cos_ptr_next, start_next, live_next)
                table_mutex.unlock(pipe=tla.pipes.MTE2)
                table_mutex.lock(pipe=tla.pipes.VECTOR)
                for nt in tla.range(block, cols, blocks):
                    _apply_cached_rope_tile(
                        q, half_accum, half_q, sin_ptr, cos_ptr, exchange, output_mutex, nt, bn, start, live,
                    )
                    if has_second:
                        _apply_cached_rope_tile(
                            q, half_accum_next, half_q, sin_ptr_next, cos_ptr_next,
                            exchange_next, output_mutex, nt, bn, start_next, live_next,
                        )
                table_mutex.unlock(pipe=tla.pipes.VECTOR)


_FP8 = torch.float8_e4m3fn
_E8M0 = torch.float8_e8m0fnu
_FIXED_EPS = 1e-6
_QB_TOKEN_TILE = 128
_SMALL_QB_CUBE_BLOCKS = 28
_COMPILE_LOCK = Lock()
_ARTIFACTS = {}
_PACK_LOCK = Lock()
_PACKED_WEIGHTS = {}
_PACK_STREAMS = {}
_PAYLOAD_TEMPLATES = {}


# Ascend950DT tiled pipelines.


@tla.jit
def _quantize_mx_group_pair(values, output, upper=None, packed: tla.Constexpr[bool]=False):
    """Compute both group exponents in one vector and reuse the converted FP8 words for the upper half."""
    lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    low = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
    magnitude = tla.abs(values)
    peak_lo = tla.full(magnitude.reduce(tla.ReductionOp.MAX, mask=low), tla.Float32)
    peak_hi = tla.full(
        tla.where(low, tla.full(0.0, tla.Float32), magnitude).reduce(tla.ReductionOp.MAX, mask=lanes),
        tla.Float32,
    )
    peak = tla.where(low, peak_lo, peak_hi)
    ratio = tla.mul(tla.max(peak, 0.0001), 1.0 / 448.0)
    exponent = tla.shift_right(tla.add(ratio.bitcast(tla.Int32), 0x7FFFFF), 23)
    inv_scale = tla.shift_left(tla.sub(tla.full(254, tla.Int32), exponent), 23).bitcast(tla.Float32)
    scaled = tla.max(tla.min(tla.mul(values, inv_scale), 448.0), -448.0)
    cast = tla.params.CastParams(sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT)
    store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32)
    payload = scaled.to(tla.Float8E4M3FN, cast)
    output.store(payload, store)
    if tla.const_expr(packed):
        upper_indices = tla.arange(base=32, dtype=tla.Int32)
        upper_words = tla.gather(payload.bitcast(tla.Int32), upper_indices)
        upper.store(upper_words.bitcast(tla.Float8E4M3FN), store)
    high_exponent = tla.gather(exponent, tla.full(32, tla.Int32))
    return tla.bitwise_or(exponent, tla.shift_left(high_exponent, 8))


@tla.jit
def _publish_vector_panel(cube_ready):
    tla.cross_core_set_flag(cube_ready, tla.pipes.MTE3)


@tla.jit
def _relay_vector_panel(local_ready, all_ready):
    """Relay local AIV completion on FIX so that MTE3 can continue producing panels."""
    tla.cross_core_wait_flag(local_ready, tla.pipes.FIX)
    tla.cross_core_set_flag(all_ready, tla.pipes.FIX)


@tla.jit
def _prefetch_dt_projection(
    a, b, sa, sb, a_l1, b_l1, sa_l1, sb_l1, a_mutex, b_mutex, mt, nt, kt, bm, bn, bk,
    copy_weight: tla.Constexpr[bool]=True,
):
    scale_k = bk // 32
    a_mutex.lock(pipe=tla.pipes.MTE2)
    tla.copy(a_l1, tla.tile_view(a, tla.make_shape(bm, bk), tla.make_coord(mt, kt)))
    tla.copy(sa_l1, tla.tile_view(sa, tla.make_shape(bm, scale_k), tla.make_coord(mt, kt)))
    a_mutex.unlock(pipe=tla.pipes.MTE2)
    if tla.const_expr(copy_weight):
        _copy_weight(b, sb, b_l1, sb_l1, b_mutex, nt, kt, bn, bk, True)


@tla.jit
def _load_dt_l0(
    a_l0, b_l0, a_l1, b_l1, sa_l1, sb_l1, am, bm, rows, cols, sk, a_sub, b_sub,
    scale_sub: tla.Constexpr[int]=-1,
):
    a_scale_sub = a_sub if scale_sub < 0 else scale_sub
    sa = tla.tile_view(sa_l1, tla.make_shape(rows, sk // 32), tla.make_coord(0, a_scale_sub))
    sb = tla.tile_view(sb_l1, tla.make_shape(sk // 32, cols), tla.make_coord(b_sub, 0))
    am.lock(pipe=tla.pipes.MTE1)
    bm.lock(pipe=tla.pipes.MTE1)
    tla.copy(a_l0, tla.tile_view(a_l1, tla.make_shape(rows, sk), tla.make_coord(0, a_sub)), scale=sa)
    tla.copy(b_l0, tla.tile_view(b_l1, tla.make_shape(sk, cols), tla.make_coord(b_sub, 0)), scale=sb)
    am.unlock(pipe=tla.pipes.MTE1)
    bm.unlock(pipe=tla.pipes.MTE1)


@tla.jit
def _dt_projection_matmul(
    a, b, sa, sb, dst, mt, nt, c_ptr, workspace, gates,
    panel_n: tla.Constexpr[int] = 112, panel_k: tla.Constexpr[int] = 1024,
):
    """Full-K L0C accumulation in projection buffers owned by the caller."""
    n = dst.origin_shape[1]
    m = dst.origin_shape[0]
    fp8, e8m0 = (tla.Float8E4M3FN, tla.Float8E8M0)
    data, scales, pa0, pa1, pb0, pb1 = workspace
    am0, bm0, am1, bm1, aa0, bb0, aa1, bb1 = gates
    a_bytes = 128 * panel_k
    b_bytes = panel_n * panel_k
    a0, a1 = (data, data + a_bytes)
    b0 = data + 2 * a_bytes
    b1 = b0 + b_bytes
    sa0, sa1 = (scales, scales + a_bytes // 32)
    sb0 = scales + 2 * (a_bytes // 32)
    sb1 = sb0 + b_bytes // 32
    la = tla.make_layout_with_tag((m, panel_k), fp8, tla.arch.zN)
    lb = tla.make_layout_with_tag((panel_k, n), fp8, tla.arch.nZ)
    lsa = tla.make_layout_with_tag((m, panel_k // 32), e8m0, tla.arch.zZMxScale)
    lsb = tla.make_layout_with_tag((panel_k // 32, n), e8m0, tla.arch.nNMxScale)
    al0 = tla.make_tensor(a0, la)
    al1 = tla.make_tensor(a1, la)
    bl0 = tla.make_tensor(b0, lb)
    bl1 = tla.make_tensor(b1, lb)
    sal0 = tla.make_tensor(sa0, lsa)
    sal1 = tla.make_tensor(sa1, lsa)
    sbl0 = tla.make_tensor(sb0, lsb)
    sbl1 = tla.make_tensor(sb1, lsb)
    l0a_layout = tla.make_layout_with_tag((m, 256), fp8, tla.arch.zN)
    l0b_layout = tla.make_layout_with_tag((256, n), fp8, tla.arch.nZ)
    l0c = tla.make_tensor_like(c_ptr, dst)
    _prefetch_dt_projection(a, b, sa, sb, al0, bl0, sal0, sbl0, am0, bm0, mt, nt, 0, 128, panel_n, panel_k, False)
    k_tiles = 5120 // panel_k
    for kt in tla.range(k_tiles):
        phase = kt % 2
        if phase == 0:
            am0.lock(pipe=tla.pipes.MTE1)
            bm0.lock(pipe=tla.pipes.MTE1)
            if kt + 1 < k_tiles:
                _prefetch_dt_projection(
                    a, b, sa, sb, al1, bl1, sal1, sbl1, am1, bm1, mt, nt, kt + 1, 128, panel_n, panel_k, True,
                )
        else:
            am1.lock(pipe=tla.pipes.MTE1)
            bm1.lock(pipe=tla.pipes.MTE1)
            if kt + 1 < k_tiles:
                _prefetch_dt_projection(
                    a, b, sa, sb, al0, bl0, sal0, sbl0, am0, bm0, mt, nt, kt + 1, 128, panel_n, panel_k, True,
                )
        a_lo = tla.make_tensor(pa0, l0a_layout)
        a_hi = tla.make_tensor(pa1, l0a_layout)
        b_lo = tla.make_tensor(pb0, l0b_layout)
        b_hi = tla.make_tensor(pb1, l0b_layout)
        at = tla.make_tensor(a0 if phase == 0 else a1, la)
        bt = tla.make_tensor(b0 if phase == 0 else b1, lb)
        sat = tla.make_tensor(sa0 if phase == 0 else sa1, lsa)
        sbt = tla.make_tensor(sb0 if phase == 0 else sb1, lsb)
        for pair in tla.range_constexpr(panel_k // 512):
            lo, hi = (2 * pair, 2 * pair + 1)
            _load_dt_l0(a_lo, b_lo, at, bt, sat, sbt, aa0, bb0, m, n, 256, lo, lo)
            _load_dt_l0(a_hi, b_hi, at, bt, sat, sbt, aa1, bb1, m, n, 256, hi, hi)
            _multiply_pair(l0c, a_lo, b_lo, aa0, bb0, kt == 0 and pair == 0, 2)
            unit_flag = 3 if kt + 1 == k_tiles and hi + 1 == panel_k // 256 else 2
            _multiply_pair(l0c, a_hi, b_hi, aa1, bb1, False, unit_flag)
        if phase == 0:
            am0.unlock(pipe=tla.pipes.MTE1)
            bm0.unlock(pipe=tla.pipes.MTE1)
        else:
            am1.unlock(pipe=tla.pipes.MTE1)
            bm1.unlock(pipe=tla.pipes.MTE1)
    return l0c


@tla.jit
def _finish_dt_kv(
    projections: tla.Tensor, gamma_kv: tla.Tensor, sin: tla.Tensor, cos: tla.Tensor, indices: tla.Tensor,
    cache: tla.Tensor, worker, loading, writing, arena=None, workers: tla.Constexpr[int] = 32,
):
    arena_bytes = tla.recast_ptr(arena, dtype=tla.UInt8)
    src_ptr = tla.recast_ptr(arena_bytes, dtype=tla.BFloat16)
    gamma_ptr = tla.recast_ptr(arena_bytes + 2560, dtype=tla.BFloat16)
    cb_ptr = tla.recast_ptr(arena_bytes + 7680, dtype=tla.Float8E4M3FN)
    scale_words_ptr = tla.recast_ptr(arena_bytes + 8960, dtype=tla.Int32)
    sin_local = tla.recast_ptr(arena_bytes + 9280, dtype=tla.Float32)
    cos_local = tla.recast_ptr(arena_bytes + 9536, dtype=tla.Float32)
    sine = _ub_row(sin_local, 64)
    cosine = _ub_row(cos_local, 64)
    _use_instruction_saturation()
    capacity = tla.Int64(cache.origin_shape[0])
    for task in tla.range(worker, 2 * indices.origin_shape[0], 2 * workers):
        row = task // 2
        slot = indices[row]
        nonnegative = slot >= tla.Int64(0)
        below_capacity = slot < capacity
        if nonnegative and below_capacity:
            source = _ub_row(src_ptr, 512)
            weights = _ub_row(gamma_ptr, 512)
            cache_row = _ub_row(cb_ptr, KV_CACHE_ROW_BYTES)
            scratch = _ub_row(scale_words_ptr, 8)
            scales = _ub_row(tla.recast_ptr(cb_ptr + 512, dtype=tla.UInt16), 8)
            loading.lock(pipe=tla.pipes.MTE2)
            tla.copy(source, _dense_gm_row(projections, row, 1280, 512))
            tla.copy(weights, _ub_row(gamma_kv.ptr, 512))
            tla.copy(sine, _dense_gm_row(sin, row, 0, 64))
            tla.copy(cosine, _dense_gm_row(cos, row, 0, 64))
            loading.unlock(pipe=tla.pipes.MTE2)
            loading.lock(pipe=tla.pipes.VECTOR)
            writing.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode='simd'):
                inv_rms = _rms_scale(source, 8)
                for chunk in tla.range(8):
                    offset = chunk * 64
                    values = _as_bf16(_normalized(source, weights, inv_rms, offset)).to(tla.Float32, tla.params.CastParams())
                    if chunk == 7:
                        values = _as_bf16(_rope(values, sine.load(), cosine.load())).to(tla.Float32, tla.params.CastParams())
                    lo, hi = _quantize_chunk(values, _row_window(cache_row, 0, offset, 64))
                    word = tla.bitwise_or(lo, tla.shift_left(hi, 8))
                    _put_word(scratch, chunk, word)
                _pack_mx_words(scratch, scales)
            writing.unlock(pipe=tla.pipes.VECTOR)
            loading.unlock(pipe=tla.pipes.VECTOR)
            writing.lock(pipe=tla.pipes.MTE3)
            out = _ub_row(cache.ptr + slot * tla.Int64(KV_CACHE_ROW_BYTES), KV_CACHE_ROW_BYTES)
            tla.copy(out, cache_row)
            writing.unlock(pipe=tla.pipes.MTE3)


@tla.extern(source=r"""
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void attn_qr_inverse_pair(uint64_t row_address, uint64_t partial_address, int32_t second) {
    auto row0 = reinterpret_cast<__ubuf__ bfloat16_t *>(row_address);
    auto row1 = row0 + 1280;
    auto partial0 = reinterpret_cast<__ubuf__ float *>(partial_address);
    auto partial1 = partial0 + 64;
    constexpr auto even = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    const vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float squares0, squares1;
    if (second) {
        asc_loadalign(squares0, partial0);
        asc_loadalign(squares1, partial1);
    } else {
        squares0 = asc_duplicate_scalar(0.0f, all);
        squares1 = asc_duplicate_scalar(0.0f, all);
    }
    const int32_t start = second ? 640 : 0;
    for (int32_t col = start; col < start + 640; col += 64) {
        const vector_float x0 = asc_bfloat162float(asc_loadalign_unpack(row0 + col), all, even);
        const vector_float x1 = asc_bfloat162float(asc_loadalign_unpack(row1 + col), all, even);
        squares0 = asc_add(squares0, asc_mul(x0, x0, all), all);
        squares1 = asc_add(squares1, asc_mul(x1, x1, all), all);
    }
    if (second) {
        const vector_float scale = asc_duplicate_scalar(1.0f / 1280.0f, all);
        const vector_float eps = asc_duplicate_scalar(1.0e-6f, all);
        const vector_float one = asc_duplicate_scalar(1.0f, all);
        const vector_float sum0 = asc_duplicate(asc_reduce_sum(squares0, all), all);
        const vector_float sum1 = asc_duplicate(asc_reduce_sum(squares1, all), all);
        squares0 = asc_div(one, asc_sqrt(asc_add(asc_mul(sum0, scale, all), eps, all), all), all);
        squares1 = asc_div(one, asc_sqrt(asc_add(asc_mul(sum1, scale, all), eps, all), all), all);
    }
    asc_storealign(partial0, squares0, all);
    asc_storealign(partial1, squares1, all);
}
""")
def attn_qr_inverse_pair(
    row: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    partial: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    second: tla.Int32,
) -> None: ...


@tla.jit
def _finish_qr_split(
    projections, qr, qr8, sqr, worker, loading, writing, arena, prefix_flags, suffix_flags, gamma_ptr,
    gamma_gate, projection_tail=None, rows: tla.Constexpr[int] = 4, live=None,
):
    """Finish the QR rows assigned to each AIV. Publish the first 640 channels before completing the suffix."""
    bytes_ptr = tla.recast_ptr(arena, dtype=tla.UInt8)
    src_ptr = tla.recast_ptr(bytes_ptr, dtype=tla.BFloat16)
    qr_ptr = tla.recast_ptr(bytes_ptr + 12800, dtype=tla.BFloat16)
    payload_ptr = tla.recast_ptr(bytes_ptr + 23040, dtype=tla.Float8E4M3FN)
    scratch_ptr = tla.recast_ptr(bytes_ptr + 28160, dtype=tla.Int32)
    scale_ptr = tla.recast_ptr(bytes_ptr + 28416, dtype=tla.UInt16)
    scale_tail_ptr = tla.recast_ptr(bytes_ptr + 28928, dtype=tla.UInt16)
    first_row = worker * rows
    if tla.const_expr(live is not None):
        # Each AIV owns and initializes only its own missing projection rows.
        if first_row + rows > live:
            # The preceding group's RoPE store may still read its UB tile.
            zeros = tla.allocate(896, tla.UInt32, tla.AddressSpace.ub, 32)
            loading.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                value = tla.full(0, tla.UInt32)
                for part in tla.range_constexpr(14):
                    _ub_row(zeros + part * 64, 64).store(value)
            loading.unlock(pipe=tla.pipes.VECTOR)
            loading.lock(pipe=tla.pipes.MTE3)
            zero_row = _ub_row(tla.recast_ptr(zeros, dtype=tla.BFloat16), 1792)
            for row in tla.range(max(live, first_row), first_row + rows):
                tla.copy(_dense_gm_row(projections, row, 0, 1792), zero_row)
            loading.unlock(pipe=tla.pipes.MTE3)
    coord = tla.make_coord(first_row, 0)
    shape = tla.make_shape(rows, 1280)
    layout = tla.make_layout(shape, tla.make_stride(1280, 1))
    gamma = _ub_row(gamma_ptr, 1280)
    stripe = tla.make_shape(20, rows * 32)
    dense = tla.make_layout(stripe, tla.make_stride(rows * 32, 1))
    nz = tla.make_layout(stripe, tla.make_stride(4096, 1))
    offset = first_row // 128 * 128 * 1280 + first_row % 128 * 32
    _use_instruction_saturation()
    tail_loading = tla.mutex('qr_projection_tail', id=12)
    partial = tla.recast_ptr(bytes_ptr + 29184, dtype=tla.Float32)
    band_shape = tla.make_shape(rows, 640)
    band_layout = tla.make_layout(band_shape, tla.make_stride(1280, 1))
    loading.lock(pipe=tla.pipes.MTE2)
    tla.copy(tla.make_tensor(src_ptr, band_layout), tla.get_tile(projections, coord, band_shape))
    loading.unlock(pipe=tla.pipes.MTE2)
    if tla.const_expr(projection_tail is not None):
        tla.cross_core_wait_flag(projection_tail, tla.pipes.MTE2)
    tail_loading.lock(pipe=tla.pipes.MTE2)
    tla.copy(
        tla.make_tensor(src_ptr + 640, band_layout),
        tla.get_tile(projections, tla.make_coord(first_row, 640), band_shape),
    )
    tail_loading.unlock(pipe=tla.pipes.MTE2)
    loading.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode='simd'):
        if tla.const_expr(rows == 2):
            attn_qr_inverse_pair(src_ptr, partial, tla.Int32(0))
        else:
            for pair in tla.range(2):
                attn_qr_inverse_pair(src_ptr + pair * 2 * 1280, partial + pair * 128, tla.Int32(0))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    tail_loading.lock(pipe=tla.pipes.VECTOR)
    gamma_gate.lock(pipe=tla.pipes.VECTOR)
    for piece in tla.range_constexpr(2):
        start = piece * 640
        scales = scale_ptr if piece == 0 else scale_tail_ptr
        flags = prefix_flags if piece == 0 else suffix_flags
        writing[piece].lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode='simd'):
            if tla.const_expr(piece == 0):
                if tla.const_expr(rows == 2):
                    attn_qr_inverse_pair(src_ptr, partial, tla.Int32(1))
                else:
                    for pair in tla.range(2):
                        attn_qr_inverse_pair(src_ptr + pair * 2 * 1280, partial + pair * 128, tla.Int32(1))
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            for row in tla.range(rows):
                source = _ub_row(src_ptr + row * 1280, 1280)
                normalized = _ub_row(qr_ptr + row * 1280, 1280)
                scratch = _ub_row(scratch_ptr, 10)
                inverse = _ub_row(partial + row * 64, 1)
                inv_rms = tla.gather(inverse.load(), tla.full(0, tla.Int32))
                for chunk in tla.range(10):
                    col = start + chunk * 64
                    value = _as_bf16(_normalized(source, gamma, inv_rms, col))
                    _row_window(normalized, 0, col, 64).store(
                        value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32),
                    )
                    packed = payload_ptr + col * rows + row * 32
                    word = _quantize_mx_group_pair(
                        value.to(tla.Float32, tla.params.CastParams()), _ub_row(packed, 32),
                        _ub_row(packed + rows * 32, 32), True,
                    )
                    _put_word(scratch, chunk, word)
                _pack_mx_words(scratch, _ub_row(scales + row * 32, 10))
            if tla.const_expr(piece == 0):
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        writing[piece].unlock(pipe=tla.pipes.VECTOR)
        writing[piece].lock(pipe=tla.pipes.MTE3)
        destination = tla.make_tensor(qr8.ptr + offset + start * 128, nz)
        source_band = tla.make_tensor(payload_ptr + start * rows, dense)
        tla.copy(destination, source_band)
        for row in tla.range_constexpr(rows):
            tla.copy(_dense_gm_row(sqr, first_row + row, piece * 10, 10), _ub_row(scales + row * 32, 10))
        if tla.const_expr(flags is not None):
            _publish_vector_panel(flags[1])
        if tla.const_expr(piece == 1):
            tla.copy(tla.get_tile(qr, coord, shape), tla.make_tensor(qr_ptr, layout))
        writing[piece].unlock(pipe=tla.pipes.MTE3)
    gamma_gate.unlock(pipe=tla.pipes.VECTOR)
    tail_loading.unlock(pipe=tla.pipes.VECTOR)
    loading.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _finish_ready_qr(
    projections, qr, qr8, sqr, worker, workers: tla.Constexpr[int], loading, writing,
    arena, gamma, gamma_gate, rows: tla.Constexpr[int] = 4, live=None,
):
    aligned = projections.origin_shape[0]
    if tla.const_expr(live is not None):
        aligned = (live + 15) // 16 * 16
    for task in tla.range(worker, aligned // rows, workers):
        _finish_qr_split(projections, qr, qr8, sqr, task, loading, writing, arena,
                         None, None, gamma, gamma_gate, rows=rows, live=live)


@tla.jit
def _write_dt_q_tile(dst, tile, nt, half_accum, exchange, free=None, aiv: tla.Constexpr[int]=-1):
    if nt % 4 != 3:
        tla.copy(dst, tile, tla.params.CopyL0C2DstParams(unit_flag=0),
                 cache_policy=tla.params.CachePolicy.DISABLE)
    elif tla.const_expr(aiv < 0):
        tla.cross_core_wait_flag(exchange, tla.pipes.FIX)
        ub_view = tla.make_tensor_like(half_accum, tile, tla.arch.RowMajor)
        tla.copy(
            ub_view, tile,
            tla.params.CopyL0C2DstParams(unit_flag=0, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.cross_core_set_flag(exchange, tla.pipes.FIX)
    else:
        _write_q_bf16_to_vector(tile, half_accum, exchange, free, 0, aiv)


@tla.jit
def _prefetch_qr_pair(a0, a1, gm_a0, gm_a1, start: tla.Constexpr[int], width: tla.Constexpr[int]):
    layout = tla.make_layout_with_tag((128, width), tla.Float8E4M3FN, tla.arch.zN)
    offset = 128 * start
    tla.copy(tla.make_tensor(a0.ptr + offset, layout), tla.make_tensor(gm_a0.ptr + offset, layout))
    tla.copy(tla.make_tensor(a1.ptr + offset, layout), tla.make_tensor(gm_a1.ptr + offset, layout))


@tla.jit
def _qb_ring_dt(
    weight, scale, nt, cols, blocks, resident, accumulators, l0, l1, gates, qr_suffix=None, scale_tail=None,
    second_ready=None, rows1=128, first_nt=None, next_nt=None, wait_a: tla.Constexpr[bool | None] = None,
):
    """Each B panel serves both 128-row outputs. The leading K=256 can enter L0 while the rest arrives."""
    a0, a1, sa0, sa1 = resident
    c0, c1 = accumulators
    a0_ptr, a1_ptr, b0_ptr = l0
    b_ptr, sb_ptr = l1
    a0_gates, a1_gates, b_gates, ring_gates = gates
    la = tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN)
    la1 = tla.make_layout_with_tag((rows1, 128), tla.Float8E4M3FN, tla.arch.zN)
    lb = tla.make_layout_with_tag((256, 128), tla.Float8E4M3FN, tla.arch.nZ)
    lb0 = tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ)
    ls = tla.make_layout_with_tag((8, 128), tla.Float8E8M0, tla.arch.nNMxScale)
    first = tla.arch.block_idx() if first_nt is None else first_nt
    following = nt + blocks if next_nt is None else next_nt
    for kt in tla.range_constexpr(10):
        if tla.const_expr(kt * 128 == 256):
            if tla.const_expr(wait_a is not None):
                if tla.const_expr(wait_a):
                    second_ready.lock(pipe=tla.pipes.MTE1)
                    second_ready.unlock(pipe=tla.pipes.MTE1)
            elif nt == first:
                second_ready.lock(pipe=tla.pipes.MTE1)
                second_ready.unlock(pipe=tla.pipes.MTE1)
        if tla.const_expr(kt * 128 == 640):
            if tla.const_expr(wait_a is not None):
                if tla.const_expr(wait_a):
                    qr_suffix.lock(pipe=tla.pipes.MTE1)
                    qr_suffix.unlock(pipe=tla.pipes.MTE1)
            elif nt == first:
                qr_suffix.lock(pipe=tla.pipes.MTE1)
                qr_suffix.unlock(pipe=tla.pipes.MTE1)
        slot, part = (kt // 2, kt % 2)
        panel = tla.make_tensor(b_ptr + slot * 256 * 128, lb)
        panel_scale = tla.make_tensor(sb_ptr + slot * 8 * 128, ls)
        a0_l0 = tla.make_tensor(a0_ptr + part * 128 * 128, la)
        a1_l0 = tla.make_tensor(a1_ptr + part * 128 * 128, la1)
        b_l0 = tla.make_tensor(b0_ptr + part * 128 * 128, lb0)
        ag0, ag1, bg, slot_gate = (a0_gates[part], a1_gates[part], b_gates[part], ring_gates[slot])
        if tla.const_expr(kt * 128 >= 640):
            load_scale0, load_scale1 = scale_tail
            scale_kt = kt - 5
        else:
            load_scale0, load_scale1 = (sa0, sa1)
            scale_kt = kt
        slot_gate.lock(pipe=tla.pipes.MTE1)
        _load_dt_l0(
            a0_l0, b_l0, a0, panel, load_scale0, panel_scale, ag0, bg, 128, 128, 128, kt, kt % 2, scale_kt,
        )
        slot_gate.unlock(pipe=tla.pipes.MTE1)
        if tla.const_expr(part == 1):
            if 0 <= following and following < cols:
                _prefetch_packed_qb(
                    weight, scale, panel, panel_scale, lb, slot_gate, following, slot, 128, 256,
                )
        ag1.lock(pipe=tla.pipes.MTE1)
        tla.copy(
            a1_l0, tla.tile_view(a1, tla.make_shape(rows1, 128), tla.make_coord(0, kt)),
            scale=tla.tile_view(load_scale1, tla.make_shape(rows1, 4), tla.make_coord(0, scale_kt)),
        )
        ag1.unlock(pipe=tla.pipes.MTE1)
        bg.lock(pipe=tla.pipes.CUBE)
        ag0.lock(pipe=tla.pipes.CUBE)
        tla.mmad_mx(c0, a0_l0, b_l0, init_c=kt == 0, unit_flag=0)
        ag0.unlock(pipe=tla.pipes.CUBE)
        ag1.lock(pipe=tla.pipes.CUBE)
        tla.mmad_mx(c1, a1_l0, b_l0, init_c=kt == 0, unit_flag=0)
        ag1.unlock(pipe=tla.pipes.CUBE)
        bg.unlock(pipe=tla.pipes.CUBE)


@tla.jit
def _qb_n128_tile(
    weight, scale, q, nt, cols, blocks, resident, accum, l0, l1, gates, rope_buffer, exchange, free,
    accumulator_gate, qr_suffix=None, scale_tail=None, second_ready=None, live=None,
    first_nt=None, next_nt=None,
):
    dst0 = tla.tile_view(q, tla.make_shape(128, 128), tla.make_coord(0, nt))
    if tla.const_expr(live is not None):
        r1 = (live - 128 + 15) // 16 * 16
        rows1 = 32 if r1 < 32 else r1
        if r1 < 32:
            # Pad the tiny <=16-row L0C tile to 32 rows for Cube, then FIX-slice r1 rows into GM.
            dst1 = tla.tile_view(q, tla.make_shape(r1, 128), tla.make_coord(128 // r1, nt))
            c0 = tla.make_tensor_like(accum, dst0)
            c1 = tla.make_tensor(
                accum + 16384, tla.make_layout_with_tag((rows1, 128), tla.Float32, tla.arch.L0Clayout),
            )
            accumulator_gate.lock(pipe=tla.pipes.CUBE)
            _qb_ring_dt(
                weight, scale, nt, cols, blocks, resident, (c0, c1), l0, l1, gates, qr_suffix, scale_tail,
                second_ready, rows1, first_nt, next_nt,
            )
            accumulator_gate.unlock(pipe=tla.pipes.CUBE)
            accumulator_gate.lock(pipe=tla.pipes.FIX)
            _write_dt_q_tile(dst0, c0, nt, rope_buffer, exchange, free, 0)
            if nt % 4 != 3:
                tla.copy(
                    dst1, tla.tile_view(c1, tla.make_shape(r1, 128), tla.make_coord(0, 0)),
                    tla.params.CopyL0C2DstParams(unit_flag=0), cache_policy=tla.params.CachePolicy.DISABLE,
                )
            else:
                _write_q_bf16_to_vector(c1, rope_buffer, exchange, free, 0, 1)
            accumulator_gate.unlock(pipe=tla.pipes.FIX)
        else:
            dst1 = tla.get_tile(q, tla.make_coord(128, nt * 128), tla.make_shape(r1, 128))
            c0 = tla.make_tensor_like(accum, dst0)
            c1 = tla.make_tensor_like(accum + 16384, dst1)
            accumulator_gate.lock(pipe=tla.pipes.CUBE)
            _qb_ring_dt(
                weight, scale, nt, cols, blocks, resident, (c0, c1), l0, l1, gates, qr_suffix, scale_tail,
                second_ready, r1, first_nt, next_nt,
            )
            accumulator_gate.unlock(pipe=tla.pipes.CUBE)
            accumulator_gate.lock(pipe=tla.pipes.FIX)
            _write_dt_q_tile(dst0, c0, nt, rope_buffer, exchange, free, 0)
            _write_dt_q_tile(dst1, c1, nt, rope_buffer, exchange, free, 1)
            accumulator_gate.unlock(pipe=tla.pipes.FIX)
    else:
        dst1 = tla.tile_view(q, tla.make_shape(128, 128), tla.make_coord(1, nt))
        c0 = tla.make_tensor_like(accum, dst0)
        c1 = tla.make_tensor_like(accum + 16384, dst1)
        accumulator_gate.lock(pipe=tla.pipes.CUBE)
        _qb_ring_dt(
            weight, scale, nt, cols, blocks, resident, (c0, c1), l0, l1, gates, qr_suffix, scale_tail,
            second_ready, 128, first_nt, next_nt,
        )
        accumulator_gate.unlock(pipe=tla.pipes.CUBE)
        accumulator_gate.lock(pipe=tla.pipes.FIX)
        _write_dt_q_tile(dst0, c0, nt, rope_buffer, exchange, free, 0)
        _write_dt_q_tile(dst1, c1, nt, rope_buffer, exchange, free, 1)
        accumulator_gate.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _project_dt_first_matrix(
    x, weight, sx, scale, projections, accum, workspace, gates, acc_mutex, projection_head,
    single_tile: tla.Constexpr[bool] = False,
    panel_n: tla.Constexpr[int] = 112, panel_k: tla.Constexpr[int] = 1024,
):
    block = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    n_tiles = 1792 // panel_n
    tasks = (projections.origin_shape[0] + 128 - 1) // 128 * n_tiles
    if tla.const_expr(single_tile and projection_head is not None):
        if block >= tasks:
            tla.cross_core_set_flag(projection_head, tla.pipes.FIX)
    for task in tla.range(block, tasks, blocks):
        mt, nt = (task // n_tiles, task % n_tiles)
        projected = tla.tile_view(projections, tla.make_shape(128, panel_n), tla.make_coord(mt, nt))
        acc_mutex.lock(pipe=tla.pipes.CUBE)
        first = _dt_projection_matmul(
            x, weight, sx, scale, projected, mt, nt, accum, workspace, gates,
            panel_n=panel_n, panel_k=panel_k,
        )
        acc_mutex.unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(projection_head is not None):
            if nt >= 6:
                tla.cross_core_set_flag(projection_head, tla.pipes.FIX)
        acc_mutex.lock(pipe=tla.pipes.FIX)
        tla.copy(projected, first, tla.params.CopyL0C2DstParams(unit_flag=3))
        if tla.const_expr(projection_head is not None):
            if nt < 6:
                tla.cross_core_set_flag(projection_head, tla.pipes.FIX)
        acc_mutex.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _prefetch_qr_tile(a0, gm_a0, start: tla.Constexpr[int], width: tla.Constexpr[int]):
    layout = tla.make_layout_with_tag((128, width), tla.Float8E4M3FN, tla.arch.zN)
    offset = 128 * start
    tla.copy(tla.make_tensor(a0.ptr + offset, layout), tla.make_tensor(gm_a0.ptr + offset, layout))


@tla.jit
def _prefetch_qr_live(dst, src, start: tla.Constexpr[int], width: tla.Constexpr[int], rows):
    layout = tla.make_layout_with_tag((128, width), tla.Float8E4M3FN, tla.arch.zN)
    offset = 128 * start
    dst_band = tla.make_tensor(dst.ptr + offset, layout)
    src_band = tla.make_tensor(src.ptr + offset, layout)
    shape = tla.make_shape(rows, width)
    origin = tla.make_coord(0, 0)
    tla.copy(tla.get_tile(dst_band, origin, shape), tla.get_tile(src_band, origin, shape))


@tla.jit
def _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, start: tla.Constexpr[int], width: tla.Constexpr[int],
                       tail: tla.Constexpr[bool], single: tla.Constexpr[bool]):
    if tla.const_expr(single):
        _prefetch_qr_live(a0, gm_a0, start, width, (live + 15) // 16 * 16)
    elif tla.const_expr(tail):
        _prefetch_qr_tile(a0, gm_a0, start, width)
        _prefetch_qr_live(a1, gm_a1, start, width, (live - 128 + 15) // 16 * 16)
    else:
        _prefetch_qr_pair(a0, a1, gm_a0, gm_a1, start, width)


@tla.jit
def _qb_ring_dt_single(
    weight, scale, nt, cols, blocks, resident, accumulators, l0, l1, gates, qr_suffix=None, scale_tail=None,
    second_ready=None, rows=128, bn: tla.Constexpr[int] = 128, first_nt=None, next_nt=None,
):
    """The leading K=256 can enter L0 while the rest arrives."""
    a0, sa0 = resident
    c0 = accumulators
    a0_ptr, b0_ptr = l0
    b_ptr, sb_ptr = l1
    a0_gates, b_gates, ring_gates = gates
    la = tla.make_layout_with_tag((rows, 128), tla.Float8E4M3FN, tla.arch.zN)
    lb = tla.make_layout_with_tag((256, bn), tla.Float8E4M3FN, tla.arch.nZ)
    lb0 = tla.make_layout_with_tag((128, bn), tla.Float8E4M3FN, tla.arch.nZ)
    ls = tla.make_layout_with_tag((8, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    first = tla.arch.block_idx() if first_nt is None else first_nt
    following = nt + blocks if next_nt is None else next_nt
    for kt in tla.range_constexpr(10):
        if tla.const_expr(kt * 128 == 256):
            if nt == first:
                second_ready.lock(pipe=tla.pipes.MTE1)
                second_ready.unlock(pipe=tla.pipes.MTE1)
        if tla.const_expr(kt * 128 == 640):
            if nt == first:
                qr_suffix.lock(pipe=tla.pipes.MTE1)
                qr_suffix.unlock(pipe=tla.pipes.MTE1)
        panel_index = kt // 2
        slot, part = (panel_index % 5, kt % 2)
        panel = tla.make_tensor(b_ptr + slot * 256 * bn, lb)
        panel_scale = tla.make_tensor(sb_ptr + slot * 8 * bn, ls)
        a0_l0 = tla.make_tensor(a0_ptr + part * 128 * 128, la)
        b_l0 = tla.make_tensor(b0_ptr + part * 128 * bn, lb0)
        ag0, bg, slot_gate = a0_gates[part], b_gates[part], ring_gates[slot]
        if tla.const_expr(kt * 128 >= 640):
            load_scale0 = scale_tail
            scale_kt = kt - 5
        else:
            load_scale0 = sa0
            scale_kt = kt
        slot_gate.lock(pipe=tla.pipes.MTE1)
        _load_dt_l0(
            a0_l0, b_l0, a0, panel, load_scale0, panel_scale, ag0, bg, rows, bn, 128, kt, kt % 2, scale_kt,
        )
        slot_gate.unlock(pipe=tla.pipes.MTE1)
        if tla.const_expr(kt % 2 == 1):
            if 0 <= following and following < cols:
                _prefetch_packed_qb(
                    weight, scale, panel, panel_scale, lb, slot_gate, following, panel_index, bn, 256,
                )
        bg.lock(pipe=tla.pipes.CUBE)
        ag0.lock(pipe=tla.pipes.CUBE)
        tla.mmad_mx(c0, a0_l0, b_l0, init_c=kt == 0, unit_flag=0)
        ag0.unlock(pipe=tla.pipes.CUBE)
        bg.unlock(pipe=tla.pipes.CUBE)


@tla.jit
def _qb_single_m_tile(
    weight, scale, q, nt, cols, blocks, resident, accum, l0, l1, gates, rope_buffer, exchange, free,
    accumulator_gate, qr_suffix=None, scale_tail=None, second_ready=None, live=None, bn: tla.Constexpr[int] = 128,
    first_nt=None, next_nt=None, m_pad: tla.Constexpr[int] = 0,
):
    rows = 128
    if tla.const_expr(m_pad > 0):
        rows = m_pad
        dst0 = tla.tile_view(q, tla.make_shape(m_pad, bn), tla.make_coord(0, nt))
    elif tla.const_expr(live is not None):
        rows = (live + 15) // 16 * 16
        dst0 = tla.get_tile(q, tla.make_coord(0, nt * bn), tla.make_shape(rows, bn))
    else:
        dst0 = tla.tile_view(q, tla.make_shape(128, bn), tla.make_coord(0, nt))
    c0 = tla.make_tensor_like(accum, dst0)
    accumulator_gate.lock(pipe=tla.pipes.CUBE)
    _qb_ring_dt_single(
        weight, scale, nt, cols, blocks, resident, c0, l0, l1, gates, qr_suffix, scale_tail,
        second_ready, rows, bn, first_nt, next_nt,
    )
    accumulator_gate.unlock(pipe=tla.pipes.CUBE)
    accumulator_gate.lock(pipe=tla.pipes.FIX)
    if nt % (512 // bn) != 512 // bn - 1:
        tla.copy(dst0, c0, tla.params.CopyL0C2DstParams(unit_flag=0),
                 cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        _write_q_bf16_to_vector(c0, rope_buffer, exchange, free, 0, 0)
    accumulator_gate.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _project_dt_first_single_64(
    x, weight, sx, scale, projections, accum, workspace, gates, acc_mutex,
    m_rows: tla.Constexpr[int], first_prefix_global=None,
):
    block = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    n_tiles = 28
    if tla.const_expr(first_prefix_global is not None):
        if block >= n_tiles:
            tla.cross_core_set_flag(first_prefix_global, tla.pipes.FIX)
    for nt in tla.range(block, n_tiles, blocks):
        projected = tla.tile_view(projections, tla.make_shape(m_rows, 64), tla.make_coord(0, nt))
        acc_mutex.lock(pipe=tla.pipes.CUBE)
        first = _dt_projection_matmul(
            x, weight, sx, scale, projected, 0, nt, accum, workspace, gates,
            panel_n=64, panel_k=1024,
        )
        acc_mutex.unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(first_prefix_global is not None):
            if nt >= 20:
                tla.cross_core_set_flag(first_prefix_global, tla.pipes.FIX)
        acc_mutex.lock(pipe=tla.pipes.FIX)
        tla.copy(projected, first, tla.params.CopyL0C2DstParams(unit_flag=3))
        if tla.const_expr(first_prefix_global is not None):
            if nt < 20:
                tla.cross_core_set_flag(first_prefix_global, tla.pipes.FIX)
        acc_mutex.unlock(pipe=tla.pipes.FIX)


@tla.kernel(core_ratio=tla.arch.C1V2)
def _attn_prologue_dt_single(
    x: tla.Tensor, first_weight: tla.Tensor, sx: tla.Tensor, first_scale: tla.Tensor, qr8: tla.Tensor,
    weight: tla.Tensor, sqr: tla.Tensor, sw: tla.Tensor, sin: tla.Tensor, cos: tla.Tensor, q: tla.Tensor,
    projections: tla.Tensor, gamma_qr: tla.Tensor, gamma_kv: tla.Tensor, indices: tla.Tensor,
    qr: tla.Tensor, sqr_output: tla.Tensor, cache: tla.Tensor,
    cube_blocks: tla.Constexpr[int], m_pad: tla.Constexpr[int],
):
    """Read one <=128-row ND MXFP8 tile on the DT block grid with 64-col first panels."""
    fp8, e8m0 = (tla.Float8E4M3FN, tla.Float8E8M0)
    a_ptr = tla.allocate(491520, fp8, tla.AddressSpace.l1, 512)
    sa_ptr = tla.allocate(15360, e8m0, tla.AddressSpace.l1, 512)
    b_ptr = a_ptr + 163840
    sb_ptr = sa_ptr + 5120
    a0_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    a1_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    b_l0_ptr = tla.allocate(65536, fp8, tla.AddressSpace.l0b, 1024)
    accum = tla.allocate(65536, tla.Float32, tla.AddressSpace.l0c, 1024)
    rope_bf16 = tla.allocate(32768, tla.BFloat16, tla.AddressSpace.ub, 32)
    sin_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    cos_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    gates = _projection_gates()
    held_a, weight0, first_a1, weight1, a0_gate0, b_gate0, a0_gate1, b_gate1 = gates
    a0_slots = (a0_gate0, a0_gate1)
    b_slots = (b_gate0, b_gate1)
    acc_mutex = tla.mutex('paired_c', id=8)
    qb_c_gates = (acc_mutex, tla.mutex('second_qb_accumulators', id=13))
    qr_suffix = tla.mutex('qb_qr_suffix', id=14)
    table_mutex = tla.mutex('rope_table', id=2)
    output_mutex = tla.mutex('rope_output', id=3)
    exchange = tla.cross_flag('q_rope_exchange', mode=4)
    exchange_next = tla.cross_flag('paired_rope_exchange', mode=4)
    block = tla.arch.block_idx()
    qb_gates = (weight0, weight1, first_a1, tla.mutex('qb_panel_3', id=11), tla.mutex('qb_panel_4', id=12))
    qr_prefix_global = tla.cross_flag('qr_prefix_global', mode=0)
    qr_prefix_local = tla.cross_flag('qr_prefix_local', mode=2)
    qr_tail_global = tla.cross_flag('qr_tail_global', mode=0)
    qr_tail_local = tla.cross_flag('qr_tail_local', mode=2)
    projected_global = tla.cross_flag('projected_global_ready', mode=0)
    projected_local = tla.cross_flag('projected_local_ready', mode=2)
    first_prefix_global = tla.cross_flag('projected_head_collective', mode=0)
    first_prefix_local = tla.cross_flag('projected_head_ready', mode=2)
    tokens = x.origin_shape[0]
    qa_panel_n = 64
    qa_panel_k = 1024

    with tla.cube():
        first_workspace = (a_ptr, sa_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, b_l0_ptr + 32768)
        weight_layout = tla.make_layout_with_tag((qa_panel_k, qa_panel_n), fp8, tla.arch.nZ)
        scale_layout = tla.make_layout_with_tag((qa_panel_k // 32, qa_panel_n), e8m0, tla.arch.nNMxScale)
        w0 = tla.make_tensor(a_ptr + 262144, weight_layout)
        sw0 = tla.make_tensor(sa_ptr + 8192, scale_layout)
        if block < 28:
            _copy_weight(first_weight, first_scale, w0, sw0, weight0, block, 0, qa_panel_n, qa_panel_k, True)
        _project_dt_first_single_64(
            x, first_weight, sx, first_scale, projections, accum, first_workspace, gates, acc_mutex,
            m_pad, first_prefix_global if (cube_blocks == 32 and m_pad == 128) else None,
        )
        l1_reuse = tla.mutex('projection_to_qb_l1', id=15)
        l1_reuse.lock(pipe=tla.pipes.MTE1)
        l1_reuse.unlock(pipe=tla.pipes.MTE1)
        tla.cross_core_set_flag(projected_global, tla.pipes.FIX)
        tla.cross_core_wait_flag(projected_global, tla.pipes.FIX)
        tla.cross_core_set_flag(projected_local, tla.pipes.FIX)
        if tla.const_expr(cube_blocks == 32 and m_pad == 128):
            tla.cross_core_wait_flag(first_prefix_global, tla.pipes.MTE2)
            tla.cross_core_set_flag(first_prefix_local, tla.pipes.MTE2)
        l1_reuse.lock(pipe=tla.pipes.MTE2)
        qb_layout = tla.make_layout_with_tag((256, 256), fp8, tla.arch.nZ)
        qb_scale_layout = tla.make_layout_with_tag((8, 256), e8m0, tla.arch.nNMxScale)
        for stage in tla.range_constexpr(5):
            qb_panel = tla.make_tensor(b_ptr + stage * 256 * 256, qb_layout)
            qb_scale = tla.make_tensor(sb_ptr + stage * 8 * 256, qb_scale_layout)
            _prefetch_packed_qb(
                weight, sw, qb_panel, qb_scale, qb_layout, qb_gates[stage], block, stage, 256, 256,
            )
        _relay_vector_panel(qr_prefix_local, qr_prefix_global)
        _relay_vector_panel(qr_tail_local, qr_tail_global)
        tla.cross_core_wait_flag(qr_prefix_global, tla.pipes.MTE2)
        qa_layout = tla.make_layout_with_tag((128, 1280), fp8, tla.arch.zN)
        gm_a0 = tla.make_tensor(qr8.ptr, qa_layout)
        a0 = tla.make_tensor_like(a_ptr, gm_a0, tla.arch.zN)
        held_a.lock(pipe=tla.pipes.MTE2)
        half_scale = tla.make_shape(128, 20)
        qr_half_layout = tla.make_layout_with_tag((128, 20), e8m0, tla.arch.zZMxScale)
        sa0 = tla.make_tensor(sa_ptr, qr_half_layout)
        tail0 = tla.make_tensor(sa_ptr + 2560, qr_half_layout)
        tla.copy(sa0, tla.tile_view(sqr, half_scale, tla.make_coord(0, 0)))
        _prefetch_qr_live(a0, gm_a0, 0, 256, m_pad)
        held_a.unlock(pipe=tla.pipes.MTE2)
        _prefetch_qr_live(a0, gm_a0, 256, 384, m_pad)
        l1_reuse.unlock(pipe=tla.pipes.MTE2)
        tla.cross_core_wait_flag(qr_tail_global, tla.pipes.MTE2)
        qr_suffix.lock(pipe=tla.pipes.MTE2)
        tla.copy(tail0, tla.tile_view(sqr, half_scale, tla.make_coord(0, 1)))
        _prefetch_qr_live(a0, gm_a0, 640, 640, m_pad)
        qr_suffix.unlock(pipe=tla.pipes.MTE2)
        held_a.lock(pipe=tla.pipes.MTE1)
        for wave in tla.range((128 + 2 * cube_blocks - 1) // (2 * cube_blocks)):
            for bank in tla.range_constexpr(2):
                nt = block + (wave * 2 + bank) * cube_blocks
                if tla.const_expr(128 % cube_blocks == 0) or nt < 128:
                    _qb_single_m_tile(
                        weight, sw, q, nt, 128, cube_blocks, (a0, sa0), accum + bank * 128 * 256,
                        (a0_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr),
                        (a0_slots, b_slots, qb_gates), rope_bf16, exchange, exchange_next,
                        qb_c_gates[bank], qr_suffix, tail0, l1_reuse, bn=256, m_pad=m_pad,
                    )
        held_a.unlock(pipe=tla.pipes.MTE1)

    with tla.vector():
        _use_instruction_saturation()
        early_gamma = tla.recast_ptr(sin_ptr, dtype=tla.BFloat16)
        gamma_gate = tla.mutex('qr_split_gamma', id=10)
        gamma_gate.lock(pipe=tla.pipes.MTE2)
        tla.copy(_ub_row(early_gamma, 1280), _ub_row(gamma_qr.ptr, 1280))
        gamma_gate.unlock(pipe=tla.pipes.MTE2)
        sub = tla.arch.sub_block_idx()
        worker = block * 2 + sub
        loading = tla.mutex('norm_input', id=0)
        writing = tla.mutex('norm_output', id=1)
        qr_writes = (writing, tla.mutex('qr_tail_write', id=11))
        if tla.const_expr(cube_blocks == 32 and m_pad == 128):
            tla.cross_core_wait_flag(first_prefix_local, tla.pipes.MTE2)
            _finish_qr_split(
                projections, qr, qr8, sqr_output, worker, loading, qr_writes, rope_bf16,
                (qr_prefix_global, qr_prefix_local), (qr_tail_global, qr_tail_local), early_gamma, gamma_gate,
                projected_local, 2, live=tokens,
            )
        else:
            tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
            _finish_ready_qr(
                projections, qr, qr8, sqr_output, worker, 2 * cube_blocks, loading,
                qr_writes, rope_bf16, early_gamma, gamma_gate, rows=2, live=tokens,
            )
            _publish_vector_panel(qr_prefix_local)
            _publish_vector_panel(qr_tail_local)
        if block % 2 == 0:
            kv_worker = block // 2 * 2 + sub
            _finish_dt_kv(
                projections, gamma_kv, sin, cos, indices, cache, 2 * kv_worker + 1, loading, writing,
                rope_bf16, cube_blocks,
            )
        elif sub == 0:
            gamma_gate.lock(pipe=tla.pipes.MTE2)
            gamma_gate.unlock(pipe=tla.pipes.MTE2)
            _apply_dt_paired_rope(
                q, sin, cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next, table_mutex,
                output_mutex, block, cube_blocks, 128, m_pad, 256, 0, valid_tokens=tokens,
            )


@tla.kernel(core_ratio=tla.arch.C1V2)
def _attn_prologue_dt128(
    x: tla.Tensor, first_weight: tla.Tensor, sx: tla.Tensor, first_scale: tla.Tensor, qr8: tla.Tensor,
    weight: tla.Tensor, sqr: tla.Tensor, sw: tla.Tensor, sin: tla.Tensor, cos: tla.Tensor, q: tla.Tensor,
    projections: tla.Tensor, gamma_qr: tla.Tensor, gamma_kv: tla.Tensor, indices: tla.Tensor,
    qr: tla.Tensor, sqr_output: tla.Tensor, cache: tla.Tensor,
    cube_blocks: tla.Constexpr[int],
):
    """Read one full 128-row ND MXFP8 tile on the DT block grid."""
    fp8, e8m0 = (tla.Float8E4M3FN, tla.Float8E8M0)
    # Both projections reuse the same L1 arena. The initial layout stages X and QA/KV weights.
    a_ptr = tla.allocate(491520, fp8, tla.AddressSpace.l1, 512)
    sa_ptr = tla.allocate(15360, e8m0, tla.AddressSpace.l1, 512)
    b_ptr = a_ptr + 163840
    sb_ptr = sa_ptr + 5120
    a0_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    a1_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    b_l0_ptr = tla.allocate(65536, fp8, tla.AddressSpace.l0b, 1024)
    accum = tla.allocate(65536, tla.Float32, tla.AddressSpace.l0c, 1024)
    # Per-AIV arena shared by the QR/KV epilogue and BF16 RoPE tiles.
    rope_bf16 = tla.allocate(32768, tla.BFloat16, tla.AddressSpace.ub, 32)
    sin_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    cos_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    gates = _projection_gates()
    held_a, weight0, first_a1, weight1, a0_gate0, b_gate0, a0_gate1, b_gate1 = gates
    a0_slots = (a0_gate0, a0_gate1)
    b_slots = (b_gate0, b_gate1)
    acc_mutex = tla.mutex('paired_c', id=8)
    qb_c_gates = (acc_mutex, tla.mutex('second_qb_accumulators', id=13))
    qr_suffix = tla.mutex('qb_qr_suffix', id=14)
    table_mutex = tla.mutex('rope_table', id=2)
    output_mutex = tla.mutex('rope_output', id=3)
    exchange = tla.cross_flag('q_rope_exchange', mode=4)
    exchange_next = tla.cross_flag('paired_rope_exchange', mode=4)
    block = tla.arch.block_idx()
    qb_gates = (weight0, weight1, first_a1, tla.mutex('qb_panel_3', id=11), tla.mutex('qb_panel_4', id=12))
    qr_prefix_global = tla.cross_flag('qr_prefix_global', mode=0)
    qr_prefix_local = tla.cross_flag('qr_prefix_local', mode=2)
    qr_tail_global = tla.cross_flag('qr_tail_global', mode=0)
    qr_tail_local = tla.cross_flag('qr_tail_local', mode=2)
    projected_global = tla.cross_flag('projected_global_ready', mode=0)
    projected_local = tla.cross_flag('projected_local_ready', mode=2)
    first_prefix_global = tla.cross_flag('projected_head_collective', mode=0)
    first_prefix_local = tla.cross_flag('projected_head_ready', mode=2)
    with tla.cube():
        first_workspace = (a_ptr, sa_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, b_l0_ptr + 32768)
        weight_layout = tla.make_layout_with_tag((1024, 112), fp8, tla.arch.nZ)
        scale_layout = tla.make_layout_with_tag((32, 112), e8m0, tla.arch.nNMxScale)
        w0 = tla.make_tensor(a_ptr + 262144, weight_layout)
        sw0 = tla.make_tensor(sa_ptr + 8192, scale_layout)
        _copy_weight(first_weight, first_scale, w0, sw0, weight0, block % 16, 0, 112, 1024, True)
        _project_dt_first_matrix(
            x, first_weight, sx, first_scale, projections, accum, first_workspace, gates, acc_mutex,
            first_prefix_global if cube_blocks == 32 else None, True,
        )
        # AIC must finish reading projection inputs before MTE2 overwrites its L1.
        l1_reuse = tla.mutex('projection_to_qb_l1', id=15)
        l1_reuse.lock(pipe=tla.pipes.MTE1)
        l1_reuse.unlock(pipe=tla.pipes.MTE1)
        tla.cross_core_set_flag(projected_global, tla.pipes.FIX)
        tla.cross_core_wait_flag(projected_global, tla.pipes.FIX)
        tla.cross_core_set_flag(projected_local, tla.pipes.FIX)
        if tla.const_expr(cube_blocks == 32):
            tla.cross_core_wait_flag(first_prefix_global, tla.pipes.MTE2)
            tla.cross_core_set_flag(first_prefix_local, tla.pipes.MTE2)
        l1_reuse.lock(pipe=tla.pipes.MTE2)
        qb_layout = tla.make_layout_with_tag((256, 256), fp8, tla.arch.nZ)
        qb_scale_layout = tla.make_layout_with_tag((8, 256), e8m0, tla.arch.nNMxScale)
        for stage in tla.range_constexpr(5):
            qb_panel = tla.make_tensor(b_ptr + stage * 256 * 256, qb_layout)
            qb_scale = tla.make_tensor(sb_ptr + stage * 8 * 256, qb_scale_layout)
            _prefetch_packed_qb(
                weight, sw, qb_panel, qb_scale, qb_layout, qb_gates[stage], block, stage, 256, 256,
            )
        _relay_vector_panel(qr_prefix_local, qr_prefix_global)
        _relay_vector_panel(qr_tail_local, qr_tail_global)
        tla.cross_core_wait_flag(qr_prefix_global, tla.pipes.MTE2)
        qa_layout = tla.make_layout_with_tag((128, 1280), fp8, tla.arch.zN)
        gm_a0 = tla.make_tensor(qr8.ptr, qa_layout)
        a0 = tla.make_tensor_like(a_ptr, gm_a0, tla.arch.zN)
        held_a.lock(pipe=tla.pipes.MTE2)
        half_scale = tla.make_shape(128, 20)
        qr_half_layout = tla.make_layout_with_tag((128, 20), e8m0, tla.arch.zZMxScale)
        sa0 = tla.make_tensor(sa_ptr, qr_half_layout)
        tail0 = tla.make_tensor(sa_ptr + 2560, qr_half_layout)
        tla.copy(sa0, tla.tile_view(sqr, half_scale, tla.make_coord(0, 0)))
        # MTE1 can start QB with two K=128 slices while the rest of the prefix arrives.
        _prefetch_qr_tile(a0, gm_a0, 0, 256)
        held_a.unlock(pipe=tla.pipes.MTE2)
        _prefetch_qr_tile(a0, gm_a0, 256, 384)
        l1_reuse.unlock(pipe=tla.pipes.MTE2)
        tla.cross_core_wait_flag(qr_tail_global, tla.pipes.MTE2)
        qr_suffix.lock(pipe=tla.pipes.MTE2)
        tla.copy(tail0, tla.tile_view(sqr, half_scale, tla.make_coord(0, 1)))
        _prefetch_qr_tile(a0, gm_a0, 640, 640)
        qr_suffix.unlock(pipe=tla.pipes.MTE2)
        held_a.lock(pipe=tla.pipes.MTE1)
        for wave in tla.range((128 + 2 * cube_blocks - 1) // (2 * cube_blocks)):
            for bank in tla.range_constexpr(2):
                nt = block + (wave * 2 + bank) * cube_blocks
                if tla.const_expr(128 % cube_blocks == 0) or nt < 128:
                    _qb_single_m_tile(
                        weight, sw, q, nt, 128, cube_blocks, (a0, sa0), accum + bank * 128 * 256,
                        (a0_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr),
                        (a0_slots, b_slots, qb_gates), rope_bf16, exchange, exchange_next,
                        qb_c_gates[bank], qr_suffix, tail0, l1_reuse, bn=256,
                    )
        held_a.unlock(pipe=tla.pipes.MTE1)
    with tla.vector():
        _use_instruction_saturation()
        early_gamma = tla.recast_ptr(sin_ptr, dtype=tla.BFloat16)
        gamma_gate = tla.mutex('qr_split_gamma', id=10)
        gamma_gate.lock(pipe=tla.pipes.MTE2)
        tla.copy(_ub_row(early_gamma, 1280), _ub_row(gamma_qr.ptr, 1280))
        gamma_gate.unlock(pipe=tla.pipes.MTE2)
        sub = tla.arch.sub_block_idx()
        worker = block * 2 + sub
        loading = tla.mutex('norm_input', id=0)
        writing = tla.mutex('norm_output', id=1)
        qr_writes = (writing, tla.mutex('qr_tail_write', id=11))
        if tla.const_expr(cube_blocks == 32):
            tla.cross_core_wait_flag(first_prefix_local, tla.pipes.MTE2)
            _finish_qr_split(
                projections, qr, qr8, sqr_output, worker, loading, qr_writes, rope_bf16,
                (qr_prefix_global, qr_prefix_local), (qr_tail_global, qr_tail_local), early_gamma, gamma_gate,
                projected_local, 2,
            )
        else:
            tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
            _finish_ready_qr(projections, qr, qr8, sqr_output, worker, 2 * cube_blocks, loading,
                             qr_writes, rope_bf16, early_gamma, gamma_gate, rows=2)
            _publish_vector_panel(qr_prefix_local)
            _publish_vector_panel(qr_tail_local)
        if block % 2 == 0:
            kv_worker = block // 2 * 2 + sub
            _finish_dt_kv(
                projections, gamma_kv, sin, cos, indices, cache, 2 * kv_worker + 1, loading, writing,
                rope_bf16, cube_blocks,
            )
        elif sub == 0:
            # The RoPE sine buffer held QR gamma until Vector released it.
            gamma_gate.lock(pipe=tla.pipes.MTE2)
            gamma_gate.unlock(pipe=tla.pipes.MTE2)
            _apply_dt_paired_rope(
                q, sin, cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next, table_mutex,
                output_mutex, block, cube_blocks, 128, 128, 256, 0,
            )


@tla.jit
def _dt256_rows(tensor, group, width: tla.Constexpr[int], rows: tla.Constexpr[int] = 256):
    layout = tla.make_layout(tla.make_shape(rows, width), tla.make_stride(width, 1))
    return tla.make_tensor(tensor.ptr + group * (256 * width), layout)


@tla.jit
def _dt256_scale_rows(tensor, group, width: tla.Constexpr[int]):
    return tla.tile_view(tensor, tla.make_shape(256, width), tla.make_coord(group, 0))


@tla.jit
def _dt256_live_rows(tensor, group, live, width: tla.Constexpr[int]):
    layout = tla.make_layout(tla.make_shape(live, width), tla.make_stride(width, 1))
    return tla.make_tensor(tensor.ptr + group * (256 * width), layout)


@tla.jit
def _dt256_indices(tensor, group, live):
    layout = tla.make_layout(tla.make_shape(live), tla.make_stride(1))
    return tla.make_tensor(tensor.ptr + group * 256, layout)


@tla.kernel(core_ratio=tla.arch.C1V2)
def _attn_prologue_dt_grouped(
    x: tla.Tensor, first_weight: tla.Tensor, sx: tla.Tensor, first_scale: tla.Tensor, qr8: tla.Tensor,
    weight: tla.Tensor, sqr: tla.Tensor, sw: tla.Tensor, sin: tla.Tensor, cos: tla.Tensor, q: tla.Tensor,
    projections: tla.Tensor, gamma_qr: tla.Tensor, gamma_kv: tla.Tensor, indices: tla.Tensor,
    qr: tla.Tensor, sqr_output: tla.Tensor, cache: tla.Tensor,
    groups: tla.Constexpr[int], padded: tla.Constexpr[bool], single_tail: tla.Constexpr[bool],
    cube_blocks: tla.Constexpr[int],
):
    """Process 256-row groups directly from ND MXFP8 activations."""
    fp8, e8m0 = (tla.Float8E4M3FN, tla.Float8E8M0)
    # Both projections reuse the same L1 arena. The initial layout stages X and QA/KV weights.
    a_ptr = tla.allocate(491520, fp8, tla.AddressSpace.l1, 512)
    sa_ptr = tla.allocate(15360, e8m0, tla.AddressSpace.l1, 512)
    b_ptr = a_ptr + 327680
    sb_ptr = sa_ptr + 10240
    a0_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    a1_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    b_l0_ptr = tla.allocate(65536, fp8, tla.AddressSpace.l0b, 1024)
    accum = tla.allocate(65536, tla.Float32, tla.AddressSpace.l0c, 1024)
    # Per-AIV arena shared by the QR/KV epilogue and BF16 RoPE tiles.
    rope_bf16 = tla.allocate(16640, tla.BFloat16, tla.AddressSpace.ub, 32)
    sin_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    cos_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    gates = _projection_gates()
    held_a, weight0, first_a1, weight1, a0_gate0, b_gate0, a0_gate1, b_gate1 = gates
    a0_slots = (a0_gate0, a0_gate1)
    a1_slots = (tla.mutex('paired_a1_l0_0', id=9), tla.mutex('paired_a1_l0_1', id=10))
    b_slots = (b_gate0, b_gate1)
    acc_mutex = tla.mutex('paired_c', id=8)
    qb_c_gates = (acc_mutex, tla.mutex('second_qb_accumulators', id=13))
    qr_suffix = tla.mutex('qb_qr_suffix', id=14)
    table_mutex = tla.mutex('rope_table', id=2)
    output_mutex = tla.mutex('rope_output', id=3)
    exchange = tla.cross_flag('q_rope_exchange', mode=4)
    exchange_next = tla.cross_flag('paired_rope_exchange', mode=4)
    block = tla.arch.block_idx()
    qb_gates = (weight0, weight1, first_a1, tla.mutex('qb_panel_3', id=11), tla.mutex('qb_panel_4', id=12))
    qr_prefix_global = tla.cross_flag('qr_prefix_global', mode=0)
    qr_prefix_local = tla.cross_flag('qr_prefix_local', mode=2)
    qr_tail_global = tla.cross_flag('qr_tail_global', mode=0)
    qr_tail_local = tla.cross_flag('qr_tail_local', mode=2)
    group_done_global = tla.cross_flag('group_done_global', mode=0)
    group_done_local = tla.cross_flag('group_done_local', mode=2)
    projected_global = tla.cross_flag('projected_global_ready', mode=0)
    projected_local = tla.cross_flag('projected_local_ready', mode=2)
    first_prefix_global = tla.cross_flag('projected_head_collective', mode=0)
    first_prefix_local = tla.cross_flag('projected_head_ready', mode=2)
    l1_reuse = tla.mutex('projection_to_qb_l1', id=15)
    vector_group_reuse = tla.mutex('vector_group_reuse', id=13)
    qa_panel_n = 128 if cube_blocks == 28 else 112
    qa_panel_k = 512 if cube_blocks == 28 else 1024
    qa_left_bytes = 2 * 128 * qa_panel_k
    with tla.cube():
        for group in tla.range_constexpr(groups):
            tail = padded and group + 1 == groups
            single = tail and single_tail
            work_rows = 128 if single else 256
            live = 256
            if tla.const_expr(tail):
                live = x.origin_shape[0] - group * 256
            tile_x = _dt256_live_rows(x, group, live, 5120) if tail else _dt256_rows(x, group, 5120)
            tile_sx = _dt256_scale_rows(sx, group, 160)
            tile_qr8 = _dt256_rows(qr8, group, 1280, work_rows)
            tile_sqr = _dt256_scale_rows(sqr, group, 40)
            rows_q = (live + 15) // 16 * 16
            tile_q = (_dt256_live_rows(q, group, rows_q, 32768) if tail
                      else _dt256_rows(q, group, 32768))
            tile_projections = _dt256_rows(projections, group, 1792, work_rows)
            first_workspace = (a_ptr, sa_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, b_l0_ptr + 32768)
            weight_layout = tla.make_layout_with_tag((qa_panel_k, qa_panel_n), fp8, tla.arch.nZ)
            scale_layout = tla.make_layout_with_tag((qa_panel_k // 32, qa_panel_n), e8m0, tla.arch.nNMxScale)
            w0 = tla.make_tensor(a_ptr + qa_left_bytes, weight_layout)
            sw0 = tla.make_tensor(sa_ptr + qa_left_bytes // 32, scale_layout)
            if tla.const_expr(group > 0):
                l1_reuse.lock(pipe=tla.pipes.MTE2)
            _copy_weight(first_weight, first_scale, w0, sw0, weight0, block % (1792 // qa_panel_n), 0,
                         qa_panel_n, qa_panel_k, True)
            if tla.const_expr(group > 0):
                l1_reuse.unlock(pipe=tla.pipes.MTE2)
            _project_dt_first_matrix(
                tile_x, first_weight, tile_sx, first_scale,
                _dt256_live_rows(projections, group, live, 1792) if tail else tile_projections,
                accum, first_workspace, gates, acc_mutex,
                first_prefix_global if cube_blocks == 32 else None, tail, panel_n=qa_panel_n, panel_k=qa_panel_k,
            )
            # AIC must finish reading projection inputs before MTE2 overwrites its L1.
            l1_reuse.lock(pipe=tla.pipes.MTE1)
            l1_reuse.unlock(pipe=tla.pipes.MTE1)
            tla.cross_core_set_flag(projected_global, tla.pipes.FIX)
            tla.cross_core_wait_flag(projected_global, tla.pipes.FIX)
            tla.cross_core_set_flag(projected_local, tla.pipes.FIX)
            if tla.const_expr(cube_blocks == 32):
                tla.cross_core_wait_flag(first_prefix_global, tla.pipes.MTE2)
                tla.cross_core_set_flag(first_prefix_local, tla.pipes.MTE2)
            l1_reuse.lock(pipe=tla.pipes.MTE2)
            qb_layout = tla.make_layout_with_tag((256, 128), fp8, tla.arch.nZ)
            qb_scale_layout = tla.make_layout_with_tag((8, 128), e8m0, tla.arch.nNMxScale)
            for stage in tla.range_constexpr(5):
                qb_panel = tla.make_tensor(b_ptr + stage * 256 * 128, qb_layout)
                qb_scale = tla.make_tensor(sb_ptr + stage * 8 * 128, qb_scale_layout)
                _prefetch_packed_qb(
                    weight, sw, qb_panel, qb_scale, qb_layout, qb_gates[stage], block, stage, 128, 256,
                )
            _relay_vector_panel(qr_prefix_local, qr_prefix_global)
            _relay_vector_panel(qr_tail_local, qr_tail_global)
            tla.cross_core_wait_flag(qr_prefix_global, tla.pipes.MTE2)
            qa_layout = tla.make_layout_with_tag((128, 1280), fp8, tla.arch.zN)
            gm_a0 = tla.make_tensor(tile_qr8.ptr, qa_layout)
            gm_a1 = tla.make_tensor(tile_qr8.ptr + 163840, qa_layout)
            a0 = tla.make_tensor_like(a_ptr, gm_a0, tla.arch.zN)
            a1 = tla.make_tensor_like(a_ptr + 163840, gm_a1, tla.arch.zN)
            held_a.lock(pipe=tla.pipes.MTE2)
            half_scale = tla.make_shape(128, 20)
            qr_half_layout = tla.make_layout_with_tag((128, 20), e8m0, tla.arch.zZMxScale)
            sa0 = tla.make_tensor(sa_ptr, qr_half_layout)
            sa1 = tla.make_tensor(sa_ptr + 5120, qr_half_layout)
            tail0 = tla.make_tensor(sa_ptr + 2560, qr_half_layout)
            tail1 = tla.make_tensor(sa_ptr + 7680, qr_half_layout)
            scale_tail = (tail0, tail1)
            tla.copy(sa0, tla.tile_view(tile_sqr, half_scale, tla.make_coord(0, 0)))
            if tla.const_expr(not single):
                tla.copy(sa1, tla.tile_view(tile_sqr, half_scale, tla.make_coord(1, 0)))
            # MTE1 can start QB with two K=128 slices while the rest of the prefix arrives.
            _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 0, 256, tail, single)
            held_a.unlock(pipe=tla.pipes.MTE2)
            _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 256, 384, tail, single)
            l1_reuse.unlock(pipe=tla.pipes.MTE2)
            tla.cross_core_wait_flag(qr_tail_global, tla.pipes.MTE2)
            qr_suffix.lock(pipe=tla.pipes.MTE2)
            tla.copy(tail0, tla.tile_view(tile_sqr, half_scale, tla.make_coord(0, 1)))
            if tla.const_expr(not single):
                tla.copy(tail1, tla.tile_view(tile_sqr, half_scale, tla.make_coord(1, 1)))
            _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 640, 640, tail, single)
            qr_suffix.unlock(pipe=tla.pipes.MTE2)
            held_a.lock(pipe=tla.pipes.MTE1)
            for wave in tla.range((256 + 2 * cube_blocks - 1) // (2 * cube_blocks)):
                for bank in tla.range_constexpr(2):
                    nt = block + (wave * 2 + bank) * cube_blocks
                    if tla.const_expr(256 % cube_blocks == 0) or nt < 256:
                        if tla.const_expr(single):
                            _qb_single_m_tile(
                                weight, sw, tile_q, nt, 256, cube_blocks, (a0, sa0), accum + bank * 2 * 128 * 128,
                                (a0_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr), (a0_slots, b_slots, qb_gates),
                                rope_bf16, exchange, exchange_next, qb_c_gates[bank], qr_suffix, tail0, l1_reuse, live,
                            )
                        else:
                            _qb_n128_tile(
                                weight, sw, tile_q, nt, 256, cube_blocks, (a0, a1, sa0, sa1), accum + bank * 2 * 128 * 128,
                                (a0_l0_ptr, a1_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr),
                                (a0_slots, a1_slots, b_slots, qb_gates), rope_bf16, exchange, exchange_next,
                                qb_c_gates[bank], qr_suffix, scale_tail, l1_reuse, live if tail else None,
                            )
            held_a.unlock(pipe=tla.pipes.MTE1)
            if tla.const_expr(group + 1 < groups):
                # Consume the final two RoPE free credits before entering the next group.
                if block % 4 == 3:
                    tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=1)
                l1_reuse.lock(pipe=tla.pipes.MTE1)
                l1_reuse.unlock(pipe=tla.pipes.MTE1)
                _relay_vector_panel(group_done_local, group_done_global)
                tla.cross_core_wait_flag(group_done_global, tla.pipes.FIX)
    with tla.vector():
        for group in tla.range_constexpr(groups):
            tail = padded and group + 1 == groups
            single = tail and single_tail
            work_rows = 128 if single else 256
            live = 256
            if tla.const_expr(tail):
                live = x.origin_shape[0] - group * 256
            tile_sin = _dt256_live_rows(sin, group, live, 64) if tail else _dt256_rows(sin, group, 64)
            tile_cos = _dt256_live_rows(cos, group, live, 64) if tail else _dt256_rows(cos, group, 64)
            tile_indices = _dt256_indices(indices, group, live)
            tile_qr = _dt256_rows(qr, group, 1280, work_rows)
            tile_qr8 = _dt256_rows(qr8, group, 1280, work_rows)
            tile_sqr_output = _dt256_rows(sqr_output, group, 20, work_rows)
            tile_projections = _dt256_rows(projections, group, 1792, work_rows)
            rows_q = (live + 15) // 16 * 16
            tile_q = (_dt256_live_rows(q, group, rows_q, 32768) if tail
                      else _dt256_rows(q, group, 32768))
            _use_instruction_saturation()
            early_gamma = tla.recast_ptr(sin_ptr, dtype=tla.BFloat16)
            gamma_gate = tla.mutex('qr_split_gamma', id=10)
            gamma_gate.lock(pipe=tla.pipes.MTE2)
            tla.copy(_ub_row(early_gamma, 1280), _ub_row(gamma_qr.ptr, 1280))
            gamma_gate.unlock(pipe=tla.pipes.MTE2)
            sub = tla.arch.sub_block_idx()
            worker = block * 2 + sub
            loading = tla.mutex('norm_input', id=0)
            writing = tla.mutex('norm_output', id=1)
            qr_writes = (writing, tla.mutex('qr_tail_write', id=11))
            if tla.const_expr(cube_blocks == 32):
                tla.cross_core_wait_flag(first_prefix_local, tla.pipes.MTE2)
                if not tail or worker * 4 < (live + 15) // 16 * 16:
                    _finish_qr_split(
                        tile_projections, tile_qr, tile_qr8, tile_sqr_output, worker, loading, qr_writes, rope_bf16,
                        (qr_prefix_global, qr_prefix_local), (qr_tail_global, qr_tail_local), early_gamma, gamma_gate,
                        projected_local, live=live if tail else None,
                    )
                else:
                    tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                    _publish_vector_panel(qr_prefix_local)
                    _publish_vector_panel(qr_tail_local)
            else:
                tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                _finish_ready_qr(tile_projections, tile_qr, tile_qr8, tile_sqr_output, worker, 2 * cube_blocks,
                                 loading, qr_writes, rope_bf16, early_gamma, gamma_gate, live=live if tail else None)
                _publish_vector_panel(qr_prefix_local)
                _publish_vector_panel(qr_tail_local)
            if block % 2 == 0:
                kv_worker = block // 2 * 2 + sub
                _finish_dt_kv(
                    tile_projections, gamma_kv, tile_sin, tile_cos, tile_indices, cache, 2 * kv_worker + 1, loading, writing,
                    rope_bf16, cube_blocks,
                )
            elif block % 4 == 3:
                # The RoPE sine buffer held QR gamma until Vector released it.
                gamma_gate.lock(pipe=tla.pipes.MTE2)
                gamma_gate.unlock(pipe=tla.pipes.MTE2)
                if sub == 0:
                    _apply_dt_paired_rope(
                        tile_q, tile_sin, tile_cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next, table_mutex,
                        output_mutex, block, cube_blocks, 256, 128, 128, 0, live if tail else None,
                    )
                elif tla.const_expr(not single):
                    _apply_dt_paired_rope(
                        tile_q, tile_sin, tile_cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next, table_mutex,
                        output_mutex, block, cube_blocks, 256, 128, 128, 1, live if tail else None,
                    )
            if tla.const_expr(group + 1 < groups):
                _publish_vector_panel(group_done_local)
                vector_group_reuse.lock(pipe=tla.pipes.MTE3)
                vector_group_reuse.unlock(pipe=tla.pipes.MTE3)
                vector_group_reuse.lock(pipe=tla.pipes.MTE2)
                vector_group_reuse.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _dt_first_2m_matmul(
    a, b, sa, sb, dst0, dst1, mt0, mt1, nt, has1, c0_ptr, c1_ptr, workspace, gates,
    bn: tla.Constexpr[int], bk: tla.Constexpr[int], sk: tla.Constexpr[int],
):
    fp8, e8m0 = tla.Float8E4M3FN, tla.Float8E8M0
    data, scales, pa0, pa1, pb0, pb1 = workspace
    am0, bm0, am1, bm1, aa0, bb0, aa1, bb1 = gates
    scale_k = bk // 32
    s_sk = sk // 32
    a0_0 = data
    a0_1 = data + 128 * bk
    a1_0 = data + 2 * 128 * bk
    a1_1 = data + 3 * 128 * bk
    b0 = data + 4 * 128 * bk
    b1 = b0 + bk * bn
    sa0_0 = scales
    sa0_1 = scales + 128 * scale_k
    sa1_0 = scales + 2 * 128 * scale_k
    sa1_1 = scales + 3 * 128 * scale_k
    sb0 = scales + 4 * 128 * scale_k
    sb1 = sb0 + scale_k * bn

    la = tla.make_layout_with_tag((128, bk), fp8, tla.arch.zN)
    lb = tla.make_layout_with_tag((bk, bn), fp8, tla.arch.nZ)
    lsa = tla.make_layout_with_tag((128, scale_k), e8m0, tla.arch.zZMxScale)
    lsb = tla.make_layout_with_tag((scale_k, bn), e8m0, tla.arch.nNMxScale)
    l0a_layout = tla.make_layout_with_tag((128, sk), fp8, tla.arch.zN)
    l0b_layout = tla.make_layout_with_tag((sk, bn), fp8, tla.arch.nZ)

    c0 = tla.make_tensor_like(c0_ptr, dst0)
    c1 = tla.make_tensor_like(c1_ptr, dst1)

    am0.lock(pipe=tla.pipes.MTE2)
    tla.copy(tla.make_tensor(a0_0, la), tla.tile_view(a, tla.make_shape(128, bk), tla.make_coord(mt0, 0)))
    tla.copy(tla.make_tensor(sa0_0, lsa), tla.tile_view(sa, tla.make_shape(128, scale_k), tla.make_coord(mt0, 0)))
    if has1:
        tla.copy(tla.make_tensor(a0_1, la), tla.tile_view(a, tla.make_shape(128, bk), tla.make_coord(mt1, 0)))
        tla.copy(tla.make_tensor(sa0_1, lsa), tla.tile_view(sa, tla.make_shape(128, scale_k), tla.make_coord(mt1, 0)))
    am0.unlock(pipe=tla.pipes.MTE2)
    _copy_weight(b, sb, tla.make_tensor(b0, lb), tla.make_tensor(sb0, lsb), bm0, nt, 0, bn, bk, True)

    k_tiles = 5120 // bk
    subs = bk // sk
    for kt in tla.range(k_tiles):
        phase = kt % 2
        if phase == 0:
            am0.lock(pipe=tla.pipes.MTE1)
            bm0.lock(pipe=tla.pipes.MTE1)
            if kt + 1 < k_tiles:
                am1.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor(a1_0, la), tla.tile_view(a, tla.make_shape(128, bk), tla.make_coord(mt0, kt + 1)))
                tla.copy(tla.make_tensor(sa1_0, lsa), tla.tile_view(sa, tla.make_shape(128, scale_k), tla.make_coord(mt0, kt + 1)))
                if has1:
                    tla.copy(tla.make_tensor(a1_1, la), tla.tile_view(a, tla.make_shape(128, bk), tla.make_coord(mt1, kt + 1)))
                    tla.copy(tla.make_tensor(sa1_1, lsa), tla.tile_view(sa, tla.make_shape(128, scale_k), tla.make_coord(mt1, kt + 1)))
                am1.unlock(pipe=tla.pipes.MTE2)
                _copy_weight(b, sb, tla.make_tensor(b1, lb), tla.make_tensor(sb1, lsb), bm1, nt, kt + 1, bn, bk, True)
        else:
            am1.lock(pipe=tla.pipes.MTE1)
            bm1.lock(pipe=tla.pipes.MTE1)
            if kt + 1 < k_tiles:
                am0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor(a0_0, la), tla.tile_view(a, tla.make_shape(128, bk), tla.make_coord(mt0, kt + 1)))
                tla.copy(tla.make_tensor(sa0_0, lsa), tla.tile_view(sa, tla.make_shape(128, scale_k), tla.make_coord(mt0, kt + 1)))
                if has1:
                    tla.copy(tla.make_tensor(a0_1, la), tla.tile_view(a, tla.make_shape(128, bk), tla.make_coord(mt1, kt + 1)))
                    tla.copy(tla.make_tensor(sa0_1, lsa), tla.tile_view(sa, tla.make_shape(128, scale_k), tla.make_coord(mt1, kt + 1)))
                am0.unlock(pipe=tla.pipes.MTE2)
                _copy_weight(b, sb, tla.make_tensor(b0, lb), tla.make_tensor(sb0, lsb), bm0, nt, kt + 1, bn, bk, True)

        at0 = tla.make_tensor(a0_0 if phase == 0 else a1_0, la)
        at1 = tla.make_tensor(a0_1 if phase == 0 else a1_1, la)
        sat0 = tla.make_tensor(sa0_0 if phase == 0 else sa1_0, lsa)
        sat1 = tla.make_tensor(sa0_1 if phase == 0 else sa1_1, lsa)
        bt = tla.make_tensor(b0 if phase == 0 else b1, lb)
        sbt = tla.make_tensor(sb0 if phase == 0 else sb1, lsb)

        for sub in tla.range_constexpr(subs):
            if tla.const_expr(sub % 2 == 0):
                ap0, ap1, bp, ag, bg = pa0, pa0 + 16384, pb0, aa0, bb0
            else:
                ap0, ap1, bp, ag, bg = pa1, pa1 + 16384, pb1, aa1, bb1
            a0_l0 = tla.make_tensor(ap0, l0a_layout)
            a1_l0 = tla.make_tensor(ap1, l0a_layout)
            b_l0 = tla.make_tensor(bp, l0b_layout)
            ag.lock(pipe=tla.pipes.MTE1)
            bg.lock(pipe=tla.pipes.MTE1)
            tla.copy(a0_l0, tla.tile_view(at0, tla.make_shape(128, sk), tla.make_coord(0, sub)),
                     scale=tla.tile_view(sat0, tla.make_shape(128, s_sk), tla.make_coord(0, sub)))
            tla.copy(b_l0, tla.tile_view(bt, tla.make_shape(sk, bn), tla.make_coord(sub, 0)),
                     scale=tla.tile_view(sbt, tla.make_shape(s_sk, bn), tla.make_coord(sub, 0)))
            if has1:
                tla.copy(a1_l0, tla.tile_view(at1, tla.make_shape(128, sk), tla.make_coord(0, sub)),
                         scale=tla.tile_view(sat1, tla.make_shape(128, s_sk), tla.make_coord(0, sub)))
            ag.unlock(pipe=tla.pipes.MTE1)
            bg.unlock(pipe=tla.pipes.MTE1)

            init_c = kt == 0 and sub == 0
            ag.lock(pipe=tla.pipes.CUBE)
            bg.lock(pipe=tla.pipes.CUBE)
            tla.mmad_mx(c0, a0_l0, b_l0, init_c=init_c, unit_flag=0)
            if has1:
                tla.mmad_mx(c1, a1_l0, b_l0, init_c=init_c, unit_flag=0)
            ag.unlock(pipe=tla.pipes.CUBE)
            bg.unlock(pipe=tla.pipes.CUBE)

        if phase == 0:
            am0.unlock(pipe=tla.pipes.MTE1)
            bm0.unlock(pipe=tla.pipes.MTE1)
        else:
            am1.unlock(pipe=tla.pipes.MTE1)
            bm1.unlock(pipe=tla.pipes.MTE1)
    return c0, c1


@tla.jit
def _project_dt_first_chunk(
    x, first_weight, sx, first_scale, projections, accum, workspace, gates, acc_mutex,
    first_mt, m_tiles_chunk, bn: tla.Constexpr[int], bk: tla.Constexpr[int], sk: tla.Constexpr[int],
):
    block = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    m_pairs = (m_tiles_chunk + 1) // 2
    n_tiles = 1792 // bn
    tasks = m_pairs * n_tiles
    for task in tla.range(block, tasks, blocks):
        mp, nt = task // n_tiles, task % n_tiles
        mt0 = first_mt + 2 * mp
        has1 = 2 * mp + 1 < m_tiles_chunk
        mt1 = mt0 + (1 if has1 else 0)
        dst0 = tla.get_tile(projections, tla.make_coord(mt0 * 128, nt * bn), tla.make_shape(128, bn))
        dst1 = tla.get_tile(projections, tla.make_coord(mt1 * 128, nt * bn), tla.make_shape(128, bn))
        acc_mutex.lock(pipe=tla.pipes.CUBE)
        c0, c1 = _dt_first_2m_matmul(
            x, first_weight, sx, first_scale, dst0, dst1, mt0, mt1, nt, has1,
            accum, accum + 128 * bn, workspace, gates, bn, bk, sk,
        )
        acc_mutex.unlock(pipe=tla.pipes.CUBE)
        acc_mutex.lock(pipe=tla.pipes.FIX)
        tla.copy(dst0, c0, tla.params.CopyL0C2DstParams(unit_flag=0))
        if has1:
            tla.copy(dst1, c1, tla.params.CopyL0C2DstParams(unit_flag=0))
        acc_mutex.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _phased_first_1m_group(
    lg, group, live, x, sx, projections, first_weight, first_scale, accum, first_workspace, gates, acc_mutex,
    l1_reuse, projected_global, projected_local, block,
    qa_panel_n: tla.Constexpr[int], qa_panel_k: tla.Constexpr[int], is_tail: tla.Constexpr[bool],
):
    fp8, e8m0 = tla.Float8E4M3FN, tla.Float8E8M0
    qa_left_bytes = 2 * 128 * qa_panel_k
    w0 = tla.make_tensor(
        first_workspace[0] + qa_left_bytes, tla.make_layout_with_tag((qa_panel_k, qa_panel_n), fp8, tla.arch.nZ),
    )
    sw0 = tla.make_tensor(
        first_workspace[1] + qa_left_bytes // 32,
        tla.make_layout_with_tag((qa_panel_k // 32, qa_panel_n), e8m0, tla.arch.nNMxScale),
    )
    if lg > 0:
        l1_reuse.lock(pipe=tla.pipes.MTE2)
    _copy_weight(first_weight, first_scale, w0, sw0, gates[1], block % (1792 // qa_panel_n), 0,
                 qa_panel_n, qa_panel_k, True)
    if lg > 0:
        l1_reuse.unlock(pipe=tla.pipes.MTE2)
    tx = _dt256_live_rows(x, group, live, 5120) if is_tail else _dt256_rows(x, group, 5120)
    tp = _dt256_live_rows(projections, group, live, 1792) if is_tail else _dt256_rows(projections, group, 1792)
    _project_dt_first_matrix(
        tx, first_weight, _dt256_scale_rows(sx, group, 160), first_scale,
        tp, accum, first_workspace, gates, acc_mutex, None, is_tail,
        panel_n=qa_panel_n, panel_k=qa_panel_k,
    )
    l1_reuse.lock(pipe=tla.pipes.MTE1)
    l1_reuse.unlock(pipe=tla.pipes.MTE1)
    tla.cross_core_set_flag(projected_global, tla.pipes.FIX)
    tla.cross_core_wait_flag(projected_global, tla.pipes.FIX)
    tla.cross_core_set_flag(projected_local, tla.pipes.FIX)


@tla.jit
def _phased_first_2m_chunk(
    first_mt, mc, x, sx, projections, first_weight, first_scale,
    accum, first_workspace, gates, acc_mutex, l1_reuse, projected_global, projected_local,
    qa_panel_n: tla.Constexpr[int], qa_panel_k: tla.Constexpr[int],
):
    _project_dt_first_chunk(
        x, first_weight, sx, first_scale, projections, accum, first_workspace, gates, acc_mutex,
        first_mt, mc, qa_panel_n, qa_panel_k, 128,
    )
    l1_reuse.lock(pipe=tla.pipes.MTE1)
    l1_reuse.unlock(pipe=tla.pipes.MTE1)
    tla.cross_core_set_flag(projected_global, tla.pipes.FIX)
    tla.cross_core_wait_flag(projected_global, tla.pipes.FIX)
    tla.cross_core_set_flag(projected_local, tla.pipes.FIX)


@tla.jit
def _phased_cube_qb_group(
    lg, sc_total, group, live, qr8, sqr, q, weight, sw,
    a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
    rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
    a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
    qr_local0, qr_local1, qr_global0, qr_global1, qr_free0, qr_free1,
    block, columns, cube_blocks: tla.Constexpr[int],
    is_tail: tla.Constexpr[bool], single: tla.Constexpr[bool],
    wait_after,
):
    fp8, e8m0 = tla.Float8E4M3FN, tla.Float8E8M0
    qb_layout = tla.make_layout_with_tag((256, 128), fp8, tla.arch.nZ)
    qb_scale_layout = tla.make_layout_with_tag((8, 128), e8m0, tla.arch.nNMxScale)
    qr_layout = tla.make_layout_with_tag((128, 1280), fp8, tla.arch.zN)
    mxe = tla.make_layout_with_tag((128, 20), e8m0, tla.arch.zZMxScale)
    shape = tla.make_shape(128, 20)

    l1_reuse.lock(pipe=tla.pipes.MTE2)
    if lg == 0:
        for stage in tla.range_constexpr(5):
            panel = tla.make_tensor(b_ptr + stage * 32768, qb_layout)
            scale = tla.make_tensor(sb_ptr + stage * 1024, qb_scale_layout)
            _prefetch_packed_qb(weight, sw, panel, scale, qb_layout, qb_gates[stage], block, stage, 128, 256)
    if lg % 2 == 0:
        _relay_vector_panel(qr_local0, qr_global0)
        tla.cross_core_wait_flag(qr_global0, tla.pipes.MTE2)
        if lg + 2 < sc_total:
            tla.cross_core_set_flag(qr_free0, tla.pipes.MTE2)
    else:
        _relay_vector_panel(qr_local1, qr_global1)
        tla.cross_core_wait_flag(qr_global1, tla.pipes.MTE2)
        if lg + 2 < sc_total:
            tla.cross_core_set_flag(qr_free1, tla.pipes.MTE2)

    tile_qr8 = _dt256_rows(qr8, group, 1280, 128 if single else 256)
    tile_sqr = _dt256_scale_rows(sqr, group, 40)
    tile_q = _dt256_live_rows(q, group, (live + 15) // 16 * 16, 32768) if is_tail else _dt256_rows(q, group, 32768)
    gm_a0 = tla.make_tensor(tile_qr8.ptr, qr_layout)
    gm_a1 = tla.make_tensor(tile_qr8.ptr + 163840, qr_layout)
    a0 = tla.make_tensor(a_ptr, qr_layout)
    a1 = tla.make_tensor(a_ptr + 163840, qr_layout)
    sa0 = tla.make_tensor(sa_ptr, mxe)
    sa1 = tla.make_tensor(sa_ptr + 5120, mxe)
    tail0 = tla.make_tensor(sa_ptr + 2560, mxe)
    tail1 = tla.make_tensor(sa_ptr + 7680, mxe)
    held_a.lock(pipe=tla.pipes.MTE2)
    tla.copy(sa0, tla.tile_view(tile_sqr, shape, tla.make_coord(0, 0)))
    if tla.const_expr(not single):
        tla.copy(sa1, tla.tile_view(tile_sqr, shape, tla.make_coord(1, 0)))
    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 0, 256, is_tail, single)
    held_a.unlock(pipe=tla.pipes.MTE2)
    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 256, 384, is_tail, single)
    l1_reuse.unlock(pipe=tla.pipes.MTE2)
    qr_suffix.lock(pipe=tla.pipes.MTE2)
    tla.copy(tail0, tla.tile_view(tile_sqr, shape, tla.make_coord(0, 1)))
    if tla.const_expr(not single):
        tla.copy(tail1, tla.tile_view(tile_sqr, shape, tla.make_coord(1, 1)))
    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 640, 640, is_tail, single)
    qr_suffix.unlock(pipe=tla.pipes.MTE2)
    held_a.lock(pipe=tla.pipes.MTE1)
    for wave in tla.range((columns + 1) // 2):
        for bank in tla.range_constexpr(2):
            column = wave * 2 + bank
            if tla.const_expr(256 % cube_blocks == 0) or column < columns:
                nt = block + column * cube_blocks
                first = block
                next_nt = nt + cube_blocks
                if lg % 2 == 1:
                    first = block + (columns - 1) * cube_blocks
                    nt = first - column * cube_blocks
                    next_nt = nt - cube_blocks
                if tla.const_expr(single):
                    _qb_single_m_tile(
                        weight, sw, tile_q, nt, 256, cube_blocks, (a0, sa0), accum + bank * 32768,
                        (a0_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr), (a0_slots, b_slots, qb_gates),
                        rope_bf16, exchange, exchange_next, qb_c_gates[bank], qr_suffix, tail0,
                        l1_reuse, live, first_nt=first, next_nt=next_nt,
                    )
                else:
                    _qb_n128_tile(
                        weight, sw, tile_q, nt, 256, cube_blocks, (a0, a1, sa0, sa1), accum + bank * 32768,
                        (a0_l0_ptr, a1_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr),
                        (a0_slots, a1_slots, b_slots, qb_gates), rope_bf16, exchange, exchange_next,
                        qb_c_gates[bank], qr_suffix, (tail0, tail1), l1_reuse, live if is_tail else None,
                        first_nt=first, next_nt=next_nt,
                    )
    held_a.unlock(pipe=tla.pipes.MTE1)
    if wait_after:
        if block % 4 == 3:
            tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=1)
        l1_reuse.lock(pipe=tla.pipes.MTE1)
        l1_reuse.unlock(pipe=tla.pipes.MTE1)


@tla.jit
def _phased_vec_qr(
    lg, group, live, projections, qr, qr8, sqr_output,
    worker, qr_workers, loading, qr_writes, rope_bf16,
    gamma, gamma_gate, qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
    is_tail: tla.Constexpr[bool], single: tla.Constexpr[bool],
):
    work_rows = 128 if single else 256
    tile_projections = _dt256_rows(projections, group, 1792, work_rows)
    tile_qr = _dt256_rows(qr, group, 1280, work_rows)
    tile_qr8 = _dt256_rows(qr8, group, 1280, work_rows)
    tile_scale = _dt256_rows(sqr_output, group, 20, work_rows)
    if tla.const_expr(is_tail):
        workers = (live + 15) // 16 * 4
        if worker < workers:
            _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker, loading, qr_writes,
                             rope_bf16, None, None, gamma, gamma_gate, live=live)
        if worker + qr_workers < workers:
            _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker + qr_workers, loading,
                             qr_writes, rope_bf16, None, None, gamma, gamma_gate, live=live)
    else:
        _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker, loading, qr_writes,
                         rope_bf16, None, None, gamma, gamma_gate)
        if worker + qr_workers < 64:
            _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker + qr_workers, loading,
                             qr_writes, rope_bf16, None, None, gamma, gamma_gate)
    if lg % 2 == 0:
        if lg >= 2:
            tla.cross_core_wait_flag(qr_free0, tla.pipes.MTE3)
        _publish_vector_panel(qr_local0)
    else:
        if lg >= 2:
            tla.cross_core_wait_flag(qr_free1, tla.pipes.MTE3)
        _publish_vector_panel(qr_local1)
    vector_group_reuse.lock(pipe=tla.pipes.MTE3)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE3)
    vector_group_reuse.lock(pipe=tla.pipes.MTE2)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _phased_vec_kv(
    group, live, projections, sin, cos, indices, cache, gamma_kv,
    block, sub, loading, writing, rope_bf16, vector_group_reuse,
    cube_blocks: tla.Constexpr[int], is_tail: tla.Constexpr[bool], single: tla.Constexpr[bool],
):
    work_rows = 128 if single else 256
    tile_projections = _dt256_rows(projections, group, 1792, work_rows)
    kv_worker = block // 2 * 2 + sub
    tile_sin = _dt256_live_rows(sin, group, live, 64) if is_tail else _dt256_rows(sin, group, 64)
    tile_cos = _dt256_live_rows(cos, group, live, 64) if is_tail else _dt256_rows(cos, group, 64)
    tile_idx = _dt256_indices(indices, group, live)
    _finish_dt_kv(
        tile_projections, gamma_kv, tile_sin, tile_cos, tile_idx,
        cache, 2 * kv_worker + 1, loading, writing, rope_bf16, cube_blocks,
    )
    vector_group_reuse.lock(pipe=tla.pipes.MTE3)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE3)
    vector_group_reuse.lock(pipe=tla.pipes.MTE2)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _phased_vec_rope(
    lg, group, live, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
    exchange, exchange_next, table_mutex, output_mutex, block, sub,
    qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
    cube_blocks: tla.Constexpr[int], is_tail: tla.Constexpr[bool], single: tla.Constexpr[bool],
):
    if lg % 2 == 0:
        if lg >= 2:
            tla.cross_core_wait_flag(qr_free0, tla.pipes.MTE3)
        _publish_vector_panel(qr_local0)
    else:
        if lg >= 2:
            tla.cross_core_wait_flag(qr_free1, tla.pipes.MTE3)
        _publish_vector_panel(qr_local1)
    tile_q = _dt256_live_rows(q, group, (live + 15) // 16 * 16, 32768) if is_tail else _dt256_rows(q, group, 32768)
    tile_sin = _dt256_live_rows(sin, group, live, 64) if is_tail else _dt256_rows(sin, group, 64)
    tile_cos = _dt256_live_rows(cos, group, live, 64) if is_tail else _dt256_rows(cos, group, 64)
    vt = live if is_tail else None
    if sub == 0:
        _apply_dt_paired_rope(tile_q, tile_sin, tile_cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next,
                              table_mutex, output_mutex, block, cube_blocks, 256, 128, 128, 0,
                              valid_tokens=vt, reverse=(lg % 2 == 1))
    elif tla.const_expr(not single):
        _apply_dt_paired_rope(tile_q, tile_sin, tile_cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next,
                              table_mutex, output_mutex, block, cube_blocks, 256, 128, 128, 1,
                              valid_tokens=vt, reverse=(lg % 2 == 1))
    vector_group_reuse.lock(pipe=tla.pipes.MTE3)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE3)
    vector_group_reuse.lock(pipe=tla.pipes.MTE2)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _phased_flat_qb_part(
    g_start, n_groups,
    qr8, sqr, q, weight, sw,
    a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
    rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
    a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
    block, cube_blocks: tla.Constexpr[int], wrap_nt,
):
    fp8, e8m0 = (tla.Float8E4M3FN, tla.Float8E8M0)
    qr_layout = tla.make_layout_with_tag((128, 1280), fp8, tla.arch.zN)
    mxe = tla.make_layout_with_tag((128, 20), e8m0, tla.arch.zZMxScale)
    shape = tla.make_shape(128, 20)
    a0 = tla.make_tensor(a_ptr, qr_layout)
    a1 = tla.make_tensor(a_ptr + 163840, qr_layout)
    sa0 = tla.make_tensor(sa_ptr, mxe)
    sa1 = tla.make_tensor(sa_ptr + 5120, mxe)
    tail0 = tla.make_tensor(sa_ptr + 2560, mxe)
    tail1 = tla.make_tensor(sa_ptr + 7680, mxe)
    tasks = n_groups * 256

    for wave_task in tla.range(block, tasks, 2 * cube_blocks):
        for bank in tla.range_constexpr(2):
            task = wave_task + bank * cube_blocks
            if task < tasks:
                lg = task // 256
                nt = task % 256
                group = g_start + lg
                new_group = (task == block) or (lg != ((task - cube_blocks) // 256))
                next_task = task + cube_blocks
                next_nt = (next_task % 256) if (next_task < tasks) else wrap_nt
                tile_q = _dt256_rows(q, group, 32768)
                dst0 = tla.tile_view(tile_q, tla.make_shape(128, 128), tla.make_coord(0, nt))
                dst1 = tla.tile_view(tile_q, tla.make_shape(128, 128), tla.make_coord(1, nt))
                c0 = tla.make_tensor_like(accum + bank * 32768, dst0)
                c1 = tla.make_tensor_like(accum + bank * 32768 + 16384, dst1)
                ag = qb_c_gates[bank]
                if new_group:
                    tile_qr8 = _dt256_rows(qr8, group, 1280, 256)
                    tile_sqr = _dt256_scale_rows(sqr, group, 40)
                    gm_a0 = tla.make_tensor(tile_qr8.ptr, qr_layout)
                    gm_a1 = tla.make_tensor(tile_qr8.ptr + 163840, qr_layout)
                    held_a.lock(pipe=tla.pipes.MTE2)
                    l1_reuse.lock(pipe=tla.pipes.MTE2)
                    tla.copy(sa0, tla.tile_view(tile_sqr, shape, tla.make_coord(0, 0)))
                    tla.copy(sa1, tla.tile_view(tile_sqr, shape, tla.make_coord(1, 0)))
                    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, 256, 0, 256, False, False)
                    held_a.unlock(pipe=tla.pipes.MTE2)
                    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, 256, 256, 384, False, False)
                    l1_reuse.unlock(pipe=tla.pipes.MTE2)
                    qr_suffix.lock(pipe=tla.pipes.MTE2)
                    tla.copy(tail0, tla.tile_view(tile_sqr, shape, tla.make_coord(0, 1)))
                    tla.copy(tail1, tla.tile_view(tile_sqr, shape, tla.make_coord(1, 1)))
                    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, 256, 640, 640, False, False)
                    qr_suffix.unlock(pipe=tla.pipes.MTE2)
                    held_a.lock(pipe=tla.pipes.MTE1)
                    ag.lock(pipe=tla.pipes.CUBE)
                    _qb_ring_dt(
                        weight, sw, nt, 256, cube_blocks, (a0, a1, sa0, sa1), (c0, c1),
                        (a0_l0_ptr, a1_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr),
                        (a0_slots, a1_slots, b_slots, qb_gates), qr_suffix, (tail0, tail1),
                        l1_reuse, 128, None, next_nt, wait_a=True,
                    )
                    ag.unlock(pipe=tla.pipes.CUBE)
                    held_a.unlock(pipe=tla.pipes.MTE1)
                else:
                    held_a.lock(pipe=tla.pipes.MTE1)
                    ag.lock(pipe=tla.pipes.CUBE)
                    _qb_ring_dt(
                        weight, sw, nt, 256, cube_blocks, (a0, a1, sa0, sa1), (c0, c1),
                        (a0_l0_ptr, a1_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr),
                        (a0_slots, a1_slots, b_slots, qb_gates), qr_suffix, (tail0, tail1),
                        l1_reuse, 128, None, next_nt, wait_a=False,
                    )
                    ag.unlock(pipe=tla.pipes.CUBE)
                    held_a.unlock(pipe=tla.pipes.MTE1)
                ag.lock(pipe=tla.pipes.FIX)
                _write_dt_q_tile(dst0, c0, nt, rope_bf16, exchange, exchange_next, 0)
                _write_dt_q_tile(dst1, c1, nt, rope_bf16, exchange, exchange_next, 1)
                ag.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _phased_flat_qb_tail(
    group, live, qr8, sqr, q, weight, sw,
    a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
    rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
    a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
    block, columns, cube_blocks: tla.Constexpr[int], single: tla.Constexpr[bool], wait_after,
):
    fp8, e8m0 = (tla.Float8E4M3FN, tla.Float8E8M0)
    qr_layout = tla.make_layout_with_tag((128, 1280), fp8, tla.arch.zN)
    mxe = tla.make_layout_with_tag((128, 20), e8m0, tla.arch.zZMxScale)
    shape = tla.make_shape(128, 20)
    tile_qr8 = _dt256_rows(qr8, group, 1280, 128 if single else 256)
    tile_sqr = _dt256_scale_rows(sqr, group, 40)
    tile_q = _dt256_live_rows(q, group, (live + 15) // 16 * 16, 32768)
    gm_a0 = tla.make_tensor(tile_qr8.ptr, qr_layout)
    gm_a1 = tla.make_tensor(tile_qr8.ptr + 163840, qr_layout)
    a0 = tla.make_tensor(a_ptr, qr_layout)
    a1 = tla.make_tensor(a_ptr + 163840, qr_layout)
    sa0 = tla.make_tensor(sa_ptr, mxe)
    sa1 = tla.make_tensor(sa_ptr + 5120, mxe)
    tail0 = tla.make_tensor(sa_ptr + 2560, mxe)
    tail1 = tla.make_tensor(sa_ptr + 7680, mxe)
    scale_tail = (tail0, tail1)
    held_a.lock(pipe=tla.pipes.MTE2)
    l1_reuse.lock(pipe=tla.pipes.MTE2)
    tla.copy(sa0, tla.tile_view(tile_sqr, shape, tla.make_coord(0, 0)))
    if tla.const_expr(not single):
        tla.copy(sa1, tla.tile_view(tile_sqr, shape, tla.make_coord(1, 0)))
    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 0, 256, True, single)
    held_a.unlock(pipe=tla.pipes.MTE2)
    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 256, 384, True, single)
    l1_reuse.unlock(pipe=tla.pipes.MTE2)
    qr_suffix.lock(pipe=tla.pipes.MTE2)
    tla.copy(tail0, tla.tile_view(tile_sqr, shape, tla.make_coord(0, 1)))
    if tla.const_expr(not single):
        tla.copy(tail1, tla.tile_view(tile_sqr, shape, tla.make_coord(1, 1)))
    _prefetch_group_qr(a0, a1, gm_a0, gm_a1, live, 640, 640, True, single)
    qr_suffix.unlock(pipe=tla.pipes.MTE2)
    held_a.lock(pipe=tla.pipes.MTE1)
    for wave in tla.range((columns + 1) // 2):
        for bank in tla.range_constexpr(2):
            column = wave * 2 + bank
            if tla.const_expr(256 % cube_blocks == 0) or column < columns:
                nt = block + column * cube_blocks
                next_nt = nt + cube_blocks
                if tla.const_expr(single):
                    _qb_single_m_tile(
                        weight, sw, tile_q, nt, 256, cube_blocks, (a0, sa0), accum + bank * 32768,
                        (a0_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr), (a0_slots, b_slots, qb_gates),
                        rope_bf16, exchange, exchange_next, qb_c_gates[bank], qr_suffix, tail0, l1_reuse,
                        live, 128, block, next_nt,
                    )
                else:
                    _qb_n128_tile(
                        weight, sw, tile_q, nt, 256, cube_blocks, (a0, a1, sa0, sa1), accum + bank * 32768,
                        (a0_l0_ptr, a1_l0_ptr, b_l0_ptr), (b_ptr, sb_ptr),
                        (a0_slots, a1_slots, b_slots, qb_gates), rope_bf16, exchange, exchange_next,
                        qb_c_gates[bank], qr_suffix, scale_tail, l1_reuse, live, block, next_nt,
                    )
    held_a.unlock(pipe=tla.pipes.MTE1)
    if wait_after:
        if block % 4 == 3:
            tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=1)


@tla.jit
def _phased_flat_qr_step(
    group, live, projections, qr, qr8, sqr_output, worker, qr_workers: tla.Constexpr[int],
    loading, qr_writes, rope_bf16, gamma, gamma_gate, vector_group_reuse,
    is_tail: tla.Constexpr[bool], single: tla.Constexpr[bool],
):
    work_rows = 128 if single else 256
    tile_projections = _dt256_rows(projections, group, 1792, work_rows)
    tile_qr = _dt256_rows(qr, group, 1280, work_rows)
    tile_qr8 = _dt256_rows(qr8, group, 1280, work_rows)
    tile_scale = _dt256_rows(sqr_output, group, 20, work_rows)
    if tla.const_expr(is_tail):
        workers = (live + 15) // 16 * 4
        if worker < workers:
            _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker, loading, qr_writes,
                             rope_bf16, None, None, gamma, gamma_gate, live=live)
        if worker + qr_workers < workers:
            _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker + qr_workers, loading,
                             qr_writes, rope_bf16, None, None, gamma, gamma_gate, live=live)
    else:
        _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker, loading, qr_writes,
                         rope_bf16, None, None, gamma, gamma_gate)
        if worker + qr_workers < 64:
            _finish_qr_split(tile_projections, tile_qr, tile_qr8, tile_scale, worker + qr_workers, loading,
                             qr_writes, rope_bf16, None, None, gamma, gamma_gate)
    vector_group_reuse.lock(pipe=tla.pipes.MTE3)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE3)
    vector_group_reuse.lock(pipe=tla.pipes.MTE2)
    vector_group_reuse.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _phased_flat_rope_part(
    g_start, n_groups, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
    exchange, exchange_next, table_mutex, output_mutex,
    block, cube_blocks: tla.Constexpr[int], sub: tla.Constexpr[int],
):
    tasks = n_groups * 256
    row = sub * 128
    for task in tla.range(block, tasks, cube_blocks):
        lg = task // 256
        nt = task % 256
        group = g_start + lg
        new_group = (task == block) or (lg != ((task - cube_blocks) // 256))
        if new_group:
            tile_sin = _dt256_rows(sin, group, 64)
            tile_cos = _dt256_rows(cos, group, 64)
            table_mutex.lock(pipe=tla.pipes.MTE2)
            _load_rope_tables(tile_sin, tile_cos, sin_ptr, cos_ptr, row, 128)
            table_mutex.unlock(pipe=tla.pipes.MTE2)
        tile_q = _dt256_rows(q, group, 32768)
        table_mutex.lock(pipe=tla.pipes.VECTOR)
        _rotate_q_bf16(tile_q, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next, output_mutex,
                       nt * 128, 128, 128, row, sub, False)
        table_mutex.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _phased_flat_rope_tail(
    group, live, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
    exchange, exchange_next, table_mutex, output_mutex,
    block, cube_blocks: tla.Constexpr[int], sub: tla.Constexpr[int], single: tla.Constexpr[bool],
):
    tile_q = _dt256_live_rows(q, group, (live + 15) // 16 * 16, 32768)
    tile_sin = _dt256_live_rows(sin, group, live, 64)
    tile_cos = _dt256_live_rows(cos, group, live, 64)
    if sub == 0:
        _apply_dt_paired_rope(tile_q, tile_sin, tile_cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next,
                              table_mutex, output_mutex, block, cube_blocks, 256, 128, 128, 0,
                              valid_tokens=live, reverse=False)
    elif tla.const_expr(not single):
        _apply_dt_paired_rope(tile_q, tile_sin, tile_cos, sin_ptr, cos_ptr, rope_bf16, exchange, exchange_next,
                              table_mutex, output_mutex, block, cube_blocks, 256, 128, 128, 1,
                              valid_tokens=live, reverse=False)


@tla.kernel(core_ratio=tla.arch.C1V2)
def _attn_prologue_dt_phased(
    x: tla.Tensor, first_weight: tla.Tensor, sx: tla.Tensor, first_scale: tla.Tensor, qr8: tla.Tensor,
    weight: tla.Tensor, sqr: tla.Tensor, sw: tla.Tensor, sin: tla.Tensor, cos: tla.Tensor, q: tla.Tensor,
    projections: tla.Tensor, gamma_qr: tla.Tensor, gamma_kv: tla.Tensor, indices: tla.Tensor,
    qr: tla.Tensor, sqr_output: tla.Tensor, cache: tla.Tensor,
    cube_blocks: tla.Constexpr[int], mode: tla.Constexpr[int], tail_kind: tla.Constexpr[int],
):
    """Overlap QR preparation and QB across super-chunks for any T >= 256."""
    padded = tail_kind != 0
    single_tail = tail_kind == 1
    fp8, e8m0 = (tla.Float8E4M3FN, tla.Float8E8M0)
    a_ptr = tla.allocate(491520, fp8, tla.AddressSpace.l1, 512)
    sa_ptr = tla.allocate(15360, e8m0, tla.AddressSpace.l1, 512)
    b_ptr = a_ptr + 327680
    sb_ptr = sa_ptr + 10240
    a0_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    a1_l0_ptr = tla.allocate(32768, fp8, tla.AddressSpace.l0a, 1024)
    b_l0_ptr = tla.allocate(65536, fp8, tla.AddressSpace.l0b, 1024)
    accum = tla.allocate(65536, tla.Float32, tla.AddressSpace.l0c, 1024)
    rope_bf16 = tla.allocate(16640, tla.BFloat16, tla.AddressSpace.ub, 32)
    sin_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    cos_ptr = tla.allocate(8192, tla.Float32, tla.AddressSpace.ub, 32)
    gates = _projection_gates()
    held_a, weight0, first_a1, weight1, a0_gate0, b_gate0, a0_gate1, b_gate1 = gates
    a0_slots = (a0_gate0, a0_gate1)
    a1_slots = (tla.mutex('paired_a1_l0_0', id=9), tla.mutex('paired_a1_l0_1', id=10))
    b_slots = (b_gate0, b_gate1)
    acc_mutex = tla.mutex('paired_c', id=8)
    qb_c_gates = (acc_mutex, tla.mutex('second_qb_accumulators', id=13))
    qr_suffix = tla.mutex('qb_qr_suffix', id=14)
    table_mutex = tla.mutex('rope_table', id=2)
    output_mutex = tla.mutex('rope_output', id=3)
    exchange = tla.cross_flag('q_rope_exchange', mode=4)
    exchange_next = tla.cross_flag('paired_rope_exchange', mode=4)
    block = tla.arch.block_idx()
    qb_gates = (weight0, weight1, first_a1, tla.mutex('qb_panel_3', id=11), tla.mutex('qb_panel_4', id=12))
    l1_reuse = tla.mutex('projection_to_qb_l1', id=15)
    vector_group_reuse = tla.mutex('vector_group_reuse', id=13)
    qr_local0 = tla.cross_flag("qr_local_0", mode=2)
    qr_local1 = tla.cross_flag("qr_local_1", mode=2)
    qr_global0 = tla.cross_flag("qr_global_0", mode=0)
    qr_global1 = tla.cross_flag("qr_global_1", mode=0)
    qr_free0 = tla.cross_flag("qr_free_0", mode=2)
    qr_free1 = tla.cross_flag("qr_free_1", mode=2)
    projected_global = tla.cross_flag("phased_projected_global", mode=0)
    projected_local = tla.cross_flag("phased_projected_local", mode=2)

    tokens = x.origin_shape[0]
    full_groups = tokens // 256
    total_groups = full_groups + (1 if padded else 0)
    columns = _dt_columns_for_block(block, cube_blocks, 256)
    qr_workers = cube_blocks // 4 * 6
    super_groups = 16
    super_chunks = (total_groups + super_groups - 1) // super_groups
    qa_panel_n = 224 if (mode == 2 or (cube_blocks == 32 and mode == 1)) else (128 if cube_blocks == 28 else 112)
    qa_panel_k = 512 if (cube_blocks == 28 or mode >= 1) else 1024
    chunk_groups = 2 if cube_blocks == 28 else 4
    qb_layout = tla.make_layout_with_tag((256, 128), fp8, tla.arch.nZ)
    qb_scale_layout = tla.make_layout_with_tag((8, 128), e8m0, tla.arch.nNMxScale)

    with tla.cube():
        first_workspace = (a_ptr, sa_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, b_l0_ptr + 32768)
        for sc in tla.range(super_chunks):
            g0 = sc * super_groups
            rem_full = full_groups - g0
            sc_full = super_groups if rem_full > super_groups else (rem_full if rem_full > 0 else 0)
            has_sc_tail = tla.const_expr(padded) and (sc + 1 == super_chunks)
            sc_total = sc_full + (1 if has_sc_tail else 0)

            if tla.const_expr(mode >= 1):
                m_tiles_sc = sc_full * 2 + ((1 if single_tail else 2) if has_sc_tail else 0)
                if sc_total == 1:
                    _phased_first_2m_chunk(
                        g0 * 2, m_tiles_sc, x, sx, projections, first_weight, first_scale,
                        accum, first_workspace, gates, acc_mutex, l1_reuse, projected_global, projected_local,
                        qa_panel_n, qa_panel_k,
                    )
                    # Drain the final phase-1 MTE1 wave (am1/bm1) before QB preload reuses L1 b_ptr.
                    gates[2].lock(pipe=tla.pipes.MTE2)
                    gates[2].unlock(pipe=tla.pipes.MTE2)
                    gates[3].lock(pipe=tla.pipes.MTE2)
                    gates[3].unlock(pipe=tla.pipes.MTE2)
                    if tla.const_expr(padded):
                        _phased_cube_qb_group(
                            0, 1, full_groups, tokens - full_groups * 256, qr8, sqr, q, weight, sw,
                            a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
                            rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
                            a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
                            qr_local0, qr_local1, qr_global0, qr_global1, qr_free0, qr_free1,
                            block, columns, cube_blocks, True, single_tail, sc + 1 < super_chunks,
                        )
                    else:
                        _phased_cube_qb_group(
                            0, 1, g0, 256, qr8, sqr, q, weight, sw,
                            a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
                            rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
                            a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
                            qr_local0, qr_local1, qr_global0, qr_global1, qr_free0, qr_free1,
                            block, columns, cube_blocks, False, False, sc + 1 < super_chunks,
                        )
                else:
                    mc0 = chunk_groups * 2 if m_tiles_sc > chunk_groups * 2 else m_tiles_sc
                    _phased_first_2m_chunk(
                        g0 * 2, mc0, x, sx, projections, first_weight, first_scale,
                        accum, first_workspace, gates, acc_mutex, l1_reuse, projected_global, projected_local,
                        qa_panel_n, qa_panel_k,
                    )
                    rem_mc = m_tiles_sc - mc0
                    if rem_mc > 0:
                        _phased_first_2m_chunk(
                            g0 * 2 + mc0, rem_mc, x, sx, projections, first_weight, first_scale,
                            accum, first_workspace, gates, acc_mutex, l1_reuse, projected_global, projected_local,
                            qa_panel_n, qa_panel_k,
                        )
                    # Drain the final phase-1 MTE1 wave (am1/bm1) before QB preload reuses L1 b_ptr.
                    gates[2].lock(pipe=tla.pipes.MTE2)
                    gates[2].unlock(pipe=tla.pipes.MTE2)
                    gates[3].lock(pipe=tla.pipes.MTE2)
                    gates[3].unlock(pipe=tla.pipes.MTE2)
                    for stage in tla.range_constexpr(5):
                        panel = tla.make_tensor(b_ptr + stage * 32768, qb_layout)
                        scale = tla.make_tensor(sb_ptr + stage * 1024, qb_scale_layout)
                        _prefetch_packed_qb(weight, sw, panel, scale, qb_layout, qb_gates[stage], block, stage, 128, 256)
                    qb_cg0 = 1 if (sc_full == 1 or (cube_blocks == 32 and sc_full <= 4) or (cube_blocks == 28 and sc_total == 2)) else (2 if cube_blocks == 28 else 4)
                    qb_cg1_full = sc_full - qb_cg0
                    _relay_vector_panel(qr_local0, qr_global0)
                    tla.cross_core_wait_flag(qr_global0, tla.pipes.MTE2)
                    _phased_flat_qb_part(
                        g0, qb_cg0, qr8, sqr, q, weight, sw,
                        a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
                        rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
                        a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
                        block, cube_blocks, block,
                    )
                    _relay_vector_panel(qr_local1, qr_global1)
                    tla.cross_core_wait_flag(qr_global1, tla.pipes.MTE2)
                    tail_wrap_nt = block if has_sc_tail else -1
                    if qb_cg1_full > 0:
                        _phased_flat_qb_part(
                            g0 + qb_cg0, qb_cg1_full, qr8, sqr, q, weight, sw,
                            a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
                            rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
                            a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
                            block, cube_blocks, tail_wrap_nt,
                        )
                    if has_sc_tail:
                        _phased_flat_qb_tail(
                            full_groups, tokens - full_groups * 256, qr8, sqr, q, weight, sw,
                            a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
                            rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
                            a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
                            block, columns, cube_blocks, single_tail, sc + 1 < super_chunks,
                        )
                    elif sc + 1 < super_chunks:
                        if block % 4 == 3:
                            tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=0)
                            tla.cross_core_wait_flag(exchange_next, tla.pipes.FIX, aiv_id=1)
            else:
                for lg_m0_f in tla.range(sc_full):
                    _phased_first_1m_group(
                        lg_m0_f, g0 + lg_m0_f, 256, x, sx, projections, first_weight, first_scale,
                        accum, first_workspace, gates, acc_mutex, l1_reuse, projected_global, projected_local,
                        block, qa_panel_n, qa_panel_k, False,
                    )
                if has_sc_tail:
                    _phased_first_1m_group(
                        sc_full, full_groups, tokens - full_groups * 256, x, sx, projections, first_weight, first_scale,
                        accum, first_workspace, gates, acc_mutex, l1_reuse, projected_global, projected_local,
                        block, qa_panel_n, qa_panel_k, True,
                    )
                for lg_m0_qb in tla.range(sc_full):
                    _phased_cube_qb_group(
                        lg_m0_qb, sc_total, g0 + lg_m0_qb, 256, qr8, sqr, q, weight, sw,
                        a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
                        rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
                        a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
                        qr_local0, qr_local1, qr_global0, qr_global1, qr_free0, qr_free1,
                        block, columns, cube_blocks, False, False, (lg_m0_qb + 1 < sc_total) or (sc + 1 < super_chunks),
                    )
                if has_sc_tail:
                    _phased_cube_qb_group(
                        sc_full, sc_total, full_groups, tokens - full_groups * 256, qr8, sqr, q, weight, sw,
                        a_ptr, sa_ptr, b_ptr, sb_ptr, a0_l0_ptr, a1_l0_ptr, b_l0_ptr, accum,
                        rope_bf16, exchange, exchange_next, held_a, qr_suffix, l1_reuse,
                        a0_slots, a1_slots, b_slots, qb_gates, qb_c_gates,
                        qr_local0, qr_local1, qr_global0, qr_global1, qr_free0, qr_free1,
                        block, columns, cube_blocks, True, single_tail, sc + 1 < super_chunks,
                    )

            if sc + 1 < super_chunks:
                tla.sync_all()

    with tla.vector():
        _use_instruction_saturation()
        sub = tla.arch.sub_block_idx()
        worker = (block // 4 * 3 + block % 4) * 2 + sub
        loading = tla.mutex("norm_input", id=0)
        writing = tla.mutex("norm_output", id=1)
        qr_writes = (writing, tla.mutex("qr_tail_write", id=11))
        gamma_gate = tla.mutex("qr_split_gamma", id=10)
        gamma = tla.recast_ptr(sin_ptr, dtype=tla.BFloat16)
        if block % 4 != 3:
            gamma_gate.lock(pipe=tla.pipes.MTE2)
            tla.copy(_ub_row(gamma, 1280), _ub_row(gamma_qr.ptr, 1280))
            gamma_gate.unlock(pipe=tla.pipes.MTE2)

        for sc in tla.range(super_chunks):
            g0 = sc * super_groups
            rem_full = full_groups - g0
            sc_full = super_groups if rem_full > super_groups else (rem_full if rem_full > 0 else 0)
            has_sc_tail = tla.const_expr(padded) and (sc + 1 == super_chunks)
            sc_total = sc_full + (1 if has_sc_tail else 0)

            if tla.const_expr(mode >= 1):
                if sc_total == 1:
                    if block % 4 != 3:
                        tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        if tla.const_expr(padded):
                            _phased_vec_qr(
                                0, full_groups, tokens - full_groups * 256, projections, qr, qr8, sqr_output,
                                worker, qr_workers, loading, qr_writes, rope_bf16,
                                gamma, gamma_gate, qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                                True, single_tail,
                            )
                            if block % 2 == 0:
                                _phased_vec_kv(
                                    full_groups, tokens - full_groups * 256, projections, sin, cos, indices, cache, gamma_kv,
                                    block, sub, loading, writing, rope_bf16, vector_group_reuse,
                                    cube_blocks, True, single_tail,
                                )
                        else:
                            _phased_vec_qr(
                                0, g0, 256, projections, qr, qr8, sqr_output,
                                worker, qr_workers, loading, qr_writes, rope_bf16,
                                gamma, gamma_gate, qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                                False, False,
                            )
                            if block % 2 == 0:
                                _phased_vec_kv(
                                    g0, 256, projections, sin, cos, indices, cache, gamma_kv,
                                    block, sub, loading, writing, rope_bf16, vector_group_reuse,
                                    cube_blocks, False, False,
                                )
                    else:
                        tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        if tla.const_expr(padded):
                            _phased_vec_rope(
                                0, full_groups, tokens - full_groups * 256, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
                                exchange, exchange_next, table_mutex, output_mutex, block, sub,
                                qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                                cube_blocks, True, single_tail,
                            )
                        else:
                            _phased_vec_rope(
                                0, g0, 256, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
                                exchange, exchange_next, table_mutex, output_mutex, block, sub,
                                qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                                cube_blocks, False, False,
                            )
                else:
                    qb_cg0 = 1 if (sc_full == 1 or (cube_blocks == 32 and sc_full <= 4) or (cube_blocks == 28 and sc_total == 2)) else (2 if cube_blocks == 28 else 4)
                    qb_cg1_full = sc_full - qb_cg0
                    if block % 4 != 3:
                        for lg_qr in tla.range(sc_full):
                            if lg_qr == 0 or (sc_total > chunk_groups and lg_qr == chunk_groups):
                                tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                            _phased_flat_qr_step(
                                g0 + lg_qr, 256, projections, qr, qr8, sqr_output, worker, qr_workers,
                                loading, qr_writes, rope_bf16, gamma, gamma_gate, vector_group_reuse,
                                False, False,
                            )
                            if lg_qr + 1 == qb_cg0:
                                _publish_vector_panel(qr_local0)
                        if has_sc_tail:
                            if sc_full == 0 or (sc_total > chunk_groups and sc_full == chunk_groups):
                                tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                            _phased_flat_qr_step(
                                full_groups, tokens - full_groups * 256, projections, qr, qr8, sqr_output, worker, qr_workers,
                                loading, qr_writes, rope_bf16, gamma, gamma_gate, vector_group_reuse,
                                True, single_tail,
                            )
                        _publish_vector_panel(qr_local1)
                        if block % 2 == 0:
                            for lg_kv in tla.range(sc_full):
                                _phased_vec_kv(
                                    g0 + lg_kv, 256, projections, sin, cos, indices, cache, gamma_kv,
                                    block, sub, loading, writing, rope_bf16, vector_group_reuse,
                                    cube_blocks, False, False,
                                )
                            if has_sc_tail:
                                _phased_vec_kv(
                                    full_groups, tokens - full_groups * 256, projections, sin, cos, indices, cache, gamma_kv,
                                    block, sub, loading, writing, rope_bf16, vector_group_reuse,
                                    cube_blocks, True, single_tail,
                                )
                    else:
                        tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        _publish_vector_panel(qr_local0)
                        if sc_total > chunk_groups:
                            tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        _publish_vector_panel(qr_local1)
                        for sub_idx in tla.range_constexpr(2):
                            if sub == sub_idx:
                                tla.cross_core_set_flag(exchange_next, tla.pipes.MTE3, aiv_id=sub_idx)
                                _phased_flat_rope_part(
                                    g0, qb_cg0, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
                                    exchange, exchange_next, table_mutex, output_mutex, block, cube_blocks, sub_idx,
                                )
                                if qb_cg1_full > 0:
                                    _phased_flat_rope_part(
                                        g0 + qb_cg0, qb_cg1_full, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
                                        exchange, exchange_next, table_mutex, output_mutex, block, cube_blocks, sub_idx,
                                    )
                                if has_sc_tail:
                                    _phased_flat_rope_tail(
                                        full_groups, tokens - full_groups * 256, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
                                        exchange, exchange_next, table_mutex, output_mutex, block, cube_blocks, sub_idx, single_tail,
                                    )
            else:
                if block % 4 != 3:
                    for lg_m0_qr in tla.range(sc_full):
                        tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        _phased_vec_qr(
                            lg_m0_qr, g0 + lg_m0_qr, 256, projections, qr, qr8, sqr_output,
                            worker, qr_workers, loading, qr_writes, rope_bf16,
                            gamma, gamma_gate, qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                            False, False,
                        )
                        if block % 2 == 0:
                            _phased_vec_kv(
                                g0 + lg_m0_qr, 256, projections, sin, cos, indices, cache, gamma_kv,
                                block, sub, loading, writing, rope_bf16, vector_group_reuse,
                                cube_blocks, False, False,
                            )
                    if has_sc_tail:
                        tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        _phased_vec_qr(
                            sc_full, full_groups, tokens - full_groups * 256, projections, qr, qr8, sqr_output,
                            worker, qr_workers, loading, qr_writes, rope_bf16,
                            gamma, gamma_gate, qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                            True, single_tail,
                        )
                        if block % 2 == 0:
                            _phased_vec_kv(
                                full_groups, tokens - full_groups * 256, projections, sin, cos, indices, cache, gamma_kv,
                                block, sub, loading, writing, rope_bf16, vector_group_reuse,
                                cube_blocks, True, single_tail,
                            )
                else:
                    for lg_m0_rp in tla.range(sc_full):
                        tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        _phased_vec_rope(
                            lg_m0_rp, g0 + lg_m0_rp, 256, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
                            exchange, exchange_next, table_mutex, output_mutex, block, sub,
                            qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                            cube_blocks, False, False,
                        )
                    if has_sc_tail:
                        tla.cross_core_wait_flag(projected_local, tla.pipes.MTE2)
                        _phased_vec_rope(
                            sc_full, full_groups, tokens - full_groups * 256, q, sin, cos, sin_ptr, cos_ptr, rope_bf16,
                            exchange, exchange_next, table_mutex, output_mutex, block, sub,
                            qr_local0, qr_local1, qr_free0, qr_free1, vector_group_reuse,
                            cube_blocks, True, single_tail,
                        )

            if sc + 1 < super_chunks:
                tla.sync_all()


def _model_inputs(
    x, descale_x, wqa, wqb, wkv, sa, sb, skv, gamma_qr, gamma_kv, sin, cos, index, cache,
    *, check_unique=True,
):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("x must have shape [T,5120] with T > 0")
    tokens = x.shape[0]
    device = x.device
    if device.type != "npu":
        raise ValueError("attn_prologue requires an Ascend NPU tensor")
    specs = (
        ("x", x, (tokens, 5120), _FP8),
        ("descale_x", descale_x, (tokens, 80, 2), _E8M0),
        ("wqa", wqa, (1280, 5120), _FP8),
        ("wqb", wqb, (32768, 1280), _FP8),
        ("wkv", wkv, (512, 5120), _FP8),
        ("sa", sa, (1280, 80, 2), _E8M0),
        ("sb", sb, (32768, 20, 2), _E8M0),
        ("skv", skv, (512, 80, 2), _E8M0),
        ("gamma_qr", gamma_qr, (1280,), torch.bfloat16),
        ("gamma_kv", gamma_kv, (512,), torch.bfloat16),
        ("sin", sin, (tokens, 1, 1, 64), torch.float32),
        ("cos", cos, (tokens, 1, 1, 64), torch.float32),
        ("index", index, (tokens,), torch.int64),
        ("cache", cache, None, _FP8),
    )
    for name, tensor, shape, dtype in specs:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        valid_shape = valid_kv_cache_shape(tensor.shape) if shape is None else tuple(tensor.shape) == shape
        if not valid_shape or tensor.device != device:
            expected = f"[P,B,1,{KV_CACHE_ROW_BYTES}] with P and B positive" if shape is None else shape
            raise ValueError(f"{name} must have shape {expected} on {device}")
        if not tensor.is_contiguous() or tensor.storage_offset() or torch_npu.get_npu_format(tensor) not in (0, 2):
            raise ValueError(f"{name} must use contiguous ND storage at offset 0")
    backing = cache.untyped_storage().data_ptr()
    if any(tensor.untyped_storage().data_ptr() == backing for _, tensor, _, _ in specs[:-1]):
        raise ValueError("cache may not share storage with a read-only input")

    if check_unique:
        cache_slots = cache.shape[0] * cache.shape[1]
        valid = [slot for slot in index.tolist() if 0 <= slot < cache_slots]
        if len(set(valid)) != len(valid):
            raise ValueError("cache index must be unique among valid slots")
    return tokens


def _dt_workspace_rows(tokens):
    return (tokens + 127) // 128 * 128


def _use_dt_pipeline(tokens, cube_blocks):
    # DT pipeline covers all positive token counts on 28- and 32-block Ascend 950DT grids.
    return cube_blocks in (28, 32) and tokens >= 1


def _dt_phased_mode(tokens, cube_blocks):
    if cube_blocks == 32:
        return 1 if tokens >= 768 else 0
    if tokens >= 2560:
        return 2
    return 1 if tokens >= 512 else 0


@lru_cache(maxsize=128)
def _contracts(tokens, *, fused=False):
    work_tokens = _dt_workspace_rows(tokens) if fused else tokens
    if fused and tokens <= 128:
        m_pad = (tokens + 15) // 16 * 16
        work_tokens = m_pad
        aligned = 128
    else:
        aligned = (work_tokens + 15) // 16 * 16
    q_rows = (tokens + 15) // 16 * 16
    row, col = tla.arch.RowMajor, tla.arch.ColumnMajor
    scale_a, scale_b = tla.arch.RowMajorMxScaleA, tla.arch.ColMajorMxScaleB
    bf16, f32 = tla.BFloat16, tla.Float32
    f8, e8m0 = tla.Float8E4M3FN, tla.Float8E8M0
    # Physical storage shape and logical TLA shape are both explicit for scaled MX operands.
    return {
        "x8": ((tokens, 5120), torch.uint8, row, (tokens, 5120), f8),
        "sx_mx": ((tokens, 160), torch.uint8, scale_a, (tokens, 160), e8m0),
        "wa": ((1792 * 5120,), torch.uint8, row, (1792 * 5120,), f8) if fused else
              ((1792, 5120), torch.uint8, col, (5120, 1792), f8),
        "sa": ((1792, 160), torch.uint8, scale_b, (160, 1792), e8m0),
        "projections": ((work_tokens, 1792), torch.bfloat16, row, (work_tokens, 1792), bf16),
        "gamma_qr": ((1, 1280), torch.bfloat16, row, (1, 1280), bf16),
        "gamma_kv": ((1, 512), torch.bfloat16, row, (1, 512), bf16),
        "sin": ((tokens, 64), torch.float32, row, (tokens, 64), f32),
        "cos": ((tokens, 64), torch.float32, row, (tokens, 64), f32),
        "index": ((tokens,), torch.int64, row, (tokens,), tla.Int64),
        "qr": ((work_tokens, 1280), torch.bfloat16, row, (work_tokens, 1280), bf16),
        "qr8": ((aligned, 1280), torch.uint8, row, (aligned, 1280), f8),
        "sqr": ((aligned, 20), torch.int16, row, (aligned, 20), tla.UInt16),
        "sqr_mx": ((aligned, 40), torch.uint8, scale_a, (aligned, 40), e8m0),
        # Bind the cache's actual shape. The compile-only fixture needs one row.
        "cache": ((1, KV_CACHE_ROW_BYTES), torch.uint8, row, None, f8),
        "wb": ((32768 * 1280,), torch.uint8, row, (32768 * 1280,), f8),
        "sb": ((32768, 40), torch.uint8, scale_b, (40, 32768), e8m0),
        "q": ((q_rows, 32768), torch.bfloat16, row, (q_rows, 32768), bf16),
    }


def _bind_tensor(tensor, contract):
    _, _, layout, shape, dtype = contract
    if shape is None:
        shape = tuple(tensor.shape)
    return from_dlpack(tensor, layout_tag=layout, origin_shape=shape, element_type=dtype).mark_layout_dynamic()


def _bind(tensors, contracts):
    return {name: _bind_tensor(tensor, contracts[name]) for name, tensor in tensors.items()}


def _launch_specs(tokens, *, fused=False, cube_blocks=32):
    first = ("x8", "wa", "sx_mx", "sa")
    finish = ("qr8", "wb", "sqr_mx", "sb", "sin", "cos", "q", "projections",
              "gamma_qr", "gamma_kv", "index", "qr", "sqr", "cache")
    if fused:
        if tokens <= 128:
            core = _attn_prologue_dt_single
        elif tokens <= 256:
            core = _attn_prologue_dt_grouped
        else:
            core = _attn_prologue_dt_phased
        return core, first + finish
    core = _attn_prologue_small if tokens <= _QB_TOKEN_TILE else _attn_prologue_paired
    return core, first + finish


def _use_small_qb(tokens, cube_blocks):
    return 81 <= tokens <= 96 and cube_blocks == _SMALL_QB_CUBE_BLOCKS


def _artifacts(bindings, specs, tokens, device_index=None, *, small_qb, cube_blocks, collect_errors=False):
    errors = []
    artifacts = []
    with _COMPILE_LOCK:
        for kernel, operands in specs:
            if kernel is _attn_prologue_small:
                specialization = (small_qb,)
            elif kernel is _attn_prologue_paired:
                specialization = ()
            elif kernel is _attn_prologue_dt_single:
                specialization = (cube_blocks, (tokens + 15) // 16 * 16)
            elif kernel is _attn_prologue_dt128:
                specialization = (cube_blocks,)
            elif kernel is _attn_prologue_dt_phased:
                tail = tokens % 256
                tail_kind = 0 if tail == 0 else (1 if tail <= 128 else 2)
                specialization = (cube_blocks, _dt_phased_mode(tokens, cube_blocks), tail_kind)
            elif kernel is _attn_prologue_dt_grouped:
                tail = tokens % 256
                specialization = ((tokens + 255) // 256, tail != 0, 0 < tail <= 128, cube_blocks)
            else:
                raise ValueError(f"unexpected attention prologue kernel: {kernel}")
            # CATLASS 2.3 pins the lazily loaded executor to one NPU.
            key = (device_index, id(kernel), specialization)
            if key not in _ARTIFACTS:
                try:
                    _ARTIFACTS[key] = tla.compile(kernel, *(bindings[name] for name in operands), *specialization)
                except Exception as exc:
                    if not collect_errors:
                        raise
                    errors.append(f"{operands}: {type(exc).__name__}: {exc}")
                    continue
            artifacts.append(_ARTIFACTS[key])
        if errors:
            raise RuntimeError("\n\n".join(errors))
        return tuple(artifacts)


def compile_for_contract(tokens, *, cube_blocks=_SMALL_QB_CUBE_BLOCKS, dt=False):
    """Compile the dynamic operand contracts without launching any NPU operators."""
    if tokens < 1:
        raise ValueError("T must be positive")
    if dt and not _use_dt_pipeline(tokens, cube_blocks):
        raise ValueError("the DT contract requires a tuned shape for the selected Cube group count")
    contracts = _contracts(tokens, fused=dt)
    tensors = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype, *_rest) in contracts.items()}
    artifacts = _artifacts(
        _bind(tensors, contracts), (_launch_specs(tokens, fused=dt, cube_blocks=cube_blocks),), tokens,
        small_qb=_use_small_qb(tokens, cube_blocks), cube_blocks=cube_blocks, collect_errors=True,
    )
    return [str(artifact.kernel_binary_path) for artifact in artifacts]


@lru_cache(maxsize=None)
def _core_counts(device):
    properties = torch.npu.get_device_properties(device)
    vector = int(properties.vector_core_num)
    cube_blocks = min(int(properties.cube_core_num), vector // 2)
    # The mixed kernels assign RoPE by N-tile parity. Use an even stride.
    cube_blocks -= cube_blocks % 2
    if cube_blocks < 2:
        raise RuntimeError("attn_prologue requires at least two usable Cube/Vector groups")
    return cube_blocks, vector


def _pack_nz_panels(weight, panel_n):
    outputs, reduction = weight.shape
    return (
        weight.view(torch.uint8)
        .reshape(outputs // panel_n, panel_n, reduction // 32, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(-1)
    )


def _pack_small_qb(weight):
    # Full heads first, then the aligned direct and RoPE tail tiles by width.
    # Keep this order in sync with _qb_tail_position.
    primary = 56 * 512
    heads = weight[primary:].view(torch.uint8).reshape(8, 512, 1280)
    direct128 = torch.cat([heads[h, :128] for h in (0, 3)] + [heads[h, :384] for h in (2, 5, 6, 7)])
    rope128 = torch.cat([heads[h, 384:] for h in (1, 2, 4, 5, 6, 7)])
    direct192 = torch.cat([heads[h, 128:320] for h in (0, 3)] + [heads[h, :384] for h in (1, 4)])
    rope192 = torch.cat([heads[h, 320:] for h in (0, 3)])
    return torch.cat((
        _pack_nz_panels(weight[:primary], 512),
        _pack_nz_panels(direct128, 128),
        _pack_nz_panels(rope128, 128),
        _pack_nz_panels(direct192, 192),
        _pack_nz_panels(rope192, 192),
    ))


def _pack_first_weights(wqa, wkv, first_panel):
    weights = torch.cat((wqa.view(torch.uint8), wkv.view(torch.uint8)), dim=0)
    return _pack_nz_panels(weights, first_panel) if first_panel else weights


@dataclass
class _PackedWeights:
    owners: tuple
    versions: tuple
    stream_id: int
    event: object | None = None
    first: dict = field(default_factory=dict)
    qb: dict = field(default_factory=dict)
    scales: object | None = None


def _forget_weights(device_index, owner):
    lock = _PACK_LOCK
    if lock is None or _PACKED_WEIGHTS is None:
        return
    with lock:
        entry = _PACKED_WEIGHTS.get(device_index)
        if entry is not None and any(owner is ref_ for ref_ in entry.owners):
            del _PACKED_WEIGHTS[device_index]


def _pack_stream_for_device(device):
    device_index = device.index
    stream = _PACK_STREAMS.get(device_index)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _PACK_STREAMS[device_index] = stream
    return stream


def _materialize_packed_weights(entry, weights, pack_stream, *, small_qb, first_panel, qb_panel, sync_host):
    wqa, wqb, wkv, sa, skv = weights
    qb_layout = (small_qb, qb_panel)
    need_first = first_panel not in entry.first
    need_qb = qb_layout not in entry.qb
    need_scales = entry.scales is None
    if not (need_first or need_qb or need_scales):
        return entry.first[first_panel], entry.qb[qb_layout], entry.scales
    with torch.npu.stream(pack_stream):
        if need_first:
            entry.first[first_panel] = _pack_first_weights(wqa, wkv, first_panel)
        if need_qb:
            entry.qb[qb_layout] = _pack_small_qb(wqb) if small_qb else _pack_nz_panels(wqb, qb_panel)
        if need_scales:
            entry.scales = torch.cat(
                (sa.view(torch.uint8).reshape(1280, 160), skv.view(torch.uint8).reshape(512, 160)), dim=0,
            )
        if sync_host:
            pack_stream.synchronize()
            entry.event = None
        elif entry.owners:
            event = entry.event
            if event is None:
                event = torch.npu.Event()
                entry.event = event
            event.record(pack_stream)
    return entry.first[first_panel], entry.qb[qb_layout], entry.scales


def _cached_weights(weights, stream, *, small_qb, first_panel, qb_panel, capturing):
    device = stream.device
    device_index = device.index
    if any(torch.is_inference(weight) for weight in weights):
        # Inference tensors have no version counter and are not retained in _PACKED_WEIGHTS;
        # pack on the capture stream when capturing so the graph owns the packed buffers.
        entry = _PackedWeights((), (), stream.stream_id)
        return _materialize_packed_weights(
            entry, weights, stream, small_qb=small_qb, first_panel=first_panel,
            qb_panel=qb_panel, sync_host=False,
        )

    versions = tuple(weight._version for weight in weights)
    # Cache packed weight tensors on the global allocator so graph captures never
    # retain pointers into another graph's private memory pool. When capturing,
    # pack eagerly on a dedicated utility stream and synchronize that stream.
    with _PACK_LOCK:
        entry = _PACKED_WEIGHTS.get(device_index)
        if (entry is None or entry.versions != versions
                or any(owner() is not weight for owner, weight in zip(entry.owners, weights, strict=True))):
            forget = partial(_forget_weights, device_index)
            pack_stream = _pack_stream_for_device(device) if capturing else stream
            entry = _PackedWeights(tuple(ref(weight, forget) for weight in weights), versions, pack_stream.stream_id)
            packed = _materialize_packed_weights(
                entry, weights, pack_stream, small_qb=small_qb, first_panel=first_panel,
                qb_panel=qb_panel, sync_host=capturing,
            )
            _PACKED_WEIGHTS[device_index] = entry
            return packed
        qb_layout = (small_qb, qb_panel)
        if first_panel not in entry.first or qb_layout not in entry.qb or entry.scales is None:
            pack_stream = _pack_stream_for_device(device) if capturing else stream
            if not capturing and entry.event is not None and entry.stream_id != stream.stream_id:
                stream.wait_event(entry.event)
                entry.event = None
            packed = _materialize_packed_weights(
                entry, weights, pack_stream, small_qb=small_qb, first_panel=first_panel,
                qb_panel=qb_panel, sync_host=capturing,
            )
            if pack_stream.stream_id != entry.stream_id and not capturing:
                entry.stream_id = pack_stream.stream_id
            return packed
        if entry.event is not None and (capturing or entry.stream_id != stream.stream_id):
            if capturing:
                entry.event.synchronize()
                entry.event = None
            else:
                stream.wait_event(entry.event)
                entry.event = None
        return entry.first[first_panel], entry.qb[qb_layout], entry.scales


_PACK_TWO_U64 = struct.Struct("<2Q").pack_into
_PACK_ONE_U64 = struct.Struct("<Q").pack_into


def _payload_template(artifact, tensors, contracts, operands):
    template = _PAYLOAD_TEMPLATES.get(artifact)
    if template is None:
        bound = _bind(tensors, contracts)
        template = bytes(artifact.execution_args.generate_launch_payload(tuple(bound[name] for name in operands)))
        _PAYLOAD_TEMPLATES[artifact] = template
    return template


def _build_payload(template, ordered_tensors, tokens, work_tokens, aligned, q_rows, cache_rows, *, fused):
    buf = bytearray(template)
    pack2 = _PACK_TWO_U64
    pack1 = _PACK_ONE_U64
    for index, tensor in enumerate(ordered_tensors):
        ptr = tensor.data_ptr()
        pack2(buf, index * 104, ptr, ptr)
    # Operands follow ("x8", "wa", "sx_mx", "sa", "qr8", "wb", "sqr_mx", "sb",
    # "sin", "cos", "q", "projections", "gamma_qr", "gamma_kv", "index", "qr", "sqr", "cache").
    pack1(buf, 0 * 104 + 24, tokens)
    pack1(buf, 0 * 104 + 88, tokens)
    pack1(buf, 2 * 104 + 32, tokens)
    pack1(buf, 2 * 104 + 88, tokens)
    pack1(buf, 8 * 104 + 24, tokens)
    pack1(buf, 8 * 104 + 88, tokens)
    pack1(buf, 9 * 104 + 24, tokens)
    pack1(buf, 9 * 104 + 88, tokens)
    pack1(buf, 14 * 104 + 24, tokens)
    pack1(buf, 14 * 104 + 88, tokens)
    pack1(buf, 17 * 104 + 24, cache_rows)
    pack1(buf, 17 * 104 + 88, cache_rows)
    if not fused or tokens > 128:
        pack1(buf, 10 * 104 + 24, q_rows)
        pack1(buf, 10 * 104 + 88, q_rows)
    if not fused or tokens > 256:
        pack1(buf, 4 * 104 + 24, aligned)
        pack1(buf, 4 * 104 + 88, aligned)
        pack1(buf, 6 * 104 + 32, aligned)
        pack1(buf, 6 * 104 + 88, aligned)
        pack1(buf, 11 * 104 + 24, work_tokens)
        pack1(buf, 11 * 104 + 88, work_tokens)
        pack1(buf, 15 * 104 + 24, work_tokens)
        pack1(buf, 15 * 104 + 88, work_tokens)
        pack1(buf, 16 * 104 + 24, aligned)
        pack1(buf, 16 * 104 + 88, aligned)
    return bytes(buf)


def run(
    x, descale_x, wqa, wqb, wkv, sa, sb, skv, gamma_qr, gamma_kv, sin, cos, index, cache,
    *, norm_eps=_FIXED_EPS,
):
    """Return (q, qr, descale_qr) and update the specified KV cache slots in-place."""
    if norm_eps != _FIXED_EPS:
        raise ValueError(f"the model contract fixes norm_eps to {_FIXED_EPS}")
    capturing = torch_npu.npu.is_current_stream_capturing()
    tokens = _model_inputs(
        x, descale_x, wqa, wqb, wkv, sa, sb, skv, gamma_qr, gamma_kv, sin, cos, index, cache,
        check_unique=not capturing,
    )
    device = x.device
    if torch.npu.current_device() != device.index:
        raise ValueError(f"set the current Ascend device to {device} before running attn_prologue")
    stream = torch.npu.current_stream(device)
    cube, vector = _core_counts(device)
    fused = (
        _use_dt_pipeline(tokens, cube)
        and ((cube, vector) == (32, 64) or (cube == 28 and vector >= 56))
        and torch.npu.get_device_properties(device).name.startswith("Ascend950DT")
    )
    small_qb = False if fused else _use_small_qb(tokens, cube)
    contracts = _contracts(tokens, fused=fused)
    qb_panel = 128 if fused and tokens > 128 else 256
    first_panel = 0
    if fused:
        if tokens <= 128:
            first_panel = 64
        elif tokens > 256 and (_dt_phased_mode(tokens, cube) == 2 or (cube == 32 and _dt_phased_mode(tokens, cube) == 1)):
            first_panel = 224
        elif cube == 28:
            first_panel = 128
        else:
            first_panel = 112
    wa, wb, sa_packed = _cached_weights(
        (wqa, wqb, wkv, sa, skv), stream, small_qb=small_qb, first_panel=first_panel,
        qb_panel=qb_panel, capturing=capturing,
    )
    if fused and tokens <= 128:
        work_tokens = (tokens + 15) // 16 * 16
        aligned = 128
    else:
        work_tokens = _dt_workspace_rows(tokens) if fused else tokens
        aligned = (work_tokens + 15) // 16 * 16
    q_rows = (tokens + 15) // 16 * 16

    sqr = torch.empty((aligned, 20), dtype=torch.int16, device=device)
    projections = torch.empty((work_tokens, 1792), dtype=torch.bfloat16, device=device)
    qr = torch.empty((work_tokens, 1280), dtype=torch.bfloat16, device=device)
    qr8 = torch.empty((aligned, 1280), dtype=torch.uint8, device=device)
    q = torch.empty((q_rows, 32768), dtype=torch.bfloat16, device=device)
    cache_flat = cache.view(torch.uint8).view(-1, KV_CACHE_ROW_BYTES)
    tensors = {
        "x8": x.view(torch.uint8),
        "wa": wa,
        "sx_mx": descale_x.view(torch.uint8).reshape(tokens, 160),
        "sa": sa_packed,
        "qr8": qr8,
        "wb": wb,
        "sqr_mx": sqr.view(torch.uint8),
        "sb": sb.view(torch.uint8).reshape(32768, 40),
        "sin": sin.reshape(tokens, 64),
        "cos": cos.reshape(tokens, 64),
        "q": q,
        "projections": projections,
        "gamma_qr": gamma_qr.reshape(1, 1280),
        "gamma_kv": gamma_kv.reshape(1, 512),
        "index": index,
        "qr": qr,
        "sqr": sqr,
        "cache": cache_flat,
    }
    kernel, operands = _launch_specs(tokens, fused=fused, cube_blocks=cube)
    with _COMPILE_LOCK:
        if kernel is _attn_prologue_small:
            specialization = (small_qb,)
        elif kernel is _attn_prologue_paired:
            specialization = ()
        elif kernel is _attn_prologue_dt_single:
            specialization = (cube, q_rows)
        elif kernel is _attn_prologue_dt_phased:
            tail = tokens % 256
            tail_kind = 0 if tail == 0 else (1 if tail <= 128 else 2)
            specialization = (cube, _dt_phased_mode(tokens, cube), tail_kind)
        elif kernel is _attn_prologue_dt_grouped:
            tail = tokens % 256
            specialization = ((tokens + 255) // 256, tail != 0, 0 < tail <= 128, cube)
        else:
            raise ValueError(f"unexpected attention prologue kernel: {kernel}")
        key = (device.index, id(kernel), specialization)
        artifact = _ARTIFACTS.get(key)
        if artifact is None:
            bindings = _bind(tensors, contracts)
            artifact = tla.compile(kernel, *(bindings[name] for name in operands), *specialization)
            _ARTIFACTS[key] = artifact
    template = _payload_template(artifact, tensors, contracts, operands)
    ordered_tensors = tuple(tensors[name] for name in operands)
    payload = _build_payload(
        template, ordered_tensors, tokens, work_tokens, aligned, q_rows, cache_flat.shape[0], fused=fused,
    )
    _submit_raw(artifact, payload, ordered_tensors, block_num=cube)
    scale = tensors["sqr_mx"].view(torch.int8).reshape(-1, 20, 2)
    return q[:tokens].view(tokens, 64, 512), qr[:tokens], scale[:tokens]


attn_prologue = run
