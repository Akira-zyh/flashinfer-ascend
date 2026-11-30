"""attn_epilogue (T, NG*8*512) -> (T, 5120) on Ascend 950DT, CATLASS Python DSL.

Two implementations of the same operator live here:

  * ``_run_fused``  - one MIX kernel (1 AIC : 2 AIV) holding the whole pipeline
    (inverse RoPE + MXFP8 quantize of A, MX GEMM vs WoA, quantize of Y, MX GEMM
    vs WoB) in a single launch with funnel cross-core handoff.  Requires the
    whole M extent to fit one cube row tile (T <= 128).
  * ``_run_seq``    - the generic four kernel pipeline, valid for any T.

``run`` dispatches on T.  Both paths are bit exact against the sample oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import catlass.tla as tla
from catlass.params import RoundMode
from catlass.tla_ast_decorators import _internal_frontend_max as _smax
from catlass.tla_ast_decorators import _internal_frontend_min as _smin

from dataclasses import dataclass

import torch

import catlass.tla as tla

from catlass.params import RoundMode

from catlass.tla.runtime import from_dlpack

MX_SCALE_GROUP_NUM = 32

VL = 64

HEAD = 512

ROPE_DIM = 64

K_A = 4096

N1 = 1024

BM = 128

OUT = 5120

CHUNKS_PER_HEAD = HEAD // VL

CHUNKS_PER_ROW = K_A // VL

TAIL_CHUNK = CHUNKS_PER_HEAD - 1

Q_ROWS_PER_ITER = 2

_LOAD_UNPACK16 = tla.params.NormalLoadParams(
    load_dist=tla.params.LoadDist.DIST_UNPACK_B16
)

FP8 = tla.Float8E4M3FN

@dataclass(frozen=True)
class RopeQuantTiling:
    ng: tla.Constexpr[int] = 8

@dataclass(frozen=True)
class QuantTiling:
    ng: tla.Constexpr[int] = 8

@dataclass(frozen=True)
class MxPipelinedTiling:
    bm: tla.Constexpr[int] = 128
    bn: tla.Constexpr[int] = 128
    bk: tla.Constexpr[int] = 128
    sm: tla.Constexpr[int] = 8
    sn: tla.Constexpr[int] = 8
    groups: tla.Constexpr[int] = 1

@tla.kernel
def mx_gemm_pipelined(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[MxPipelinedTiling],
) -> None:
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype

    c0 = 0
    c1 = 1
    bm = _tiling.bm
    bn = _tiling.bn
    bk = _tiling.bk
    sm = _tiling.sm
    sn = _tiling.sn
    bkg = bk // MX_SCALE_GROUP_NUM

    groups = _tiling.groups
    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    nk = (gm_a.origin_shape[1] + bk - 1) // bk

    l1a0 = tla.allocate(bm * bk, dtype_a, tla.AddressSpace.l1, 512)
    l1a1 = tla.allocate(bm * bk, dtype_a, tla.AddressSpace.l1, 512)
    l1b0 = tla.allocate(bk * bn, dtype_b, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(bk * bn, dtype_b, tla.AddressSpace.l1, 512)
    l1sa0 = tla.allocate(bm * bkg, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sa1 = tla.allocate(bm * bkg, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb0 = tla.allocate(bkg * bn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb1 = tla.allocate(bkg * bn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(bm * bk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(bk * bn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)

    ab_ready0 = tla.flag("ab_ready0", tla.pipes.MTE2, tla.pipes.MTE1, id=0)
    ab_ready1 = tla.flag("ab_ready1", tla.pipes.MTE2, tla.pipes.MTE1, id=1)
    l1_avail0 = tla.flag("l1_avail0", tla.pipes.MTE1, tla.pipes.MTE2, id=2)
    l1_avail1 = tla.flag("l1_avail1", tla.pipes.MTE1, tla.pipes.MTE2, id=3)
    l0_ready = tla.flag("l0_ready", tla.pipes.MTE1, tla.pipes.CUBE, id=4)
    l0_avail = tla.flag("l0_avail", tla.pipes.CUBE, tla.pipes.MTE1, id=5)

    per_g = nm * nn
    total = groups * per_g

    with tla.cube():
        for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
            grp = task // per_g
            rem = task % per_g
            mt = rem // nn
            nt = rem % nn
            if mt < nm and nt < nn:
                # Fold the group into the global tile indices: A / scale-A / C are
                # stacked as groups * nm tiles of bm rows, B / scale-B as
                # groups * nn tiles of bn columns.
                mt = grp * nm + mt
                nt = grp * nn + nt
                # C is laid out as (m rows, groups * n cols): the group only
                # shifts the column tile, the row tile stays group-local.
                og = tla.tile_view(
                    gm_c,
                    tla.make_shape(bm, bn),
                    tla.make_coord(mt - grp * nm, nt),
                )
                l0_c = tla.make_tensor_like(l0c, og)

                tla.set_flag(l1_avail0)
                tla.set_flag(l1_avail1)
                tla.set_flag(l0_avail)

                # Prologue: K tile 0 into stage 0, so the first turn already has
                # a tile waiting while it issues the prefetch of tile 1.
                ga0 = tla.tile_view(
                    gm_a, tla.make_shape(bm, bk), tla.make_coord(mt, c0)
                )
                gb0 = tla.tile_view(
                    gm_b, tla.make_shape(bk, bn), tla.make_coord(c0, nt)
                )
                gsa0 = tla.tile_view(
                    gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, c0)
                )
                gsb0 = tla.tile_view(
                    gm_sb, tla.make_shape(bkg, bn), tla.make_coord(c0, nt)
                )
                tla.wait_flag(l1_avail0)
                tla.copy(
                    tla.make_tensor(
                        l1a0,
                        tla.make_layout_with_tag((bm, bk), dtype_a, tla.arch.zN),
                    ),
                    ga0,
                )
                tla.copy(
                    tla.make_tensor_like(l1sa0, gsa0, tla.arch.zZMxScale), gsa0
                )
                tla.copy(
                    tla.make_tensor(
                        l1b0,
                        tla.make_layout_with_tag((bk, bn), dtype_b, tla.arch.nZ),
                    ),
                    gb0,
                )
                tla.copy(
                    tla.make_tensor_like(l1sb0, gsb0, tla.arch.nNMxScale), gsb0
                )
                tla.set_flag(ab_ready0)

                l1_phase = tla.as_numeric(c0)
                for kb in tla.range(c0, nk, c1):
                    if kb + c1 < nk:
                        if l1_phase == c0:
                            ga_n1 = tla.tile_view(
                                gm_a,
                                tla.make_shape(bm, bk),
                                tla.make_coord(mt, kb + c1),
                            )
                            gb_n1 = tla.tile_view(
                                gm_b,
                                tla.make_shape(bk, bn),
                                tla.make_coord(kb + c1, nt),
                            )
                            gsa_n1 = tla.tile_view(
                                gm_sa,
                                tla.make_shape(bm, bkg),
                                tla.make_coord(mt, kb + c1),
                            )
                            gsb_n1 = tla.tile_view(
                                gm_sb,
                                tla.make_shape(bkg, bn),
                                tla.make_coord(kb + c1, nt),
                            )
                            tla.wait_flag(l1_avail1)
                            tla.copy(
                                tla.make_tensor(
                                    l1a1,
                                    tla.make_layout_with_tag(
                                        (bm, bk), dtype_a, tla.arch.zN
                                    ),
                                ),
                                ga_n1,
                            )
                            tla.copy(
                                tla.make_tensor_like(
                                    l1sa1, gsa_n1, tla.arch.zZMxScale
                                ),
                                gsa_n1,
                            )
                            tla.copy(
                                tla.make_tensor(
                                    l1b1,
                                    tla.make_layout_with_tag(
                                        (bk, bn), dtype_b, tla.arch.nZ
                                    ),
                                ),
                                gb_n1,
                            )
                            tla.copy(
                                tla.make_tensor_like(
                                    l1sb1, gsb_n1, tla.arch.nNMxScale
                                ),
                                gsb_n1,
                            )
                            tla.set_flag(ab_ready1)
                        else:
                            ga_n0 = tla.tile_view(
                                gm_a,
                                tla.make_shape(bm, bk),
                                tla.make_coord(mt, kb + c1),
                            )
                            gb_n0 = tla.tile_view(
                                gm_b,
                                tla.make_shape(bk, bn),
                                tla.make_coord(kb + c1, nt),
                            )
                            gsa_n0 = tla.tile_view(
                                gm_sa,
                                tla.make_shape(bm, bkg),
                                tla.make_coord(mt, kb + c1),
                            )
                            gsb_n0 = tla.tile_view(
                                gm_sb,
                                tla.make_shape(bkg, bn),
                                tla.make_coord(kb + c1, nt),
                            )
                            tla.wait_flag(l1_avail0)
                            tla.copy(
                                tla.make_tensor(
                                    l1a0,
                                    tla.make_layout_with_tag(
                                        (bm, bk), dtype_a, tla.arch.zN
                                    ),
                                ),
                                ga_n0,
                            )
                            tla.copy(
                                tla.make_tensor_like(
                                    l1sa0, gsa_n0, tla.arch.zZMxScale
                                ),
                                gsa_n0,
                            )
                            tla.copy(
                                tla.make_tensor(
                                    l1b0,
                                    tla.make_layout_with_tag(
                                        (bk, bn), dtype_b, tla.arch.nZ
                                    ),
                                ),
                                gb_n0,
                            )
                            tla.copy(
                                tla.make_tensor_like(
                                    l1sb0, gsb_n0, tla.arch.nNMxScale
                                ),
                                gsb_n0,
                            )
                            tla.set_flag(ab_ready0)
                    if l1_phase == c0:
                        ga_c = tla.tile_view(
                            gm_a,
                            tla.make_shape(bm, bk),
                            tla.make_coord(mt, kb),
                        )
                        gb_c = tla.tile_view(
                            gm_b,
                            tla.make_shape(bk, bn),
                            tla.make_coord(kb, nt),
                        )
                        gsa_c = tla.tile_view(
                            gm_sa,
                            tla.make_shape(bm, bkg),
                            tla.make_coord(mt, kb),
                        )
                        gsb_c = tla.tile_view(
                            gm_sb,
                            tla.make_shape(bkg, bn),
                            tla.make_coord(kb, nt),
                        )
                        a_cur = tla.make_tensor(
                            l1a0,
                            tla.make_layout_with_tag(
                                (bm, bk), dtype_a, tla.arch.zN
                            ),
                        )
                        b_cur = tla.make_tensor(
                            l1b0,
                            tla.make_layout_with_tag(
                                (bk, bn), dtype_b, tla.arch.nZ
                            ),
                        )
                        sa_cur = tla.make_tensor_like(
                            l1sa0, gsa_c, tla.arch.zZMxScale
                        )
                        sb_cur = tla.make_tensor_like(
                            l1sb0, gsb_c, tla.arch.nNMxScale
                        )
                        tla.wait_flag(ab_ready0)
                        t_l0a = tla.make_tensor_like(l0a, a_cur, tla.arch.zN)
                        t_l0b = tla.make_tensor_like(l0b, b_cur, tla.arch.nZ)
                        tla.wait_flag(l0_avail)
                        tla.copy(t_l0a, a_cur, scale=sa_cur)
                        tla.copy(t_l0b, b_cur, scale=sb_cur)
                        tla.set_flag(l1_avail0)
                        tla.set_flag(l0_ready)
                        tla.wait_flag(l0_ready)
                        tla.mmad_mx(
                            l0_c,
                            t_l0a,
                            t_l0b,
                            init_c=kb == c0,
                            unit_flag=0b11 if kb == nk - c1 else 0b10,
                        )
                        tla.set_flag(l0_avail)
                    else:
                        ga_c1 = tla.tile_view(
                            gm_a,
                            tla.make_shape(bm, bk),
                            tla.make_coord(mt, kb),
                        )
                        gb_c1 = tla.tile_view(
                            gm_b,
                            tla.make_shape(bk, bn),
                            tla.make_coord(kb, nt),
                        )
                        gsa_c1 = tla.tile_view(
                            gm_sa,
                            tla.make_shape(bm, bkg),
                            tla.make_coord(mt, kb),
                        )
                        gsb_c1 = tla.tile_view(
                            gm_sb,
                            tla.make_shape(bkg, bn),
                            tla.make_coord(kb, nt),
                        )
                        a_cur1 = tla.make_tensor(
                            l1a1,
                            tla.make_layout_with_tag(
                                (bm, bk), dtype_a, tla.arch.zN
                            ),
                        )
                        b_cur1 = tla.make_tensor(
                            l1b1,
                            tla.make_layout_with_tag(
                                (bk, bn), dtype_b, tla.arch.nZ
                            ),
                        )
                        sa_cur1 = tla.make_tensor_like(
                            l1sa1, gsa_c1, tla.arch.zZMxScale
                        )
                        sb_cur1 = tla.make_tensor_like(
                            l1sb1, gsb_c1, tla.arch.nNMxScale
                        )
                        tla.wait_flag(ab_ready1)
                        t_l0a1 = tla.make_tensor_like(l0a, a_cur1, tla.arch.zN)
                        t_l0b1 = tla.make_tensor_like(l0b, b_cur1, tla.arch.nZ)
                        tla.wait_flag(l0_avail)
                        tla.copy(t_l0a1, a_cur1, scale=sa_cur1)
                        tla.copy(t_l0b1, b_cur1, scale=sb_cur1)
                        tla.set_flag(l1_avail1)
                        tla.set_flag(l0_ready)
                        tla.wait_flag(l0_ready)
                        tla.mmad_mx(
                            l0_c,
                            t_l0a1,
                            t_l0b1,
                            init_c=kb == c0,
                            unit_flag=0b11 if kb == nk - c1 else 0b10,
                        )
                        tla.set_flag(l0_avail)
                    l1_phase = c1 - l1_phase

                tla.wait_flag(l1_avail0)
                tla.wait_flag(l1_avail1)
                tla.wait_flag(l0_avail)
                tla.copy(og, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))

def _rope_regs():
    """Lane constants for the inverse RoPE pair rotation.

    sgn    = [+1,-1,+1,-1,...]
    swap   = [1,0,3,2,...]   (the partner element of every pair)
    even_p = [0,0,2,2,...]   (the pair's even lane, which owns cos/sin)
    """
    lane = tla.arange(0, dtype=tla.Int32)
    even_pair = tla.shift_left(tla.shift_right(lane, 1), 1)
    parity = tla.sub(lane, even_pair)
    one = tla.full(1, tla.Int32)
    delta = tla.sub(one, tla.mul(parity, 2))
    swap = tla.add(lane, delta)
    sgn = delta.to(tla.Float32, tla.params.CastParams())
    return sgn, swap, even_pair

@tla.kernel
def rope_quant_kernel(
    gm_x: tla.Tensor,
    gm_cos: tla.Tensor,
    gm_sin: tla.Tensor,
    gm_aq: tla.Tensor,
    gm_asc: tla.Tensor,
    _tiling: tla.Constexpr[RopeQuantTiling],
) -> None:
    ng = _tiling.ng
    c0 = 0
    c1 = 1

    ub_f32 = tla.allocate(K_A, tla.Float32, tla.AddressSpace.ub, 512)
    ub_bf = tla.allocate(K_A, tla.BFloat16, tla.AddressSpace.ub, 512)
    ub_pay = tla.allocate(K_A, tla.Int8, tla.AddressSpace.ub, 512)
    ub_scl = tla.allocate(K_A // MX_SCALE_GROUP_NUM, tla.Int8, tla.AddressSpace.ub, 512)
    ub_cos = tla.allocate(ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)
    ub_sin = tla.allocate(ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)

    loaded = tla.flag("k1_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, 0)
    converted = tla.flag("k1_converted", tla.pipes.VECTOR, tla.pipes.MTE3, 1)

    dense_l = tla.make_layout(
        tla.make_shape(1, K_A),
        tla.make_stride(K_A, 1),
        origin_shape=tla.make_shape(1, K_A),
        layoutTag=tla.arch.RowMajor,
    )
    flat_l = tla.make_layout(
        tla.make_shape(K_A),
        tla.make_stride(1),
        origin_shape=tla.make_shape(K_A),
        layoutTag=tla.arch.RowMajor,
    )
    pay_l = tla.make_layout(tla.make_shape(1, K_A), tla.make_stride(K_A, 1))
    scl_l = tla.make_layout(
        tla.make_shape(1, K_A // MX_SCALE_GROUP_NUM),
        tla.make_stride(K_A // MX_SCALE_GROUP_NUM, 1),
    )

    with tla.vector():
        t_f32 = tla.make_tensor(ub_f32, dense_l)
        f_f32 = tla.make_tensor(ub_f32, flat_l)
        f_bf = tla.make_tensor(ub_bf, flat_l)
        payload = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), pay_l)
        scale = tla.make_tensor(
            tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0), scl_l
        )
        f_cos = tla.make_tensor(
            ub_cos, tla.make_layout(tla.make_shape(ROPE_DIM), tla.make_stride(1))
        )
        f_sin = tla.make_tensor(
            ub_sin, tla.make_layout(tla.make_shape(ROPE_DIM), tla.make_stride(1))
        )
        f_pay = tla.make_tensor(ub_pay, dense_l)
        f_scl = tla.make_tensor(ub_scl, scl_l)

        n_rows = gm_x.origin_shape[0]
        m_pad = gm_aq.origin_shape[0] // ng
        for r in tla.range(
            tla.arch.block_idx(), n_rows, tla.arch.block_num()
        ):
            g = r % ng
            row = r // ng
            gm_x_t = tla.tile_view(
                gm_x, tla.make_shape(1, K_A), tla.make_coord(r, c0)
            )
            gm_cos_t = tla.tile_view(
                gm_cos, tla.make_shape(1, ROPE_DIM), tla.make_coord(row, c0)
            )
            gm_sin_t = tla.tile_view(
                gm_sin, tla.make_shape(1, ROPE_DIM), tla.make_coord(row, c0)
            )
            src_bf = tla.make_tensor_like(ub_bf, gm_x_t, tla.arch.RowMajor)
            t_cos = tla.make_tensor_like(ub_cos, gm_cos_t, tla.arch.RowMajor)
            t_sin = tla.make_tensor_like(ub_sin, gm_sin_t, tla.arch.RowMajor)

            tla.copy(src_bf, gm_x_t)
            tla.copy(t_cos, gm_cos_t)
            tla.copy(t_sin, gm_sin_t)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)

            with tla.vec.func(mode="simd"):
                # bf16 -> f32 for the whole row first: the tail chunks must
                # be in f32 before the rope pass, so that the rope pass
                # itself contains no cast (a cast owns a register slot and
                # would clobber the lane-constant registers held live).
                for h in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    for j in tla.range(c0, CHUNKS_PER_HEAD, c1):
                        c = h * CHUNKS_PER_HEAD + j
                        d = tla.tile_view(
                            f_f32, tla.make_shape(VL), tla.make_coord(c)
                        )
                        s = tla.tile_view(
                            f_bf, tla.make_shape(VL), tla.make_coord(c)
                        )
                        d.store(
                            s.load(_LOAD_UNPACK16).to(
                                tla.Float32, tla.params.CastParams()
                            )
                        )
                # The tail 64 of every head: rotate the pairs in registers
                # and round to bf16, the storage dtype the sample quantises
                # from. The lane constants are rebuilt per chunk on purpose:
                # a cast owns a register slot, so values held across a cast
                # are not safe to reuse.
                for hh in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    ct = hh * CHUNKS_PER_HEAD + TAIL_CHUNK
                    sgn, swap, even_p = _rope_regs()
                    # cos/sin belong to the pair, so every lane reads the
                    # value stored at its pair's even lane. Tables that already
                    # repeat each entry ([c0,c0,c1,c1,...]) are unaffected.
                    cv = tla.gather(
                        tla.tile_view(f_cos, tla.make_shape(VL), tla.make_coord(c0)),
                        even_p,
                    )
                    sv = tla.gather(
                        tla.tile_view(f_sin, tla.make_shape(VL), tla.make_coord(c0)),
                        even_p,
                    )
                    xr = tla.tile_view(
                        f_f32, tla.make_shape(VL), tla.make_coord(ct)
                    )
                    xv = xr.load()
                    pv = tla.gather(xr, swap)
                    res = tla.add(
                        tla.mul(xv, cv), tla.mul(tla.mul(pv, sv), sgn)
                    )
                    xr.store(
                        res.to(
                            tla.BFloat16,
                            tla.params.CastParams(round_mode=RoundMode.CAST_RINT),
                        ).to(tla.Float32, tla.params.CastParams())
                    )

            tla.set_flag(converted)
            tla.wait_flag(converted)

            tla.experimental.mx_to(
                t_f32,
                (payload, scale),
                round_mode=RoundMode.CAST_RINT,
            )

            tla.set_flag(converted)
            tla.wait_flag(converted)

            gm_aq_t = tla.tile_view(
                gm_aq,
                tla.make_shape(1, K_A),
                tla.make_coord(g * m_pad + row, c0),
            )
            gm_asc_t = tla.tile_view(
                gm_asc,
                tla.make_shape(1, K_A // MX_SCALE_GROUP_NUM),
                tla.make_coord(g * m_pad + row, c0),
            )
            tla.copy(gm_aq_t, payload)
            tla.copy(gm_asc_t, scale)
            tla.pipe_barrier(tla.pipes.ALL)

@tla.kernel
def rope_quant_kernel4(
    gm_x: tla.Tensor,
    gm_cos: tla.Tensor,
    gm_sin: tla.Tensor,
    gm_aq: tla.Tensor,
    gm_asc: tla.Tensor,
    _tiling: tla.Constexpr[RopeQuantTiling],
) -> None:
    ng = _tiling.ng
    c0 = 0
    c1 = 1
    c2 = 2
    c3 = 3
    c4 = 4
    KQ = K_A // MX_SCALE_GROUP_NUM
    RPI = 4  # rows per iteration

    ub_f32 = tla.allocate(RPI * K_A, tla.Float32, tla.AddressSpace.ub, 512)
    ub_bf = tla.allocate(RPI * K_A, tla.BFloat16, tla.AddressSpace.ub, 512)
    ub_pay = tla.allocate(RPI * K_A, tla.Int8, tla.AddressSpace.ub, 512)
    ub_scl = tla.allocate(RPI * KQ, tla.Int8, tla.AddressSpace.ub, 512)
    ub_cos = tla.allocate(RPI * ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)
    ub_sin = tla.allocate(RPI * ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)

    loaded = tla.flag("k1_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, 0)
    converted = tla.flag("k1_converted", tla.pipes.VECTOR, tla.pipes.MTE3, 1)

    d1_l = tla.make_layout(
        tla.make_shape(RPI * K_A),
        tla.make_stride(1),
        origin_shape=tla.make_shape(RPI * K_A),
        layoutTag=tla.arch.RowMajor,
    )
    d2_l = tla.make_layout(
        tla.make_shape(RPI, K_A),
        tla.make_stride(K_A, 1),
        origin_shape=tla.make_shape(RPI, K_A),
        layoutTag=tla.arch.RowMajor,
    )
    s2_l = tla.make_layout(
        tla.make_shape(RPI, KQ),
        tla.make_stride(KQ, 1),
        origin_shape=tla.make_shape(RPI, KQ),
        layoutTag=tla.arch.RowMajor,
    )
    cs_l = tla.make_layout(
        tla.make_shape(RPI, ROPE_DIM),
        tla.make_stride(ROPE_DIM, 1),
        origin_shape=tla.make_shape(RPI, ROPE_DIM),
        layoutTag=tla.arch.RowMajor,
    )
    rope_l = tla.make_layout(tla.make_shape(ROPE_DIM), tla.make_stride(1))

    with tla.vector():
        f_f32 = tla.make_tensor(ub_f32, d1_l)
        f_bf = tla.make_tensor(ub_bf, d1_l)
        bf2 = tla.make_tensor(ub_bf, d2_l)
        f322 = tla.make_tensor(ub_f32, d2_l)
        pay2 = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), d2_l)
        scl2 = tla.make_tensor(tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0), s2_l)
        cos2 = tla.make_tensor(ub_cos, cs_l)
        sin2 = tla.make_tensor(ub_sin, cs_l)
        f_cos = tla.make_tensor(ub_cos, rope_l)
        f_sin = tla.make_tensor(ub_sin, rope_l)

        n_rows = gm_x.origin_shape[0]
        m_pad = gm_aq.origin_shape[0] // ng
        n4 = n_rows // RPI * RPI

        n_it = ((n_rows // ng) // RPI) * ng
        for it in tla.range(tla.arch.block_idx(), n_it, tla.arch.block_num()):
            g = it % ng
            w0 = (it // ng) * RPI
            r0 = w0 * ng + g
            g0 = g
            x0 = tla.tile_view(gm_x, tla.make_shape(1, K_A), tla.make_coord(r0, c0))
            b0 = tla.tile_view(bf2, tla.make_shape(1, K_A), tla.make_coord(c0, c0))
            rw = g * m_pad + w0
            cs0 = tla.tile_view(gm_cos, tla.make_shape(1, ROPE_DIM), tla.make_coord(w0, c0))
            sn0 = tla.tile_view(gm_sin, tla.make_shape(1, ROPE_DIM), tla.make_coord(w0, c0))
            uc0 = tla.tile_view(cos2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c0, c0))
            us0 = tla.tile_view(sin2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c0, c0))
            tla.copy(b0, x0)
            tla.copy(uc0, cs0)
            tla.copy(us0, sn0)
            r1 = (w0 + c1) * ng + g
            g1 = g
            w1 = w0 + c1
            x1 = tla.tile_view(gm_x, tla.make_shape(1, K_A), tla.make_coord(r1, c0))
            b1 = tla.tile_view(bf2, tla.make_shape(1, K_A), tla.make_coord(c1, c0))
            cs1 = tla.tile_view(gm_cos, tla.make_shape(1, ROPE_DIM), tla.make_coord(w1, c0))
            sn1 = tla.tile_view(gm_sin, tla.make_shape(1, ROPE_DIM), tla.make_coord(w1, c0))
            uc1 = tla.tile_view(cos2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c1, c0))
            us1 = tla.tile_view(sin2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c1, c0))
            tla.copy(b1, x1)
            tla.copy(uc1, cs1)
            tla.copy(us1, sn1)
            r2 = (w0 + c2) * ng + g
            g2 = g
            w2 = w0 + c2
            x2 = tla.tile_view(gm_x, tla.make_shape(1, K_A), tla.make_coord(r2, c0))
            b2 = tla.tile_view(bf2, tla.make_shape(1, K_A), tla.make_coord(c2, c0))
            cs2 = tla.tile_view(gm_cos, tla.make_shape(1, ROPE_DIM), tla.make_coord(w2, c0))
            sn2 = tla.tile_view(gm_sin, tla.make_shape(1, ROPE_DIM), tla.make_coord(w2, c0))
            uc2 = tla.tile_view(cos2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c2, c0))
            us2 = tla.tile_view(sin2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c2, c0))
            tla.copy(b2, x2)
            tla.copy(uc2, cs2)
            tla.copy(us2, sn2)
            r3 = (w0 + c3) * ng + g
            g3 = g
            w3 = w0 + c3
            x3 = tla.tile_view(gm_x, tla.make_shape(1, K_A), tla.make_coord(r3, c0))
            b3 = tla.tile_view(bf2, tla.make_shape(1, K_A), tla.make_coord(c3, c0))
            cs3 = tla.tile_view(gm_cos, tla.make_shape(1, ROPE_DIM), tla.make_coord(w3, c0))
            sn3 = tla.tile_view(gm_sin, tla.make_shape(1, ROPE_DIM), tla.make_coord(w3, c0))
            uc3 = tla.tile_view(cos2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c3, c0))
            us3 = tla.tile_view(sin2, tla.make_shape(1, ROPE_DIM), tla.make_coord(c3, c0))
            tla.copy(b3, x3)
            tla.copy(uc3, cs3)
            tla.copy(us3, sn3)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                for h0 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    for j0 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                        c_0 = 0 * CHUNKS_PER_ROW + h0 * CHUNKS_PER_HEAD + j0
                        d_0 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(c_0))
                        s_0 = tla.tile_view(f_bf, tla.make_shape(VL), tla.make_coord(c_0))
                        d_0.store(s_0.load(_LOAD_UNPACK16).to(tla.Float32, tla.params.CastParams()))
                for hh0 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    ct_0 = 0 * CHUNKS_PER_ROW + hh0 * CHUNKS_PER_HEAD + TAIL_CHUNK
                    sgn_0, swp_0, evp_0 = _rope_regs()
                    cv_0 = tla.gather(tla.tile_view(f_cos, tla.make_shape(ROPE_DIM), tla.make_coord(c0)), evp_0)
                    sv_0 = tla.gather(tla.tile_view(f_sin, tla.make_shape(ROPE_DIM), tla.make_coord(c0)), evp_0)
                    xr_0 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(ct_0))
                    xv_0 = xr_0.load()
                    pv_0 = tla.gather(xr_0, swp_0)
                    res_0 = tla.add(tla.mul(xv_0, cv_0), tla.mul(tla.mul(pv_0, sv_0), sgn_0))
                    xr_0.store(res_0.to(tla.BFloat16, tla.params.CastParams(round_mode=RoundMode.CAST_RINT)).to(tla.Float32, tla.params.CastParams()))
                for h1 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    for j1 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                        c_1 = 1 * CHUNKS_PER_ROW + h1 * CHUNKS_PER_HEAD + j1
                        d_1 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(c_1))
                        s_1 = tla.tile_view(f_bf, tla.make_shape(VL), tla.make_coord(c_1))
                        d_1.store(s_1.load(_LOAD_UNPACK16).to(tla.Float32, tla.params.CastParams()))
                for hh1 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    ct_1 = 1 * CHUNKS_PER_ROW + hh1 * CHUNKS_PER_HEAD + TAIL_CHUNK
                    sgn_1, swp_1, evp_1 = _rope_regs()
                    cv_1 = tla.gather(tla.tile_view(f_cos, tla.make_shape(ROPE_DIM), tla.make_coord(c1)), evp_1)
                    sv_1 = tla.gather(tla.tile_view(f_sin, tla.make_shape(ROPE_DIM), tla.make_coord(c1)), evp_1)
                    xr_1 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(ct_1))
                    xv_1 = xr_1.load()
                    pv_1 = tla.gather(xr_1, swp_1)
                    res_1 = tla.add(tla.mul(xv_1, cv_1), tla.mul(tla.mul(pv_1, sv_1), sgn_1))
                    xr_1.store(res_1.to(tla.BFloat16, tla.params.CastParams(round_mode=RoundMode.CAST_RINT)).to(tla.Float32, tla.params.CastParams()))
                for h2 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    for j2 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                        c_2 = 2 * CHUNKS_PER_ROW + h2 * CHUNKS_PER_HEAD + j2
                        d_2 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(c_2))
                        s_2 = tla.tile_view(f_bf, tla.make_shape(VL), tla.make_coord(c_2))
                        d_2.store(s_2.load(_LOAD_UNPACK16).to(tla.Float32, tla.params.CastParams()))
                for hh2 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    ct_2 = 2 * CHUNKS_PER_ROW + hh2 * CHUNKS_PER_HEAD + TAIL_CHUNK
                    sgn_2, swp_2, evp_2 = _rope_regs()
                    cv_2 = tla.gather(tla.tile_view(f_cos, tla.make_shape(ROPE_DIM), tla.make_coord(c2)), evp_2)
                    sv_2 = tla.gather(tla.tile_view(f_sin, tla.make_shape(ROPE_DIM), tla.make_coord(c2)), evp_2)
                    xr_2 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(ct_2))
                    xv_2 = xr_2.load()
                    pv_2 = tla.gather(xr_2, swp_2)
                    res_2 = tla.add(tla.mul(xv_2, cv_2), tla.mul(tla.mul(pv_2, sv_2), sgn_2))
                    xr_2.store(res_2.to(tla.BFloat16, tla.params.CastParams(round_mode=RoundMode.CAST_RINT)).to(tla.Float32, tla.params.CastParams()))
                for h3 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    for j3 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                        c_3 = 3 * CHUNKS_PER_ROW + h3 * CHUNKS_PER_HEAD + j3
                        d_3 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(c_3))
                        s_3 = tla.tile_view(f_bf, tla.make_shape(VL), tla.make_coord(c_3))
                        d_3.store(s_3.load(_LOAD_UNPACK16).to(tla.Float32, tla.params.CastParams()))
                for hh3 in tla.range(c0, CHUNKS_PER_HEAD, c1):
                    ct_3 = 3 * CHUNKS_PER_ROW + hh3 * CHUNKS_PER_HEAD + TAIL_CHUNK
                    sgn_3, swp_3, evp_3 = _rope_regs()
                    cv_3 = tla.gather(tla.tile_view(f_cos, tla.make_shape(ROPE_DIM), tla.make_coord(c3)), evp_3)
                    sv_3 = tla.gather(tla.tile_view(f_sin, tla.make_shape(ROPE_DIM), tla.make_coord(c3)), evp_3)
                    xr_3 = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(ct_3))
                    xv_3 = xr_3.load()
                    pv_3 = tla.gather(xr_3, swp_3)
                    res_3 = tla.add(tla.mul(xv_3, cv_3), tla.mul(tla.mul(pv_3, sv_3), sgn_3))
                    xr_3.store(res_3.to(tla.BFloat16, tla.params.CastParams(round_mode=RoundMode.CAST_RINT)).to(tla.Float32, tla.params.CastParams()))
            tla.set_flag(converted)
            tla.wait_flag(converted)
            tq_all = tla.make_tensor(ub_f32, d2_l)
            pq_all = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), d2_l)
            sq_all = tla.make_tensor(tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0), s2_l)
            tla.experimental.mx_to(tq_all, (pq_all, sq_all), round_mode=RoundMode.CAST_RINT)
            tla.set_flag(converted)
            tla.wait_flag(converted)
            pq0 = tla.tile_view(pay2, tla.make_shape(1, K_A), tla.make_coord(c0, c0))
            sq0 = tla.tile_view(scl2, tla.make_shape(1, KQ), tla.make_coord(c0, c0))
            aq0 = tla.tile_view(gm_aq, tla.make_shape(1, K_A), tla.make_coord(g0 * m_pad + w0, c0))
            as0 = tla.tile_view(gm_asc, tla.make_shape(1, KQ), tla.make_coord(g0 * m_pad + w0, c0))
            pq1 = tla.tile_view(pay2, tla.make_shape(1, K_A), tla.make_coord(c1, c0))
            sq1 = tla.tile_view(scl2, tla.make_shape(1, KQ), tla.make_coord(c1, c0))
            aq1 = tla.tile_view(gm_aq, tla.make_shape(1, K_A), tla.make_coord(g1 * m_pad + w1, c0))
            as1 = tla.tile_view(gm_asc, tla.make_shape(1, KQ), tla.make_coord(g1 * m_pad + w1, c0))
            pq2 = tla.tile_view(pay2, tla.make_shape(1, K_A), tla.make_coord(c2, c0))
            sq2 = tla.tile_view(scl2, tla.make_shape(1, KQ), tla.make_coord(c2, c0))
            aq2 = tla.tile_view(gm_aq, tla.make_shape(1, K_A), tla.make_coord(g2 * m_pad + w2, c0))
            as2 = tla.tile_view(gm_asc, tla.make_shape(1, KQ), tla.make_coord(g2 * m_pad + w2, c0))
            pq3 = tla.tile_view(pay2, tla.make_shape(1, K_A), tla.make_coord(c3, c0))
            sq3 = tla.tile_view(scl2, tla.make_shape(1, KQ), tla.make_coord(c3, c0))
            aq3 = tla.tile_view(gm_aq, tla.make_shape(1, K_A), tla.make_coord(g3 * m_pad + w3, c0))
            as3 = tla.tile_view(gm_asc, tla.make_shape(1, KQ), tla.make_coord(g3 * m_pad + w3, c0))
            tla.copy(aq0, pq0)
            tla.copy(as0, sq0)
            tla.copy(aq1, pq1)
            tla.copy(as1, sq1)
            tla.copy(aq2, pq2)
            tla.copy(as2, sq2)
            tla.copy(aq3, pq3)
            tla.copy(as3, sq3)
            tla.pipe_barrier(tla.pipes.ALL)

@tla.kernel
def quant_kernel(
    gm_y: tla.Tensor,
    gm_yq: tla.Tensor,
    gm_ysc: tla.Tensor,
    _tiling: tla.Constexpr[QuantTiling],
) -> None:
    ng = _tiling.ng
    c0 = 0
    c1 = 1
    # The group boundaries are multiples of the 32-element MX block, so one
    # mx_to over the whole groups*N1 row produces exactly the per-group block
    # scales.  Y, Yq and Ysc therefore share the same (m, groups*N1) layout and
    # no transpose is needed.
    kq = ng * N1
    sq = kq // MX_SCALE_GROUP_NUM
    # Quantise a row pair per iteration: the m_pad rows are always a multiple
    # of 128, so the pair never runs past the end, and the row level DMA and
    # flag cost is halved.  Both rows are moved with one-row DMAs because a
    # multi-row tile copy is not supported.
    rows = Q_ROWS_PER_ITER
    nchunk = kq // VL

    ub_f32 = tla.allocate(rows * kq, tla.Float32, tla.AddressSpace.ub, 512)
    ub_bf = tla.allocate(rows * kq, tla.BFloat16, tla.AddressSpace.ub, 512)
    ub_pay = tla.allocate(rows * kq, tla.Int8, tla.AddressSpace.ub, 512)
    ub_scl = tla.allocate(rows * sq, tla.Int8, tla.AddressSpace.ub, 512)

    loaded = tla.flag("k3_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, 2)
    converted = tla.flag("k3_converted", tla.pipes.VECTOR, tla.pipes.MTE3, 3)

    dense_l = tla.make_layout(
        tla.make_shape(rows, kq),
        tla.make_stride(kq, 1),
        origin_shape=tla.make_shape(rows, kq),
        layoutTag=tla.arch.RowMajor,
    )
    flat_l = tla.make_layout(
        tla.make_shape(rows * kq),
        tla.make_stride(1),
        origin_shape=tla.make_shape(rows * kq),
        layoutTag=tla.arch.RowMajor,
    )
    row_l = tla.make_layout(
        tla.make_shape(1, kq),
        tla.make_stride(kq, 1),
        origin_shape=tla.make_shape(1, kq),
        layoutTag=tla.arch.RowMajor,
    )
    srow_l = tla.make_layout(
        tla.make_shape(1, sq),
        tla.make_stride(sq, 1),
        origin_shape=tla.make_shape(1, sq),
        layoutTag=tla.arch.RowMajor,
    )

    with tla.vector():
        t_f32 = tla.make_tensor(ub_f32, dense_l)
        f_f32 = tla.make_tensor(ub_f32, flat_l)
        f_bf = tla.make_tensor(ub_bf, flat_l)
        f_payflat = tla.make_tensor(
            tla.recast_ptr(ub_pay, dtype=FP8), flat_l
        )
        f_sclflat = tla.make_tensor(
            tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0),
            tla.make_layout(
                tla.make_shape(rows * sq),
                tla.make_stride(1),
                origin_shape=tla.make_shape(rows * sq),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        payload = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), dense_l)
        scale = tla.make_tensor(
            tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0),
            tla.make_layout(tla.make_shape(rows, sq), tla.make_stride(sq, 1)),
        )

        n_src = gm_y.origin_shape[0] // rows
        for q in tla.range(tla.arch.block_idx(), n_src, tla.arch.block_num()):
            r0 = q * rows
            tla.copy(
                tla.tile_view(f_bf, tla.make_shape(kq), tla.make_coord(c0)),
                tla.tile_view(
                    gm_y, tla.make_shape(1, kq), tla.make_coord(r0, c0)
                ),
            )
            tla.copy(
                tla.tile_view(f_bf, tla.make_shape(kq), tla.make_coord(c1)),
                tla.tile_view(
                    gm_y, tla.make_shape(1, kq), tla.make_coord(r0 + c1, c0)
                ),
            )
            tla.set_flag(loaded)
            tla.wait_flag(loaded)

            with tla.vec.func(mode="simd"):
                for c in tla.range(c0, rows * nchunk, c1):
                    d = tla.tile_view(f_f32, tla.make_shape(VL), tla.make_coord(c))
                    s = tla.tile_view(f_bf, tla.make_shape(VL), tla.make_coord(c))
                    d.store(
                        s.load(_LOAD_UNPACK16).to(
                            tla.Float32, tla.params.CastParams()
                        )
                    )

            tla.set_flag(converted)
            tla.wait_flag(converted)

            tla.experimental.mx_to(
                t_f32,
                (payload, scale),
                round_mode=RoundMode.CAST_RINT,
            )

            tla.set_flag(converted)
            tla.wait_flag(converted)

            tla.copy(
                tla.tile_view(gm_yq, tla.make_shape(1, kq), tla.make_coord(r0, c0)),
                tla.tile_view(f_payflat, tla.make_shape(kq), tla.make_coord(c0)),
            )
            tla.copy(
                tla.tile_view(gm_ysc, tla.make_shape(1, sq), tla.make_coord(r0, c0)),
                tla.tile_view(f_sclflat, tla.make_shape(sq), tla.make_coord(c0)),
            )
            tla.copy(
                tla.tile_view(
                    gm_yq, tla.make_shape(1, kq), tla.make_coord(r0 + c1, c0)
                ),
                tla.tile_view(f_payflat, tla.make_shape(kq), tla.make_coord(c1)),
            )
            tla.copy(
                tla.tile_view(
                    gm_ysc, tla.make_shape(1, sq), tla.make_coord(r0 + c1, c0)
                ),
                tla.tile_view(f_sclflat, tla.make_shape(sq), tla.make_coord(c1)),
            )
            tla.pipe_barrier(tla.pipes.ALL)

_CACHE: dict = {}

_BIND_CACHE: dict = {}

def _bind_key(buf, tag, element_type, origin, dynamic=True):
    return (
        buf.data_ptr(),
        tuple(buf.shape),
        tuple(buf.stride()),
        str(tag),
        None if element_type is None else str(element_type),
        None if origin is None else tuple(origin),
        bool(dynamic),
    )

def _bind_cached(buf, tag, element_type, origin, build, dynamic=True):
    """Memoise DLPack binding: `from_dlpack` + `mark_layout_dynamic` cost ~0.1 ms each.

    The cache keeps a strong reference to the source buffer, so a later allocation can
    never reuse the address of a still-cached binding (no stale-pointer hazard).
    `dynamic` is part of the key: the same buffer binds to two different TLA tensors
    depending on whether its extents stay symbolic, and a stale hit would feed the
    launch the wrong descriptor.
    """
    key = _bind_key(buf, tag, element_type, origin, dynamic)
    hit = _BIND_CACHE.get(key)
    if hit is not None:
        return hit[0]
    bound = build()
    _BIND_CACHE[key] = (bound, buf, tag)
    return bound

def _layout(t, dynamic):
    """`dynamic=False` bakes every extent into the compiled kernel.

    A dynamic layout makes each core normalise its shapes at run time.  Measured
    on the 96-core MIX ABI probe (tools/probe_entry_floor.py, 32 blocks, msprof
    median of 20): 5 static args 2.635 us, 4 static + 1 dynamic 4.692 us,
    5 dynamic 5.034 us -- the first dynamic argument pays ~2.1 us and every
    further one ~0.08, so the cost is a switch, not a per-argument slope.
    ITERATIONS.md, 静态绑定去动态标记.
    """
    return t.mark_layout_dynamic() if dynamic else t

def _bind(buf, tag, element_type=None, dynamic=True):
    """Bind a device buffer as a TLA tensor.

    fp8 / e8m0 buffers cannot be exported to DLPack by torch, so they are handed
    over as a same-width int8 view with the real element type supplied here.
    """
    if element_type is not None:
        buf = buf.view(torch.int8)
    return _bind_cached(
        buf, tag, element_type, None,
        lambda: _layout(
            from_dlpack(
                buf.contiguous(), layout_tag=tag, element_type=element_type
            ),
            dynamic,
        ),
        dynamic,
    )

def _row(buf, element_type=None, dynamic=True):
    return _bind(buf, tla.arch.RowMajor, element_type, dynamic)

def _row2(buf, origin, element_type=None, dynamic=True):
    """Bind a contiguous buffer with an explicit logical row-major shape."""
    if element_type is not None:
        buf = buf.view(torch.int8)
    return _bind_cached(
        buf, tla.arch.RowMajor, element_type, origin,
        lambda: _layout(
            from_dlpack(
                buf.contiguous(),
                layout_tag=tla.arch.RowMajor,
                origin_shape=origin,
                element_type=element_type,
            ),
            dynamic,
        ),
        dynamic,
    )

def _col(buf, element_type=None, dynamic=True):
    return _bind(buf, tla.arch.ColumnMajor, element_type, dynamic)

def _scale_a(buf, m, k_groups, dynamic=True):
    return _bind_cached(
        buf, tla.arch.RowMajorMxScaleA, tla.Float8E8M0, (m, k_groups),
        lambda: _layout(
            from_dlpack(
                buf.contiguous().view(torch.int8),
                layout_tag=tla.arch.RowMajorMxScaleA,
                origin_shape=(m, k_groups),
                element_type=tla.Float8E8M0,
            ),
            dynamic,
        ),
        dynamic,
    )

def _scale_b(buf, k_groups, n, dynamic=True):
    return _bind_cached(
        buf, tla.arch.ColMajorMxScaleB, tla.Float8E8M0, (k_groups, n),
        lambda: _layout(
            from_dlpack(
                buf.contiguous().view(torch.int8),
                layout_tag=tla.arch.ColMajorMxScaleB,
                origin_shape=(k_groups, n),
                element_type=tla.Float8E8M0,
            ),
            dynamic,
        ),
        dynamic,
    )


def _e8m0_zeros(*shape, device="npu"):
    """e8m0 buffers: torch has no zero_ kernel for them, so allocate as bytes."""
    buf = torch.zeros(*shape, dtype=torch.uint8, device=device)
    return buf.view(torch.float8_e8m0fnu)

def _e8m0_zeros_host(*shape):
    return torch.zeros(*shape, dtype=torch.uint8).npu().view(torch.float8_e8m0fnu)

# tools/probe_s0wall.py reaches the e8m0 allocator as ``F._v5c._e8m0_zeros``
# (that is where the v5c line of modules keeps it).  Alias this module itself so
# the probe runs against this file unchanged.
import sys as _sys
_v5c = _sys.modules[__name__]

def get_block_num(block_num=-1, device=0, kind="vector"):
    if block_num != -1:
        return int(block_num)
    props = torch.npu.get_device_properties(int(device))
    if kind == "vector":
        return max(1, int(props.vector_core_num))
    return max(1, int(props.cube_core_num))

def _device():
    return torch.npu.current_device()

def _vec_blocks():
    return get_block_num(-1, _device(), kind="vector")

def _cube_blocks():
    return get_block_num(-1, _device(), kind="cube")

def _k1_artifact(ng):
    key = ("k1", ng)
    art = _CACHE.get(key)
    if art is not None:
        return art
    x = torch.zeros(8 * ng, K_A, dtype=torch.bfloat16).npu()
    cos = torch.zeros(8, ROPE_DIM, dtype=torch.float32).npu()
    aq = torch.zeros(ng * 8, K_A, dtype=torch.float8_e4m3fn).npu()
    asc = _e8m0_zeros_host(ng * 8, K_A // MX_SCALE_GROUP_NUM)
    art = tla.compile(
        rope_quant_kernel,
        _row(x),
        _row(cos),
        _row(cos),
        _row(aq, FP8),
        _row(asc, tla.Float8E8M0),
        RopeQuantTiling(ng=ng),
        options="--npu-arch 3510",
    )
    _CACHE[key] = art
    return art

def _k1_artifact4(ng):
    """Artifact for the 4-rows-per-iteration variant (no tail path)."""
    key = ("k1b", ng)
    art = _CACHE.get(key)
    if art is not None:
        return art
    x = torch.zeros(8 * ng, K_A, dtype=torch.bfloat16).npu()
    cos = torch.zeros(8, ROPE_DIM, dtype=torch.float32).npu()
    aq = torch.zeros(ng * 8, K_A, dtype=torch.float8_e4m3fn).npu()
    asc = _e8m0_zeros_host(ng * 8, K_A // MX_SCALE_GROUP_NUM)
    art = tla.compile(
        rope_quant_kernel4,
        _row(x),
        _row(cos),
        _row(cos),
        _row(aq, FP8),
        _row(asc, tla.Float8E8M0),
        RopeQuantTiling(ng=ng),
        options="--npu-arch 3510",
    )
    _CACHE[key] = art
    return art

def _k3_artifact(ng):
    key = ("k3", ng)
    art = _CACHE.get(key)
    if art is not None:
        return art
    y = torch.zeros(8, ng * N1, dtype=torch.bfloat16).npu()
    yq = torch.zeros(8, ng * N1, dtype=torch.float8_e4m3fn).npu()
    ysc = _e8m0_zeros_host(8, ng * N1 // MX_SCALE_GROUP_NUM)
    art = tla.compile(
        quant_kernel,
        _row(y),
        _row(yq, FP8),
        _row(ysc, tla.Float8E8M0),
        QuantTiling(ng=ng),
        options="--npu-arch 3510",
    )
    _CACHE[key] = art
    return art

K2_TILE = (128, 256, 128)

K4_TILE = (128, 256, 256)

def _mm_artifact(groups=1, tile=(128, 128, 128)):
    key = ("mm", groups, tile)
    art = _CACHE.get(key)
    if art is not None:
        return art
    g = groups
    bm, bn, bk = tile
    a = torch.zeros(g * 128, 2 * bk, dtype=torch.float8_e4m3fn).npu()
    b = torch.zeros(g * bn, 2 * bk, dtype=torch.float8_e4m3fn).npu()
    sa = _e8m0_zeros_host(g * 128, 2 * bk // 32)
    sb = _e8m0_zeros_host(2 * bk // 32, g * bn)
    c = torch.zeros(g * 128, g * bn, dtype=torch.bfloat16).npu()
    art = tla.compile(
        mx_gemm_pipelined,
        _row(a, FP8),
        _col(b, FP8),
        _scale_a(sa, g * 128, 2 * bk // 32),
        _scale_b(sb, 2 * bk // 32, g * bn),
        _row(c),
        MxPipelinedTiling(bm=bm, bn=bn, bk=bk, groups=g),
        options="--npu-arch 3510",
    )
    _CACHE[key] = art
    return art

_WS_CACHE: dict = {}

def _workspace(ng, m_pad, k2, dev):
    """Reuse the four byte workspaces across calls: they are pure scratch.

    Reusing them keeps the (T*NG, 4096) / (T*NG, 128) buffers at a stable address, which
    lets `_bind_cached` hit for every launch of the same shape.
    """
    key = (ng, m_pad, k2, str(dev))
    ws = _WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.zeros(ng * m_pad, K_A, dtype=torch.float8_e4m3fn, device=dev),
            _e8m0_zeros(ng * m_pad, K_A // MX_SCALE_GROUP_NUM, device=dev),
            torch.empty(m_pad, k2, dtype=torch.bfloat16, device=dev),
            torch.empty(m_pad, k2, dtype=torch.float8_e4m3fn, device=dev),
            _e8m0_zeros(m_pad, k2 // MX_SCALE_GROUP_NUM, device=dev),
            torch.empty(m_pad, OUT, dtype=torch.bfloat16, device=dev),
        )
        _WS_CACHE[key] = ws
    return ws

def _run_seq(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
    """attn_epilogue: (T, ng*8, 512) bf16 -> (T, 5120) bf16."""
    t_rows = x.shape[0]
    ng = x.shape[1] // 8
    dev = x.device
    # The cube kernels are written for whole 128-row tiles, so the M extent is
    # padded and the tail rows are dropped again at the end.
    m_pad = (t_rows + BM - 1) // BM * BM

    k2 = ng * N1
    aq, asc, y, yq, ysc, out_pad = _workspace(ng, m_pad, k2, dev)

    # ---- K1: rope + quantize A ------------------------------------------- #
    # Batched variant: four rows per iteration, quantised in one mx_to.
    art1 = _k1_artifact4(ng) if t_rows % 4 == 0 else _k1_artifact(ng)
    art1(
        _row(x.reshape(t_rows * ng, K_A)),
        _row(rope_cos),
        _row(rope_sin),
        _row(aq, FP8),
        _row(asc, tla.Float8E8M0),
        block_num=_vec_blocks(),
    )

    # ---- K2: per-group MX GEMM [t,4096] x [1024,4096]^T -> y[g] ---------- #
    art_mm_g = _mm_artifact(ng, K2_TILE)
    art_mm = _mm_artifact(1, K4_TILE)
    cubes = _cube_blocks()
    woa2 = woa.reshape(ng * N1, K_A)
    swa = descale_woa.reshape(ng * N1, K_A // MX_SCALE_GROUP_NUM)
    art_mm_g(
        _row(aq, FP8),
        _col(woa2, FP8),
        _scale_a(asc, ng * m_pad, K_A // MX_SCALE_GROUP_NUM),
        _scale_b(swa, K_A // MX_SCALE_GROUP_NUM, ng * N1),
        _row(y),
        block_num=cubes,
    )

    # ---- K3: quantize Y -------------------------------------------------- #
    art3 = _k3_artifact(ng)
    art3(
        _row(y),
        _row(yq, FP8),
        _row(ysc, tla.Float8E8M0),
        block_num=_vec_blocks(),
    )

    # ---- K4: MX GEMM [t,ng*1024] x [5120,ng*1024]^T -> out --------------- #
    art_mm(
        _row(yq, FP8),
        _col(wob.reshape(OUT, k2), FP8),
        _scale_a(ysc, m_pad, k2 // MX_SCALE_GROUP_NUM),
        _scale_b(
            descale_wob.reshape(OUT, k2 // MX_SCALE_GROUP_NUM),
            k2 // MX_SCALE_GROUP_NUM,
            OUT,
        ),
        _row(out_pad),
        block_num=cubes,
    )

    return out_pad[:t_rows]

# --------------------------------------------------------------------------- #
# hand written MX quantize: f32 -> e4m3 payload + E8M0 scale
# --------------------------------------------------------------------------- #
# ``tla.experimental.mx_to`` costs 34.4 us in the fused kernel (ablation:
# 98.09 -> 62.06 us).  Its bitcode runs ~60 vector instructions per 64 elements
# and ~32 of them are waste on the CAST_RINT path this operator uses: a 5-step
# DeInterleave/Max tree for the block maximum plus a second identical tree for
# the NaN flag, nine Duplicate constants rebuilt for every 64 elements, and six
# instructions that only matter for the directed round modes.
#
# The replacement below needs 25 instructions per 64 elements and is bit
# identical (probe: 3.15M payload bytes and 98304 scale bytes, 0 differences,
# 35.1 us -> 11.7 us for the same 768 x 4096 tile in 64 AIV):
#
#   * |x| has its sign bit clear, so its bit pattern orders like the number and
#     every NaN pattern sits above +inf, so ONE 32-bit vcmax per 32-lane group
#     gives both the block maximum and the NaN flag;
#   * the reciprocal is applied as the bit-built float 2^(127 - scale) (the
#     same trick quantizeToMx uses), so the fp8 hardware conversion with
#     CAST_RINT + SAT stays the only rounding and the tie behaviour matches.
#
# TLA restricts extern calls to one call site per buffer inside a vec.func, so
# the C side loops over the rows of the tile itself.

_MXQ_SRC = r"""
#include "kernel_operator.h"

namespace mxq_detail {

using namespace AscendC::Reg;
using AscendC::RoundMode;

// 64 f32 lanes -> 64 e4m3 bytes + 2 E8M0 scale bytes, one block per MX group.
template <int VAR>
__simd_callee__ inline void QuantRows(__ubuf__ float* src, __ubuf__ uint8_t* dst,
                                      __ubuf__ uint8_t* scale, uint32_t rows,
                                      uint32_t cols) {
    static constexpr CastTrait fp8Trait = {
        RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    RegTensor<int32_t> k262, k254, k127, k255;
    Duplicate(k262, 262);
    Duplicate(k254, 254);
    Duplicate(k127, 127);
    Duplicate(k255, 255);
    for (uint32_t row = 0; row < rows; ++row) {
        __ubuf__ float* in = src + row * cols;
        __ubuf__ uint8_t* out = dst + row * cols;
        __ubuf__ uint8_t* expo = scale + row * (cols >> 5);
        UnalignRegForLoad inLoad;
        UnalignRegForStore outStore;
        LoadUnAlignPre(inLoad, in);
        for (uint32_t pos = 0; pos < cols; pos += 64) {
            // Masks are re-derived inside the innermost loop on purpose: mask
            // registers are clobbered by CompareScalar below, and a single
            // hoisted copy survives only in small VFs (it silently broke in
            // the fused kernel with ~8% of groups off by one exponent).
            auto all = CreateMask<float, MaskPattern::ALL>();
            uint32_t half = 32;
            MaskReg lo = UpdateMask<float>(half);
            MaskReg hi;
            Not(hi, lo, all);
            RegTensor<float> x, normalized;
            RegTensor<fp8_e4m3fn_t> q8;
            LoadUnAlign<float>(x, inLoad, in, 64);
            RegTensor<int32_t> s;   // E8M0 scale bytes of this 64-element block
            if (VAR == 1) {
                Cast<fp8_e4m3fn_t, float, fp8Trait>(q8, x, all);
            } else {
                RegTensor<float> x_abs;
                RegTensor<uint32_t> b0, b1, sp, d0, d1;
                Abs(x_abs, x, all);
                RegTensor<uint32_t>& bits_abs =
                    reinterpret_cast<RegTensor<uint32_t>&>(x_abs);
                if (VAR == 0) {
                    // Empirically (dbg_mx_ab, T=1/NG=1 and T=96/NG=8): the mask from
                    // UpdateMask<float>(32) covers the UPPER 32 lanes here, so the
                    // reduce below that must yield the LOWER group maximum takes `hi`.
                    Reduce<ReduceType::MAX>(b0, bits_abs, hi);
                    Reduce<ReduceType::MAX>(b1, bits_abs, lo);
                    Duplicate(d0, b0, all);
                    Duplicate(d1, b1, all);
                } else {
                    // b0[i] = max over ax[32i .. 32i+31]; lane0 and lane1 are
                    // the two group maxima of this 64-element block.
                    RegTensor<uint32_t> e, o;
                    DeInterleave(e, o, bits_abs, bits_abs);
                    Max(b0, e, o, all);
                    for (int step = 0; step < 4; ++step) {
                        DeInterleave(e, o, b0, b0);
                        Max(b0, e, o, all);
                    }
                    DeInterleave(e, o, b0, b0);
                    Duplicate(d0, b0, all);     // group 0 maximum
                    Duplicate(d1, o, all);      // group 1 maximum
                }
                Select(sp, d0, d1, hi);
                RegTensor<int32_t>& bits = reinterpret_cast<RegTensor<int32_t>&>(sp);
                RegTensor<int32_t> exponent, t, shifted;
                ShiftRights(exponent, bits, int16_t(23), all);
                // E = max(exponent, 8) -> t = 262 - E clamped at 254; s = 254 - t
                Sub(t, k262, exponent, all);
                Mins(t, t, 254, all);
                Sub(s, k254, t, all);
                MaskReg isZero, isNan;
                CompareScalar<float, AscendC::CMPMODE::EQ>(
                    isZero, reinterpret_cast<RegTensor<float>&>(sp), 0.0f, all);
                Select(s, k127, s, isZero);    // all-zero group -> E8M0 0x7f
                CompareScalar<int32_t, AscendC::CMPMODE::GT>(
                    isNan, bits, int32_t(0x7f800000), all);
                Select(s, k255, s, isNan);     // any NaN -> E8M0 0xff
                Sub(shifted, k254, s, all);
                ShiftLefts(shifted, shifted, int16_t(23), all);
                Mul(normalized, x, reinterpret_cast<RegTensor<float>&>(shifted), all);
                Cast<fp8_e4m3fn_t, float, fp8Trait>(q8, normalized, all);
            }
            RegTensor<uint8_t> t0, t1;
            DeInterleave(t0, t1, reinterpret_cast<RegTensor<uint8_t>&>(q8),
                         reinterpret_cast<RegTensor<uint8_t>&>(q8));
            DeInterleave(t0, t1, t0, t0);
            StoreUnAlign<uint8_t>(out, t0, outStore, 64);
            if (VAR != 1) {
                // `s` holds one E8M0 byte per 32-element group: lanes 0..31 are group 0,
                // lanes 32..63 group 1. The store must emit [group0, group1] in order, so
                // the upper group's byte is pulled into lane 0 with a MAX reduce (the upper
                // half is uniform) and both bytes are stored one by one -- packing `s` with
                // DeInterleave would emit [group0, group0].
                RegTensor<uint32_t> s1, sh8, pair;
                Reduce<ReduceType::MAX>(s1, reinterpret_cast<RegTensor<uint32_t>&>(s), hi);
                ShiftLefts(sh8, s1, int16_t(8), all);
                Or(pair, reinterpret_cast<RegTensor<uint32_t>&>(s), sh8, all);
                // The two scale bytes are flushed per block: an accumulating
                // UnalignRegForStore shared with the payload store emitted
                // garbage in the fused kernel (see ITERATIONS.md).
                UnalignRegForStore scOne;
                __ubuf__ uint8_t* e0 = expo + (pos >> 5);
                StoreUnAlign<uint8_t>(e0, reinterpret_cast<RegTensor<uint8_t>&>(pair), scOne, 2);
                StoreUnAlignPost<uint8_t>(e0, scOne, 0);
            }
        }
        StoreUnAlignPost<uint8_t>(out, outStore, 0);
    }
}

}  // namespace mxq_detail

extern "C" {
[aicore] __attribute__((always_inline)) void mxq_full(
    uint64_t src, uint64_t dst, uint64_t scl, int32_t rows, int32_t cols, int32_t reps) {
    auto* s = reinterpret_cast<__ubuf__ float*>(src);
    auto* d = reinterpret_cast<__ubuf__ uint8_t*>(dst);
    auto* c = reinterpret_cast<__ubuf__ uint8_t*>(scl);
    for (int32_t r = 0; r < reps; ++r) {
        mxq_detail::QuantRows<0>(s, d, c, static_cast<uint32_t>(rows),
                                 static_cast<uint32_t>(cols));
    }
}
[aicore] __attribute__((always_inline)) void mxq_payload(
    uint64_t src, uint64_t dst, uint64_t scl, int32_t rows, int32_t cols, int32_t reps) {
    auto* s = reinterpret_cast<__ubuf__ float*>(src);
    auto* d = reinterpret_cast<__ubuf__ uint8_t*>(dst);
    auto* c = reinterpret_cast<__ubuf__ uint8_t*>(scl);
    for (int32_t r = 0; r < reps; ++r) {
        mxq_detail::QuantRows<1>(s, d, c, static_cast<uint32_t>(rows),
                                 static_cast<uint32_t>(cols));
    }
}
[aicore] __attribute__((always_inline)) void mxq_tree(
    uint64_t src, uint64_t dst, uint64_t scl, int32_t rows, int32_t cols, int32_t reps) {
    auto* s = reinterpret_cast<__ubuf__ float*>(src);
    auto* d = reinterpret_cast<__ubuf__ uint8_t*>(dst);
    auto* c = reinterpret_cast<__ubuf__ uint8_t*>(scl);
    for (int32_t r = 0; r < reps; ++r) {
        mxq_detail::QuantRows<2>(s, d, c, static_cast<uint32_t>(rows),
                                 static_cast<uint32_t>(cols));
    }
}
}
"""


@tla.extern(source=_MXQ_SRC, name="mxq_full")
def _mxq_full(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scl: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    cols: tla.Int32,
    reps: tla.Int32,
) -> None: ...


# --------------------------------------------------------------------------- #
# S0 quantiser in the bf16 / u16 domain (no f32 staging buffer)
#
# Ported from the reference register schedule (pypto deepseek_v4_1
# ``_compute_mx_block_scales`` / ``_quantize_to_fp8_payload``) and from the
# vendor PTO ``TQuant.hpp`` a5 (950DT) b16 kernels, which is the tuned
# implementation of exactly this problem:
#
#   * scale  : two DINTLV_B16 registers cover 256 values, so a 16-lane
#              datablock maximum is one 32-value MX group maximum (vcgmax).
#              byte = clamp(E-8, 0, 254) with no 0x7f/0xff special cases (that
#              is what reference.mx_quant does), and the reciprocal is the bf16
#              bit pattern (254-byte)<<7 == 0x7F00 - (g - 0x0400), i.e. an exact
#              power of two, so a bf16 multiply is bit identical to the f32
#              multiply by (254-s)<<23 that the old kernel did.
#   * payload: bf16 * reciprocal in the bf16 domain, widen ZERO/ONE (even/odd
#              element halves), f32->fp8 with PART_P0/PART_P1 (one byte per
#              4-byte lane each), OR them together and one PACK_B32 store, which
#              compacts the two adjacent bytes of every slot into 128
#              contiguous bytes.  No DeInterleave in the payload path.
#
# LAYOUT selects what vcgmax leaves in the destination register; it is picked
# by S0_MXQ_LAYOUT below and verified against reference.mx_quant byte for byte:
#   0 = one dense value per group in lanes 0..7
#   1 = each group maximum broadcast over its own 16-lane datablock
_MXQ_BF_SRC = r"""
#include "kernel_operator.h"

namespace mxqbf_detail {

using namespace AscendC::Reg;
using AscendC::RoundMode;

template <int LAYOUT>
__simd_callee__ inline void QuantRowsBf(__ubuf__ uint16_t* src, __ubuf__ uint8_t* dst,
                                        __ubuf__ uint8_t* scale, uint32_t rows,
                                        uint32_t cols, uint32_t scl_stride) {
    static constexpr CastTrait fp8P0 = {
        RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait fp8P1 = {
        RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait widenZ = {
        RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait widenO = {
        RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait narrowU8 = {
        RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    // No CompareScalar anywhere below, so these masks cannot be clobbered by
    // the hardware mask register side effects and are hoisted once per call.
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m8 = CreateMask<uint8_t, MaskPattern::ALL>();

    RegTensor<uint16_t> k7f80, k1024, k32512;
    Duplicate(k7f80, uint16_t(0x7F80));
    Duplicate(k1024, uint16_t(1024));
    Duplicate(k32512, uint16_t(0x7F00));

    // index register: lane k -> the lane holding its group's reciprocal
    RegTensor<uint16_t> idxLo, idxHi;
    RegTensor<int16_t>& idxLoI = reinterpret_cast<RegTensor<int16_t>&>(idxLo);
    RegTensor<int16_t>& idxHiI = reinterpret_cast<RegTensor<int16_t>&>(idxHi);
    Arange<int16_t, IndexOrder::INCREASE_ORDER>(idxLoI, int16_t(0));
    ShiftRights(idxLoI, idxLoI, int16_t(5), m16);
    if (LAYOUT == 0) {
        Adds(idxHiI, idxLoI, int16_t(4), m16);
    } else {
        Muls(idxLoI, idxLoI, int16_t(16), m16);
        Adds(idxHiI, idxLoI, int16_t(64), m16);
    }
    // u16 index that brings the 8 group scales of one chunk into lanes 0..7
    RegTensor<uint16_t> idxScl;
    RegTensor<int16_t>& idxSclI = reinterpret_cast<RegTensor<int16_t>&>(idxScl);
    Arange<int16_t, IndexOrder::INCREASE_ORDER>(idxSclI, int16_t(0));
    Muls(idxSclI, idxSclI, int16_t(16), m16);

    for (uint32_t row = 0; row < rows; ++row) {
        __ubuf__ uint16_t* in = src + row * cols;
        __ubuf__ uint8_t* out = dst + row * cols;
        // scl_stride == 0 keeps the compact (cols/32) layout that stage 0 and
        // the old GM stage 2 use; a non-zero stride pads every scale row so
        // each one starts 32-byte aligned.
        __ubuf__ uint8_t* expo = scale + row * ((scl_stride != 0) ? scl_stride : (cols >> 5));
        for (uint32_t pos = 0; pos < cols; pos += 256) {
            // ---- MX block scale + reciprocal, 256 values per iteration ----
            RegTensor<uint16_t> x0, x1;
            LoadAlign<uint16_t, LoadDist::DIST_DINTLV_B16>(x0, x1, in + pos);
            RegTensor<uint16_t> a0, a1, b, g, e, s7, sb, rev;
            And(a0, x0, k7f80, m16);
            And(a1, x1, k7f80, m16);
            Max(b, a0, a1, m16);
            ReduceDataBlock<ReduceType::MAX>(g, b, m16);
            Maxs(e, g, uint16_t(1024), m16);   // clamp E to >= 8
            Sub(s7, e, k1024, m16);            // (E-8)<<7, 0 when clamped
            ShiftRights(sb, s7, int16_t(7), m16);  // E8M0 byte = max(E-8, 0)
            Sub(rev, k32512, s7, m16);         // bf16 2^(127-byte)

            // ---- fp8 payload, 2 x 128 values ----
            for (int half = 0; half < 2; ++half) {
                RegTensor<bfloat16_t> xv, rb, y;
                LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(
                    xv, reinterpret_cast<__ubuf__ bfloat16_t*>(in + pos + half * 128));
                Gather(reinterpret_cast<RegTensor<uint16_t>&>(rb), rev,
                       half == 0 ? idxLo : idxHi);
                Mul(y, xv, rb, m16);
                RegTensor<float> fz, fo;
                Cast<float, bfloat16_t, widenZ>(fz, y, m16);
                Cast<float, bfloat16_t, widenO>(fo, y, m16);
                RegTensor<fp8_e4m3fn_t> q0, q1;
                Cast<fp8_e4m3fn_t, float, fp8P0>(q0, fz, m32);
                Cast<fp8_e4m3fn_t, float, fp8P1>(q1, fo, m32);
                RegTensor<uint8_t> qo;
                Or(qo, reinterpret_cast<RegTensor<uint8_t>&>(q0),
                   reinterpret_cast<RegTensor<uint8_t>&>(q1), m8);
                // PACK_B32 keeps the two low bytes of every 4-byte slot, i.e.
                // the even and the odd fp8 byte, in natural order: 128 bytes.
                StoreAlign<uint32_t, StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ uint32_t*>(out + pos + half * 128),
                    reinterpret_cast<RegTensor<uint32_t>&>(qo), m8);
            }

            // ---- 8 E8M0 scale bytes of this chunk ----
            RegTensor<uint16_t> sbg;
            RegTensor<uint8_t> sb8, sc8, scT;
            if (LAYOUT == 0) {
                Cast<uint8_t, uint16_t, narrowU8>(sb8, sb, m16);
            } else {
                Gather(sbg, sb, idxScl);
                Cast<uint8_t, uint16_t, narrowU8>(sb8, sbg, m16);
            }
            // the u16 -> u8 narrowing lands the bytes at even b8 positions
            DeInterleave(sc8, scT, sb8, sb8);
            // A fresh one-shot unaligned store per chunk: `Store(addr, reg,
            // count)` allocates and flushes its own ureg, so the store queue
            // cannot overflow however many 256-value chunks a row has (32 at
            // the S2 width of 8192 columns, versus 8 in the S0 probe).
            if (scl_stride != 0) {
                // Padded scale rows: the destination is 32-byte aligned, so the
                // 8 dense bytes go out with one aligned StoreAlign.  Its
                // 256-byte tail lands inside the row's own padding and the
                // strided copy only reads the first 8 bytes.  Unaligned per-row
                // stores (vstu/vstus) silently drop everything past the first
                // row of a 48-row epilogue tile.
                StoreAlign<uint8_t>(expo + (pos >> 5), sc8, m8);
            } else {
                // Compact rows: a fresh one-shot unaligned store per chunk, the
                // form stage 0 and the old GM stage 2 were verified with.
                UnalignRegForStore scStore;
                __ubuf__ uint8_t* scAddr = expo + (pos >> 5);
                StoreUnAlign<uint8_t>(scAddr, sc8, scStore, 8);
                StoreUnAlignPost<uint8_t>(scAddr, scStore, 0);
            }
        }
    }
}

}  // namespace mxqbf_detail

extern "C" {
[aicore] __attribute__((always_inline)) void mxq_bf(
    uint64_t src, uint64_t dst, uint64_t scl, int32_t rows, int32_t cols, int32_t reps,
    int32_t layout, int32_t scl_stride) {
    auto* s = reinterpret_cast<__ubuf__ uint16_t*>(src);
    auto* d = reinterpret_cast<__ubuf__ uint8_t*>(dst);
    auto* c = reinterpret_cast<__ubuf__ uint8_t*>(scl);
    for (int32_t r = 0; r < reps; ++r) {
        if (layout == 0) {
            mxqbf_detail::QuantRowsBf<0>(s, d, c, static_cast<uint32_t>(rows),
                                         static_cast<uint32_t>(cols),
                                         static_cast<uint32_t>(scl_stride));
        } else {
            mxqbf_detail::QuantRowsBf<1>(s, d, c, static_cast<uint32_t>(rows),
                                         static_cast<uint32_t>(cols),
                                         static_cast<uint32_t>(scl_stride));
        }
    }
}
}
"""


@tla.extern(source=_MXQ_BF_SRC, name="mxq_bf")
def _mxq_bf(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scl: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    cols: tla.Int32,
    reps: tla.Int32,
    layout: tla.Int32,
    scl_stride: tla.Int32,
) -> None: ...


# 0 / 1 pick the vcgmax destination layout, see _MXQ_BF_SRC.
S0_MXQ_LAYOUT = 0


# (timing variants of the probe are not needed here)
# @tla.extern(name="mxq_payload")
def _mxq_payload(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scl: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    cols: tla.Int32,
    reps: tla.Int32,
) -> None: ...


# @tla.extern(name="mxq_tree")
def _mxq_tree(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scl: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    cols: tla.Int32,
    reps: tla.Int32,
) -> None: ...


# --------------------------------------------------------------------------- #
# device wide barrier
# --------------------------------------------------------------------------- #
# The MIX 1:2 form of AscendC::SyncAll<false>(), lifted from the shipped
# fused_ffn example (tla/kernel/matmul/fused_ffn/ffn/sync_hard.py).  Its AIC
# half waits for both AIV sub blocks of its own pair, joins the FFTS barrier
# over every AIC, then publishes back to the pair; the AIV half arrives and
# waits for that publication.  One call therefore synchronises all 32 AIC and
# all 64 AIV, and both halves must call it the same number of times.


def _aic_wait_both_arrive(aiv_arrive, pipe) -> None:
    tla.cross_core_wait_flag(aiv_arrive, pipe, aiv_id=0)
    tla.cross_core_wait_flag(aiv_arrive, pipe, aiv_id=1)


def _aic_arrive_handshake(aiv_arrive, aic_ffts, aic_done) -> None:
    tla.pipe_barrier(tla.pipes.ALL)
    _aic_wait_both_arrive(aiv_arrive, tla.pipes.SCALAR)
    tla.cross_core_set_flag(aic_ffts, tla.pipes.FIX)
    tla.cross_core_wait_flag(aic_ffts, tla.pipes.SCALAR)
    tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


@tla.jit
def stage_barrier(aiv_arrive, aic_ffts, aic_done) -> None:
    """Device wide barrier: every AIC and every AIV passes it together."""
    with tla.cube():
        _aic_arrive_handshake(aiv_arrive, aic_ffts, aic_done)

    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
        aiv_sub = tla.arch.sub_block_idx()
        if aiv_sub == 0:
            tla.cross_core_set_flag(aiv_arrive, tla.pipes.MTE3, aiv_id=0)
        else:
            tla.cross_core_set_flag(aiv_arrive, tla.pipes.MTE3, aiv_id=1)
        tla.cross_core_wait_flag(aic_done, tla.pipes.SCALAR)


# --------------------------------------------------------------------------- #
# Streaming form: the same three barriers, cut open at chunk boundaries.
#
# S0 writes A in CHUNK_K wide column chunks (a multiple of the 32 wide MX scale
# group, and a multiple of the 512 wide head, so a chunk is whole heads and the
# MX scales of a chunk are exactly the scales of that store).  Each finished
# chunk is published to the cube side, which then runs the matching K steps of
# MM1 while the AIV builds the next chunk.  S2 publishes one 1024 wide K group
# of y at a time and MM2 consumes it the same way.
#
# A chunk boundary is a one way hand-off: the AIV drains its stores, sets
# aiv_pub (one mode 2 flag per pair, so both sub blocks must arrive) and carries
# on, while the AIC waits for its pair, joins the FFTS barrier over all AIC and
# proceeds.
# There is no return leg, so the AIV never stalls on the cube.  The FFTS
# barrier is the second half of the hand-off: it is what makes "my pair
# published the chunk" mean "every AIV published the chunk", which is required
# because a whole K chunk of A is read by every MM1 task.  Every AIC therefore
# has to reach every boundary, i.e. total tasks must equal block_num; the host
# side only enables this form when that holds.
CHUNK_K = K_A // 2  # two K chunks of 2048 columns, one fence each
CHUNK_GROUPS = K_A // CHUNK_K
# S2 publishes this many 1024 wide K groups of y at a time (2 -> 64 wide scale
# rows in UB, which is the level the mx_to scale path is known good at).
S2_GROUPS = 4
# How many chunks the producer may run ahead of the slowest consumer.  One
# credit is pre-opened per extra slot, so PIPE_DEPTH = 1 is strict lockstep.
PIPE_DEPTH = 2
# bn2 = OUT // 32 gives MM2 exactly one task per AIC, which the boundaries need.
PIPE_TILE2 = (K4_TILE[0], OUT // 32, K4_TILE[2])
# MM2 panel schedule: one L1 panel holds bkl K columns; the mad loop
# walks four K = bks sub-steps inside it (tools/mx_gemm_ring3.py).
PANEL_BKL = 512
PANEL_BKS = 128
PANEL_BKG = PANEL_BKL // MX_SCALE_GROUP_NUM


def _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release) -> None:
    """AIC half of one chunk boundary: wait for the pair, then release it."""
    tla.pipe_barrier(tla.pipes.ALL)
    _aic_wait_both_arrive(aiv_pub, tla.pipes.SCALAR)
    tla.cross_core_set_flag(aic_ffts, tla.pipes.FIX)
    tla.cross_core_wait_flag(aic_ffts, tla.pipes.SCALAR)
    tla.cross_core_set_flag(aic_release, tla.pipes.MTE3, aiv_id=0)
    tla.cross_core_set_flag(aic_release, tla.pipes.MTE3, aiv_id=1)


def _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release) -> None:
    """Same hand-off, but the arrival is waited on the MTE2 pipe.

    Used by MM2 only: the AIV side drains its own MTE3 queue before it
    publishes (``set/wait stored``), so by the time the flag is up the yq rows
    are really in GM and the waiting pipe is the one that reads them.
    """
    tla.pipe_barrier(tla.pipes.ALL)
    _aic_wait_both_arrive(aiv_pub, tla.pipes.MTE2)
    tla.cross_core_set_flag(aic_ffts, tla.pipes.FIX)
    tla.cross_core_wait_flag(aic_ffts, tla.pipes.SCALAR)
    tla.cross_core_set_flag(aic_release, tla.pipes.MTE3, aiv_id=0)
    tla.cross_core_set_flag(aic_release, tla.pipes.MTE3, aiv_id=1)


@dataclass(frozen=True)
class FusedTiling:
    """One descriptor for the whole fused kernel."""

    ng: tla.Constexpr[int] = 8
    bm1: tla.Constexpr[int] = K2_TILE[0]
    bn1: tla.Constexpr[int] = K2_TILE[1]
    bk1: tla.Constexpr[int] = K2_TILE[2]
    bm2: tla.Constexpr[int] = K4_TILE[0]
    bn2: tla.Constexpr[int] = K4_TILE[1]
    bk2: tla.Constexpr[int] = K4_TILE[2]
    pipe: tla.Constexpr[int] = 0
    s2g: tla.Constexpr[int] = 1


# --------------------------------------------------------------------------- #
# S0: inverse RoPE on the tail 64 of every head, then MX quantization (v5c K1)
# --------------------------------------------------------------------------- #
@tla.jit
def _s0_load(
    gm_x,
    gm_cos,
    gm_sin,
    ng,
    g,
    w0,
    rows_g,
    kw: tla.Constexpr[int],
    kc: tla.Constexpr[int],
    ub_bf,
    ub_cos,
    ub_sin,
    loaded,
) -> None:
    """Queue the 12 GM->UB copies of one batch into one UB slot.

    One descriptor per row: a multi-row (RPI, ROPE_DIM) tile faults with
    errcode 82 (MTE2 UB OOB) and an over-wide (1, RPI*ROPE_DIM) tile over the
    rank-2 table is silently clamped to the table's last-dim extent, so per-row
    copies are the only exact form for the 64-wide cos / sin rows.  The four x
    rows of a batch are ``ng`` rows apart (``r = w*ng + g``) and are fetched one
    at a time.  Row indices are clamped to the group's last row so a partly
    filled batch recomputes the last row instead of reading outside the tensor;
    the padded aq / asc rows it writes are never read back.

    ``loaded`` (MTE2 -> VECTOR) is set once every copy is queued, so the vector
    pipe consumes the whole batch with one wait.
    """
    c0 = 0
    c1 = 1
    RPI = 4

    d2_l = tla.make_layout(
        tla.make_shape(RPI, kw),
        tla.make_stride(kw, 1),
        origin_shape=tla.make_shape(RPI, kw),
        layoutTag=tla.arch.RowMajor,
    )
    cs_l = tla.make_layout(
        tla.make_shape(RPI, ROPE_DIM),
        tla.make_stride(ROPE_DIM, 1),
        origin_shape=tla.make_shape(RPI, ROPE_DIM),
        layoutTag=tla.arch.RowMajor,
    )

    bf2 = tla.make_tensor(ub_bf, d2_l)
    cos2 = tla.make_tensor(ub_cos, cs_l)
    sin2 = tla.make_tensor(ub_sin, cs_l)

    for jx in tla.range_constexpr(c0, RPI):
        idx = _smin(w0 + jx, rows_g - c1)
        tla.copy(
            tla.tile_view(bf2, tla.make_shape(1, kw), tla.make_coord(jx, c0)),
            tla.tile_view(
                gm_x, tla.make_shape(1, kw), tla.make_coord(idx * ng + g, kc)
            ),
        )
        tla.copy(
            tla.tile_view(
                cos2, tla.make_shape(1, ROPE_DIM), tla.make_coord(jx, c0)
            ),
            tla.tile_view(
                gm_cos, tla.make_shape(1, ROPE_DIM), tla.make_coord(idx, c0)
            ),
        )
        tla.copy(
            tla.tile_view(
                sin2, tla.make_shape(1, ROPE_DIM), tla.make_coord(jx, c0)
            ),
            tla.tile_view(
                gm_sin, tla.make_shape(1, ROPE_DIM), tla.make_coord(idx, c0)
            ),
        )
    tla.set_flag(loaded)


@tla.jit
def _s0_compute(
    gm_aq,
    gm_asc,
    g,
    w0,
    m_pad,
    kw: tla.Constexpr[int],
    kc: tla.Constexpr[int],
    ub_f32,
    ub_bf,
    ub_pay,
    ub_scl,
    ub_cos,
    ub_sin,
    loaded,
    free,
    converted,
    payfree,
) -> None:
    """Convert + inverse-RoPE one loaded batch, quantise it, write aq / asc.

    Called right after ``_s0_load`` of the *next* batch, so the next batch's
    copies are in flight while this batch is converted and stored.
    """
    c0 = 0
    c1 = 1
    RPI = 4
    KQ = kw // MX_SCALE_GROUP_NUM
    KCW = kw // VL
    # aq stores kw columns and asc stores KQ scale columns per chunk, so
    # both start at the same tile index along K.
    ks = kc

    d1_l = tla.make_layout(
        tla.make_shape(RPI * kw),
        tla.make_stride(1),
        origin_shape=tla.make_shape(RPI * kw),
        layoutTag=tla.arch.RowMajor,
    )
    d2_l = tla.make_layout(
        tla.make_shape(RPI, kw),
        tla.make_stride(kw, 1),
        origin_shape=tla.make_shape(RPI, kw),
        layoutTag=tla.arch.RowMajor,
    )
    s2_l = tla.make_layout(
        tla.make_shape(RPI, KQ),
        tla.make_stride(KQ, 1),
        origin_shape=tla.make_shape(RPI, KQ),
        layoutTag=tla.arch.RowMajor,
    )
    rope_l = tla.make_layout(tla.make_shape(ROPE_DIM), tla.make_stride(1))

    f_f32 = tla.make_tensor(ub_f32, d1_l)
    f_bf = tla.make_tensor(ub_bf, d1_l)
    pay2 = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), d2_l)
    scl2 = tla.make_tensor(tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0), s2_l)
    f_cos = tla.make_tensor(ub_cos, rope_l)
    f_sin = tla.make_tensor(ub_sin, rope_l)

    tla.wait_flag(loaded)

    with tla.vec.func(mode="simd"):
        # inverse RoPE on the last ROPE_DIM columns of every head, rounded to
        # bf16 in place: that bf16 value is exactly what reference.inverse_rope
        # hands to mx_quant, so the quantiser can consume ub_bf directly and the
        # bf16 -> f32 staging pass over all kw columns disappears.
        for j in tla.range_constexpr(c0, RPI):
            for hh in tla.range_constexpr(c0, kw // HEAD):
                ct = j * KCW + hh * CHUNKS_PER_HEAD + TAIL_CHUNK
                sgn, swp, evp = _rope_regs()
                cv = tla.gather(
                    tla.tile_view(
                        f_cos, tla.make_shape(ROPE_DIM), tla.make_coord(j)
                    ),
                    evp,
                )
                sv = tla.gather(
                    tla.tile_view(
                        f_sin, tla.make_shape(ROPE_DIM), tla.make_coord(j)
                    ),
                    evp,
                )
                xr = tla.tile_view(f_bf, tla.make_shape(VL), tla.make_coord(ct))
                xv = xr.load(_LOAD_UNPACK16).to(
                    tla.Float32, tla.params.CastParams()
                )
                pv = tla.gather(xv, swp)
                res = tla.add(tla.mul(xv, cv), tla.mul(tla.mul(pv, sv), sgn))
                xr.store(
                    res.to(
                        tla.BFloat16,
                        tla.params.CastParams(round_mode=RoundMode.CAST_RINT),
                    ),
                    tla.params.NormalStoreParams(
                        store_dist=tla.params.StoreDist.DIST_PACK_B32
                    ),
                )

    # The payload / scale buffers are single buffered: wait until the previous
    # batch's stores are done before the quantiser overwrites them.
    tla.wait_flag(payfree)

    with tla.vec.func(mode="simd"):
        _mxq_bf(
            tla.recast_ptr(ub_bf, dtype=tla.UInt8),
            tla.recast_ptr(ub_pay, dtype=tla.UInt8),
            tla.recast_ptr(ub_scl, dtype=tla.UInt8),
            RPI, kw, 1, S0_MXQ_LAYOUT, 0,
        )

    # ub_bf is the quantiser input now, so the slot only goes back to MTE2
    # after the extern has consumed it.
    tla.set_flag(free)

    tla.set_flag(converted)
    tla.wait_flag(converted)

    for jy in tla.range_constexpr(c0, RPI):
        tla.copy(
            tla.tile_view(
                gm_aq,
                tla.make_shape(1, kw),
                tla.make_coord(g * m_pad + w0 + jy, kc),
            ),
            tla.tile_view(
                pay2, tla.make_shape(1, kw), tla.make_coord(jy, c0)
            ),
        )
    for js in tla.range_constexpr(c0, RPI):
        tla.copy(
            tla.tile_view(
                gm_asc,
                tla.make_shape(1, KQ),
                tla.make_coord(g * m_pad + w0 + js, ks),
            ),
            tla.tile_view(
                scl2, tla.make_shape(1, KQ), tla.make_coord(js, c0)
            ),
        )
    tla.set_flag(payfree)


@tla.jit
def _stage_rope_quant(
    gm_x,
    gm_cos,
    gm_sin,
    gm_aq,
    gm_asc,
    ng: tla.Constexpr[int],
    wid,
    wnum,
    ub_f32,
    ub_bf0,
    ub_bf1,
    ub_pay,
    ub_scl,
    ub_cos0,
    ub_cos1,
    ub_sin0,
    ub_sin1,
    ld0,
    ld1,
    fr0,
    fr1,
    converted,
    payfree,
    nchunk: tla.Constexpr[int],
    publish: tla.Constexpr[int],
    aiv_pub,
    s0_fence,
    ub_pay2=None,
    ub_scl2=None,
    payfree2=None,
) -> None:
    """Every group's rows, four per iteration, group index fastest.

    Two UB slots act as a double buffer: the prologue loads this core's first
    batch into slot 0 and every iteration prefetches the next batch into the
    other slot before converting the current one, so MTE2 (loads), the vector
    pipe (convert / rope / mx_to) and MTE3 (aq / asc stores) overlap instead of
    running behind one ``pipe_barrier`` per batch.
    """
    c0 = 0
    c1 = 1
    RPI = 4

    n_rows = gm_x.origin_shape[0]
    m_pad = gm_aq.origin_shape[0] // ng
    rows_g = n_rows // ng
    n_batch = (rows_g + (RPI - c1)) // RPI
    anchor = _smax(rows_g - RPI, c0)
    stop = n_batch * ng

    # Pre-issue the slot credits and the payload credit so the first loads and
    # the first mx_to do not wait (same trick as mx_gemm_pipelined).
    #
    # The slot credits are primed once and then recycled across chunks: every
    # chunk's batch loop ends with exactly one credit on each slot flag (the
    # last compute of the slot, whichever slot it was), and the chunk drain
    # below guarantees those slots really are free, so the next chunk's first
    # load / prologue wait consumes a real event.  Re-priming per chunk would
    # double count and let a wait through before its slot was released.
    kw = K_A // nchunk
    # S0 的 payload / scale 也是双缓冲：给奇数批一块独立的 UB 和一份独立的
    # MTE3 credit，这样第 k+1 批的量化不必等第 k 批的 aq/asc 搬完。
    two_pay = ub_pay2 is not None
    pay_b = ub_pay if ub_pay2 is None else ub_pay2
    scl_b = ub_scl if ub_scl2 is None else ub_scl2
    pf_b = payfree if payfree2 is None else payfree2
    tla.set_flag(fr0)
    tla.set_flag(fr1)
    for jc in tla.range_constexpr(c0, nchunk):
        # tile_view coordinates count tiles, so a chunk of kw K columns
        # starts at tile jc along K, not at element jc * kw.
        kc = jc
        # The payload / scale buffers are single buffered, and the drain wait at
        # the end of the previous chunk consumed the credit, so re-issue it.
        tla.set_flag(payfree)
        if two_pay:
            tla.set_flag(pf_b)

        # Prologue: slot 0 holds this core's first batch.
        if wid < stop:
            tla.wait_flag(fr0)
            _s0_load(
                gm_x,
                gm_cos,
                gm_sin,
                ng,
                wid % ng,
                _smin((wid // ng) * RPI, anchor),
                rows_g,
                kw,
                kc,
                ub_bf0,
                ub_cos0,
                ub_sin0,
                ld0,
            )

        ph = tla.as_numeric(c0)
        for it in tla.range(wid, stop, wnum):
            g = it % ng
            bi = it // ng
            w0 = _smin(bi * RPI, anchor)
            nt = it + wnum
            if nt < stop:
                ntg = nt % ng
                nw0 = _smin((nt // ng) * RPI, anchor)
                if ph == c0:
                    tla.wait_flag(fr1)
                    _s0_load(
                        gm_x,
                        gm_cos,
                        gm_sin,
                        ng,
                        ntg,
                        nw0,
                        rows_g,
                        kw,
                        kc,
                        ub_bf1,
                        ub_cos1,
                        ub_sin1,
                        ld1,
                    )
                else:
                    tla.wait_flag(fr0)
                    _s0_load(
                        gm_x,
                        gm_cos,
                        gm_sin,
                        ng,
                        ntg,
                        nw0,
                        rows_g,
                        kw,
                        kc,
                        ub_bf0,
                        ub_cos0,
                        ub_sin0,
                        ld0,
                    )
            if ph == c0:
                _s0_compute(
                    gm_aq,
                    gm_asc,
                    g,
                    w0,
                    m_pad,
                    kw,
                    kc,
                    ub_f32,
                    ub_bf0,
                    ub_pay,
                    ub_scl,
                    ub_cos0,
                    ub_sin0,
                    ld0,
                    fr0,
                    converted,
                    payfree,
                )
            else:
                _s0_compute(
                    gm_aq,
                    gm_asc,
                    g,
                    w0,
                    m_pad,
                    kw,
                    kc,
                    ub_f32,
                    ub_bf1,
                    pay_b,
                    scl_b,
                    ub_cos1,
                    ub_sin1,
                    ld1,
                    fr1,
                    converted,
                    pf_b,
                )
            ph = c1 - ph

        # Drain this chunk's stores, then hand it to the cube side.  The chunk
        # is whole heads and whole MX scale groups, so nothing is cut in half.
        tla.wait_flag(payfree)
        if two_pay:
            tla.wait_flag(pf_b)
        # The drain has to be a full barrier: a chunk is readable only once
        # every MTE3 store of this AIV has landed in GM.
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(publish != 0):
            aiv_sub = tla.arch.sub_block_idx()
            # Funnel half 1: the device wide AIV fence.  Passing it means all
            # 64 AIV have drained their stores for this chunk, which is what
            # promotes the pair level signal below to a device wide guarantee
            # (a whole K chunk of A is read by every MM1 task).
            tla.cross_core_set_flag(s0_fence, tla.pipes.MTE3)
            tla.cross_core_wait_flag(s0_fence, tla.pipes.SCALAR)
            # Funnel half 2: pair level (mode 4), so the AIC waits on the very
            # cores that produced the rows it is about to read.
            if aiv_sub == 0:
                tla.cross_core_set_flag(aiv_pub, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_set_flag(aiv_pub, tla.pipes.MTE3, aiv_id=1)

# --------------------------------------------------------------------------- #
# S2: MX quantization of the MM1 output (v5c K3)
# --------------------------------------------------------------------------- #
@tla.jit
def _stage_quant_y(
    gm_y,
    gm_yq,
    gm_ysc,
    ng: tla.Constexpr[int],
    s2g: tla.Constexpr[int],
    gq_lo: tla.Constexpr[int],
    gq_hi: tla.Constexpr[int],
    wid,
    wnum,
    ub_f32,
    ub_bf,
    ub_pay,
    ub_scl,
    loaded,
    converted,
    publish: tla.Constexpr[int],
    aiv_pub,
    aic_release,
    stored,
    fence,
) -> None:
    c0 = 0
    c1 = 1
    kw = N1 * s2g
    sq = kw // MX_SCALE_GROUP_NUM
    rows = Q_ROWS_PER_ITER
    nchunk = kw // VL

    dense_l = tla.make_layout(
        tla.make_shape(rows, kw),
        tla.make_stride(kw, 1),
        origin_shape=tla.make_shape(rows, kw),
        layoutTag=tla.arch.RowMajor,
    )
    flat_l = tla.make_layout(
        tla.make_shape(rows * kw),
        tla.make_stride(1),
        origin_shape=tla.make_shape(rows * kw),
        layoutTag=tla.arch.RowMajor,
    )

    t_f32 = tla.make_tensor(ub_f32, dense_l)
    f_f32 = tla.make_tensor(ub_f32, flat_l)
    f_bf = tla.make_tensor(ub_bf, flat_l)
    f_payflat = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), flat_l)
    f_sclflat = tla.make_tensor(
        tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0),
        tla.make_layout(
            tla.make_shape(rows * sq),
            tla.make_stride(1),
            origin_shape=tla.make_shape(rows * sq),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    payload = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), dense_l)
    scale = tla.make_tensor(
        tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0),
        tla.make_layout(tla.make_shape(rows, sq), tla.make_stride(sq, 1)),
    )

    # One K group of y (1024 columns = one MM1 group, 8 whole scale groups) per
    # turn: as soon as every worker has stored this group it is published and
    # MM2 starts on it while the AIV quantises the next one.
    n_src = gm_y.origin_shape[0] // rows
    for gq in tla.range_constexpr(gq_lo, gq_hi):
        for q in tla.range(wid, n_src, wnum):
            r0 = q * rows
            tla.copy(
                tla.tile_view(f_bf, tla.make_shape(kw), tla.make_coord(c0)),
                tla.tile_view(
                    gm_y, tla.make_shape(1, kw), tla.make_coord(r0, gq)
                ),
            )
            tla.copy(
                tla.tile_view(f_bf, tla.make_shape(kw), tla.make_coord(c1)),
                tla.tile_view(
                    gm_y, tla.make_shape(1, kw), tla.make_coord(r0 + c1, gq)
                ),
            )
            tla.set_flag(loaded)
            tla.wait_flag(loaded)

            # y already arrives as bf16 (the MM1 L0C -> UB dump) and the
            # quantiser works in the bf16 domain, so the bf16 -> f32 staging
            # pass over the whole tile disappears.
            with tla.vec.func(mode="simd"):
                _mxq_bf(
                    tla.recast_ptr(ub_bf, dtype=tla.UInt8),
                    tla.recast_ptr(ub_pay, dtype=tla.UInt8),
                    tla.recast_ptr(ub_scl, dtype=tla.UInt8),
                    rows, kw, 1, S0_MXQ_LAYOUT, 0,
                )

            tla.set_flag(converted)
            tla.wait_flag(converted)

            tla.copy(
                tla.tile_view(
                    gm_yq, tla.make_shape(1, kw), tla.make_coord(r0, gq)
                ),
                tla.tile_view(f_payflat, tla.make_shape(kw), tla.make_coord(c0)),
            )
            tla.copy(
                tla.tile_view(
                    gm_ysc, tla.make_shape(1, sq), tla.make_coord(r0, gq)
                ),
                tla.tile_view(f_sclflat, tla.make_shape(sq), tla.make_coord(c0)),
            )
            tla.copy(
                tla.tile_view(
                    gm_yq, tla.make_shape(1, kw), tla.make_coord(r0 + c1, gq)
                ),
                tla.tile_view(f_payflat, tla.make_shape(kw), tla.make_coord(c1)),
            )
            tla.copy(
                tla.tile_view(
                    gm_ysc, tla.make_shape(1, sq), tla.make_coord(r0 + c1, gq)
                ),
                tla.tile_view(f_sclflat, tla.make_shape(sq), tla.make_coord(c1)),
            )
            tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)
        # The cross core flag only orders signals; the store queue needs its own
        # drain, or the cube side may issue MTE2 reads while the last rows are
        # still in flight.
        tla.set_flag(stored)
        tla.wait_flag(stored)
        if tla.const_expr(publish != 0):
            aiv_sub = tla.arch.sub_block_idx()
            # Funnel half 1: the device wide AIV fence, the S0 chunk boundary's
            # counterpart.  Passing it means every AIV has drained this chunk's
            # stores, which is what promotes the pair level signal below to a
            # device wide guarantee (a whole K half of yq is read by every MM2
            # task).
            tla.cross_core_set_flag(fence, tla.pipes.MTE3)
            tla.cross_core_wait_flag(fence, tla.pipes.SCALAR)
            if aiv_sub == 0:
                tla.cross_core_set_flag(aiv_pub, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_set_flag(aiv_pub, tla.pipes.MTE3, aiv_id=1)
            # Return leg: the cube side releases only after every AIC has
            # reached this boundary, i.e. this chunk is fully consumed.
            if aiv_sub == 0:
                tla.cross_core_wait_flag(aic_release, tla.pipes.SCALAR, aiv_id=0)
            else:
                tla.cross_core_wait_flag(aic_release, tla.pipes.SCALAR, aiv_id=1)


@tla.jit
def _stage_quant_y_epl(
    gm_yq,
    gm_ysc,
    bm: tla.Constexpr[int],
    bn: tla.Constexpr[int],
    ub_c,
    ub_bf,
    ub_pay,
    ub_scl,
    conv,
    yq_ub,
) -> None:
    """Fused stage 2: quantise MM1's L0C epilogue tile straight out of UB.

    ``_mix_task`` hands its finished (bm, bn) f32 tile to this pair's two AIV
    through UB with ``l0c2ub_mode=SPLIT_M``, so AIV ``sub`` owns the contiguous
    row half ``[sub * half, (sub + 1) * half)``.  The half is rounded to bf16 --
    the same value the old GM path got from the fixpipe's f32 -> bf16 -- and then
    quantised by the bf16 domain MX quantiser stage 0 uses, so y never has to be
    written to and read back from GM.
    """
    c0 = 0
    half = bm // 2
    sq = bn // MX_SCALE_GROUP_NUM
    m = gm_yq.origin_shape[0]
    n = gm_yq.origin_shape[1]
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    total = nm * nn
    sub = tla.arch.sub_block_idx()

    d1_l = tla.make_layout(
        tla.make_shape(half * bn),
        tla.make_stride(1),
        origin_shape=tla.make_shape(half * bn),
        layoutTag=tla.arch.RowMajor,
    )
    d2_l = tla.make_layout(
        tla.make_shape(half, bn),
        tla.make_stride(bn, 1),
        origin_shape=tla.make_shape(half, bn),
        layoutTag=tla.arch.RowMajor,
    )
    s2_l = tla.make_layout(
        tla.make_shape(half, bn),
        tla.make_stride(bn, 1),
        origin_shape=tla.make_shape(half, bn),
        layoutTag=tla.arch.RowMajor,
    )

    f_c = tla.make_tensor(ub_c, d1_l)
    f_bf = tla.make_tensor(ub_bf, d1_l)
    pay2 = tla.make_tensor(tla.recast_ptr(ub_pay, dtype=FP8), d2_l)
    sclp = tla.make_tensor(tla.recast_ptr(ub_scl, dtype=tla.Float8E8M0), s2_l)

    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        mt_l = task // nn
        nt_l = task % nn
        if mt_l < nm and nt_l < nn:
            # SPLIT_M halves the M dimension, so this AIV writes row tile
            # ``sub`` of the pair's tile; the scale column tile index is the
            # payload's because sq = bn / 32.
            rt = sub
            nt = nt_l
            tla.cross_core_wait_flag(yq_ub, tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                # f32 -> bf16 in place: the cast leaves the value in the low
                # two bytes of every 4-byte slot, so the store has to be
                # PACK_B32 (the same idiom the stage 0 RoPE store uses).
                for cc in tla.range(c0, half * bn // VL):
                    sv = tla.tile_view(
                        f_c, tla.make_shape(VL), tla.make_coord(cc))
                    dv = tla.tile_view(
                        f_bf, tla.make_shape(VL), tla.make_coord(cc))
                    dv.store(
                        sv.load().to(
                            tla.BFloat16,
                            tla.params.CastParams(
                                round_mode=RoundMode.CAST_RINT),
                        ),
                        tla.params.NormalStoreParams(
                            store_dist=tla.params.StoreDist.DIST_PACK_B32
                        ),
                    )
                # 48 unaligned scale stores overflow the pending-store state
                # of the extern (everything past the 32nd stayed unwritten in
                # the first attempt), so hand it three 16-row blocks.
                _mxq_bf(
                    tla.recast_ptr(ub_bf, dtype=tla.UInt8),
                    tla.recast_ptr(ub_pay, dtype=tla.UInt8),
                    tla.recast_ptr(ub_scl, dtype=tla.UInt8),
                    half, bn, 1, S0_MXQ_LAYOUT, bn,
                )
            # The quantiser writes UB asynchronously, so the stores below need
            # the explicit vector -> MTE3 ordering stage 2 used.
            tla.set_flag(conv)
            tla.wait_flag(conv)
            tla.copy(
                tla.tile_view(
                    gm_yq, tla.make_shape(half, bn), tla.make_coord(rt, nt)
                ),
                pay2,
            )
            # Scale rows are padded to bn bytes so the quantiser can store them
            # with aligned writes; this tile only picks the first sq.
            tla.copy(
                tla.tile_view(
                    gm_ysc, tla.make_shape(half, sq), tla.make_coord(rt, nt)
                ),
                tla.tile_view(sclp, tla.make_shape(half, sq), tla.make_coord(c0, c0)),
            )


@tla.jit
def _stage_mx_gemm_ring3(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    bm: tla.Constexpr[int],
    bn: tla.Constexpr[int],
    bk: tla.Constexpr[int],
    groups: tla.Constexpr[int],
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1b2,
    l1sa0,
    l1sa1,
    l1sb0,
    l1sb1,
    l1sb2,
    l0a,
    l0b,
    l0c,
    a_ready0,
    a_ready1,
    b_ready0,
    b_ready1,
    b_ready2,
    a_avail0,
    a_avail1,
    b_avail0,
    b_avail1,
    b_avail2,
    l0_ready,
    l0_avail,
    boundary_step: tla.Constexpr[int],
    publish_done: tla.Constexpr[int],
    aiv_pub,
    aic_ffts,
    aic_done,
    aic_release,
) -> None:
    """MM1 with 2 A slabs (distance 1) and 3 B slabs (distance 2).

    Body taken from tools/mx_gemm_ring3.py, where this schedule measured
    20.52 us standalone against 27.3 us for the two-slab body: the weight
    panels are the long pole (they are 2x the activation bytes per tile), so
    they get two turns of lookahead while the activations keep one.
    """
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype

    c0 = 0
    c1 = 1
    c2 = 2
    c3 = 3
    bkg = bk // MX_SCALE_GROUP_NUM

    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    nk = (gm_a.origin_shape[1] + bk - 1) // bk

    # Slab handles: A is zN, B is nZ (the mad_mx orientation).
    a_s0 = tla.make_tensor(
        l1a0, tla.make_layout_with_tag((bm, bk), dtype_a, tla.arch.zN)
    )
    a_s1 = tla.make_tensor(
        l1a1, tla.make_layout_with_tag((bm, bk), dtype_a, tla.arch.zN)
    )
    b_s0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((bk, bn), dtype_b, tla.arch.nZ)
    )
    b_s1 = tla.make_tensor(
        l1b1, tla.make_layout_with_tag((bk, bn), dtype_b, tla.arch.nZ)
    )
    b_s2 = tla.make_tensor(
        l1b2, tla.make_layout_with_tag((bk, bn), dtype_b, tla.arch.nZ)
    )
    t_l0a = tla.make_tensor(
        l0a, tla.make_layout_with_tag((bm, bk), dtype_a, tla.arch.zN)
    )
    t_l0b = tla.make_tensor(
        l0b, tla.make_layout_with_tag((bk, bn), dtype_b, tla.arch.nZ)
    )

    per_g = nm * nn
    total = groups * per_g

    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        grp = task // per_g
        rem = task % per_g
        mt_l = rem // nn
        nt_l = rem % nn
        if mt_l < nm and nt_l < nn:
            # Fold the group into the global tile indices: A / scale-A are
            # groups*nm row tiles, B / scale-B are groups*nn column tiles, C
            # stays (m rows, groups*n columns) so the row tile stays local.
            mt = grp * nm + mt_l
            nt = grp * nn + nt_l
            og = tla.tile_view(gm_c, tla.make_shape(bm, bn), tla.make_coord(mt_l, nt))
            l0_c = tla.make_tensor_like(l0c, og)

            # Chunk 0 of A has to be in GM before the prologue reads it.
            if tla.const_expr(boundary_step > 0):
                _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release)

            # Initial credits, drained at the end of the task so the flag
            # counters are back to zero for the next task on this core.
            tla.set_flag(a_avail0)
            tla.set_flag(a_avail1)
            tla.set_flag(b_avail0)
            tla.set_flag(b_avail1)
            tla.set_flag(b_avail2)
            tla.set_flag(l0_avail)

            # Prologue: A tile 0 into A slot 0, B tiles 0 and 1 into B slots
            # 0/1, so from the first turn on B is already two ahead.
            ga0 = tla.tile_view(gm_a, tla.make_shape(bm, bk), tla.make_coord(mt, c0))
            gsa0 = tla.tile_view(
                gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, c0)
            )
            tla.wait_flag(a_avail0)
            tla.copy(a_s0, ga0)
            tla.copy(tla.make_tensor_like(l1sa0, gsa0, tla.arch.zZMxScale), gsa0)
            tla.set_flag(a_ready0)

            gb0 = tla.tile_view(gm_b, tla.make_shape(bk, bn), tla.make_coord(c0, nt))
            gsb0 = tla.tile_view(
                gm_sb, tla.make_shape(bkg, bn), tla.make_coord(c0, nt)
            )
            tla.wait_flag(b_avail0)
            tla.copy(b_s0, gb0)
            tla.copy(tla.make_tensor_like(l1sb0, gsb0, tla.arch.nNMxScale), gsb0)
            tla.set_flag(b_ready0)
            if nk > c1:
                gb1 = tla.tile_view(
                    gm_b, tla.make_shape(bk, bn), tla.make_coord(c1, nt)
                )
                gsb1 = tla.tile_view(
                    gm_sb, tla.make_shape(bkg, bn), tla.make_coord(c1, nt)
                )
                tla.wait_flag(b_avail1)
                tla.copy(b_s1, gb1)
                tla.copy(tla.make_tensor_like(l1sb1, gsb1, tla.arch.nNMxScale), gsb1)
                tla.set_flag(b_ready1)

            aphase = tla.as_numeric(c0)
            bphase = tla.as_numeric(c0)
            for kb in tla.range(c0, nk, c1):
                # The prefetch below reads K tile kb+1, so the chunk / group it
                # belongs to has to be published before the copy is issued.
                if tla.const_expr(boundary_step > 0):
                    if kb + c1 < nk:
                        if (kb + c1) % boundary_step == c0:
                            _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release)
                # ---- MTE2: A prefetch, distance 1, into slot (kb+1) % 2
                if kb + c1 < nk:
                    if aphase == c0:
                        ga_n = tla.tile_view(
                            gm_a, tla.make_shape(bm, bk), tla.make_coord(mt, kb + c1)
                        )
                        gsa_n = tla.tile_view(
                            gm_sa,
                            tla.make_shape(bm, bkg),
                            tla.make_coord(mt, kb + c1),
                        )
                        tla.wait_flag(a_avail1)
                        tla.copy(a_s1, ga_n)
                        tla.copy(
                            tla.make_tensor_like(l1sa1, gsa_n, tla.arch.zZMxScale),
                            gsa_n,
                        )
                        tla.set_flag(a_ready1)
                    else:
                        ga_n0 = tla.tile_view(
                            gm_a, tla.make_shape(bm, bk), tla.make_coord(mt, kb + c1)
                        )
                        gsa_n0 = tla.tile_view(
                            gm_sa,
                            tla.make_shape(bm, bkg),
                            tla.make_coord(mt, kb + c1),
                        )
                        tla.wait_flag(a_avail0)
                        tla.copy(a_s0, ga_n0)
                        tla.copy(
                            tla.make_tensor_like(l1sa0, gsa_n0, tla.arch.zZMxScale),
                            gsa_n0,
                        )
                        tla.set_flag(a_ready0)

                # ---- MTE2: B prefetch, distance 2, into slot (kb+2) % 3
                if kb + c2 < nk:
                    if bphase == c0:
                        gb_n = tla.tile_view(
                            gm_b, tla.make_shape(bk, bn), tla.make_coord(kb + c2, nt)
                        )
                        gsb_n = tla.tile_view(
                            gm_sb,
                            tla.make_shape(bkg, bn),
                            tla.make_coord(kb + c2, nt),
                        )
                        tla.wait_flag(b_avail2)
                        tla.copy(b_s2, gb_n)
                        tla.copy(
                            tla.make_tensor_like(l1sb2, gsb_n, tla.arch.nNMxScale),
                            gsb_n,
                        )
                        tla.set_flag(b_ready2)
                    elif bphase == c1:
                        gb_n0 = tla.tile_view(
                            gm_b, tla.make_shape(bk, bn), tla.make_coord(kb + c2, nt)
                        )
                        gsb_n0 = tla.tile_view(
                            gm_sb,
                            tla.make_shape(bkg, bn),
                            tla.make_coord(kb + c2, nt),
                        )
                        tla.wait_flag(b_avail0)
                        tla.copy(b_s0, gb_n0)
                        tla.copy(
                            tla.make_tensor_like(l1sb0, gsb_n0, tla.arch.nNMxScale),
                            gsb_n0,
                        )
                        tla.set_flag(b_ready0)
                    else:
                        gb_n1 = tla.tile_view(
                            gm_b, tla.make_shape(bk, bn), tla.make_coord(kb + c2, nt)
                        )
                        gsb_n1 = tla.tile_view(
                            gm_sb,
                            tla.make_shape(bkg, bn),
                            tla.make_coord(kb + c2, nt),
                        )
                        tla.wait_flag(b_avail1)
                        tla.copy(b_s1, gb_n1)
                        tla.copy(
                            tla.make_tensor_like(l1sb1, gsb_n1, tla.arch.nNMxScale),
                            gsb_n1,
                        )
                        tla.set_flag(b_ready1)

                # ---- MTE1: A slab kb % 2 -> L0A
                if aphase == c0:
                    gsa_c = tla.tile_view(
                        gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, kb)
                    )
                    tla.wait_flag(a_ready0)
                    tla.wait_flag(l0_avail)
                    tla.copy(
                        t_l0a,
                        a_s0,
                        scale=tla.make_tensor_like(l1sa0, gsa_c, tla.arch.zZMxScale),
                    )
                    tla.set_flag(a_avail0)
                else:
                    gsa_c1 = tla.tile_view(
                        gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, kb)
                    )
                    tla.wait_flag(a_ready1)
                    tla.wait_flag(l0_avail)
                    tla.copy(
                        t_l0a,
                        a_s1,
                        scale=tla.make_tensor_like(l1sa1, gsa_c1, tla.arch.zZMxScale),
                    )
                    tla.set_flag(a_avail1)

                # ---- MTE1: B slab kb % 3 -> L0B
                if bphase == c0:
                    gsb_c = tla.tile_view(
                        gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kb, nt)
                    )
                    tla.wait_flag(b_ready0)
                    tla.copy(
                        t_l0b,
                        b_s0,
                        scale=tla.make_tensor_like(l1sb0, gsb_c, tla.arch.nNMxScale),
                    )
                    tla.set_flag(b_avail0)
                elif bphase == c1:
                    gsb_c1 = tla.tile_view(
                        gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kb, nt)
                    )
                    tla.wait_flag(b_ready1)
                    tla.copy(
                        t_l0b,
                        b_s1,
                        scale=tla.make_tensor_like(l1sb1, gsb_c1, tla.arch.nNMxScale),
                    )
                    tla.set_flag(b_avail1)
                else:
                    gsb_c2 = tla.tile_view(
                        gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kb, nt)
                    )
                    tla.wait_flag(b_ready2)
                    tla.copy(
                        t_l0b,
                        b_s2,
                        scale=tla.make_tensor_like(l1sb2, gsb_c2, tla.arch.nNMxScale),
                    )
                    tla.set_flag(b_avail2)

                # ---- CUBE
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                tla.mmad_mx(
                    l0_c,
                    t_l0a,
                    t_l0b,
                    init_c=kb == c0,
                    unit_flag=0b11 if kb == nk - c1 else 0b10,
                )
                tla.set_flag(l0_avail)

                aphase = c1 - aphase
                bphase = bphase + c1
                bphase = bphase % c3

            tla.wait_flag(a_avail0)
            tla.wait_flag(a_avail1)
            tla.wait_flag(b_avail0)
            tla.wait_flag(b_avail1)
            tla.wait_flag(b_avail2)
            tla.wait_flag(l0_avail)
            tla.copy(og, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))

            # MM1 is the last cube stage before the quantY stage, so its tail
            # publishes the B2 handshake for the AIV side.
            if tla.const_expr(publish_done != 0):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


# --------------------------------------------------------------------------- #
# S1 / S3: the pipelined MX mad kernel (v5c K2 / K4), one body, two callers
# --------------------------------------------------------------------------- #
@tla.jit
def _stage_mx_gemm_panel_l0db(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    bm: tla.Constexpr[int],
    bn: tla.Constexpr[int],
    groups: tla.Constexpr[int],
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1sa0,
    l1sa1,
    l1sb0,
    l1sb1,
    l0a0,
    l0a1,
    l0b0,
    l0b1,
    l0c,
    ab_ready0,
    ab_ready1,
    ab_avail0,
    ab_avail1,
    l0_ready0,
    l0_ready1,
    l0_avail0,
    l0_avail1,
    publish_done: tla.Constexpr[int],
    kpan0: tla.Constexpr[int],
    nkpan: tla.Constexpr[int],
    k_init: tla.Constexpr[int],
    k_out: tla.Constexpr[int],
    aic_done,
) -> None:
    """Panel GEMM (bkl = 4 * bks) with a two-slot L0 ring.

    Body taken verbatim from tools/mx_gemm_ring3.py ``mx_gemm_ring_panel_l0db``,
    where MM1 measured 22.73 -> 16.996 us and MM2 31.09 -> ~29 us: the L1 panel
    prefetch now overlaps an L0 copy of the *next* K = bks sub-step instead of
    idling behind the mad.  The accumulation order is unchanged (``init_c`` on
    the first sub-step of the first panel, ``unit_flag=0b11`` on the last
    sub-step of the last panel), which is what keeps it bit-exact.
    """
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype

    c0 = 0
    c1 = 1
    bkl = PANEL_BKL
    bks = PANEL_BKS
    bkg = bkl // MX_SCALE_GROUP_NUM
    skg = bks // MX_SCALE_GROUP_NUM

    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    kbase = kpan0
    nkp = nkpan


    a_p0 = tla.make_tensor(l1a0, tla.make_layout_with_tag((bm, bkl), dtype_a, tla.arch.zN))
    a_p1 = tla.make_tensor(l1a1, tla.make_layout_with_tag((bm, bkl), dtype_a, tla.arch.zN))
    b_p0 = tla.make_tensor(l1b0, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ))
    b_p1 = tla.make_tensor(l1b1, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ))
    sa_p0 = tla.make_tensor(
        l1sa0, tla.make_layout_with_tag((bm, bkg), tla.Float8E8M0, tla.arch.zZMxScale)
    )
    sa_p1 = tla.make_tensor(
        l1sa1, tla.make_layout_with_tag((bm, bkg), tla.Float8E8M0, tla.arch.zZMxScale)
    )
    sb_p0 = tla.make_tensor(
        l1sb0, tla.make_layout_with_tag((bkg, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    sb_p1 = tla.make_tensor(
        l1sb1, tla.make_layout_with_tag((bkg, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    t_l0a0 = tla.make_tensor(l0a0, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN))
    t_l0a1 = tla.make_tensor(l0a1, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN))
    t_l0b0 = tla.make_tensor(l0b0, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ))
    t_l0b1 = tla.make_tensor(l0b1, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ))


    # Element offsets of the four ordered sub-steps inside one panel.
    o0 = tla.as_numeric(c0)
    o1 = bks
    o2 = bks + bks
    o3 = bks + bks + bks
    q3 = skg + skg + skg

    per_g = nm * nn
    total = groups * per_g

    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        grp = task // per_g
        rem = task % per_g
        mt_l = rem // nn
        nt_l = rem % nn
        if mt_l < nm and nt_l < nn:
            mt = grp * nm + mt_l
            nt = grp * nn + nt_l
            og = tla.tile_view(gm_c, tla.make_shape(bm, bn), tla.make_coord(mt_l, nt))
            l0_c = tla.make_tensor_like(l0c, og)

            tla.set_flag(ab_avail0)
            tla.set_flag(ab_avail1)
            tla.set_flag(l0_avail0)
            tla.set_flag(l0_avail1)

            # Prologue: L1 panel 0 into slot 0.
            ga0 = tla.tile_view(gm_a, tla.make_shape(bm, bkl), tla.make_coord(mt, kbase))
            gsa0 = tla.tile_view(gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, kbase))
            gb0 = tla.tile_view(gm_b, tla.make_shape(bkl, bn), tla.make_coord(kbase, nt))
            gsb0 = tla.tile_view(gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kbase, nt))
            tla.wait_flag(ab_avail0)
            tla.copy(a_p0, ga0)
            tla.copy(sa_p0, gsa0)
            tla.copy(b_p0, gb0)
            tla.copy(sb_p0, gsb0)
            tla.set_flag(ab_ready0)

            phase = tla.as_numeric(c0)
            for kp in tla.range(c0, nkp, c1):
                # ---- MTE2: whole next panel (A and B) into the other L1 slot
                if kp + c1 < nkp:
                    if phase == c0:
                        ga_n = tla.tile_view(
                            gm_a, tla.make_shape(bm, bkl), tla.make_coord(mt, kbase + kp + c1)
                        )
                        gsa_n = tla.tile_view(
                            gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, kbase + kp + c1)
                        )
                        gb_n = tla.tile_view(
                            gm_b, tla.make_shape(bkl, bn), tla.make_coord(kbase + kp + c1, nt)
                        )
                        gsb_n = tla.tile_view(
                            gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kbase + kp + c1, nt)
                        )
                        tla.wait_flag(ab_avail1)
                        tla.copy(a_p1, ga_n)
                        tla.copy(sa_p1, gsa_n)
                        tla.copy(b_p1, gb_n)
                        tla.copy(sb_p1, gsb_n)
                        tla.set_flag(ab_ready1)
                    else:
                        ga_n0 = tla.tile_view(
                            gm_a, tla.make_shape(bm, bkl), tla.make_coord(mt, kbase + kp + c1)
                        )
                        gsa_n0 = tla.tile_view(
                            gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, kbase + kp + c1)
                        )
                        gb_n0 = tla.tile_view(
                            gm_b, tla.make_shape(bkl, bn), tla.make_coord(kbase + kp + c1, nt)
                        )
                        gsb_n0 = tla.tile_view(
                            gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kbase + kp + c1, nt)
                        )
                        tla.wait_flag(ab_avail0)
                        tla.copy(a_p0, ga_n0)
                        tla.copy(sa_p0, gsa_n0)
                        tla.copy(b_p0, gb_n0)
                        tla.copy(sb_p0, gsb_n0)
                        tla.set_flag(ab_ready0)

                # ---- MTE1 + CUBE: four ordered K = bks sub-steps, L0 double-buffered.
                # copy of sub-step j+1 is issued before the mmad of sub-step j.
                if phase == c0:
                    tla.wait_flag(ab_ready0)
                    a_s0_0 = tla.get_tile(
                        a_p0, tla.make_coord(c0, o0), tla.make_shape(bm, bks)
                    )
                    sa_s0_0 = tla.get_tile(
                        sa_p0, tla.make_coord(c0, o0), tla.make_shape(bm, skg)
                    )
                    b_s0_0 = tla.get_tile(
                        b_p0, tla.make_coord(o0, c0), tla.make_shape(bks, bn)
                    )
                    sb_s0_0 = tla.get_tile(
                        sb_p0, tla.make_coord(o0, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail0)
                    tla.copy(t_l0a0, a_s0_0, scale=sa_s0_0)
                    tla.copy(t_l0b0, b_s0_0, scale=sb_s0_0)
                    tla.set_flag(l0_ready0)
                    a_s0_1 = tla.get_tile(
                        a_p0, tla.make_coord(c0, o1), tla.make_shape(bm, bks)
                    )
                    sa_s0_1 = tla.get_tile(
                        sa_p0, tla.make_coord(c0, skg), tla.make_shape(bm, skg)
                    )
                    b_s0_1 = tla.get_tile(
                        b_p0, tla.make_coord(o1, c0), tla.make_shape(bks, bn)
                    )
                    sb_s0_1 = tla.get_tile(
                        sb_p0, tla.make_coord(skg, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail1)
                    tla.copy(t_l0a1, a_s0_1, scale=sa_s0_1)
                    tla.copy(t_l0b1, b_s0_1, scale=sb_s0_1)
                    tla.set_flag(l0_ready1)
                    tla.wait_flag(l0_ready0)
                    tla.mmad_mx(
                        l0_c, t_l0a0, t_l0b0,
                        init_c=kp < k_init,
                        unit_flag=0b10,
                    )
                    tla.set_flag(l0_avail0)
                    a_s0_2 = tla.get_tile(
                        a_p0, tla.make_coord(c0, o2), tla.make_shape(bm, bks)
                    )
                    sa_s0_2 = tla.get_tile(
                        sa_p0, tla.make_coord(c0, skg + skg), tla.make_shape(bm, skg)
                    )
                    b_s0_2 = tla.get_tile(
                        b_p0, tla.make_coord(o2, c0), tla.make_shape(bks, bn)
                    )
                    sb_s0_2 = tla.get_tile(
                        sb_p0, tla.make_coord(skg + skg, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail0)
                    tla.copy(t_l0a0, a_s0_2, scale=sa_s0_2)
                    tla.copy(t_l0b0, b_s0_2, scale=sb_s0_2)
                    tla.set_flag(l0_ready0)
                    tla.wait_flag(l0_ready1)
                    tla.mmad_mx(
                        l0_c, t_l0a1, t_l0b1,
                        init_c=kp < c0,
                        unit_flag=0b10,
                    )
                    tla.set_flag(l0_avail1)
                    a_s0_3 = tla.get_tile(
                        a_p0, tla.make_coord(c0, o3), tla.make_shape(bm, bks)
                    )
                    sa_s0_3 = tla.get_tile(
                        sa_p0, tla.make_coord(c0, q3), tla.make_shape(bm, skg)
                    )
                    b_s0_3 = tla.get_tile(
                        b_p0, tla.make_coord(o3, c0), tla.make_shape(bks, bn)
                    )
                    sb_s0_3 = tla.get_tile(
                        sb_p0, tla.make_coord(q3, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail1)
                    tla.copy(t_l0a1, a_s0_3, scale=sa_s0_3)
                    tla.copy(t_l0b1, b_s0_3, scale=sb_s0_3)
                    tla.set_flag(l0_ready1)
                    tla.set_flag(ab_avail0)
                    tla.wait_flag(l0_ready0)
                    tla.mmad_mx(
                        l0_c, t_l0a0, t_l0b0,
                        init_c=kp < c0,
                        unit_flag=0b10,
                    )
                    tla.set_flag(l0_avail0)
                    tla.wait_flag(l0_ready1)
                    tla.mmad_mx(
                        l0_c, t_l0a1, t_l0b1,
                        init_c=kp < c0,
                        unit_flag=0b11 if kp == nkp - c1 + (c1 - k_out) else 0b10,
                    )
                    tla.set_flag(l0_avail1)
                else:
                    tla.wait_flag(ab_ready1)
                    a_s1_0 = tla.get_tile(
                        a_p1, tla.make_coord(c0, o0), tla.make_shape(bm, bks)
                    )
                    sa_s1_0 = tla.get_tile(
                        sa_p1, tla.make_coord(c0, o0), tla.make_shape(bm, skg)
                    )
                    b_s1_0 = tla.get_tile(
                        b_p1, tla.make_coord(o0, c0), tla.make_shape(bks, bn)
                    )
                    sb_s1_0 = tla.get_tile(
                        sb_p1, tla.make_coord(o0, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail0)
                    tla.copy(t_l0a0, a_s1_0, scale=sa_s1_0)
                    tla.copy(t_l0b0, b_s1_0, scale=sb_s1_0)
                    tla.set_flag(l0_ready0)
                    a_s1_1 = tla.get_tile(
                        a_p1, tla.make_coord(c0, o1), tla.make_shape(bm, bks)
                    )
                    sa_s1_1 = tla.get_tile(
                        sa_p1, tla.make_coord(c0, skg), tla.make_shape(bm, skg)
                    )
                    b_s1_1 = tla.get_tile(
                        b_p1, tla.make_coord(o1, c0), tla.make_shape(bks, bn)
                    )
                    sb_s1_1 = tla.get_tile(
                        sb_p1, tla.make_coord(skg, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail1)
                    tla.copy(t_l0a1, a_s1_1, scale=sa_s1_1)
                    tla.copy(t_l0b1, b_s1_1, scale=sb_s1_1)
                    tla.set_flag(l0_ready1)
                    tla.wait_flag(l0_ready0)
                    tla.mmad_mx(
                        l0_c, t_l0a0, t_l0b0,
                        init_c=kp < k_init,
                        unit_flag=0b10,
                    )
                    tla.set_flag(l0_avail0)
                    a_s1_2 = tla.get_tile(
                        a_p1, tla.make_coord(c0, o2), tla.make_shape(bm, bks)
                    )
                    sa_s1_2 = tla.get_tile(
                        sa_p1, tla.make_coord(c0, skg + skg), tla.make_shape(bm, skg)
                    )
                    b_s1_2 = tla.get_tile(
                        b_p1, tla.make_coord(o2, c0), tla.make_shape(bks, bn)
                    )
                    sb_s1_2 = tla.get_tile(
                        sb_p1, tla.make_coord(skg + skg, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail0)
                    tla.copy(t_l0a0, a_s1_2, scale=sa_s1_2)
                    tla.copy(t_l0b0, b_s1_2, scale=sb_s1_2)
                    tla.set_flag(l0_ready0)
                    tla.wait_flag(l0_ready1)
                    tla.mmad_mx(
                        l0_c, t_l0a1, t_l0b1,
                        init_c=kp < c0,
                        unit_flag=0b10,
                    )
                    tla.set_flag(l0_avail1)
                    a_s1_3 = tla.get_tile(
                        a_p1, tla.make_coord(c0, o3), tla.make_shape(bm, bks)
                    )
                    sa_s1_3 = tla.get_tile(
                        sa_p1, tla.make_coord(c0, q3), tla.make_shape(bm, skg)
                    )
                    b_s1_3 = tla.get_tile(
                        b_p1, tla.make_coord(o3, c0), tla.make_shape(bks, bn)
                    )
                    sb_s1_3 = tla.get_tile(
                        sb_p1, tla.make_coord(q3, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail1)
                    tla.copy(t_l0a1, a_s1_3, scale=sa_s1_3)
                    tla.copy(t_l0b1, b_s1_3, scale=sb_s1_3)
                    tla.set_flag(l0_ready1)
                    tla.set_flag(ab_avail1)
                    tla.wait_flag(l0_ready0)
                    tla.mmad_mx(
                        l0_c, t_l0a0, t_l0b0,
                        init_c=kp < c0,
                        unit_flag=0b10,
                    )
                    tla.set_flag(l0_avail0)
                    tla.wait_flag(l0_ready1)
                    tla.mmad_mx(
                        l0_c, t_l0a1, t_l0b1,
                        init_c=kp < c0,
                        unit_flag=0b11 if kp == nkp - c1 + (c1 - k_out) else 0b10,
                    )
                    tla.set_flag(l0_avail1)

                phase = c1 - phase

            tla.wait_flag(ab_avail0)
            tla.wait_flag(ab_avail1)
            tla.wait_flag(l0_avail0)
            tla.wait_flag(l0_avail1)
            if tla.const_expr(k_out != 0):
                tla.copy(og, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            if tla.const_expr(publish_done != 0):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


@tla.jit
def _stage_mx_gemm_panel(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    bm: tla.Constexpr[int],
    bn: tla.Constexpr[int],
    groups: tla.Constexpr[int],
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1sa0,
    l1sa1,
    l1sb0,
    l1sb1,
    l0a,
    l0b,
    l0c,
    ab_ready0,
    ab_ready1,
    ab_avail0,
    ab_avail1,
    l0_ready,
    l0_avail,
    publish_done: tla.Constexpr[int],
    aic_done,
) -> None:
    """MM2 with 512-column L1 panels and K = 128 L0 sub-steps.

    Body taken from tools/mx_gemm_ring3.py ``mx_gemm_ring_panel``, where it
    measured 38.89 -> 31.49 us standalone (1972 -> 2362 GB/s effective): one
    80 KiB weight DMA per panel, then four ordered K = 128 mad steps out of the
    resident panel.  The accumulation order -- init_c on the first sub-step of
    the first panel, unit_flag=0b11 on the last sub-step of the last panel --
    is what keeps the result bit-exact.
    """
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype

    c0 = 0
    c1 = 1
    bkl = PANEL_BKL
    bks = PANEL_BKS
    bkg = bkl // MX_SCALE_GROUP_NUM
    skg = bks // MX_SCALE_GROUP_NUM

    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    nkp = (gm_a.origin_shape[1] + bkl - 1) // bkl


    # Panel handles (built once) and the L0 sub-tile handles.
    a_p0 = tla.make_tensor(l1a0, tla.make_layout_with_tag((bm, bkl), dtype_a, tla.arch.zN))
    a_p1 = tla.make_tensor(l1a1, tla.make_layout_with_tag((bm, bkl), dtype_a, tla.arch.zN))
    b_p0 = tla.make_tensor(l1b0, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ))
    b_p1 = tla.make_tensor(l1b1, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ))
    sa_p0 = tla.make_tensor(
        l1sa0, tla.make_layout_with_tag((bm, bkg), tla.Float8E8M0, tla.arch.zZMxScale)
    )
    sa_p1 = tla.make_tensor(
        l1sa1, tla.make_layout_with_tag((bm, bkg), tla.Float8E8M0, tla.arch.zZMxScale)
    )
    sb_p0 = tla.make_tensor(
        l1sb0, tla.make_layout_with_tag((bkg, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    sb_p1 = tla.make_tensor(
        l1sb1, tla.make_layout_with_tag((bkg, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    t_l0a = tla.make_tensor(l0a, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN))
    t_l0b = tla.make_tensor(l0b, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ))


    # Element offsets of the four ordered sub-steps inside one panel.
    o0 = tla.as_numeric(c0)
    o1 = bks
    o2 = bks + bks
    o3 = bks + bks + bks
    q3 = skg + skg + skg

    per_g = nm * nn
    total = groups * per_g

    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        grp = task // per_g
        rem = task % per_g
        mt_l = rem // nn
        nt_l = rem % nn
        if mt_l < nm and nt_l < nn:
            mt = grp * nm + mt_l
            nt = grp * nn + nt_l
            og = tla.tile_view(gm_c, tla.make_shape(bm, bn), tla.make_coord(mt_l, nt))
            l0_c = tla.make_tensor_like(l0c, og)

            tla.set_flag(ab_avail0)
            tla.set_flag(ab_avail1)
            tla.set_flag(l0_avail)

            # Prologue: panel 0 (A + scale, B + scale) into slot 0.
            ga0 = tla.tile_view(gm_a, tla.make_shape(bm, bkl), tla.make_coord(mt, c0))
            gsa0 = tla.tile_view(gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, c0))
            gb0 = tla.tile_view(gm_b, tla.make_shape(bkl, bn), tla.make_coord(c0, nt))
            gsb0 = tla.tile_view(gm_sb, tla.make_shape(bkg, bn), tla.make_coord(c0, nt))
            tla.wait_flag(ab_avail0)
            tla.copy(a_p0, ga0)
            tla.copy(sa_p0, gsa0)
            tla.copy(b_p0, gb0)
            tla.copy(sb_p0, gsb0)
            tla.set_flag(ab_ready0)

            phase = tla.as_numeric(c0)
            for kp in tla.range(c0, nkp, c1):
                # ---- MTE2: whole next panel (A and B) into the other slot
                if kp + c1 < nkp:
                    if phase == c0:
                        ga_n = tla.tile_view(
                            gm_a, tla.make_shape(bm, bkl), tla.make_coord(mt, kp + c1)
                        )
                        gsa_n = tla.tile_view(
                            gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, kp + c1)
                        )
                        gb_n = tla.tile_view(
                            gm_b, tla.make_shape(bkl, bn), tla.make_coord(kp + c1, nt)
                        )
                        gsb_n = tla.tile_view(
                            gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kp + c1, nt)
                        )
                        tla.wait_flag(ab_avail1)
                        tla.copy(a_p1, ga_n)
                        tla.copy(sa_p1, gsa_n)
                        tla.copy(b_p1, gb_n)
                        tla.copy(sb_p1, gsb_n)
                        tla.set_flag(ab_ready1)
                    else:
                        ga_n0 = tla.tile_view(
                            gm_a, tla.make_shape(bm, bkl), tla.make_coord(mt, kp + c1)
                        )
                        gsa_n0 = tla.tile_view(
                            gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, kp + c1)
                        )
                        gb_n0 = tla.tile_view(
                            gm_b, tla.make_shape(bkl, bn), tla.make_coord(kp + c1, nt)
                        )
                        gsb_n0 = tla.tile_view(
                            gm_sb, tla.make_shape(bkg, bn), tla.make_coord(kp + c1, nt)
                        )
                        tla.wait_flag(ab_avail0)
                        tla.copy(a_p0, ga_n0)
                        tla.copy(sa_p0, gsa_n0)
                        tla.copy(b_p0, gb_n0)
                        tla.copy(sb_p0, gsb_n0)
                        tla.set_flag(ab_ready0)

                # ---- MTE1 + CUBE: four ordered K = bks sub-steps
                if phase == c0:
                    tla.wait_flag(ab_ready0)
                    a_00 = tla.get_tile(a_p0, tla.make_coord(c0, o0), tla.make_shape(bm, bks))
                    sa_00 = tla.get_tile(sa_p0, tla.make_coord(c0, o0), tla.make_shape(bm, skg))
                    b_00 = tla.get_tile(b_p0, tla.make_coord(o0, c0), tla.make_shape(bks, bn))
                    sb_00 = tla.get_tile(sb_p0, tla.make_coord(o0, c0), tla.make_shape(skg, bn))
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_00, scale=sa_00)
                    tla.copy(t_l0b, b_00, scale=sb_00)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(l0_c, t_l0a, t_l0b, init_c=kp == c0, unit_flag=0b10)
                    tla.set_flag(l0_avail)

                    a_01 = tla.get_tile(a_p0, tla.make_coord(c0, o1), tla.make_shape(bm, bks))
                    sa_01 = tla.get_tile(sa_p0, tla.make_coord(c0, skg), tla.make_shape(bm, skg))
                    b_01 = tla.get_tile(b_p0, tla.make_coord(o1, c0), tla.make_shape(bks, bn))
                    sb_01 = tla.get_tile(sb_p0, tla.make_coord(skg, c0), tla.make_shape(skg, bn))
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_01, scale=sa_01)
                    tla.copy(t_l0b, b_01, scale=sb_01)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(l0_c, t_l0a, t_l0b, init_c=kp < c0, unit_flag=0b10)
                    tla.set_flag(l0_avail)

                    a_02 = tla.get_tile(a_p0, tla.make_coord(c0, o2), tla.make_shape(bm, bks))
                    sa_02 = tla.get_tile(
                        sa_p0, tla.make_coord(c0, skg + skg), tla.make_shape(bm, skg)
                    )
                    b_02 = tla.get_tile(b_p0, tla.make_coord(o2, c0), tla.make_shape(bks, bn))
                    sb_02 = tla.get_tile(
                        sb_p0, tla.make_coord(skg + skg, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_02, scale=sa_02)
                    tla.copy(t_l0b, b_02, scale=sb_02)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(l0_c, t_l0a, t_l0b, init_c=kp < c0, unit_flag=0b10)
                    tla.set_flag(l0_avail)

                    a_03 = tla.get_tile(a_p0, tla.make_coord(c0, o3), tla.make_shape(bm, bks))
                    sa_03 = tla.get_tile(sa_p0, tla.make_coord(c0, q3), tla.make_shape(bm, skg))
                    b_03 = tla.get_tile(b_p0, tla.make_coord(o3, c0), tla.make_shape(bks, bn))
                    sb_03 = tla.get_tile(sb_p0, tla.make_coord(q3, c0), tla.make_shape(skg, bn))
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_03, scale=sa_03)
                    tla.copy(t_l0b, b_03, scale=sb_03)
                    tla.set_flag(ab_avail0)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(
                        l0_c, t_l0a, t_l0b,
                        init_c=kp < c0,
                        unit_flag=0b11 if kp == nkp - c1 else 0b10,
                    )
                    tla.set_flag(l0_avail)
                else:
                    tla.wait_flag(ab_ready1)
                    a_10 = tla.get_tile(a_p1, tla.make_coord(c0, o0), tla.make_shape(bm, bks))
                    sa_10 = tla.get_tile(sa_p1, tla.make_coord(c0, o0), tla.make_shape(bm, skg))
                    b_10 = tla.get_tile(b_p1, tla.make_coord(o0, c0), tla.make_shape(bks, bn))
                    sb_10 = tla.get_tile(sb_p1, tla.make_coord(o0, c0), tla.make_shape(skg, bn))
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_10, scale=sa_10)
                    tla.copy(t_l0b, b_10, scale=sb_10)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(l0_c, t_l0a, t_l0b, init_c=kp < c0, unit_flag=0b10)
                    tla.set_flag(l0_avail)

                    a_11 = tla.get_tile(a_p1, tla.make_coord(c0, o1), tla.make_shape(bm, bks))
                    sa_11 = tla.get_tile(sa_p1, tla.make_coord(c0, skg), tla.make_shape(bm, skg))
                    b_11 = tla.get_tile(b_p1, tla.make_coord(o1, c0), tla.make_shape(bks, bn))
                    sb_11 = tla.get_tile(sb_p1, tla.make_coord(skg, c0), tla.make_shape(skg, bn))
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_11, scale=sa_11)
                    tla.copy(t_l0b, b_11, scale=sb_11)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(l0_c, t_l0a, t_l0b, init_c=kp < c0, unit_flag=0b10)
                    tla.set_flag(l0_avail)

                    a_12 = tla.get_tile(a_p1, tla.make_coord(c0, o2), tla.make_shape(bm, bks))
                    sa_12 = tla.get_tile(
                        sa_p1, tla.make_coord(c0, skg + skg), tla.make_shape(bm, skg)
                    )
                    b_12 = tla.get_tile(b_p1, tla.make_coord(o2, c0), tla.make_shape(bks, bn))
                    sb_12 = tla.get_tile(
                        sb_p1, tla.make_coord(skg + skg, c0), tla.make_shape(skg, bn)
                    )
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_12, scale=sa_12)
                    tla.copy(t_l0b, b_12, scale=sb_12)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(l0_c, t_l0a, t_l0b, init_c=kp < c0, unit_flag=0b10)
                    tla.set_flag(l0_avail)

                    a_13 = tla.get_tile(a_p1, tla.make_coord(c0, o3), tla.make_shape(bm, bks))
                    sa_13 = tla.get_tile(sa_p1, tla.make_coord(c0, q3), tla.make_shape(bm, skg))
                    b_13 = tla.get_tile(b_p1, tla.make_coord(o3, c0), tla.make_shape(bks, bn))
                    sb_13 = tla.get_tile(sb_p1, tla.make_coord(q3, c0), tla.make_shape(skg, bn))
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_13, scale=sa_13)
                    tla.copy(t_l0b, b_13, scale=sb_13)
                    tla.set_flag(ab_avail1)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(
                        l0_c, t_l0a, t_l0b,
                        init_c=kp < c0,
                        unit_flag=0b11 if kp == nkp - c1 else 0b10,
                    )
                    tla.set_flag(l0_avail)

                phase = c1 - phase

            tla.wait_flag(ab_avail0)
            tla.wait_flag(ab_avail1)
            tla.wait_flag(l0_avail)
            tla.copy(og, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            if tla.const_expr(publish_done != 0):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


@tla.jit
def _stage_mx_gemm(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    bm: tla.Constexpr[int],
    bn: tla.Constexpr[int],
    bk: tla.Constexpr[int],
    groups: tla.Constexpr[int],
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1sa0,
    l1sa1,
    l1sb0,
    l1sb1,
    l0a,
    l0b,
    l0c,
    ab_ready0,
    ab_ready1,
    l1_avail0,
    l1_avail1,
    l0_ready,
    l0_avail,
    boundary_step: tla.Constexpr[int],
    publish_done: tla.Constexpr[int],
    wait_mte2: tla.Constexpr[int],
    aiv_pub,
    aic_ffts,
    aic_done,
    aic_release,
) -> None:
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype

    c0 = 0
    c1 = 1
    bkg = bk // MX_SCALE_GROUP_NUM

    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    nk = (gm_a.origin_shape[1] + bk - 1) // bk

    per_g = nm * nn
    total = groups * per_g

    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        grp = task // per_g
        rem = task % per_g
        mt = rem // nn
        nt = rem % nn
        if mt < nm and nt < nn:
            # Fold the group into the global tile indices: A / scale-A / C are
            # stacked as groups * nm tiles of bm rows, B / scale-B as
            # groups * nn tiles of bn columns.
            mt = grp * nm + mt
            nt = grp * nn + nt
            # C is laid out as (m rows, groups * n cols): the group only
            # shifts the column tile, the row tile stays group-local.
            og = tla.tile_view(
                gm_c,
                tla.make_shape(bm, bn),
                tla.make_coord(mt - grp * nm, nt),
            )
            l0_c = tla.make_tensor_like(l0c, og)

            # Chunk 0 of A has to be in GM before the prologue reads it.
            if tla.const_expr(boundary_step > 0):
                if tla.const_expr(wait_mte2 != 0):
                    _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release)
                else:
                    _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release)

            tla.set_flag(l1_avail0)
            tla.set_flag(l1_avail1)
            tla.set_flag(l0_avail)

            # Prologue: K tile 0 into stage 0, so the first turn already has
            # a tile waiting while it issues the prefetch of tile 1.
            ga0 = tla.tile_view(
                gm_a, tla.make_shape(bm, bk), tla.make_coord(mt, c0)
            )
            gb0 = tla.tile_view(
                gm_b, tla.make_shape(bk, bn), tla.make_coord(c0, nt)
            )
            gsa0 = tla.tile_view(
                gm_sa, tla.make_shape(bm, bkg), tla.make_coord(mt, c0)
            )
            gsb0 = tla.tile_view(
                gm_sb, tla.make_shape(bkg, bn), tla.make_coord(c0, nt)
            )
            tla.wait_flag(l1_avail0)
            tla.copy(
                tla.make_tensor(
                    l1a0,
                    tla.make_layout_with_tag((bm, bk), dtype_a, tla.arch.zN),
                ),
                ga0,
            )
            tla.copy(tla.make_tensor_like(l1sa0, gsa0, tla.arch.zZMxScale), gsa0)
            tla.copy(
                tla.make_tensor(
                    l1b0,
                    tla.make_layout_with_tag((bk, bn), dtype_b, tla.arch.nZ),
                ),
                gb0,
            )
            tla.copy(tla.make_tensor_like(l1sb0, gsb0, tla.arch.nNMxScale), gsb0)
            tla.set_flag(ab_ready0)

            l1_phase = tla.as_numeric(c0)
            for kb in tla.range(c0, nk, c1):
                # The prefetch below reads K tile kb+1, so the chunk / group it
                # belongs to has to be published before the copy is issued.
                if tla.const_expr(boundary_step > 0):
                    if kb + c1 < nk:
                        if (kb + c1) % boundary_step == c0:
                            if tla.const_expr(wait_mte2 != 0):
                                _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release)
                            else:
                                _aic_acquire_mte2(aiv_pub, aic_ffts, aic_release)
                if kb + c1 < nk:
                    if l1_phase == c0:
                        ga_n1 = tla.tile_view(
                            gm_a,
                            tla.make_shape(bm, bk),
                            tla.make_coord(mt, kb + c1),
                        )
                        gb_n1 = tla.tile_view(
                            gm_b,
                            tla.make_shape(bk, bn),
                            tla.make_coord(kb + c1, nt),
                        )
                        gsa_n1 = tla.tile_view(
                            gm_sa,
                            tla.make_shape(bm, bkg),
                            tla.make_coord(mt, kb + c1),
                        )
                        gsb_n1 = tla.tile_view(
                            gm_sb,
                            tla.make_shape(bkg, bn),
                            tla.make_coord(kb + c1, nt),
                        )
                        tla.wait_flag(l1_avail1)
                        tla.copy(
                            tla.make_tensor(
                                l1a1,
                                tla.make_layout_with_tag(
                                    (bm, bk), dtype_a, tla.arch.zN
                                ),
                            ),
                            ga_n1,
                        )
                        tla.copy(
                            tla.make_tensor_like(l1sa1, gsa_n1, tla.arch.zZMxScale),
                            gsa_n1,
                        )
                        tla.copy(
                            tla.make_tensor(
                                l1b1,
                                tla.make_layout_with_tag(
                                    (bk, bn), dtype_b, tla.arch.nZ
                                ),
                            ),
                            gb_n1,
                        )
                        tla.copy(
                            tla.make_tensor_like(l1sb1, gsb_n1, tla.arch.nNMxScale),
                            gsb_n1,
                        )
                        tla.set_flag(ab_ready1)
                    else:
                        ga_n0 = tla.tile_view(
                            gm_a,
                            tla.make_shape(bm, bk),
                            tla.make_coord(mt, kb + c1),
                        )
                        gb_n0 = tla.tile_view(
                            gm_b,
                            tla.make_shape(bk, bn),
                            tla.make_coord(kb + c1, nt),
                        )
                        gsa_n0 = tla.tile_view(
                            gm_sa,
                            tla.make_shape(bm, bkg),
                            tla.make_coord(mt, kb + c1),
                        )
                        gsb_n0 = tla.tile_view(
                            gm_sb,
                            tla.make_shape(bkg, bn),
                            tla.make_coord(kb + c1, nt),
                        )
                        tla.wait_flag(l1_avail0)
                        tla.copy(
                            tla.make_tensor(
                                l1a0,
                                tla.make_layout_with_tag(
                                    (bm, bk), dtype_a, tla.arch.zN
                                ),
                            ),
                            ga_n0,
                        )
                        tla.copy(
                            tla.make_tensor_like(l1sa0, gsa_n0, tla.arch.zZMxScale),
                            gsa_n0,
                        )
                        tla.copy(
                            tla.make_tensor(
                                l1b0,
                                tla.make_layout_with_tag(
                                    (bk, bn), dtype_b, tla.arch.nZ
                                ),
                            ),
                            gb_n0,
                        )
                        tla.copy(
                            tla.make_tensor_like(l1sb0, gsb_n0, tla.arch.nNMxScale),
                            gsb_n0,
                        )
                        tla.set_flag(ab_ready0)
                if l1_phase == c0:
                    ga_c = tla.tile_view(
                        gm_a,
                        tla.make_shape(bm, bk),
                        tla.make_coord(mt, kb),
                    )
                    gb_c = tla.tile_view(
                        gm_b,
                        tla.make_shape(bk, bn),
                        tla.make_coord(kb, nt),
                    )
                    gsa_c = tla.tile_view(
                        gm_sa,
                        tla.make_shape(bm, bkg),
                        tla.make_coord(mt, kb),
                    )
                    gsb_c = tla.tile_view(
                        gm_sb,
                        tla.make_shape(bkg, bn),
                        tla.make_coord(kb, nt),
                    )
                    a_cur = tla.make_tensor(
                        l1a0,
                        tla.make_layout_with_tag(
                            (bm, bk), dtype_a, tla.arch.zN
                        ),
                    )
                    b_cur = tla.make_tensor(
                        l1b0,
                        tla.make_layout_with_tag(
                            (bk, bn), dtype_b, tla.arch.nZ
                        ),
                    )
                    sa_cur = tla.make_tensor_like(
                        l1sa0, gsa_c, tla.arch.zZMxScale
                    )
                    sb_cur = tla.make_tensor_like(
                        l1sb0, gsb_c, tla.arch.nNMxScale
                    )
                    tla.wait_flag(ab_ready0)
                    t_l0a = tla.make_tensor_like(l0a, a_cur, tla.arch.zN)
                    t_l0b = tla.make_tensor_like(l0b, b_cur, tla.arch.nZ)
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a, a_cur, scale=sa_cur)
                    tla.copy(t_l0b, b_cur, scale=sb_cur)
                    tla.set_flag(l1_avail0)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(
                        l0_c,
                        t_l0a,
                        t_l0b,
                        init_c=kb == c0,
                        unit_flag=0b11 if kb == nk - c1 else 0b10,
                    )
                    tla.set_flag(l0_avail)
                else:
                    ga_c1 = tla.tile_view(
                        gm_a,
                        tla.make_shape(bm, bk),
                        tla.make_coord(mt, kb),
                    )
                    gb_c1 = tla.tile_view(
                        gm_b,
                        tla.make_shape(bk, bn),
                        tla.make_coord(kb, nt),
                    )
                    gsa_c1 = tla.tile_view(
                        gm_sa,
                        tla.make_shape(bm, bkg),
                        tla.make_coord(mt, kb),
                    )
                    gsb_c1 = tla.tile_view(
                        gm_sb,
                        tla.make_shape(bkg, bn),
                        tla.make_coord(kb, nt),
                    )
                    a_cur1 = tla.make_tensor(
                        l1a1,
                        tla.make_layout_with_tag(
                            (bm, bk), dtype_a, tla.arch.zN
                        ),
                    )
                    b_cur1 = tla.make_tensor(
                        l1b1,
                        tla.make_layout_with_tag(
                            (bk, bn), dtype_b, tla.arch.nZ
                        ),
                    )
                    sa_cur1 = tla.make_tensor_like(
                        l1sa1, gsa_c1, tla.arch.zZMxScale
                    )
                    sb_cur1 = tla.make_tensor_like(
                        l1sb1, gsb_c1, tla.arch.nNMxScale
                    )
                    tla.wait_flag(ab_ready1)
                    t_l0a1 = tla.make_tensor_like(l0a, a_cur1, tla.arch.zN)
                    t_l0b1 = tla.make_tensor_like(l0b, b_cur1, tla.arch.nZ)
                    tla.wait_flag(l0_avail)
                    tla.copy(t_l0a1, a_cur1, scale=sa_cur1)
                    tla.copy(t_l0b1, b_cur1, scale=sb_cur1)
                    tla.set_flag(l1_avail1)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad_mx(
                        l0_c,
                        t_l0a1,
                        t_l0b1,
                        init_c=kb == c0,
                        unit_flag=0b11 if kb == nk - c1 else 0b10,
                    )
                    tla.set_flag(l0_avail)
                l1_phase = c1 - l1_phase

            tla.wait_flag(l1_avail0)
            tla.wait_flag(l1_avail1)
            tla.wait_flag(l0_avail)
            tla.copy(og, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            if tla.const_expr(publish_done != 0):
                # This stage's output is complete in GM: release the AIV side
                # without a device wide rendezvous.
                tla.pipe_barrier(tla.pipes.ALL)
                tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


# --------------------------------------------------------------------------- #
# the fused kernel
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# mix-fscale GEMM stage: the whole-call MX scale, one MTE2 pair per sub-step
# --------------------------------------------------------------------------- #
# Body taken from tools/mx_gemm_ring3.py ``mx_gemm_ring_panel_mix`` with its
# ``--mix-fscale`` branch resolved (that kernel also supports a per-panel scale
# schedule, which is not used here):
#
#   L1 = nz A chunk slots (bm x bkl_a) + 1 whole-call A scale zone
#        + 2 B panel slots (bkl x bn) + 1 whole-call B scale zone
#
# The win over the l0db panel kernel is that the MX scales are copied *once for
# the whole K of the call* in the prologue instead of once per panel, so a
# sub-step issues two MTE2 copies (A, B) instead of four.  Same session, same
# shapes, bit identical results (tools/mx_gemm_ring3.py; ITERATIONS.md):
#
#   MM1 (m=96, n=1024, k=4096, 8 groups)  l0db 15.70 -> mix 14.05 us
#   MM2 (m=96, n=5120, k=8192, 1 group)   l0db 21.0  -> mix 18.37 us
#
# ``bkl_a < bkl`` matters: with ``bkl_a = bkl`` one A zone serialises the A copy
# behind the panel and MM1 measured 16.04 us (worse than l0db).
MIX1_BKL = 512  # MM1 L1 B panel K (one call covers CHUNK_K = 2048)
MIX1_BKL_A = 256  # MM1 L1 A chunk K: two zones, so A stays double buffered
MIX1_BN = K2_TILE[1]  # 256, MM1 N tile
MIX1_SKG = CHUNK_K // MX_SCALE_GROUP_NUM  # 64 whole-call scale groups
MIX1_NPAN = CHUNK_K // MIX1_BKL  # 4 B panels per call
MIX1_NSUB = MIX1_BKL // PANEL_BKS  # 4 ordered sub-steps per panel
MIX1_NZONE = MIX1_BKL // MIX1_BKL_A  # 2 A zones per panel
MIX1_NCB = MIX1_BKL_A // PANEL_BKS  # 2 sub-steps per A zone

# MM1's p2b schedule (ported from ``tools/mx_gemm_ring3_mm1x.py``,
# ``mx_gemm_ring_p2b``): 256-column B panels on a 2-slot ring and a 3-deep ring
# of 256-column A chunks carved out of l1a0.  Standalone MM1 (g8, 96x1024x4096):
# mix1 14.32 us -> p2b 13.387 us, same worst_max_abs.
MIX3_BKL = 256  # MM1 p2b B panel K
MIX3_BKA = 256  # A chunk K, MIX3_NSUB L0 sub-steps each
MIX3_NA = 3  # A chunk ring depth, all carved out of l1a0
MIX3_NB = 3  # B panel slots (one whole l1b slab each): drain panel p
# while p+1 and p+2 stream in, i.e. a prefetch distance of 2.
MIX3_NPAN = CHUNK_K // MIX3_BKL  # 8 B panels per call
MIX3_NCH = CHUNK_K // MIX3_BKA  # 8 A chunks per call
MIX3_NSUB = MIX3_BKL // PANEL_BKS  # 2 ordered sub-steps per panel
MIX_BKS = PANEL_BKS  # 128 L0 K
MIX_SKG_S = MIX_BKS // MX_SCALE_GROUP_NUM  # 4 scale groups per sub-step

# MM2 tiling: filled in by ``_set_mix_cfg`` (it depends on ng, because the K of
# one MM2 call is ng * N1 / 2 and a call's panel count has to be even).
#   ng = 8 -> bkl 1024, bkl_a 512, 4 panels of K 4096 per call
#   ng = 4 -> bkl 1024, bkl_a 512, 2 panels of K 2048 per call
#   ng = 2 -> bkl  512, bkl_a 256, 2 panels of K 1024 per call
#   ng = 1 -> bkl  256, bkl_a 256, 2 panels of K  512 per call
MIX2_BKL = 1024
MIX2_BKL_A = 512
MIX2_BN = PIPE_TILE2[1]  # 160, MM2 N tile (OUT / 32)
MIX2_SKG = 128
MIX2_NPAN = 4
MIX2_NSUB = 8
MIX2_NZONE = 2
MIX2_NCB = 4

# p2 schedule (ported from ``tools/mx_gemm_ring3.py --impl p2``).  The K of one
# MM2 call is walked in 1024 wide B panels, but the LAST 1024 of every call is
# split into four 256 panels: the tail cube burst that MTE2 has to wait for
# before L0C may go to GM shrinks 4x, and the widest A chunk shrinks with it, so
# the A ring runs deeper (5 chunks = 1280 K of prefetch distance instead of the
# 1024 K that two 512 chunks give).
MIX2_BKA = 256  # MM2 L1 A chunk K
MIX2_NA = 5  # A chunk slots in the ring (3 in slab 0, 2 in slab 1)
MIX2_NB = 3  # B panel slots # <<< mm2x lever1 (B ring 3 slots)
# Last 0.8us lever A: MM2 B panels already in L1 when the walk starts.
MIX2_BPRE = 1
MIX2_PAN = 1024  # nominal panel K per ``pan0`` unit (the caller's stride)
MIX2_W = []  # one MM2 call's panel widths, filled by ``_set_mix_cfg``


def _mix2_widths(khalf):
    # Uniform panels: # <<< mm2x lever2 (single call over the whole K)
    if khalf % MIX2_PAN == 0:
        return [MIX2_PAN] * (khalf // MIX2_PAN)
    tail = 4 * MIX2_BKA
    if khalf >= 2 * MIX2_PAN:
        return [MIX2_PAN] * ((khalf - tail) // MIX2_PAN) + [MIX2_BKA] * 4
    return [MIX2_BKA] * (khalf // MIX2_BKA)

# L1 pool sizes for this artifact (compile-time constants, set by the host).
MIX_L1A_N = 0
MIX_L1A1_N = 0
MIX_L1B_N = 0
MIX_L1SA_N = 0
MIX_L1SB_N = 0


def _mix_mmad(l0_c, t_a, t_b, ready, avail, init_c, unit_flag):
    """CUBE: drain one L0 slot, then hand the slot back to MTE1."""
    tla.wait_flag(ready)
    tla.mmad_mx(l0_c, t_a, t_b, init_c=init_c, unit_flag=unit_flag)
    tla.set_flag(avail)


def _mix_views(bm, bn, bkl, bkl_a, bks, skg_all, dtype_a, dtype_b,
               l1a0, l1a1, l1b0, l1b1, l1sa, l1sb, l0a0, l0a1, l0b0, l0b1):
    """Open the L1 / L0 views of one stage on the shared pools (plain python)."""
    a_p = [
        tla.make_tensor(l1a0, tla.make_layout_with_tag((bm, bkl_a), dtype_a, tla.arch.zN)),
        tla.make_tensor(l1a1, tla.make_layout_with_tag((bm, bkl_a), dtype_a, tla.arch.zN)),
    ]
    b_p = [
        tla.make_tensor(l1b0, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ)),
        tla.make_tensor(l1b1, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ)),
    ]
    sa = tla.make_tensor(
        l1sa, tla.make_layout_with_tag((bm, skg_all), tla.Float8E8M0, tla.arch.zZMxScale)
    )
    sb = tla.make_tensor(
        l1sb, tla.make_layout_with_tag((skg_all, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    t_la = [
        tla.make_tensor(l0a0, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN)),
        tla.make_tensor(l0a1, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN)),
    ]
    t_lb = [
        tla.make_tensor(l0b0, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ)),
        tla.make_tensor(l0b1, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ)),
    ]
    return a_p, sa, b_p, sb, t_la, t_lb


def _mix_task(gm_a, gm_b, gm_sa, gm_sb, mt, nt, og, l0_c,
              ub_cube, t_l0c, l0c2ub, yq_ub,
              a_p, sa, b_p, sb, t_la, t_lb,
              a_ready, a_avail, b_ready, b_avail, l0_ready, l0_avail,
              bm, bn, bkl, bkl_a, bks, skg_all, nkp,
              nsub, nzone, ncb, skgs,
              pan0, sk0, k_init, uf_final, k_out, publish_done, aic_done, pro_b):
    """One cube task of a mix-fscale stage.

    Module level, so every branch here is plain python and the K walk is a
    static unroll: the runtime ``if`` (the task guard) stays in the ``@tla.jit``
    wrapper, the only place the AST rewriter lowers it correctly.

    ``pan0`` / ``sk0`` place this call inside the global K: ``pan0`` counts B
    panels of this stage's ``bkl``, ``sk0`` counts whole-call scale zones.
    ``pro_b = 0`` means the B scale and B panel 0 are already in L1 (the MM2
    cold start is emitted before the yq hand-off).
    """
    c0 = 0
    c1 = 1
    c2 = 2
    z = tla.as_numeric(c0)
    a_z = pan0 * nzone

    for _f in a_avail:
        tla.set_flag(_f)
    for _f in l0_avail:
        tla.set_flag(_f)
    if pro_b:
        for _f in b_avail:
            tla.set_flag(_f)
        if pro_b == 2:
            # The B scale and panel ``pan0`` were already pushed into L1 by
            # ``_stage_mix_gemm1_bcopy`` before the slab gate, so only the
            # credits are opened here.  ``b_ready[0]`` is published on MTE2,
            # i.e. after the copies that block already queued on the same pipe.
            tla.wait_flag(b_avail[0])
            tla.set_flag(b_ready[0])
        else:
            # B side first: the whole-call B scale, then panel ``pan0``.  MTE2
            # is in-order, so the sub-steps that wait ``b_ready`` find the
            # scale in L1.
            tla.copy(sb, tla.tile_view(gm_sb, tla.make_shape(skg_all, bn),
                                       tla.make_coord(sk0, nt)))
            tla.wait_flag(b_avail[0])
            tla.copy(b_p[0], tla.tile_view(gm_b, tla.make_shape(bkl, bn),
                                           tla.make_coord(pan0, nt)))
            tla.set_flag(b_ready[0])
    # A side: the whole-call scale, then the ``nzone`` chunks of panel ``pan0``.
    tla.copy(sa, tla.tile_view(gm_sa, tla.make_shape(bm, skg_all),
                               tla.make_coord(mt, sk0)))
    for c in range(nzone):
        tla.wait_flag(a_avail[c])
        tla.copy(a_p[c], tla.tile_view(gm_a, tla.make_shape(bm, bkl_a),
                                       tla.make_coord(mt, a_z + c)))
        tla.set_flag(a_ready[c])

    def _pref_b(kp, slot):
        """MTE2: B panel ``pan0 + kp`` into B slot ``slot``."""
        tla.wait_flag(b_avail[slot])
        tla.copy(b_p[slot], tla.tile_view(gm_b, tla.make_shape(bkl, bn),
                                          tla.make_coord(pan0 + kp, nt)))
        tla.set_flag(b_ready[slot])

    def _drain(kp, slot, refill, kc, uf_last):
        """MTE1 + CUBE: the ``nsub`` ordered sub-steps of B slot ``slot``.

        ``refill`` is a python bool: reload the A chunk slots (panel base chunk
        ``kc``) as they free up.  ``kc`` is local to the call, which is why the
        A refill never crosses the call's last panel and cannot read past GM.
        """
        bp = b_p[slot]
        tla.wait_flag(b_ready[slot])
        for j in range(nsub):
            mz = j // ncb  # A zone holding this sub-step
            o = j % ncb  # sub-step inside that zone
            s = j % 2
            if o == 0:
                tla.wait_flag(a_ready[mz])
            js = kp * nsub + j
            tla.wait_flag(l0_avail[s])
            tla.copy(
                t_la[s],
                tla.get_tile(a_p[mz], tla.make_coord(z, bks * o),
                             tla.make_shape(bm, bks)),
                scale=tla.get_tile(sa, tla.make_coord(z, skgs * js),
                                   tla.make_shape(bm, skgs)),
            )
            tla.copy(
                t_lb[s],
                tla.get_tile(bp, tla.make_coord(bks * j, z),
                             tla.make_shape(bks, bn)),
                scale=tla.get_tile(sb, tla.make_coord(skgs * js, z),
                                   tla.make_shape(skgs, bn)),
            )
            tla.set_flag(l0_ready[s])
            if j >= 1:
                p = 1 - s
                _mix_mmad(l0_c, t_la[p], t_lb[p], l0_ready[p], l0_avail[p],
                          (kp < k_init) if j - 1 == 0 else False, 0b10)
            if o == ncb - 1:
                # A zone mz fully read: hand it back, then refill it with the
                # next panel's namesake zone (set/wait keeps the credits even).
                tla.set_flag(a_avail[mz])
                tla.wait_flag(a_avail[mz])
                if refill:
                    tla.copy(a_p[mz], tla.tile_view(
                        gm_a, tla.make_shape(bm, bkl_a),
                        tla.make_coord(mt, a_z + kc + mz)))
                    tla.set_flag(a_ready[mz])
        tla.set_flag(b_avail[slot])
        last = (nsub - 1) % 2
        _mix_mmad(l0_c, t_la[last], t_lb[last], l0_ready[last], l0_avail[last],
                  (kp < k_init) if nsub == 1 else False, uf_last)

    # Two panels per step with static slot choices, the last pair peeled off so
    # the A refill (which prefetches panel kp + 1) can never be emitted out of
    # range -- an out-of-bounds GM copy hangs the task instead of corrupting it.
    for kp2 in range(c0, nkp - c2, c2):
        _pref_b(kp2 + c1, 1)
        _drain(kp2, 0, True, (kp2 + c1) * nzone, 0b10)
        _pref_b(kp2 + c2, 0)
        _drain(kp2 + c1, 1, True, (kp2 + c2) * nzone, 0b10)
    ke = nkp - c2
    _pref_b(ke + c1, 1)
    _drain(ke, 0, True, (ke + c1) * nzone, 0b10)
    _drain(ke + c1, 1, False, z, uf_final)

    for _f in b_avail:
        tla.wait_flag(_f)
    for _f in l0_avail:
        tla.wait_flag(_f)
    if k_out:
        # Fused S2: the finished (bm, bn) f32 tile goes straight to this pair's
        # two AIV through UB (SPLIT_M hands each AIV a contiguous row half)
        # instead of being written to y in GM and read back by a later stage.
        # unit_flag must stay 0b11 or the f32 lanes come back interleaved.
        tla.copy(ub_cube, t_l0c, l0c2ub)
        tla.cross_core_set_flag(yq_ub, tla.pipes.FIX)
    if publish_done:
        tla.pipe_barrier(tla.pipes.ALL)
        tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


def _mix2_views(bm, bn, widths, bka, bks, skg_all, dtype_a, dtype_b,
                l1a0, l1a1, l1b0, l1b1, l1b2, l1sa, l1sb, l0a0, l0a1, l0b0,
                l0b1):
    """Open the L1 / L0 views of the p2 MM2 schedule (plain python).

    The two A slabs hold 3 + 2 chunks of ``bka``, so the ring has ``MIX2_NA``
    slots without a third L1 site: ``get_tile`` shares its source's buffer, so
    each slot is the slab bytes at a chunk offset.  The B slots are one wide
    panel each; a narrower panel is copied into the origin-shape crop of its
    slot (``_crop``), which keeps every sub-step's ``get_tile`` in range.
    """
    n0 = MIX2_NA - MIX2_NA // 2
    slab = [
        tla.make_tensor(l1a0, tla.make_layout_with_tag((bm, n0 * bka), dtype_a,
                                                       tla.arch.zN)),
        tla.make_tensor(l1a1, tla.make_layout_with_tag((bm, (MIX2_NA - n0) * bka),
                                                       dtype_a, tla.arch.zN)),
    ]
    a_p = []
    for c in range(MIX2_NA):
        s = 0 if c < n0 else 1
        o = c if c < n0 else c - n0
        a_p.append(tla.get_tile(slab[s], tla.make_coord(0, o * bka),
                                tla.make_shape(bm, bka)))
    wmax = max(widths)
    b_p = [
        tla.make_tensor(_bs, tla.make_layout_with_tag((wmax, bn), dtype_b,
                                                      tla.arch.nZ))
        for _bs in (l1b0, l1b1, l1b2)
    ]
    sa = tla.make_tensor(
        l1sa, tla.make_layout_with_tag((bm, skg_all), tla.Float8E8M0, tla.arch.zZMxScale)
    )
    sb = tla.make_tensor(
        l1sb, tla.make_layout_with_tag((skg_all, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    t_la = [
        tla.make_tensor(l0a0, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN)),
        tla.make_tensor(l0a1, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN)),
    ]
    t_lb = [
        tla.make_tensor(l0b0, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ)),
        tla.make_tensor(l0b1, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ)),
    ]
    return a_p, sa, b_p, sb, t_la, t_lb


def _mix2_task(gm_a, gm_b, gm_sa, gm_sb, mt, nt, og, l0_c,
               a_p, sa, b_p, sb, t_la, t_lb,
               a_ready, a_avail, b_ready, b_avail, l0_ready, l0_avail,
               bm, bn, widths, bka, bks, skg_all, skgs,
               kbase, sk0, k_init, uf_final, k_out, publish_done, aic_done, pro_b):
    """One cube task of the p2 MM2 schedule (plain python, static unroll).

    ``widths`` is this call's B panel width list: the K walk is strictly
    increasing, one float32 L0C chain (``init_c`` only on the first sub-step of
    the first call, ``unit_flag=0b11`` only on the last sub-step of the last
    call), so the numerics are bit-identical to the block uniform schedule.
    ``kbase`` is this call's K base and ``sk0`` its whole-call scale tile.
    """
    c0 = 0
    c1 = 1
    c2 = 2
    z = tla.as_numeric(c0)
    na = len(a_p)
    nb = len(b_p)
    subm = bka // bks  # ordered sub-steps inside one A chunk
    koff = []  # panel K offset inside the call
    acc = c0
    for w in widths:
        koff.append(acc)
        acc += w
    nchunk = acc // bka

    def _crop(t, w):
        if w == t.origin_shape[0]:
            return t
        return tla.get_tile(t, tla.make_coord(z, z), tla.make_shape(w, bn))

    for _f in a_avail:
        tla.set_flag(_f)
    for _f in l0_avail:
        tla.set_flag(_f)
    if pro_b:
        for _f in b_avail:
            tla.set_flag(_f)
        # B side first: the whole-call B scale, then panel 0.  MTE2 is
        # in-order, so the sub-steps that wait ``b_ready`` find the scale in L1.
        tla.copy(sb, tla.tile_view(gm_sb, tla.make_shape(skg_all, bn),
                                   tla.make_coord(sk0, nt)))
        tla.wait_flag(b_avail[0])
        tla.copy(_crop(b_p[0], widths[0]),
                 tla.tile_view(gm_b, tla.make_shape(widths[0], bn),
                               tla.make_coord(kbase // widths[0], nt)))
        tla.set_flag(b_ready[0])
    # A side: the whole-call A scale, then the whole first ring of chunks.
    tla.copy(sa, tla.tile_view(gm_sa, tla.make_shape(bm, skg_all),
                               tla.make_coord(mt, sk0)))
    for c in range(na):
        tla.wait_flag(a_avail[c])
        tla.copy(a_p[c], tla.tile_view(gm_a, tla.make_shape(bm, bka),
                                       tla.make_coord(mt, kbase // bka + c)))
        tla.set_flag(a_ready[c])

    def _pref_b(p, slot):
        """MTE2: B panel ``p`` into B slot ``slot``."""
        w = widths[p]
        tla.wait_flag(b_avail[slot])
        tla.copy(_crop(b_p[slot], w),
                 tla.tile_view(gm_b, tla.make_shape(w, bn),
                               tla.make_coord((kbase + koff[p]) // w, nt)))
        tla.set_flag(b_ready[slot])

    def _drain(p, slot, refill, uf_last):
        """MTE1 + CUBE: the ``widths[p] // bks`` ordered sub-steps of panel p."""
        w = widths[p]
        bp = _crop(b_p[slot], w)
        tla.wait_flag(b_ready[slot])
        js0 = koff[p] // bks  # global (call wide) index of the first sub-step
        for j in range(w // bks):
            js = js0 + j
            s = js % 2  # L0 slot: alternates across the whole call
            c = js // subm  # A chunk holding this sub-step
            jc = js % subm  # sub-step inside that chunk
            if jc == 0:
                tla.wait_flag(a_ready[c % na])
            tla.wait_flag(l0_avail[s])
            tla.copy(
                t_la[s],
                tla.get_tile(a_p[c % na], tla.make_coord(z, bks * jc),
                             tla.make_shape(bm, bks)),
                scale=tla.get_tile(sa, tla.make_coord(z, skgs * js),
                                   tla.make_shape(bm, skgs)),
            )
            tla.copy(
                t_lb[s],
                tla.get_tile(bp, tla.make_coord(bks * j, z),
                             tla.make_shape(bks, bn)),
                scale=tla.get_tile(sb, tla.make_coord(skgs * js, z),
                                   tla.make_shape(skgs, bn)),
            )
            tla.set_flag(l0_ready[s])
            if j >= 1:
                pv = 1 - s
                _mix_mmad(l0_c, t_la[pv], t_lb[pv], l0_ready[pv], l0_avail[pv],
                          js == 1 and k_init, 0b10)
            if jc == subm - 1:
                # A chunk c fully read: hand it back (set on MTE1, wait on
                # MTE2) and refill it with chunk c + na, if this call has one.
                tla.set_flag(a_avail[c % na])
                tla.wait_flag(a_avail[c % na])
                if refill and c + na < nchunk:
                    tla.copy(a_p[c % na], tla.tile_view(
                        gm_a, tla.make_shape(bm, bka),
                        tla.make_coord(mt, kbase // bka + c + na)))
                    tla.set_flag(a_ready[c % na])
        tla.set_flag(b_avail[slot])
        _mix_mmad(l0_c, t_la[s], t_lb[s], l0_ready[s], l0_avail[s],
                  False, uf_last)

    # Panel walk with static slot choices.  The A refill of the last panel is
    # suppressed (``refill`` False), so no GM copy can be emitted past the end
    # of this call -- an out-of-range GM copy hangs the task instead of
    # corrupting it.
    npan = len(widths)
    # ``MIX2_BPRE`` panels are already in L1 when the walk starts (the pre-fence
    # prologue loaded them, yq independent).  Head prefetch takes the next one;
    # its slot credit is set by the drain that frees the slot.
    bpre = MIX2_BPRE
    if npan > bpre:
        _pref_b(bpre, bpre % nb)
    for p in range(npan):
        slot = p % nb
        _drain(p, slot, p + c1 < npan, uf_final if p == npan - c1 else 0b10)
        # Fetch the panel that will reuse this slot -- only after the drain that
        # released it, so ``_pref_b``'s wait is a real barrier on MTE1.  With
        # ``bpre`` panels preloaded the ring runs ``bpre`` deeper, so the next
        # prefetch is ``p + bpre + 1`` into the slot this drain just freed.
        if p + bpre + c1 < npan:
            _pref_b(p + bpre + c1, (p + bpre + c1) % nb)

    for _f in b_avail:
        tla.wait_flag(_f)
    for _f in l0_avail:
        tla.wait_flag(_f)
    if k_out:
        tla.copy(og, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    if publish_done:
        tla.pipe_barrier(tla.pipes.ALL)
        tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


@tla.jit
def _stage_mix_gemm1_bcopy(gm_a, gm_b, gm_sb, bm, bn, groups, l1b0, l1sb0,
                           pan0: tla.Constexpr[int],
                           sk0: tla.Constexpr[int]) -> None:
    """MM1's B data prefetch across the S0 slab gate -- copies only.

    Neither the B panel nor the B scale of MM1 depends on ``aq`` / ``asc``, so
    the bytes can be pushed into L1 while stage 0 is still producing its first
    slab; the AIC then blocks on the slab funnel with this traffic already in
    flight.  Deliberately **no flag work here**: ``b_avail`` / ``b_ready`` are
    published later, after the gate, by ``_mix_task`` (``pro_b = 2``), so this
    block only proves that an early MTE2 copy survives the mode-4 wait and is
    still visible to a ``b_ready`` published on the same pipe afterwards.
    """
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    per_g = nm * nn
    # One MM1 task per core for the model case: only the column part of the task
    # index is needed for the B tile.
    task = tla.arch.block_idx()
    nt = (task // per_g) * nn + task % nn
    b_p0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((MIX1_BKL, bn), dtype_b, tla.arch.nZ)
    )
    sb = tla.make_tensor(
        l1sb0, tla.make_layout_with_tag((MIX1_SKG, bn), tla.Float8E8M0,
                                        tla.arch.nNMxScale)
    )
    tla.copy(sb, tla.tile_view(gm_sb, tla.make_shape(MIX1_SKG, bn),
                               tla.make_coord(sk0, nt)))
    tla.copy(b_p0, tla.tile_view(gm_b, tla.make_shape(MIX1_BKL, bn),
                                 tla.make_coord(pan0, nt)))


def _mix3_views(bm, bn, bkl, bka, na, bks, skg_all, dtype_a, dtype_b,
                l1a0, l1a1, l1b0, l1b1, l1b2, l1sa, l1sb, l0a0, l0a1, l0b0,
                l0b1):
    """Open the L1 / L0 views of the p2b MM1 schedule (plain python).

    The A ring's ``na`` chunks are carved out of ``l1a0``: ``get_tile`` shares
    its source's bytes, so a chunk is that slab at a column offset and the ring
    needs no third L1 site.  The two B slots are one whole slab each, which
    keeps the B side free of origin-shape crops.
    """
    slab_a = tla.make_tensor(
        l1a0, tla.make_layout_with_tag((bm, na * bka), dtype_a, tla.arch.zN))
    a_p = [
        tla.get_tile(slab_a, tla.make_coord(0, c * bka),
                     tla.make_shape(bm, bka))
        for c in range(na)
    ]
    b_p = [
        tla.make_tensor(l1b0, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ)),
        tla.make_tensor(l1b1, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ)),
        tla.make_tensor(l1b2, tla.make_layout_with_tag((bkl, bn), dtype_b, tla.arch.nZ)),
    ]
    sa = tla.make_tensor(
        l1sa, tla.make_layout_with_tag((bm, skg_all), tla.Float8E8M0, tla.arch.zZMxScale)
    )
    sb = tla.make_tensor(
        l1sb, tla.make_layout_with_tag((skg_all, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    t_la = [
        tla.make_tensor(l0a0, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN)),
        tla.make_tensor(l0a1, tla.make_layout_with_tag((bm, bks), dtype_a, tla.arch.zN)),
    ]
    t_lb = [
        tla.make_tensor(l0b0, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ)),
        tla.make_tensor(l0b1, tla.make_layout_with_tag((bks, bn), dtype_b, tla.arch.nZ)),
    ]
    return a_p, sa, b_p, sb, t_la, t_lb


def _mix3_task(gm_a, gm_b, gm_sa, gm_sb, mt, nt, og, l0_c,
               ub_cube, t_l0c, l0c2ub, yq_ub,
               a_p, sa, b_p, sb, t_la, t_lb,
               a_ready, a_avail, b_ready, b_avail, l0_ready, l0_avail,
               bm, bn, bkl, bka, bks, skg_all, skgs,
               nchunk, ab0, pb0, sk0, k_init, uf_final, k_out, publish_done,
               aic_done, pro_b):
    """One cube task of the p2b MM1 schedule (plain python, static unroll).

    ``MIX3_NPAN`` panels of ``bkl`` columns per call on a ``nb``-slot B ring and
    an ``na``-deep ring of ``bka``-column A chunks.  The K walk is strictly
    increasing and runs one float32 L0C chain (``init_c`` only on the first
    call's first sub-step, ``unit_flag=0b11`` only on the last call's last
    sub-step), so the numerics are bit-identical to the block uniform schedule.

    ``ab0`` / ``pb0`` / ``sk0`` are this call's bases in A chunks, B panels and
    whole-call scale tiles.  ``pro_b = 2``: the B scale and B panel 0 are
    already in L1 (``_stage_mix_gemm1_p2b_bcopy`` pushed them across the S0 slab
    gate), so only the credits are opened here.
    """
    c0 = 0
    c1 = 1
    c2 = 2
    z = tla.as_numeric(c0)
    na = len(a_p)
    nb = len(b_p)
    subm = bka // bks  # ordered sub-steps inside one A chunk
    nsub = bkl // bks  # ordered sub-steps inside one B panel

    for _f in a_avail:
        tla.set_flag(_f)
    for _f in l0_avail:
        tla.set_flag(_f)
    if pro_b:
        for _f in b_avail:
            tla.set_flag(_f)
        if pro_b == 2:
            tla.wait_flag(b_avail[0])
            tla.set_flag(b_ready[0])
        else:
            tla.copy(sb, tla.tile_view(gm_sb, tla.make_shape(skg_all, bn),
                                       tla.make_coord(sk0, nt)))
            tla.wait_flag(b_avail[0])
            tla.copy(b_p[0], tla.tile_view(gm_b, tla.make_shape(bkl, bn),
                                           tla.make_coord(pb0, nt)))
            tla.set_flag(b_ready[0])
    # A side: the whole-call scale zone, then the first ring of chunks.  Panel 0
    # only needs chunk 0, so the cube can start as soon as chunk 0 lands.
    tla.copy(sa, tla.tile_view(gm_sa, tla.make_shape(bm, skg_all),
                               tla.make_coord(mt, sk0)))
    for c in range(na):
        tla.wait_flag(a_avail[c])
        tla.copy(a_p[c], tla.tile_view(gm_a, tla.make_shape(bm, bka),
                                       tla.make_coord(mt, ab0 + c)))
        tla.set_flag(a_ready[c])

    def _pref_b(p, slot):
        """MTE2: this call's B panel ``p`` into B slot ``slot``."""
        tla.wait_flag(b_avail[slot])
        tla.copy(b_p[slot], tla.tile_view(gm_b, tla.make_shape(bkl, bn),
                                          tla.make_coord(pb0 + p, nt)))
        tla.set_flag(b_ready[slot])

    def _drain(p, slot, refill, uf_last):
        """MTE1 + CUBE: the ``nsub`` ordered sub-steps of B panel ``p``."""
        bp = b_p[slot]
        tla.wait_flag(b_ready[slot])
        for j in range(nsub):
            js = p * nsub + j  # sub-step index inside this call
            s = js % 2  # L0 slot: alternates across the whole call
            c = js // subm  # A chunk holding this sub-step
            jc = js % subm  # sub-step inside that chunk
            if jc == 0:
                tla.wait_flag(a_ready[c % na])
            tla.wait_flag(l0_avail[s])
            tla.copy(
                t_la[s],
                tla.get_tile(a_p[c % na], tla.make_coord(z, bks * jc),
                             tla.make_shape(bm, bks)),
                scale=tla.get_tile(sa, tla.make_coord(z, skgs * js),
                                   tla.make_shape(bm, skgs)),
            )
            tla.copy(
                t_lb[s],
                tla.get_tile(bp, tla.make_coord(bks * j, z),
                             tla.make_shape(bks, bn)),
                scale=tla.get_tile(sb, tla.make_coord(skgs * js, z),
                                   tla.make_shape(skgs, bn)),
            )
            tla.set_flag(l0_ready[s])
            if j >= 1:
                pv = 1 - s
                _mix_mmad(l0_c, t_la[pv], t_lb[pv], l0_ready[pv], l0_avail[pv],
                          js == 1 and k_init, 0b10)
            if jc == subm - 1:
                # A chunk c fully read: hand it back and refill it with chunk
                # c + na when this call still has one.
                tla.set_flag(a_avail[c % na])
                tla.wait_flag(a_avail[c % na])
                if refill and c + na < nchunk:
                    tla.copy(a_p[c % na], tla.tile_view(
                        gm_a, tla.make_shape(bm, bka),
                        tla.make_coord(mt, ab0 + c + na)))
                    tla.set_flag(a_ready[c % na])
        tla.set_flag(b_avail[slot])
        _mix_mmad(l0_c, t_la[s], t_lb[s], l0_ready[s], l0_avail[s],
                  False, uf_last)

    # Panel walk with static slot choices: panel 1 is prefetched before panel 0
    # is consumed, and each later panel reuses the slot the previous drain just
    # released.  The refill of the last panel is suppressed, so no GM copy can
    # be emitted past the end of this call (out-of-range copies hang the task).
    if MIX3_NPAN > c1:
        _pref_b(c1, c1 % nb)
    for p in range(MIX3_NPAN):
        slot = p % nb
        # Three slot ring: panel p+2 is issued *before* panel p is consumed, so
        # two panels are always in flight (distance 2) instead of one.  Its slot
        # is (p+2)%3, which is not the slot panel p is draining.
        if p + c2 < MIX3_NPAN:
            _pref_b(p + c2, (p + c2) % nb)
        _drain(p, slot, p + c1 < MIX3_NPAN, uf_final if p == MIX3_NPAN - c1 else 0b10)

    for _f in b_avail:
        tla.wait_flag(_f)
    for _f in l0_avail:
        tla.wait_flag(_f)
    if k_out:
        # Fused S2: the finished (bm, bn) f32 tile goes to this pair's AIV
        # through UB instead of y in GM.  unit_flag stays 0b11.
        tla.copy(ub_cube, t_l0c, l0c2ub)
        tla.cross_core_set_flag(yq_ub, tla.pipes.FIX)
    if publish_done:
        tla.pipe_barrier(tla.pipes.ALL)
        tla.cross_core_set_flag(aic_done, tla.pipes.SCALAR)


@tla.jit
def _stage_mix_gemm1_p2b_bcopy(gm_a, gm_b, gm_sb, bm, bn, groups, l1b0, l1sb0,
                               pan0: tla.Constexpr[int],
                               sk0: tla.Constexpr[int]) -> None:
    """MM1's p2b B prefetch across the S0 slab gate -- copies only.

    Same contract as ``_stage_mix_gemm1_bcopy``: no flag work here, the credits
    are opened by ``_mix3_task`` (``pro_b = 2``) after the gate, and MTE2 being
    in-order means the later ``b_ready`` publish covers these bytes.  The only
    difference is the p2b geometry: a 256-column panel and a 64-group scale
    zone, both one copy each.
    """
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    per_g = nm * nn
    task = tla.arch.block_idx()
    nt = (task // per_g) * nn + task % nn
    b_p0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((MIX3_BKL, bn), dtype_b, tla.arch.nZ)
    )
    sb = tla.make_tensor(
        l1sb0, tla.make_layout_with_tag((MIX1_SKG, bn), tla.Float8E8M0,
                                        tla.arch.nNMxScale)
    )
    tla.copy(sb, tla.tile_view(gm_sb, tla.make_shape(MIX1_SKG, bn),
                               tla.make_coord(sk0, nt)))
    tla.copy(b_p0, tla.tile_view(gm_b, tla.make_shape(MIX3_BKL, bn),
                                 tla.make_coord(pan0, nt)))


@tla.jit
def _stage_mix_gemm1_p2b(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    bm,
    bn,
    groups,
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1b2,
    l1sa,
    l1sb,
    l0a0,
    l0a1,
    l0b0,
    l0b1,
    l0c,
    a_ready0,
    a_ready1,
    a_ready2,
    a_avail0,
    a_avail1,
    a_avail2,
    b_ready0,
    b_ready1,
    b_ready2,
    b_avail0,
    b_avail1,
    b_avail2,
    l0_ready0,
    l0_ready1,
    l0_avail0,
    l0_avail1,
    pan0: tla.Constexpr[int],
    ab0: tla.Constexpr[int],
    sk0: tla.Constexpr[int],
    k_init: tla.Constexpr[int],
    k_out: tla.Constexpr[int],
    publish_done: tla.Constexpr[int],
    aic_done,
    ub_cube_pool,
    yq_ub,
    pro_b: tla.Constexpr[int],
) -> None:
    """MM1 in p2b form: bkl 256 / bka 256 / na 3 / bn 256 / bks 128.

    One call covers ``CHUNK_K`` = 2048 columns as ``MIX3_NPAN`` = 8 panels of
    256, on a 3-deep A chunk ring and a 2-slot B panel ring.  ``pro_b = 2``: the
    B scale and B panel 0 bytes are already in L1.
    """
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    per_g = nm * nn
    total = groups * per_g
    a_p, sa, b_p, sb, t_la, t_lb = _mix3_views(
        bm, bn, MIX3_BKL, MIX3_BKA, MIX3_NA, PANEL_BKS, MIX1_SKG, dtype_a,
        dtype_b, l1a0, l1a1, l1b0, l1b1, l1b2, l1sa, l1sb, l0a0, l0a1, l0b0,
        l0b1)
    l0c2ub = tla.params.CopyL0C2DstParams(
        unit_flag=0b11, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        grp = task // per_g
        rem = task % per_g
        mt_l = rem // nn
        nt_l = rem % nn
        if mt_l < nm and nt_l < nn:
            mt = grp * nm + mt_l
            nt = grp * nn + nt_l
            og = tla.tile_view(gm_c, tla.make_shape(bm, bn), tla.make_coord(mt_l, nt))
            l0_c = tla.make_tensor_like(l0c, og)
            t_l0c = tla.make_tensor_like(l0c, og, tla.arch.L0Clayout)
            ub_cube = tla.make_tensor_like(
                ub_cube_pool, t_l0c, tla.arch.RowMajor)
            _mix3_task(
                gm_a, gm_b, gm_sa, gm_sb, mt, nt, og, l0_c,
                ub_cube, t_l0c, l0c2ub, yq_ub,
                a_p, sa, b_p, sb, t_la, t_lb,
                [a_ready0, a_ready1, a_ready2],
                [a_avail0, a_avail1, a_avail2],
                [b_ready0, b_ready1, b_ready2],
                [b_avail0, b_avail1, b_avail2],
                [l0_ready0, l0_ready1], [l0_avail0, l0_avail1],
                bm, bn, MIX3_BKL, MIX3_BKA, PANEL_BKS, MIX1_SKG, MIX_SKG_S,
                MIX3_NCH, ab0, pan0, sk0, tla.const_expr(k_init != 0),
                0b11 if tla.const_expr(k_out != 0) else 0b10,
                tla.const_expr(k_out != 0),
                tla.const_expr(publish_done != 0),
                aic_done, tla.const_expr(pro_b),
            )


@tla.jit
def _stage_mix_gemm1(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    bm,
    bn,
    groups,
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1sa,
    l1sb,
    l0a0,
    l0a1,
    l0b0,
    l0b1,
    l0c,
    a_ready0,
    a_ready1,
    a_avail0,
    a_avail1,
    b_ready0,
    b_ready1,
    b_avail0,
    b_avail1,
    l0_ready0,
    l0_ready1,
    l0_avail0,
    l0_avail1,
    pan0: tla.Constexpr[int],
    sk0: tla.Constexpr[int],
    k_init: tla.Constexpr[int],
    k_out: tla.Constexpr[int],
    publish_done: tla.Constexpr[int],
    aic_done,
    ub_cube_pool,
    yq_ub,
    pro_b: tla.Constexpr[int],
) -> None:
    """MM1 in mix-fscale form: bkl 512 / bkl_a 256 / bn 256 / bks 128.

    ``pro_b = 2``: the B scale and B panel ``pan0`` bytes are already in L1
    (``_stage_mix_gemm1_bcopy`` pushed them before the S0 slab gate); this call
    only opens the credits.
    """
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    per_g = nm * nn
    total = groups * per_g
    a_p, sa, b_p, sb, t_la, t_lb = _mix_views(
        bm, bn, MIX1_BKL, MIX1_BKL_A, MIX_BKS, MIX1_SKG, dtype_a, dtype_b,
        l1a0, l1a1, l1b0, l1b1, l1sa, l1sb, l0a0, l0a1, l0b0, l0b1)
    l0c2ub = tla.params.CopyL0C2DstParams(
        unit_flag=0b11, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        grp = task // per_g
        rem = task % per_g
        mt_l = rem // nn
        nt_l = rem % nn
        if mt_l < nm and nt_l < nn:
            mt = grp * nm + mt_l
            nt = grp * nn + nt_l
            og = tla.tile_view(gm_c, tla.make_shape(bm, bn), tla.make_coord(mt_l, nt))
            l0_c = tla.make_tensor_like(l0c, og)
            # The epilogue hands the tile over in UB: the tensor keeps the full
            # (bm, bn) shape while each AIV only holds its half of the rows.
            t_l0c = tla.make_tensor_like(l0c, og, tla.arch.L0Clayout)
            ub_cube = tla.make_tensor_like(
                ub_cube_pool, t_l0c, tla.arch.RowMajor)
            _mix_task(
                gm_a, gm_b, gm_sa, gm_sb, mt, nt, og, l0_c,
                ub_cube, t_l0c, l0c2ub, yq_ub,
                a_p, sa, b_p, sb, t_la, t_lb,
                [a_ready0, a_ready1], [a_avail0, a_avail1],
                [b_ready0, b_ready1], [b_avail0, b_avail1],
                [l0_ready0, l0_ready1], [l0_avail0, l0_avail1],
                bm, bn, MIX1_BKL, MIX1_BKL_A, MIX_BKS, MIX1_SKG, MIX1_NPAN,
                MIX1_NSUB, MIX1_NZONE, MIX1_NCB, MIX_SKG_S,
                pan0, sk0, k_init,
                0b11 if tla.const_expr(k_out != 0) else 0b10,
                tla.const_expr(k_out != 0),
                tla.const_expr(publish_done != 0),
                aic_done, tla.const_expr(pro_b),
            )


@tla.jit
def _stage_mix_gemm2(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    bm,
    bn,
    groups,
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1sa,
    l1sb,
    l0a0,
    l0a1,
    l0b0,
    l0b1,
    l0c,
    a_ready0,
    a_ready1,
    a_avail0,
    a_avail1,
    a_ready2,
    a_ready3,
    a_ready4,
    a_avail2,
    a_avail3,
    a_avail4,
    b_ready0,
    b_ready1,
    b_avail0,
    b_avail1,
    l0_ready0,
    l0_ready1,
    l0_avail0,
    l0_avail1,
    pan0: tla.Constexpr[int],
    sk0: tla.Constexpr[int],
    k_init: tla.Constexpr[int],
    k_out: tla.Constexpr[int],
    publish_done: tla.Constexpr[int],
    aic_done,
    pro_b: tla.Constexpr[int],
    l1b2,
    b_ready2,
    b_avail2,
) -> None:
    """MM2 in p2 form (bkl / bn / bka from ``_set_mix_cfg``): bkl / bkl_a from ``_set_mix_cfg``, bn 160.

    ``pro_b = 0``: the B scale and B panel of this call are already in L1, put
    there by ``_stage_mix_gemm2_pre`` before the yq hand-off.
    """
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0] // groups
    n = gm_b.origin_shape[1] // groups
    nm = (m + bm - 1) // bm
    nn = (n + bn - 1) // bn
    per_g = nm * nn
    total = groups * per_g
    a_p, sa, b_p, sb, t_la, t_lb = _mix2_views(
        bm, bn, MIX2_W, MIX2_BKA, MIX_BKS, MIX2_SKG, dtype_a, dtype_b,
        l1a0, l1a1, l1b0, l1b1, l1b2, l1sa, l1sb, l0a0, l0a1, l0b0, l0b1)
    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        grp = task // per_g
        rem = task % per_g
        mt_l = rem // nn
        nt_l = rem % nn
        if mt_l < nm and nt_l < nn:
            mt = grp * nm + mt_l
            nt = grp * nn + nt_l
            og = tla.tile_view(gm_c, tla.make_shape(bm, bn), tla.make_coord(mt_l, nt))
            l0_c = tla.make_tensor_like(l0c, og)
            _mix2_task(
                gm_a, gm_b, gm_sa, gm_sb, mt, nt, og, l0_c,
                a_p, sa, b_p, sb, t_la, t_lb,
                [a_ready0, a_ready1, a_ready2, a_ready3, a_ready4],
                [a_avail0, a_avail1, a_avail2, a_avail3, a_avail4],
                [b_ready0, b_ready1, b_ready2],
                [b_avail0, b_avail1, b_avail2],
                [l0_ready0, l0_ready1], [l0_avail0, l0_avail1],
                bm, bn, MIX2_W, MIX2_BKA, MIX_BKS, MIX2_SKG, MIX_SKG_S,
                pan0 * MIX2_PAN, sk0,
                tla.const_expr(k_init != 0),
                0b11 if tla.const_expr(k_out != 0) else 0b10,
                tla.const_expr(k_out != 0),
                tla.const_expr(publish_done != 0),
                aic_done, tla.const_expr(pro_b != 0),
            )


@tla.jit
def _stage_mix_gemm2_pre(gm_b, gm_sb, bm, bn, groups, l1b0, l1sb,
                         b_avail0, b_avail1, b_ready0,
                         pan0: tla.Constexpr[int], sk0: tla.Constexpr[int],
                         b_avail2=None, l1b1=None, b_ready1=None,
                         l1b2=None, b_ready2=None) -> None:
    """MM2's MTE2 B prologue, emitted before the yq hand-off.

    Neither the B panel nor the B scale of MM2 depends on yq, so this half of
    the cold start runs while S2 is still quantising the first K half.  The A
    side (which does depend on yq) is emitted after the funnel wait, and the
    AIC blocks on the funnel with the MTE2 pipe, so the B copies already in
    flight are never stalled by the wait (``_aic_acquire_mte2``).
    """
    dtype_b = gm_b.ptr.dtype
    n = gm_b.origin_shape[1] // groups
    nn = (n + bn - 1) // bn
    # MM2 always has one task per AIC (OUT / bn = 32 = block_num), so the task
    # index of this core is its own block index.
    nt = tla.arch.block_idx() % nn
    b_p0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((MIX2_BKL, bn), dtype_b, tla.arch.nZ)
    )
    sb = tla.make_tensor(
        l1sb, tla.make_layout_with_tag((MIX2_SKG, bn), tla.Float8E8M0, tla.arch.nNMxScale)
    )
    tla.set_flag(b_avail0)
    tla.set_flag(b_avail1)
    if b_avail2 is not None:
        tla.set_flag(b_avail2)
    tla.copy(sb, tla.tile_view(gm_sb, tla.make_shape(MIX2_SKG, bn),
                               tla.make_coord(sk0, nt)))
    tla.wait_flag(b_avail0)
    tla.copy(b_p0, tla.tile_view(gm_b, tla.make_shape(MIX2_BKL, bn),
                                 tla.make_coord(pan0, nt)))
    tla.set_flag(b_ready0)
    if b_ready1 is not None:
        # MM2's panels are uniform (``_mix2_widths``), so panel ``p`` starts at
        # view row ``pan0 + p`` and is ``MIX2_PAN`` wide -- exactly what one
        # ``MIX_L1B_N`` slab holds.
        b_p1 = tla.make_tensor(
            l1b1, tla.make_layout_with_tag((MIX2_PAN, bn), dtype_b, tla.arch.nZ)
        )
        tla.wait_flag(b_avail1)
        tla.copy(b_p1, tla.tile_view(gm_b, tla.make_shape(MIX2_PAN, bn),
                                     tla.make_coord(pan0 + 1, nt)))
        tla.set_flag(b_ready1)
    if b_ready2 is not None:
        b_p2 = tla.make_tensor(
            l1b2, tla.make_layout_with_tag((MIX2_PAN, bn), dtype_b, tla.arch.nZ)
        )
        tla.wait_flag(b_avail2)
        tla.copy(b_p2, tla.tile_view(gm_b, tla.make_shape(MIX2_PAN, bn),
                                     tla.make_coord(pan0 + 2, nt)))
        tla.set_flag(b_ready2)


def _set_mix_cfg(ng, bm1, bn1, bm2, bn2):
    """Fix the two mix tilings and the L1 pool sizes of this artifact.

    Everything here has to be a compile-time int: ``tla.allocate`` takes static
    sizes only, and the mix kernel picks its zone counts at trace time.
    """
    global MIX2_BKL, MIX2_BKL_A, MIX2_SKG, MIX2_NPAN
    global MIX2_NSUB, MIX2_NZONE, MIX2_NCB
    global MIX2_PAN, MIX2_W
    global MIX2_BPRE
    global MIX_L1A_N, MIX_L1A1_N, MIX_L1B_N, MIX_L1SA_N, MIX_L1SB_N
    if bn1 != MIX1_BN or bn2 != MIX2_BN:
        raise ValueError("mix tiling expects bn1=%d bn2=%d" % (MIX1_BN, MIX2_BN))
    # Lever 2: one MM2 call covers all of yq's K, so the prologue and the
    # drain run once per K instead of once per K half.
    khalf = ng * N1
    # Lever 1: a 512 wide panel is 81920 B, so three of them fit in the two
    # B slabs' worth of L1 and the ring can hold three panels in flight.
    bkl = 512
    while bkl > 256 and (khalf % bkl or (khalf // bkl) % 2):
        bkl //= 2
    if khalf % bkl or (khalf // bkl) % 2 != 0:
        raise ValueError("no even mix panel split for ng=%d" % ng)
    MIX2_BKL = bkl
    # Always two A zones: with a single zone the A chunk has no double
    # buffer, so the refill can overwrite an L1 zone an in flight MTE1
    # get_tile is still reading.
    MIX2_BKL_A = bkl // 2
    MIX2_NPAN = khalf // bkl
    # Lever A: the pre-fence prologue loads B scale + MIX2_BPRE whole panels.
    MIX2_BPRE = 3
    MIX2_SKG = khalf // MX_SCALE_GROUP_NUM
    MIX2_NSUB = bkl // MIX_BKS
    MIX2_NZONE = bkl // MIX2_BKL_A
    MIX2_NCB = MIX2_BKL_A // MIX_BKS
    # p2 panel widths of one call: 1024 wide, the last 1024 as four 256 panels.
    MIX2_PAN = bkl
    MIX2_W = _mix2_widths(khalf)
    if MIX2_W[0] == 0 or sum(MIX2_W) != khalf:
        raise ValueError("p2 panel widths do not cover K: %r" % (MIX2_W,))
    bm = max(bm1, bm2)
    # The A pool is two slabs that the p2 ring carves into MIX2_NA chunks
    # (3 + 2); MM1 opens its narrower MIX1_BKL_A view on the same slabs.
    n0 = MIX2_NA - MIX2_NA // 2
    MIX_L1A_N = bm * max(MIX1_BKL_A, n0 * MIX2_BKA)
    MIX_L1A1_N = bm * max(MIX1_BKL_A, (MIX2_NA - n0) * MIX2_BKA)
    MIX_L1SA_N = bm * max(MIX1_SKG, MIX2_SKG)
    MIX_L1B_N = max(MIX3_BKL * MIX1_BN, bkl * bn2)
    MIX_L1SB_N = max(MIX1_SKG * MIX1_BN, MIX2_SKG * bn2)
    tot = (MIX_L1A_N + MIX_L1A1_N + MIX_L1SA_N + MIX2_NB * MIX_L1B_N
           + MIX_L1SB_N)
    if tot > 520192:
        raise ValueError("mix L1 overflow: %d bytes" % tot)


@tla.kernel
def fused_attn_epilogue(
    gm_x: tla.Tensor,
    gm_cos: tla.Tensor,
    gm_sin: tla.Tensor,
    gm_aq: tla.Tensor,
    gm_asc: tla.Tensor,
    gm_asc_r: tla.Tensor,
    gm_woa: tla.Tensor,
    gm_swoa: tla.Tensor,
    gm_y: tla.Tensor,
    gm_yq: tla.Tensor,
    gm_ysc: tla.Tensor,
    gm_ysc_r: tla.Tensor,
    gm_wob: tla.Tensor,
    gm_swob: tla.Tensor,
    gm_out: tla.Tensor,
    _tiling: tla.Constexpr[FusedTiling],
) -> None:
    ng = _tiling.ng
    bm1 = _tiling.bm1
    bn1 = _tiling.bn1
    bk1 = _tiling.bk1
    bm2 = _tiling.bm2
    bn2 = _tiling.bn2
    bk2 = _tiling.bk2
    s2g = _tiling.s2g
    pipe = _tiling.pipe

    # One pool per memory class, sized for the wider consumer; each stage opens
    # the view it needs.  L0B is the reason this is not optional: bk1*bn1 +
    # bk2*bn2 would be 96 KiB of a 64 KiB bank.
    # mix-fscale pools: the A side is chunked and the B side keeps a wide
    # panel, so the two stages' slot widths differ; each MX scale zone is
    # whole-call wide and there is exactly one of each.  The numbers are
    # compile-time constants, fixed per artifact by ``_set_mix_cfg``.
    l1a_n = MIX_L1A_N
    l1a1_n = MIX_L1A1_N
    l1b_n = MIX_L1B_N
    l1sa_n = MIX_L1SA_N
    l1sb_n = MIX_L1SB_N

    # UB pool: stage 0 in the lead, stage 2 reopens the same bytes.
    ub_f32 = tla.allocate(4 * K_A, tla.Float32, tla.AddressSpace.ub, 512)
    # Stage 0 double buffers its four-row batch slot: ub_bf0/ub_bf1 and the
    # cos / sin windows alternate, so the next batch's copies are in flight while
    # the current batch is converted.  Stage 2 reopens ub_bf0 -- its row pair is
    # 2 * ng * N1 bf16 = 32 KiB, exactly one slot.
    ub_bf0 = tla.allocate(4 * K_A, tla.BFloat16, tla.AddressSpace.ub, 512)
    ub_bf1 = tla.allocate(4 * K_A, tla.BFloat16, tla.AddressSpace.ub, 512)
    ub_pay = tla.allocate(4 * K_A, tla.Int8, tla.AddressSpace.ub, 512)
    ub_scl = tla.allocate(4 * (K_A // MX_SCALE_GROUP_NUM), tla.Int8, tla.AddressSpace.ub, 512)
    # Second payload / scale slot: S0's odd batches quantise here, so their
    # MTE3 stores run under the next batch's rope + mxq_bf instead of blocking it.
    ub_pay2 = tla.allocate(4 * K_A, tla.Int8, tla.AddressSpace.ub, 512)
    ub_scl2 = tla.allocate(
        4 * (K_A // MX_SCALE_GROUP_NUM), tla.Int8, tla.AddressSpace.ub, 512
    )
    ub_cos0 = tla.allocate(4 * ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)
    ub_cos1 = tla.allocate(4 * ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)
    ub_sin0 = tla.allocate(4 * ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)
    ub_sin1 = tla.allocate(4 * ROPE_DIM, tla.Float32, tla.AddressSpace.ub, 512)

    l1a0 = tla.allocate(l1a_n, FP8, tla.AddressSpace.l1, 512)
    l1a1 = tla.allocate(l1a1_n, FP8, tla.AddressSpace.l1, 512)
    l1b0 = tla.allocate(l1b_n, FP8, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(l1b_n, FP8, tla.AddressSpace.l1, 512)
    l1b2 = tla.allocate(l1b_n, FP8, tla.AddressSpace.l1, 512)
    # One whole-call MX scale zone per side: every sub-step reads it, so it is
    # loaded once per call instead of once per panel.
    l1sa0 = tla.allocate(l1sa_n, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb0 = tla.allocate(l1sb_n, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    # L0 two-slot ring (shared by both GEMM stages: they never overlap in time).
    # Slot sizes follow the wider consumer: A 128x128 fp8 = 16 KiB each (32 KiB
    # of the 64 KiB bank), B 128x256 fp8 = 32 KiB each (64 KiB of the bank).
    l0a0 = tla.allocate(max(bm1, bm2) * PANEL_BKS, FP8, tla.AddressSpace.l0a, 1024)
    l0a1 = tla.allocate(max(bm1, bm2) * PANEL_BKS, FP8, tla.AddressSpace.l0a, 1024)
    l0b0 = tla.allocate(PANEL_BKS * max(bn1, bn2), FP8, tla.AddressSpace.l0b, 1024)
    l0b1 = tla.allocate(PANEL_BKS * max(bn1, bn2), FP8, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(max(bm1 * bn1, bm2 * bn2), tla.Float32, tla.AddressSpace.l0c, 1024)

    # Stage 0 pipeline: one loaded / free flag pair per double-buffer slot plus
    # the single buffered payload handshake.  Stage 2 keeps MTE2->VECTOR id 2 and
    # VECTOR->MTE3 id 3, so the ids do not collide.
    k1_loaded = tla.flag("fused_k1_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, 0)
    k1_loaded1 = tla.flag("fused_k1_loaded1", tla.pipes.MTE2, tla.pipes.VECTOR, 1)
    k1_free = tla.flag("fused_k1_free", tla.pipes.VECTOR, tla.pipes.MTE2, 0)
    k1_free1 = tla.flag("fused_k1_free1", tla.pipes.VECTOR, tla.pipes.MTE2, 1)
    k1_conv = tla.flag("fused_k1_converted", tla.pipes.VECTOR, tla.pipes.MTE3, 1)
    k1_pay = tla.flag("fused_k1_payfree", tla.pipes.MTE3, tla.pipes.VECTOR, 0)
    k1_pay2 = tla.flag("fused_k1_payfree2", tla.pipes.MTE3, tla.pipes.VECTOR, 2)
    k3_loaded = tla.flag("fused_k3_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, 2)
    k3_conv = tla.flag("fused_k3_converted", tla.pipes.VECTOR, tla.pipes.MTE3, 3)
    # MTE3 -> SCALAR drain for S2's stores: an explicit queue flush before the
    # cross core publish orders the GM writes ahead of the readiness signal.
    stored = tla.flag("fused_stored", tla.pipes.MTE3, tla.pipes.SCALAR, 0)

    # The two GEMM stages run back to back, so the six flags are reused: their
    # synchronization lifetimes do not overlap and stage 1 leaves no event
    # pending on any of them (the tail waits cancel the prologue credits), so
    # stage 3 starts from a clean slate.
    # The two GEMM stages run back to back and both drain every flag on exit, so
    # one panel ring (A/B same phase, distance 1) and one L0 two-slot ring serve
    # both of them.
    p_ab_ready0 = tla.flag("p_ab_ready0", tla.pipes.MTE2, tla.pipes.MTE1, id=0)
    p_ab_ready1 = tla.flag("p_ab_ready1", tla.pipes.MTE2, tla.pipes.MTE1, id=1)
    p_ab_avail0 = tla.flag("p_ab_avail0", tla.pipes.MTE1, tla.pipes.MTE2, id=0)
    p_ab_avail1 = tla.flag("p_ab_avail1", tla.pipes.MTE1, tla.pipes.MTE2, id=1)
    # p2 MM2 needs a 5 slot A chunk ring, so three more id pairs are needed.
    # MM1 uses MTE2->MTE1 / MTE1->MTE2 ids 0, 1 (A) and 4, 5 (B), so only 2, 3
    # and 6 are free: slot 4 takes 6.  The L0 pair keeps MTE1<->CUBE ids 2, 3
    # and B keeps 4, 5, so MM1 and MM2 can share the same flag objects.
    p_ab_ready2 = tla.flag("p_ab_ready2", tla.pipes.MTE2, tla.pipes.MTE1, id=2)
    p_ab_ready3 = tla.flag("p_ab_ready3", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
    p_ab_ready4 = tla.flag("p_ab_ready4", tla.pipes.MTE2, tla.pipes.MTE1, id=6)
    p_ab_avail2 = tla.flag("p_ab_avail2", tla.pipes.MTE1, tla.pipes.MTE2, id=2)
    p_ab_avail3 = tla.flag("p_ab_avail3", tla.pipes.MTE1, tla.pipes.MTE2, id=3)
    p_ab_avail4 = tla.flag("p_ab_avail4", tla.pipes.MTE1, tla.pipes.MTE2, id=6)
    p_l0_ready0 = tla.flag("p_l0_ready0", tla.pipes.MTE1, tla.pipes.CUBE, id=2)
    p_l0_ready1 = tla.flag("p_l0_ready1", tla.pipes.MTE1, tla.pipes.CUBE, id=3)
    p_l0_avail0 = tla.flag("p_l0_avail0", tla.pipes.CUBE, tla.pipes.MTE1, id=2)
    p_l0_avail1 = tla.flag("p_l0_avail1", tla.pipes.CUBE, tla.pipes.MTE1, id=3)
    # mix-fscale B panel ring: two wide B slots on their own id pair (the A zone
    # ring above uses ids 0/1, L0 ids 2/3; ids are per direction).
    p_b_ready0 = tla.flag("p_b_ready0", tla.pipes.MTE2, tla.pipes.MTE1, id=4)
    p_b_ready1 = tla.flag("p_b_ready1", tla.pipes.MTE2, tla.pipes.MTE1, id=5)
    p_b_avail0 = tla.flag("p_b_avail0", tla.pipes.MTE1, tla.pipes.MTE2, id=4)
    p_b_avail1 = tla.flag("p_b_avail1", tla.pipes.MTE1, tla.pipes.MTE2, id=5)
    # Third B slot of the MM2 ring: MTE2->MTE1 and MTE1->MTE2 ids 0/1/2/3/6
    # belong to the A ring and 4/5 to the first two B slots, so 7 is the
    # only free id -- ids are per direction, the same 7 serves both ways.
    p_b_ready2 = tla.flag("p_b_ready2", tla.pipes.MTE2, tla.pipes.MTE1, id=7)
    p_b_avail2 = tla.flag("p_b_avail2", tla.pipes.MTE1, tla.pipes.MTE2, id=7)

    # Three device wide barriers, one flag triple reused in sequence.
    aiv_arrive = tla.cross_flag("fused_aiv_arrive", mode=4)
    aiv_pub = tla.cross_flag("fused_aiv_pub", mode=4)
    aic_release = tla.cross_flag("fused_aic_release", mode=4)
    aic_ffts = tla.cross_flag("fused_aic_ffts", mode=0)
    aic_done = tla.cross_flag("fused_aic_done", mode=2)
    s0_fence = tla.cross_flag("fused_s0_fence", mode=0)
    # Fused stage 2 hand-off: MM1's fixpipe sets it, the pair's AIV wait on it.
    yq_ub = tla.cross_flag("fused_yq_ub")

    # S0: inverse RoPE + MX quant of A, on the 64 AIV workers.  It publishes one
    # K chunk at a time, so MM1 starts on chunk 0 while S0 builds chunk 1.
    with tla.vector():
        wid = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        wnum = tla.arch.block_num() * 2
        _stage_rope_quant(
            gm_x,
            gm_cos,
            gm_sin,
            gm_aq,
            gm_asc,
            ng,
            wid,
            wnum,
            ub_f32,
            ub_bf0,
            ub_bf1,
            ub_pay,
            ub_scl,
            ub_cos0,
            ub_cos1,
            ub_sin0,
            ub_sin1,
            k1_loaded,
            k1_loaded1,
            k1_free,
            k1_free1,
            k1_conv,
            k1_pay,
            CHUNK_GROUPS,
            1,
            aiv_pub,
            s0_fence,
            ub_pay2,
            ub_scl2,
            k1_pay2,
        )

    # S1: MM1 per group, all 32 AIC, one K chunk at a time.  There is no B1
    # rendezvous any more: the cube side enters as soon as chunk 0 is in GM and
    # waits at each later chunk boundary, so MM1's tail runs behind S0's tail
    # instead of behind the whole of S0.
    k1_tot = (gm_aq.origin_shape[1] + PANEL_BKL - 1) // PANEL_BKL
    k1_pan = k1_tot // CHUNK_GROUPS

    with tla.cube():
        # B data (scale + panel 0) crosses the S0 slab gate on purpose: it does
        # not depend on aq / asc, and the AIC issues it at kernel entry, then
        # blocks on the slab funnel with the copy already in flight.  The
        # credits stay behind the gate (pro_b = 2).
        _stage_mix_gemm1_p2b_bcopy(
            gm_aq, gm_woa, gm_swoa, bm1, bn1, ng, l1b0, l1sb0, 0, 0,
        )
        for kc1 in tla.range_constexpr(0, CHUNK_GROUPS):
            # Funnel: this pair's AIV set aiv_pub only after the device wide
            # fence, so the chunk really is in GM.
            _aic_wait_both_arrive(aiv_pub, tla.pipes.SCALAR)
            _stage_mix_gemm1_p2b(
                gm_aq,
                gm_woa,
                gm_asc_r,
                gm_swoa,
                gm_y,
                bm1,
                bn1,
                ng,
                l1a0,
                l1a1,
                l1b0,
                l1b1,
                l1b2,
                l1sa0,
                l1sb0,
                l0a0,
                l0a1,
                l0b0,
                l0b1,
                l0c,
                p_ab_ready0,
                p_ab_ready1,
                p_ab_ready2,
                p_ab_avail0,
                p_ab_avail1,
                p_ab_avail2,
                p_b_ready0,
                p_b_ready1,
                p_b_ready2,
                p_b_avail0,
                p_b_avail1,
                p_b_avail2,
                p_l0_ready0,
                p_l0_ready1,
                p_l0_avail0,
                p_l0_avail1,
                # pan0: B panel base of this call (MIX3_BKL columns each)
                kc1 * MIX3_NPAN,
                # ab0: A chunk base of this call (MIX3_BKA columns each)
                kc1 * MIX3_NCH,
                # sk0 is in scale-tile units: one call's scale zone is exactly
                # one (bm, MIX1_SKG) tile of gm_asc, so the second call is
                # tile 1, not a 64-group element offset.
                kc1,
                1 if kc1 == 0 else 0,
                1 if kc1 == CHUNK_GROUPS - 1 else 0,
                1 if kc1 == CHUNK_GROUPS - 1 else 0,
                aic_done,
                ub_f32,
                yq_ub,
                2 if kc1 == 0 else 1,
            )

    # Round 1: S2 quantises the first half of the y K groups (4 groups at a time,
    # fixed by the mx_to row width) while the cubes only poll the barrier.
    nqc = ng // s2g
    qh = nqc // 2 if nqc > 1 else nqc
    k_tot = (gm_yq.origin_shape[1] + PANEL_BKL - 1) // PANEL_BKL
    k_half = k_tot // 2

    # Fused stage 2: every AIV quantises its pair's MM1 epilogue tile into
    # yq / ysc as soon as the fixpipe hands it over through UB, so y never
    # reaches GM and the S2 stage disappears.
    with tla.vector():
        # ub_bf1 (stage 0's second input slot) is free now, and it gives the
        # padded scale rows a 32-byte aligned home.
        _stage_quant_y_epl(
            gm_yq,
            gm_ysc,
            bm1,
            bn1,
            ub_f32,
            ub_bf0,
            ub_pay,
            ub_bf1,
            k3_conv,
            yq_ub,
        )

    # MM2's B prologue crosses the fence on purpose: neither the B panel nor the
    # B scale depends on yq, so its MTE2 traffic runs underneath the device wide
    # wait instead of after it.  L1's B pool is reusable here because MM1's last
    # task drained every ``b_avail`` credit (MAC consumed the panel) before it
    # finished, and MTE2 copies from one core are ordered.
    with tla.cube():
        _stage_mix_gemm2_pre(
            gm_wob, gm_swob, bm2, bn2, 1, l1b0, l1sb0,
            p_b_avail0, p_b_avail1, p_b_ready0, 0, 0, p_b_avail2,
            l1b1, p_b_ready1, l1b2, p_b_ready2,
        )

    # The single device wide fence left: every core's yq / ysc tile is in GM.
    stage_barrier(aiv_arrive, aic_ffts, aic_done)

    with tla.cube():
        # Funnel: S2 published this yq K half behind a device wide AIV fence, so
        # the A side may be loaded now.  The wait sits on MTE2, behind the B
        # (The yq hand-off no longer needs a wait here: the fused epilogue
        # quantiser published it behind the device wide fence above.)
        _stage_mix_gemm2(
            gm_yq,
            gm_wob,
            gm_ysc_r,
            gm_swob,
            gm_out,
            bm2,
            bn2,
            1,
            l1a0,
            l1a1,
            l1b0,
            l1b1,
            l1sa0,
            l1sb0,
            l0a0,
            l0a1,
            l0b0,
            l0b1,
            l0c,
            p_ab_ready0,
            p_ab_ready1,
            p_ab_avail0,
            p_ab_avail1,
            p_ab_ready2,
            p_ab_ready3,
            p_ab_ready4,
            p_ab_avail2,
            p_ab_avail3,
            p_ab_avail4,
            p_b_ready0,
            p_b_ready1,
            p_b_avail0,
            p_b_avail1,
            p_l0_ready0,
            p_l0_ready1,
            p_l0_avail0,
            p_l0_avail1,
            0,  # pan0: the K base of the whole call
            0,  # sk0: the whole call's scale zone starts at tile 0
            1,  # k_init: this call starts the accumulator
            1,  # k_out: and ends it (unit_flag=0b11 on the last sub-step)
            1,  # publish_done
            aic_done,
            0,  # pro_b: _stage_mix_gemm2_pre already loaded B scale+panel 0
            l1b2,
            p_b_ready2,
            p_b_avail2,
        )



# --------------------------------------------------------------------------- #
# host side
# --------------------------------------------------------------------------- #
F_CACHE: dict = {}


def _pipe_ok(ng, tile1, tile2):
    """True when both GEMM stages have exactly one task per AIC.

    The streaming form is NOT enabled yet: the AIV -> AIC readiness handshake
    still corrupts data (see ITERATIONS.md, section 流式重叠), so ``run`` keeps
    the proven serial schedule and only reuses the 32 task MM2 tiling.

    The streaming form has every AIC join an FFTS barrier at each chunk
    boundary, so a stage that leaves an AIC idle (or gives it two tasks) would
    deadlock.  Only the shape that satisfies this runs the streaming form; other
    shapes take the barrier only path below.
    """
    try:
        if _cube_blocks() != 32:
            return False
        nn1 = (N1 + tile1[1] - 1) // tile1[1]
        if ng * nn1 != 32:
            return False
        nn2 = (OUT + tile2[1] - 1) // tile2[1]
        if OUT % tile2[1] != 0 or nn2 != 32:
            return False
    except Exception:
        return False
    return True


# opt7: freeze every plain fused operand; the four MxScale views stay dynamic
# because the frozen kernel-argument ABI rejects MxScale layouts (and the kernel
# cannot rebuild them -- see ITERATIONS.md, 静态绑定去动态标记).
FUSED_STATIC = True

# Plain (RowMajor / ColumnMajor) operands the model case pins down.
FUSED_STATIC_ARGS = 13


def _check_fused_static(raw, ng, m_pad, k2):
    """Fail loud when a static binding would compile for a different shape.

    A static (non-dynamic) TLA tensor freezes every extent at compile time, so
    the launch buffers must match the compiled ones exactly.  The fused path
    only ever runs the model case, and these are its shapes.
    """
    (x_rows, cs, sn, aq, asc, woa_r, swoa_r, y, yq, ysc, wob_r, swob_r,
     out_pad) = raw
    kg_a = K_A // MX_SCALE_GROUP_NUM
    kg_y = k2 // MX_SCALE_GROUP_NUM
    want = {
        "x": (tuple(x_rows.shape), (ng * m_pad, K_A)),
        "rope_cos": (tuple(cs.shape), (m_pad, ROPE_DIM)),
        "rope_sin": (tuple(sn.shape), (m_pad, ROPE_DIM)),
        "aq": (tuple(aq.shape), (ng * m_pad, K_A)),
        "asc": (tuple(asc.shape), (ng * m_pad, kg_a)),
        "woa": (tuple(woa_r.shape), (ng * N1, K_A)),
        "descale_woa": (tuple(swoa_r.shape), (ng * N1, kg_a)),
        "y": (tuple(y.shape), (m_pad, k2)),
        "yq": (tuple(yq.shape), (m_pad, k2)),
        "ysc": (tuple(ysc.shape), (m_pad, kg_y)),
        "wob": (tuple(wob_r.shape), (OUT, k2)),
        "descale_wob": (tuple(swob_r.shape), (OUT, kg_y)),
        "out": (tuple(out_pad.shape), (m_pad, OUT)),
    }
    bad = {k: v for k, v in want.items() if v[0] != v[1]}
    if bad:
        raise RuntimeError(
            f"static fused binding shape mismatch: {bad} (ng={ng}, m_pad={m_pad}, k2={k2})"
        )


def _bind_fused_args(ng, m_pad, k2, raw, dynamic=True):
    """Bind the fused kernel's 15 positional arguments, in kernel order.

    Compile and launch both go through here, so a static binding sees identical
    descriptors on the two sides.  With `dynamic=False` the thirteen plain
    operands are frozen to their model-case extents; the four MxScale views are
    always bound dynamically, the ABI having no frozen spelling for them.
    """
    (x_rows, cs, sn, aq, asc, woa_r, swoa_r, y, yq, ysc, wob_r, swob_r,
     out_pad) = raw
    d = dynamic
    return (
        _row(x_rows, dynamic=d),                      # 1  gm_x
        _row(cs, dynamic=d),                          # 2  gm_cos
        _row(sn, dynamic=d),                          # 3  gm_sin
        _row(aq, FP8, dynamic=d),                     # 4  gm_aq
        _row(asc, tla.Float8E8M0, dynamic=d),         # 5  gm_asc
        _scale_a(asc, ng * m_pad, K_A // MX_SCALE_GROUP_NUM),   # 6  gm_asc_r
        _col(woa_r, FP8, dynamic=d),                  # 7  gm_woa
        _scale_b(swoa_r, K_A // MX_SCALE_GROUP_NUM, ng * N1),   # 8  gm_swoa
        _row(y, dynamic=d),                           # 9  gm_y
        _row(yq, FP8, dynamic=d),                     # 10 gm_yq
        _row(ysc, tla.Float8E8M0, dynamic=d),         # 11 gm_ysc
        _scale_a(ysc, m_pad, k2 // MX_SCALE_GROUP_NUM),         # 12 gm_ysc_r
        _col(wob_r, FP8, dynamic=d),                  # 13 gm_wob
        _scale_b(swob_r, k2 // MX_SCALE_GROUP_NUM, OUT),        # 14 gm_swob
        _row(out_pad, dynamic=d),                     # 15 gm_out
    )


def _fused_artifact(ng, tile1, tile2, dynamic=True, raw=None):
    # bm is tile1[0] / tile2[0], so the 96 and 128 variants never share a
    # compiled artifact.
    bm1, bn1, bk1 = tile1
    bm2, bn2, bk2 = tile2
    key = ("fused", ng, tile1[0], tile1, tile2, bool(dynamic))
    art = F_CACHE.get(key)
    if art is not None:
        return art
    _set_mix_cfg(ng, bm1, bn1, bm2, bn2)
    tiling = FusedTiling(
        ng=ng,
        bm1=bm1,
        bn1=bn1,
        bk1=bk1,
        bm2=bm2,
        bn2=bn2,
        bk2=bk2,
        # Streaming stays off: the AIV -> AIC arrival handshake still leaks
        # (see ITERATIONS.md, 流式重叠): with an explicit MTE3 drain plus an
        # MTE2 wait the error drops from 21% to 10% of elements but never
        # reaches bit_exact, so the proven serial schedule ships.
        pipe=0,
        s2g=S2_GROUPS if (ng % S2_GROUPS == 0) else 1,
    )
    if not dynamic:
        # Static binding: the descriptors must carry the real extents on both
        # sides, so the artefact is compiled from the launch tensors themselves.
        assert raw is not None, "static fused binding needs the real tensors"
        _check_fused_static(raw, ng, bm1, ng * N1)
        art = tla.compile(
            fused_attn_epilogue,
            *_bind_fused_args(ng, bm1, ng * N1, raw, dynamic=False),
            tiling,
            options="--npu-arch 3510",
        )
        F_CACHE[key] = art
        return art
    # The sample arguments only fix element types and layouts: every extent the
    # kernel derives comes from origin_shape, which is dynamic here, so the
    # dummy buffers stay small the way v5c's do.
    x = torch.zeros(2 * ng, K_A, dtype=torch.bfloat16).npu()
    cs = torch.zeros(2, ROPE_DIM, dtype=torch.float32).npu()
    aq = torch.zeros(ng * bm1, 2 * bk1, dtype=torch.float8_e4m3fn).npu()
    asc = _e8m0_zeros_host(ng * bm1, 2 * bk1 // MX_SCALE_GROUP_NUM)
    woa = torch.zeros(ng * bn1, 2 * bk1, dtype=torch.float8_e4m3fn).npu()
    swoa = _e8m0_zeros_host(ng * bn1, 2 * bk1 // MX_SCALE_GROUP_NUM)
    y = torch.zeros(bm1, ng * bn1, dtype=torch.bfloat16).npu()
    yq = torch.zeros(bm1, 2 * bk2, dtype=torch.float8_e4m3fn).npu()
    ysc = _e8m0_zeros_host(bm1, 2 * bk2 // MX_SCALE_GROUP_NUM)
    wob = torch.zeros(OUT, 2 * bk2, dtype=torch.float8_e4m3fn).npu()
    swob = _e8m0_zeros_host(2 * bk2 // MX_SCALE_GROUP_NUM, OUT)
    out = torch.zeros(bm1, OUT, dtype=torch.bfloat16).npu()
    art = tla.compile(
        fused_attn_epilogue,
        _row(x),
        _row(cs),
        _row(cs),
        _row(aq, FP8),
        _row(asc, tla.Float8E8M0),
        _scale_a(asc, ng * bm1, 2 * bk1 // MX_SCALE_GROUP_NUM),
        _col(woa, FP8),
        _scale_b(swoa, 2 * bk1 // MX_SCALE_GROUP_NUM, ng * bn1),
        _row(y),
        _row(yq, FP8),
        _row(ysc, tla.Float8E8M0),
        _scale_a(ysc, bm1, 2 * bk2 // MX_SCALE_GROUP_NUM),
        _col(wob, FP8),
        _scale_b(swob, 2 * bk2 // MX_SCALE_GROUP_NUM, OUT),
        _row(out),
        tiling,
        options="--npu-arch 3510",
    )
    F_CACHE[key] = art
    return art



_DBG_ONCE = []


def _run_fused(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
    """attn_epilogue: (T, ng*8, 512) bf16 -> (T, 5120) bf16, one launch."""
    t_rows = x.shape[0]
    ng = x.shape[1] // 8
    dev = x.device
    # A shape that fills a 96 row cube tile exactly: BM = 96 pads to 96
    # instead of 128, saving a quarter of both GEMM stages' M work.  Both
    # stages are numerically correct at 96 (tools/mx_gemm_ring3.py, bm=96
    # vs 128: MM1 15.471 vs 16.974 us, MM2 25.618 vs 25.817 us, NUMERIC
    # PASS both).  Everything else keeps the 128 row tile.
    bm = 96 if (t_rows > 0 and t_rows % 16 == 0 and t_rows <= 96) else BM
    m_pad = (t_rows + bm - 1) // bm * bm

    # Stage 0 loads one RPI-row window of the cos/sin tables per batch.  A
    # group shorter than one batch (T < 4) would read past the table, so repeat
    # its last row; the extra aq / asc rows that produces sit in the pad and
    # are never read back.
    if rope_cos.shape[0] < 4:
        extra = 4 - rope_cos.shape[0]
        rope_cos = torch.cat([rope_cos, rope_cos[-1:].expand(extra, ROPE_DIM)])
        rope_sin = torch.cat([rope_sin, rope_sin[-1:].expand(extra, ROPE_DIM)])

    x_rows = x.reshape(t_rows * ng, K_A)
    if t_rows < 4:
        # stage 0 reads an RPI-row window of x per batch, so repeat the last
        # token's rows up to RPI; the extra aq / asc rows land in the pad.
        x_rows = torch.cat([x_rows, x_rows[-ng:].repeat(4 - t_rows, 1)])

    k2 = ng * N1
    aq, asc, y, yq, ysc, out_pad = _workspace(ng, m_pad, k2, dev)

    # bn2 = 160 gives MM2 exactly one task per cube core: 5120 / 160 = 32.
    # Measured 121.28 us against 131.36 us for bn2 = 256, bit exact.
    # bm rides in the tile tuple, so each variant gets its own artifact.
    tile1 = (bm, K2_TILE[1], K2_TILE[2])
    tile2 = (bm, PIPE_TILE2[1], PIPE_TILE2[2])
    # Every extent of the fused path is a compile-time constant at the model
    # case, so the run-time layout normalisation `mark_layout_dynamic` asks for
    # is pure overhead here (ITERATIONS.md, 静态绑定去动态标记).
    dynamic = not FUSED_STATIC
    raw = (
        x_rows, rope_cos, rope_sin, aq, asc,
        woa.reshape(ng * N1, K_A),
        descale_woa.reshape(ng * N1, K_A // MX_SCALE_GROUP_NUM),
        y, yq, ysc,
        wob.reshape(OUT, k2),
        descale_wob.reshape(OUT, k2 // MX_SCALE_GROUP_NUM),
        out_pad,
    )
    art = _fused_artifact(ng, tile1, tile2, dynamic=dynamic, raw=raw)
    art(
        *_bind_fused_args(ng, m_pad, k2, raw, dynamic=dynamic),
        block_num=_cube_blocks(),
    )
    return out_pad[:t_rows]

# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
MODEL_CASE = (96, 8)  # (T, NG) the fused single kernel path is built for


def run(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
    """attn_epilogue forward.

    The fused MIX kernel is specialised for the model case ``T = 96, NG = 8``
    (one 96 row cube tile, 32 cube cores, K = 8192 for the second GEMM) and is
    validated bit exact there; every other shape takes the generic four kernel
    pipeline, which is bit exact for any T >= 1 and any NG in {1, 2, 8}.
    """
    if (int(x.shape[0]), int(x.shape[1]) // 8) == MODEL_CASE:
        return _run_fused(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
    return _run_seq(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
