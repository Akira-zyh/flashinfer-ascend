# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Mixed-quantized sparse flash MLA for CATLASS."""

from __future__ import annotations
import ast
import builtins
import inspect
import linecache
import warnings
from dataclasses import dataclass
from functools import wraps
import torch
import torch_npu
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack


def _vector_layout(count, stride):
    return tla.make_layout(tla.make_shape(count), tla.make_stride(stride))


def _matrix_layout(rows, cols, row_stride, col_stride, tag=None):
    shape = tla.make_shape(rows, cols)
    stride = tla.make_stride(row_stride, col_stride)
    if tag is None:
        return tla.make_layout(shape, stride)
    return tla.make_layout(shape, stride, layoutTag=tag)


def _vector_tensor(ptr, count, stride):
    return tla.make_tensor(ptr, _vector_layout(count, stride))


def _matrix_tensor(ptr, rows, cols, row_stride, col_stride, tag=None):
    return tla.make_tensor(ptr, _matrix_layout(rows, cols, row_stride, col_stride, tag))


def _vector_view(tensor, start, count):
    return tla.tile_view(tensor, tla.make_shape(count), tla.make_coord(start))


def _matrix_view(tensor, row, col, rows, cols):
    return tla.tile_view(tensor, tla.make_shape(rows, cols), tla.make_coord(row, col))


def _matrix_tile(tensor, row, col, rows, cols):
    return tla.get_tile(tensor, tla.make_coord(row, col), tla.make_shape(rows, cols))


@tla.jit
def _locate_seq(cu_q, tok, num_seqs: tla.Constexpr[int]):
    """返回 (seq, rowq)：满足 cu_q[seq] <= tok 的最大下标。

    用二分查找替代逐序列线性扫描（O(log N) vs O(N)），避免 num_seqs 很大时
    每个 token 都要线性比较整张 cu_q。cu_q 长度为 num_seqs+1，且 tok 是有效
    token（< cu_q[num_seqs]），故结果落在 [0, num_seqs-1]。
    """
    lo = tla.as_numeric(0)
    hi = tla.as_numeric(num_seqs)
    for _ in static_range(20):
        mid = (lo + hi) // 2
        if tok >= cu_q[mid]:
            lo = mid
        else:
            hi = mid
    return (lo, tok - cu_q[lo])


@tla.jit
def _locate_query(cu_q, task, g_split: tla.Constexpr[int], num_seqs: tla.Constexpr[int]):
    """Map a flattened query and head-group task to its sequence row."""
    tok = task // g_split
    seq, rowq = _locate_seq(cu_q, tok, num_seqs)
    return (tok, seq, rowq)


@tla.jit
def _query_half_slots(task_index):
    first = task_index + task_index
    slot_a = first - first // 3 * 3
    second = first + 1
    return slot_a, second - second // 3 * 3


@tla.jit
def _clamp_row_count(count, limit):
    if count < 0:
        count = tla.as_numeric(0)
    if count > limit:
        count = tla.as_numeric(limit)
    return count


@tla.jit
def _wait_both_aiv(flag, pipe):
    tla.cross_core_wait_flag(flag, pipe, aiv_id=0)
    tla.cross_core_wait_flag(flag, pipe, aiv_id=1)


@tla.jit
def _set_both_aiv(flag, pipe):
    tla.cross_core_set_flag(flag, pipe, aiv_id=0)
    tla.cross_core_set_flag(flag, pipe, aiv_id=1)


@tla.jit
def _signal_pipe(flag):
    tla.set_flag(flag)
    tla.wait_flag(flag)




def static_range(start, stop=None):
    if stop is None:
        return tuple(builtins.range(int(start)))
    return tuple(builtins.range(int(start), int(stop)))


# Device-wide barrier kept for kernels that cannot use ``tla.sync_all``: its
# internal handshake consumes three cross-flag ids and the SWA kernel's 16-id
# pool is already fully allocated by ``declare_sync``. Every other kernel uses
# the TLA API instead.
_BLOCK_SYNC_SOURCE = r"""
#include "kernel_operator.h"

extern "C" {
[aicore] __attribute__((always_inline)) void tla_sync_all_cores() {
  AscendC::SyncAll<false>();
}
}
"""


@tla.extern(source=_BLOCK_SYNC_SOURCE, name="tla_sync_all_cores")
def sync_all_cores() -> None: ...


HEAD_DIM = 512
Q_ROWS = 64
KV_BLOCK = 128
D_CHUNK = 128
# Largest block table staged in UB.  Wider tables (small page sizes) are read
# straight from GM by the sparse gather, keeping UB footprint constant.
BT_UB_CAP = 2048
_DECODE_K_PREFIX = 2 * D_CHUNK
Q_HALF = 256
KV_SLOTS = 3
P_SLOTS = 2
KV_UNIT = 16
IDX_RING_SLOTS = 2
IDX_RING_STRIDE = 72
MIN_F = -3.4028234663852886e38
INIT_POP_ELE = 512


@dataclass
class Sync:
    s_ready: object
    s_free: object
    p_ready: object
    o_ready: object
    o_free: object
    q_vector_ready: object
    q_vector_free: object
    kv_l1_free: object
    kv_stage_ready: object
    q_l1_ready: object
    q_second_free: object
    q_second_ready: object
    q_l0a_free: object
    k_l1_ready0: object
    k_l1_ready1: object
    k_l1_ready2: object
    k_l0b_free0: object
    k_l0b_free1: object
    k_l0b_free2: object
    s_mm_ready: object
    s_mm_ready1: object
    s_fix_done: object
    s_fix_done1: object
    o_mm_ready0: object
    o_mm_ready1: object
    o_fix_done0: object
    o_fix_done1: object
    p_data_ready: object
    lse_v_mte3: object
    lse_mte3_v: object
    kv_mte2_mte3_0: object
    kv_mte2_mte3_1: object
    kv_mte3_mte2_0: object
    kv_mte3_mte2_1: object
    init_mte3_v: object
    init_v_mte3: object
    phy_m2v: object
    phy_s2v: object
    phy_v_mte3: object
    phy_m3v: object
    phy_m3s: object
    phy_vs: object
    m_dq_rec0: object
    m_dq_rec1: object
    m_dq_out0: object
    m_dq_out1: object
    idx_m2s0: object
    idx_m2s1: object
    idx_s2m0: object
    idx_s2m1: object
    bc_m3m2: object
    bc_m3v: object
    bc_m2v: object
    bc_v2m: object
    bc_v3m: object
    p_free: object
    m_l0a0: object
    m_l0a1: object
    m_l0b0: object
    m_l0b1: object
    m_o16: object
    m_p: object
    m_sink: object
    m_l0c_o0: object
    m_l0c_o1: object
    ab_ready0: object
    ab_ready1: object
    ab_ready2: object
    ab_ready3: object
    ab_free0: object
    ab_free1: object
    ab_free2: object
    ab_free3: object
    s2_mte2: object
    s2_rendezvous: object


@dataclass
class Bufs:
    l1_p: object
    l1_q: object
    l1_k: object
    l1_ori: object
    l0a0: object
    l0a1: object
    l0b0: object
    l0b1: object
    l0c_s: object
    l0c_o: object
    ub_s: object
    ub_p: object
    ub_otmp_full: object
    ub_o: object
    ub_o16: object
    ub_sink: object
    ub_max: object
    ub_sum: object
    ub_dm: object
    ub_kv0: object
    ub_kv1: object
    ub_rec_raw: object
    ub_ori_scale: object
    ub_init: object
    ub_pv_stats: object
    ub_init_lse: object
    ub_phy_idx: object
    ub_phy_bt: object
    bt_in_gm: object
    ub_phy_addr: object
    ub_idx_ring: object
    ub_pow2_rows: object
    q_rows: object
    p_stride: object
    kv_slots: object
    seg_out: object


@tla.jit
def compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, ori_template):
    need_init = tla.as_numeric(0)
    if ori_template == 1:
        need_init = tla.as_numeric(1)
    elif ori_mask_mode == 0:
        # mask0 每条 query 都能看到全部 KV，所有输出行都会被写；只有空 KV
        # 序列才需要预清零（旧实现一律置 1，会额外触发跨核 SyncAll 栅栏）。
        for b in static_range(num_seqs):
            if cu_kv[b + 1] - cu_kv[b] == 0:
                need_init = tla.as_numeric(1)
    else:
        for b in static_range(num_seqs):
            s1 = cu_q[b + 1] - cu_q[b]
            s2 = cu_kv[b + 1] - cu_kv[b]
            if s1 > s2:
                need_init = tla.as_numeric(1)
    return need_init


@tla.jit
def declare_sync(
    need_rendezvous: bool = False, need_idx_ring: bool = False, need_lse_war: bool = False,
    need_fused_dequant: bool = False, two_q_slots: bool = False, direct_kv: bool = False,
    vector_query: bool = False,
) -> Sync:
    def cross(name, mode=4):
        return tla.cross_flag(name, mode=mode)

    return Sync(
        s_ready=cross("smla_s_ready"), s_free=cross("smla_s_free"), p_ready=cross("smla_p_ready"),
        o_ready=cross("smla_o_ready"), o_free=cross("smla_o_free"),
        kv_stage_ready=cross("smla_kv_stage_ready"),
        kv_l1_free=cross("smla_kv_l1_free") if direct_kv else None,
        q_vector_ready=cross("smla_q_vector_ready") if vector_query else None,
        q_vector_free=cross("smla_q_vector_free") if vector_query else None,
        s2_rendezvous=cross("smla_s2_rendezvous", mode=0) if need_rendezvous else None,
        q_second_free=tla.flag("q_second_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4) if two_q_slots else None,
        q_second_ready=tla.flag("q_second_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=6) if two_q_slots else None,
        q_l1_ready=tla.flag("smla_q_l1_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
        q_l0a_free=tla.flag("smla_q_l0a_free", tla.pipes.MTE1, tla.pipes.MTE2, id=0),
        k_l1_ready0=tla.flag("smla_k_l1_ready0", tla.pipes.MTE2, tla.pipes.MTE1, id=1),
        k_l1_ready1=tla.flag("smla_k_l1_ready1", tla.pipes.MTE2, tla.pipes.MTE1, id=2),
        k_l1_ready2=tla.flag("smla_k_l1_ready2", tla.pipes.MTE2, tla.pipes.MTE1, id=3),
        k_l0b_free0=tla.flag("smla_k_l0b_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=1),
        k_l0b_free1=tla.flag("smla_k_l0b_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=2),
        k_l0b_free2=tla.flag("smla_k_l0b_free2", tla.pipes.MTE1, tla.pipes.MTE2, id=3),
        s_mm_ready=tla.flag("smla_s_mm_ready", tla.pipes.CUBE, tla.pipes.FIX, id=0),
        s_mm_ready1=tla.flag("smla_s_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=3),
        s_fix_done=tla.flag("smla_s_fix_done", tla.pipes.FIX, tla.pipes.CUBE, id=0),
        s_fix_done1=tla.flag("smla_s_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=3),
        o_mm_ready0=tla.flag("smla_o_mm_ready0", tla.pipes.CUBE, tla.pipes.FIX, id=1),
        o_mm_ready1=tla.flag("smla_o_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=2),
        o_fix_done0=tla.flag("smla_o_fix_done0", tla.pipes.FIX, tla.pipes.CUBE, id=1),
        o_fix_done1=tla.flag("smla_o_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=2),
        p_data_ready=tla.flag("smla_p_data_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=2),
        lse_v_mte3=tla.flag("smla_lse_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=3),
        lse_mte3_v=tla.flag("smla_lse_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=6) if need_lse_war else None,
        kv_mte2_mte3_0=tla.flag("smla_kv_m2m3_0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
        kv_mte2_mte3_1=tla.flag("smla_kv_m2m3_1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
        kv_mte3_mte2_0=tla.flag("smla_kv_m3m2_0", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
        kv_mte3_mte2_1=tla.flag("smla_kv_m3m2_1", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
        init_mte3_v=tla.flag("smla_init_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
        init_v_mte3=tla.flag("smla_init_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=4),
        phy_m2v=tla.flag("smla_phy_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
        phy_s2v=tla.flag("smla_phy_s2v", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2),
        phy_v_mte3=tla.flag("smla_phy_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=5),
        phy_m3v=tla.flag("smla_phy_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=4),
        phy_m3s=tla.flag("smla_phy_m3s", tla.pipes.MTE3, tla.pipes.SCALAR, id=0),
        phy_vs=tla.flag("smla_phy_vs", tla.pipes.VECTOR, tla.pipes.SCALAR, id=1),
        idx_m2s0=tla.flag("smla_idx_m2s0", tla.pipes.MTE2, tla.pipes.SCALAR, id=2) if need_idx_ring else None,
        idx_m2s1=tla.flag("smla_idx_m2s1", tla.pipes.MTE2, tla.pipes.SCALAR, id=3) if need_idx_ring else None,
        idx_s2m0=tla.flag("smla_idx_s2m0", tla.pipes.SCALAR, tla.pipes.MTE2, id=6) if need_idx_ring else None,
        idx_s2m1=tla.flag("smla_idx_s2m1", tla.pipes.SCALAR, tla.pipes.MTE2, id=7) if need_idx_ring else None,
        bc_m3m2=tla.flag("smla_bc_m3m2", tla.pipes.MTE3, tla.pipes.MTE2, id=6),
        bc_m3v=tla.flag("smla_bc_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=5),
        bc_m2v=tla.flag("smla_bc_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=3),
        bc_v2m=tla.flag("smla_bc_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=7),
        p_free=cross("smla_p_free"),
        bc_v3m=tla.flag("smla_bc_v3m", tla.pipes.VECTOR, tla.pipes.MTE3, id=6),
        ab_ready0=tla.flag("smla_ab_ready0", tla.pipes.MTE1, tla.pipes.CUBE, id=4),
        ab_ready1=tla.flag("smla_ab_ready1", tla.pipes.MTE1, tla.pipes.CUBE, id=5),
        ab_ready2=tla.flag("smla_ab_ready2", tla.pipes.MTE1, tla.pipes.CUBE, id=6),
        ab_ready3=tla.flag("smla_ab_ready3", tla.pipes.MTE1, tla.pipes.CUBE, id=7),
        ab_free0=tla.flag("smla_ab_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=4),
        ab_free1=tla.flag("smla_ab_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=5),
        ab_free2=tla.flag("smla_ab_free2", tla.pipes.CUBE, tla.pipes.MTE1, id=6),
        ab_free3=tla.flag("smla_ab_free3", tla.pipes.CUBE, tla.pipes.MTE1, id=7),
        s2_mte2=cross("smla_s2_mte2", mode=0),
        m_dq_rec0=tla.mutex("smla_dq_rec0", id=9) if need_fused_dequant else None,
        m_dq_rec1=tla.mutex("smla_dq_rec1", id=10) if need_fused_dequant else None,
        m_dq_out0=tla.mutex("smla_dq_out0", id=11) if need_fused_dequant else None,
        m_dq_out1=tla.mutex("smla_dq_out1", id=12) if need_fused_dequant else None,
        m_l0a0=tla.mutex("smla_l0a0", id=0), m_l0a1=tla.mutex("smla_l0a1", id=1),
        m_l0b0=tla.mutex("smla_l0b0", id=2), m_l0b1=tla.mutex("smla_l0b1", id=3),
        m_o16=tla.mutex("smla_o16", id=4), m_p=tla.mutex("smla_p", id=5),
        m_sink=tla.mutex("smla_sink", id=6), m_l0c_o0=tla.mutex("smla_l0c_o0", id=7),
        m_l0c_o1=tla.mutex("smla_l0c_o1", id=8),
    )


@tla.jit
def init_sync(
    sync: Sync, pre_phy_vs: bool = False, pre_idx_ring: bool = False,
) -> None:
    with tla.cube():
        tla.set_flag(sync.q_l0a_free)
        tla.set_flag(sync.k_l0b_free0)
        tla.set_flag(sync.k_l0b_free1)
        tla.set_flag(sync.k_l0b_free2)
        tla.set_flag(sync.ab_free0)
        tla.set_flag(sync.ab_free1)
        tla.set_flag(sync.s_fix_done)
        tla.set_flag(sync.s_fix_done1)
        tla.set_flag(sync.o_fix_done0)
        tla.set_flag(sync.o_fix_done1)
    with tla.vector():
        tla.set_flag(sync.kv_mte3_mte2_0)
        tla.set_flag(sync.kv_mte3_mte2_1)
        if pre_phy_vs:
            tla.set_flag(sync.phy_vs)
        if pre_idx_ring:
            tla.set_flag(sync.idx_s2m0)
            tla.set_flag(sync.idx_s2m1)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


@tla.jit
def init_sync_preload(sync: Sync) -> None:
    with tla.vector():
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)


_ATTENTION_UB_BYTES = 248 * 1024


class _UbPhase:
    """View a shared UB arena from one synchronized phase."""

    def __init__(self, storage):
        self.storage = storage
        self.offset = 0

    def take(self, count, dtype, alignment):
        start = (self.offset + alignment - 1) // alignment * alignment
        self.offset = start + int(count) * (int(dtype.width) // 8)
        if self.offset > _ATTENTION_UB_BYTES:
            raise ValueError(f"attention phase requires {self.offset} bytes of UB")
        return tla.recast_ptr(self.storage + start, dtype=dtype)


def _take_ub(arena, count, dtype, alignment):
    if arena is None:
        return tla.allocate(count, dtype, tla.AddressSpace.ub, alignment)
    return arena.take(count, dtype, alignment)


def _phase_view(storage):
    return None if storage is None else _UbPhase(storage)


@tla.jit
def alloc_buffers(
    dtype_in, row_cap=None, sink_cap=None, phy=0, phy_bt=0, bt_gm_ok=False, idx_ring=False,
    rolling=False, kv_pad=0, kv_raw_pad=0, stat_pad=0, keep_q=False, gather32=False,
    records: tla.Constexpr[bool] = False, cache_ori: tla.Constexpr[bool] = False, ub_arena=None,
    decode_scales: tla.Constexpr[bool] = False,
    reuse_initial_window: tla.Constexpr[bool] = False, one_ub_score: tla.Constexpr[bool] = False,
    split_decode_k: tla.Constexpr[bool] = False, single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK, alias_query: tla.Constexpr[bool] = False,
    query_columns: tla.Constexpr[int] = 0, key_columns: tla.Constexpr[int] = HEAD_DIM,
    q_rows: tla.Constexpr[int] = Q_ROWS, kv_slots: tla.Constexpr[int] = KV_SLOTS,
    seg_out: tla.Constexpr[bool] = False, pow2_rows: tla.Constexpr[int] = 0,
) -> Bufs:
    l1_p = tla.allocate(
        q_rows * KV_BLOCK * (1 if single_p_l1 else 2), dtype_in, tla.AddressSpace.l1, 512,
    )
    q_columns = query_columns or (D_CHUNK if alias_query else (2 if cache_ori else 4 if rolling else 3) * Q_HALF)
    l1_q = tla.allocate(q_rows * q_columns, dtype_in, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate(
        (2 if rolling else kv_slots) * key_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512,
    )
    l1_ori = tla.allocate(cached_ori_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512) if cache_ori else None
    l0a_size = q_rows * D_CHUNK * (2 if keep_q else 1)
    l0a0 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0c_s = tla.allocate(q_rows * KV_BLOCK * 2, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_o = tla.allocate(
        q_rows * D_CHUNK * 2 if tla.const_expr(seg_out) else q_rows * HEAD_DIM, tla.Float32,
        tla.AddressSpace.l0c, 1024,
    )
    half = Q_ROWS // 2 if row_cap is None else row_cap
    ub_s = _take_ub(ub_arena, half * KV_BLOCK * (1 if one_ub_score else 2), tla.Float32, 256)
    ub_p = _take_ub(ub_arena, half * KV_BLOCK, dtype_in, 256)
    output_elements = half * HEAD_DIM
    if tla.const_expr(reuse_initial_window):
        # Retain one Vector subblock's padded half of the initial KV window.
        output_elements = (KV_BLOCK // 2 + 1) * HEAD_DIM // 2
    # The fixed pass holds raw KV across the whole allocation. Replay uses
    # the front for PV and the tail for one raw-record chunk.
    raw_tail_words = _DECODE_RAW_ROWS * HEAD_DIM // 2 if split_decode_k else 0
    if tla.const_expr(seg_out):
        # Two per-segment PV panels, one per in-flight fixpipe slot.
        ub_otmp_full = _take_ub(ub_arena, 2 * half * D_CHUNK, tla.Float32, 256)
    else:
        ub_otmp_full = _take_ub(ub_arena, output_elements + raw_tail_words, tla.Float32, 256)
    ub_o = None if tla.const_expr(seg_out) else _take_ub(ub_arena, half * HEAD_DIM, tla.Float32, 256)
    # Adjacent packed buffers use odd row strides.
    pack_rows = 2 * half + 1 if split_decode_k else half
    ub_o16 = _take_ub(
        ub_arena, half * D_CHUNK if tla.const_expr(seg_out) else pack_rows * HEAD_DIM, dtype_in,
        256,
    )
    sink_len = half if sink_cap is None else sink_cap
    ub_sink = _take_ub(ub_arena, sink_len, tla.Float32, 256)
    ub_max = _take_ub(ub_arena, half * 2 + stat_pad, tla.Float32, 256)
    sum_pad = VL if cache_ori else stat_pad
    ub_sum = _take_ub(ub_arena, half * 2 + sum_pad, tla.Float32, 256)
    ub_dm = _take_ub(ub_arena, half * 2, tla.Float32, 256)
    raw_rows = 2 * KV_UNIT if gather32 else KV_UNIT + kv_raw_pad
    if tla.const_expr(seg_out):
        ub_kv0 = None
        ub_kv1 = None
    elif tla.const_expr(split_decode_k):
        ub_kv0 = tla.recast_ptr(ub_otmp_full + output_elements, dtype=dtype_in)
        ub_kv1 = ub_o16 + half * HEAD_DIM
    else:
        ub_kv0 = _take_ub(ub_arena, raw_rows * HEAD_DIM, dtype_in, 256)
        ub_kv1 = ub_o16 if gather32 else _take_ub(ub_arena, (KV_UNIT + kv_pad) * HEAD_DIM, dtype_in, 256)
    ub_init = _take_ub(ub_arena, INIT_POP_ELE, dtype_in, 256)
    # 原始 528B 记录 gather 的 UB 暂存（双缓冲，按 AIV 子块各自使用）。
    ub_rec_raw = (
        _take_ub(ub_arena, 2 * KV_UNIT * ORI_REC_BYTES, tla.UInt8, 256)
        if tla.const_expr(records)
        else None
    )
    # 预转换的 ORI UE8M0 scale：最多 64 行 × 16 个 bf16（32B/行，共 2KB）。
    ub_ori_scale = (
        _take_ub(ub_arena, 64 * 16, tla.UInt16, 256)
        if tla.const_expr(decode_scales)
        else None
    )
    ub_init_lse = _take_ub(ub_arena, INIT_POP_ELE, tla.Float32, 256)
    ub_pv_stats = _take_ub(ub_arena, 128, tla.Float32, 256) if stat_pad else None
    phy_cap = (phy + 63) // 64 * 64 if phy > 0 else 1
    bt_pages = phy_bt if phy_bt > 0 else 1
    # Only the sparse-decode kernel can read the block table straight from GM;
    # other variants keep the table resident and must fit in UB.
    bt_in_gm = bt_gm_ok and bt_pages > BT_UB_CAP
    bt_cap = BT_UB_CAP if bt_in_gm else bt_pages
    bt_cap = (bt_cap + 63) // 64 * 64
    ub_phy_idx = _take_ub(ub_arena, phy_cap, tla.Int32, 256)
    ub_phy_bt = _take_ub(ub_arena, bt_cap, tla.Int32, 256)
    # The FP4 route sizes the index staging by the whole top-k row, so the
    # auxiliary address scratch is capped: it only ever holds one KV_BLOCK of
    # weights.  Every other kernel keeps its previous phy_cap * 2 sizing.
    addr_cap = min(phy_cap * 2, 130)
    ub_phy_addr = _take_ub(ub_arena, addr_cap, tla.Int32, 256)
    ub_pow2_rows = (
        _take_ub(ub_arena, pow2_rows, tla.Int32, 256) if tla.const_expr(pow2_rows > 0) else None
    )
    ub_idx_ring = _take_ub(ub_arena, IDX_RING_SLOTS * IDX_RING_STRIDE, tla.Int32, 32) if idx_ring else None
    return Bufs(
        l1_p=l1_p, l1_q=l1_q, l1_k=l1_k, l1_ori=l1_ori, l0a0=l0a0, l0a1=l0a1, l0b0=l0b0, l0b1=l0b1,
        l0c_s=l0c_s, l0c_o=l0c_o, ub_s=ub_s, ub_p=ub_p, ub_otmp_full=ub_otmp_full, ub_o=ub_o,
        ub_o16=ub_o16, ub_sink=ub_sink, ub_max=ub_max, ub_sum=ub_sum, ub_dm=ub_dm, ub_kv0=ub_kv0,
        ub_kv1=ub_kv1, ub_rec_raw=ub_rec_raw, ub_ori_scale=ub_ori_scale,
        ub_init=ub_init, ub_init_lse=ub_init_lse,
        ub_pv_stats=ub_pv_stats, ub_phy_idx=ub_phy_idx, ub_phy_bt=ub_phy_bt, bt_in_gm=bt_in_gm,
        ub_phy_addr=ub_phy_addr, ub_idx_ring=ub_idx_ring, ub_pow2_rows=ub_pow2_rows, q_rows=q_rows,
        p_stride=q_rows * KV_BLOCK, kv_slots=kv_slots, seg_out=seg_out,
    )


NOPE_DIM = 448
ROPE_DIM = 64
# 记录格式：ori 528B/行（nope+rope FP8 + group32 scale）。
REC_BYTES = 544        # UB stride (32B-aligned); GM record is 528B
FP4_REC_BYTES = 320    # UB stride; GM record is 288B
GM_ORI_BYTES = 528     # mainline FlashMLA SWA record: 512B FP8 + 16B packed UE8M0
GM_CMP_BYTES = 288     # mainline FlashMLA long record: 256B FP4 + 32B E4M3 scale
# FP4 稀疏 gather 的 UB 行距：288B 逐行紧排会让相邻两行的 288B burst 跨越 512B
# 缓存行边界（每行都要拆成两个部分行写），实测 MTE2 吞吐明显低于按 512B 对齐行距。
FP4_RAW_PITCH = 512


@dataclass(frozen=True)
class _FoldConfig:
    rows: int
    original_rows: int
    compressed_rows: int
    width: int
    span: int
    batch_pairs: int
    prefix_rows: int
    prefetch_indices: bool
    prime_second_batch: bool
    standalone_at_tail: bool
    paired: bool


@dataclass(frozen=True)
class _FoldInputs:
    indices: tla.Tensor
    lengths: tla.Tensor
    config: tla.Constexpr[_FoldConfig]


def _vector_work_grid(mixed: bool):
    index = tla.arch.block_idx()
    count = tla.arch.block_num()
    if mixed:
        return index * 2 + tla.arch.sub_block_idx(), count * 2
    return index, count


@dataclass(frozen=True)
class _KvPreparation:
    fold: _FoldInputs | None


def _cast_slot(slot):
    return tla.params.CastParams(
        reg_slot=slot, sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )


@tla.jit
def _wait_for_preprocessed_kv():
    finished = tla.cross_flag("smla_preprocess_complete", mode=4)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
        tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE2)
        tla.pipe_barrier(tla.pipes.ALL)
        _set_both_aiv(finished, tla.pipes.MTE3)
    # Scalar reads the prepared top-k lengths before Cube issues its first data transfer.
    with tla.cube():
        _wait_both_aiv(finished, tla.pipes.SCALAR)


_CSA_PHASE_BARRIER_SOURCE = r"""
#include "kernel_operator.h"

constexpr AscendC::SyncAllConfig csa_preprocess_handoff = {PIPE_MTE3, PIPE_ALL};

extern "C" [aicore] __attribute__((always_inline)) void csa_preprocess_barrier() {
    AscendC::SyncAll<true, csa_preprocess_handoff>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_publish_dequant() {
    AscendC::PipeBarrier<PIPE_MTE3>();
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0, AscendC::SYNC_AIV_ONLY_ALL));
}

extern "C" [aicore] __attribute__((always_inline)) void csa_await_dequant() {
    wait_flag_dev(PIPE_S, AscendC::SYNC_AIV_ONLY_ALL);
}
"""


@tla.extern(source=_CSA_PHASE_BARRIER_SOURCE, name="csa_preprocess_barrier")
def _csa_preprocess_barrier() -> None: ...




@tla.extern(source=_CSA_PHASE_BARRIER_SOURCE, name="csa_await_dequant")
def _csa_await_dequant() -> None: ...


@tla.jit
def _wait_for_csa_preprocessing(local_pairs: tla.Constexpr[bool] = False):
    finished = tla.cross_flag("csa_preprocess_complete", mode=4)
    with tla.vector():
        if tla.const_expr(local_pairs):
            _csa_await_dequant()
        else:
            _csa_preprocess_barrier()
        _set_both_aiv(finished, tla.pipes.MTE3)
    # Scalar reads the prepared top-k lengths before Cube issues its first data transfer.
    with tla.cube():
        _wait_both_aiv(finished, tla.pipes.SCALAR)


@tla.jit
def l1_q_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, Q_HALF), dtype, tla.arch.zN))


@tla.jit
def l1_k_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((HEAD_DIM, KV_BLOCK), dtype, tla.arch.nZ))


@tla.jit
def l1_v_seg_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((KV_BLOCK, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def l1_p_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, KV_BLOCK), dtype, tla.arch.zN))


@tla.jit
def _copy_csa_query_panel(
    dst, q, task, column: tla.Constexpr[int], rows: tla.Constexpr[int],
    use_cache: tla.Constexpr[bool],
):
    gm = _matrix_tensor(
        q.ptr + task * rows * HEAD_DIM + column, rows, D_CHUNK, HEAD_DIM, 1, tla.arch.RowMajor,
    )
    l1 = tla.make_tensor(dst, tla.make_layout_with_tag((rows, D_CHUNK), q.ptr.dtype, tla.arch.zN))
    if use_cache:
        tla.copy(l1, gm)
    else:
        tla.copy(l1, gm, cache_policy=tla.params.CachePolicy.DISABLE)


@tla.jit
def load_q(sync, bufs, q_tensor, task, m, dtype, row_base=None, slot_a=0, slot_b=1):
    c0 = 0
    base = task * m if row_base is None else row_base
    with tla.cube():
        tla.wait_flag(sync.q_l0a_free)
        gm_q = _matrix_tensor(q_tensor.ptr + base * HEAD_DIM, m, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
        gm0 = _matrix_view(gm_q, c0, c0, m, Q_HALF)
        gm1 = _matrix_view(gm_q, c0, 1, m, Q_HALF)
        l1q0 = l1_q_tensor(_q_slot_ptr(bufs, slot_a), dtype, m)
        l1q1 = l1_q_tensor(_q_slot_ptr(bufs, slot_b), dtype, m)
        tla.copy(l1q0, gm0)
        tla.copy(l1q1, gm1)
        tla.set_flag(sync.q_l1_ready)


@tla.jit
def _k_slot_wait(sync, slot):
    if slot == 0:
        tla.wait_flag(sync.k_l0b_free0)
    if slot == 1:
        tla.wait_flag(sync.k_l0b_free1)
    if slot == 2:
        tla.wait_flag(sync.k_l0b_free2)


@tla.jit
def _k_slot_free(sync, slot):
    if slot == 0:
        tla.set_flag(sync.k_l0b_free0)
    if slot == 1:
        tla.set_flag(sync.k_l0b_free1)
    if slot == 2:
        tla.set_flag(sync.k_l0b_free2)


@tla.jit
def _k_slot_ready_wait(sync, slot):
    if slot == 0:
        tla.wait_flag(sync.k_l1_ready0)
    if slot == 1:
        tla.wait_flag(sync.k_l1_ready1)
    if slot == 2:
        tla.wait_flag(sync.k_l1_ready2)


@tla.jit
def _k_slot_ready_set(sync, slot):
    if slot == 0:
        tla.set_flag(sync.k_l1_ready0)
    if slot == 1:
        tla.set_flag(sync.k_l1_ready1)
    if slot == 2:
        tla.set_flag(sync.k_l1_ready2)


@tla.jit
def _k_slot_ptr(bufs, slot, columns: tla.Constexpr[int] = HEAD_DIM):
    return bufs.l1_k + slot * columns * KV_BLOCK


@tla.jit
def _q_slot_ptr(bufs, slot):
    return bufs.l1_q + slot * (bufs.q_rows * Q_HALF)


@tla.jit
def load_k_ptr(sync, bufs, src_ptr, n_load, slot, dtype):
    with tla.cube():
        _k_slot_wait(sync, slot)
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        gm_k = _matrix_tensor(src_ptr, HEAD_DIM, n_load, 1, HEAD_DIM, tla.arch.ColumnMajor)
        tla.copy(_matrix_view(l1k, 0, 0, HEAD_DIM, n_load), gm_k)
        _k_slot_ready_set(sync, slot)


@tla.jit
def _load_k_ptr_nocredit(sync, bufs, src_ptr, n_load, slot, dtype):
    with tla.cube():
        _k_slot_wait(sync, slot)
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        gm_k = _matrix_tensor(src_ptr, HEAD_DIM, n_load, 1, HEAD_DIM, tla.arch.ColumnMajor)
        tla.copy(_matrix_view(l1k, 0, 0, HEAD_DIM, n_load), gm_k)
        _k_slot_ready_set(sync, slot)


@tla.jit
def load_k(sync, bufs, kv_tensor, kv_row0, tile, n_load, slot, dtype, blk=KV_BLOCK):
    base = kv_row0 + tile * blk
    _load_k_ptr_nocredit(sync, bufs, kv_tensor.ptr + base * HEAD_DIM, n_load, slot, dtype)


@tla.jit
def load_k_pa(
    sync, bufs, kv_tensor, bt, seq, start_row, n_load, slot, dtype, pa_block_size, pa_stride,
    bt_max, pages_bound, fill_tail=0,
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        done = tla.as_numeric(0)
        cur = start_row
        for _p in static_range(pages_bound):
            if done < n_load:
                page = cur // pa_block_size
                rem = cur - page * pa_block_size
                phys = bt[seq * bt_max + page]
                if phys < 0:
                    phys = tla.as_numeric(0)
                cnt = pa_block_size - rem
                if done + cnt > n_load:
                    cnt = n_load - done
                # phys * pa_stride can exceed 2**31 on long sequences, so widen
                # the page index before the multiply to keep the GM address
                # exact (otherwise the i32 product wraps and MTE faults).
                base = phys.to(tla.Int64) * tla.Int64(pa_stride) + rem.to(tla.Int64) * tla.Int64(HEAD_DIM)
                for c in (0, 1, 2, 3):
                    gm_k = _matrix_tensor(
                        kv_tensor.ptr + base + c * D_CHUNK, D_CHUNK, cnt, 1, HEAD_DIM,
                        tla.arch.ColumnMajor,
                    )
                    k_tile = _matrix_tile(l1k, c * D_CHUNK, done, D_CHUNK, cnt)
                    tla.copy(k_tile, gm_k)
                done = done + cnt
                cur = cur + cnt
        if fill_tail == 1:
            if n_load < KV_BLOCK:
                if n_load > 0:
                    lphys = bt[seq * bt_max]
                    if lphys < 0:
                        lphys = tla.as_numeric(0)
                    pad = KV_BLOCK - n_load
                    zbase = lphys.to(tla.Int64) * tla.Int64(pa_stride)
                    for c in (0, 1, 2, 3):
                        gm_z = _matrix_tensor(
                            kv_tensor.ptr + zbase + c * D_CHUNK, D_CHUNK, pad, 1, HEAD_DIM,
                            tla.arch.ColumnMajor,
                        )
                        tla.copy(_matrix_tile(l1k, c * D_CHUNK, n_load, D_CHUNK, pad), gm_z)
        _k_slot_ready_set(sync, slot)


_SWA_Q_PACK_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

__simd_vf__ void SwizzleQuery(__ubuf__ uint16_t *dst, __ubuf__ uint16_t *src) {
    constexpr uint16_t rows = 32;
    constexpr uint16_t dim = 512;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    for (uint16_t row = 0; row < rows; ++row) {
        #pragma unroll
        for (uint16_t col = 0; col < dim; col += 128) {
            RegTensor<uint16_t> data;
            LoadAlign(data, src + row * dim + col);
            auto *block = dst + col * rows + row * 16;
            StoreAlign<uint16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                block, data, rows, 1, all);
        }
    }
}

extern "C" [aicore] __attribute__((always_inline)) void pack_swa_query(uint64_t packed, uint64_t raw) {
    SwizzleQuery(reinterpret_cast<__ubuf__ uint16_t *>(packed), reinterpret_cast<__ubuf__ uint16_t *>(raw));
}
"""


@tla.extern(source=_SWA_Q_PACK_SOURCE, name="pack_swa_query")
def _pack_swa_query(
    packed: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    raw: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _swa_load_query_vector(sync, bufs, q, task, slot):
    with tla.vector():
        rows = Q_ROWS // 2
        sub = tla.arch.sub_block_idx()
        dt = q.ptr.dtype
        layout = tla.make_layout_with_tag((rows, HEAD_DIM), dt, tla.arch.RowMajor)
        raw = tla.recast_ptr(bufs.ub_o, dtype=dt)
        packed = raw + rows * HEAD_DIM
        gm = tla.make_tensor(q.ptr + (task * Q_ROWS + sub * rows) * HEAD_DIM, layout)
        ub = tla.make_tensor(raw, layout)
        raw_lock = sync.m_dq_rec0
        packed_lock = sync.m_dq_out0
        raw_lock.lock(pipe=tla.pipes.MTE2)
        tla.copy(ub, gm, cache_policy=tla.params.CachePolicy.DISABLE)
        raw_lock.unlock(pipe=tla.pipes.MTE2)
        raw_lock.lock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.VECTOR)
        _pack_swa_query(
            tla.recast_ptr(packed, dtype=tla.UInt16), tla.recast_ptr(raw, dtype=tla.UInt16),
        )
        packed_lock.unlock(pipe=tla.pipes.VECTOR)
        raw_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.MTE3)
        _wait_both_aiv(sync.q_vector_free, tla.pipes.MTE3)
        l1 = _q_slot_ptr(bufs, 2 * slot) + sub * rows * 16
        _single_query_insert_nz(
            tla.recast_ptr(l1, dtype=tla.UInt16), tla.recast_ptr(packed, dtype=tla.UInt16), rows,
            Q_ROWS, rows, HEAD_DIM,
        )
        packed_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.q_vector_ready, tla.pipes.MTE3)


@tla.jit
def load_rolling_q(sync, bufs, q, task, m, q_slot, bypass_cache: tla.Constexpr[bool] = False):
    with tla.cube():
        if q_slot == 0:
            tla.wait_flag(sync.q_l0a_free)
        else:
            tla.wait_flag(sync.q_second_free)
        src = tla.make_tensor(
            q.ptr + task * m * HEAD_DIM,
            tla.make_layout_with_tag((m, HEAD_DIM), q.ptr.dtype, tla.arch.RowMajor),
        )
        dst = tla.make_tensor(
            _q_slot_ptr(bufs, 2 * q_slot),
            tla.make_layout_with_tag((m, HEAD_DIM), q.ptr.dtype, tla.arch.zN),
        )
        if tla.const_expr(bypass_cache):
            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
        else:
            tla.copy(dst, src)
        if q_slot == 0:
            tla.set_flag(sync.q_l1_ready)
        else:
            tla.set_flag(sync.q_second_ready)


@tla.jit
def load_rolling_window(sync, bufs, kv, bt, window_end, window_size, slot, reuse, page_size, page_stride):
    dt = kv.ptr.dtype
    with tla.cube():
        _k_slot_wait(sync, slot)
        dst = l1_k_tensor(_k_slot_ptr(bufs, slot), dt)
        remaining = window_size
        if reuse:
            remaining = 2 if remaining > 2 else remaining
        logical = window_end - remaining
        if not reuse:
            if window_size < KV_BLOCK:
                first_page = bt[0]
                first_page = first_page if first_page >= 0 else 0
                gm_pad = _matrix_tensor(
                    kv.ptr + first_page.to(tla.Int64) * tla.Int64(page_stride), HEAD_DIM, KV_BLOCK,
                    1, HEAD_DIM, tla.arch.ColumnMajor,
                )
                tla.copy(dst, gm_pad)
        for p in (0, 1, 2):
            if remaining > 0:
                page = logical // page_size
                in_page = logical - page * page_size
                offset = logical % KV_BLOCK
                count = page_size - in_page
                if count > KV_BLOCK - offset:
                    count = KV_BLOCK - offset
                if count > remaining:
                    count = remaining
                physical = bt[page]
                physical = physical if physical >= 0 else 0
                src = _matrix_tensor(
                    kv.ptr
                    + physical.to(tla.Int64) * tla.Int64(page_stride)
                    + in_page.to(tla.Int64) * tla.Int64(HEAD_DIM),
                    HEAD_DIM,
                    count,
                    1,
                    HEAD_DIM,
                    tla.arch.ColumnMajor,
                )
                tla.copy(_matrix_tile(dst, 0, offset, HEAD_DIM, count), src)
                logical = logical + count
                remaining = remaining - count
        _k_slot_ready_set(sync, slot)


@tla.jit
def wait_kv_stage(sync):
    with tla.cube():
        _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE2)


@tla.jit
def wait_p_ready(sync):
    with tla.cube():
        _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)


@tla.jit
def _csa_prefetch_first_value(sync, bufs, slot, dtype, n_k, cached_ori, ori_free, columns: tla.Constexpr[int]):
    head = _k_slot_ptr(bufs, slot)
    if cached_ori:
        head = bufs.l1_ori
    v_full = tla.make_tensor(head, tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN))
    v_tile = _matrix_view(v_full, 0, 0, n_k, columns)
    v_l0 = tla.make_tensor(bufs.l0b0, tla.make_layout_with_tag((n_k, columns), dtype, tla.arch.nZ))
    tla.wait_flag(sync.ab_free0)
    tla.copy(v_l0, v_tile)
    if cached_ori:
        tla.set_flag(ori_free)


@tla.jit
def _csa_wait_score_k(sync, slot, phase0, phase1, phase0_free, phased, reuse_k):
    if phase0 is not None and phased:
        if slot == 1:
            tla.wait_flag(phase1)
        else:
            tla.wait_flag(phase0)
            tla.set_flag(phase0_free)
    elif not reuse_k:
        _k_slot_ready_wait(sync, slot)


@tla.jit
def _csa_copy_score_pieces(bufs, target, main, slot, segment, dtype, split_rows):
    if split_rows:
        # The next original tile leaves this area of its slot free.
        private = _k_slot_ptr(bufs, (slot + 1) % KV_SLOTS) + 3 * Q_ROWS * D_CHUNK
        address = private + segment * D_CHUNK * 16
        extra = tla.make_tensor(address, tla.make_layout_with_tag((D_CHUNK, 16), dtype, tla.arch.nZ))
        tla.copy(
            _matrix_tile(target, 0, 0, D_CHUNK, 112), _matrix_tile(main, 0, 0, D_CHUNK, 112),
        )
        tla.copy(_matrix_tile(target, 0, 112, D_CHUNK, 16), extra)
    else:
        tla.copy(target, main)


@tla.jit
def _csa_copy_value_pieces(bufs, target, main, slot, segment, dtype, split_rows, columns: tla.Constexpr[int]):
    if split_rows:
        # The next original tile leaves this area of its slot free.
        private = _k_slot_ptr(bufs, (slot + 1) % KV_SLOTS) + 3 * Q_ROWS * D_CHUNK
        address = private + segment * columns * 16
        extra = tla.make_tensor(address, tla.make_layout_with_tag((16, columns), dtype, tla.arch.zN))
        tla.copy(
            _matrix_tile(target, 0, 0, 112, columns), _matrix_tile(main, 0, 0, 112, columns),
        )
        tla.copy(_matrix_tile(target, 112, 0, 16, columns), extra)
    else:
        tla.copy(target, main)


@tla.jit
def _csa_prefetch_score_k(
    sync, bufs, slot, width, dtype, phase0, phase1, phase0_free, phased, reuse_k, cached_ori,
    split_rows=False, private_ready=None,
):
    with tla.cube():
        _csa_wait_score_k(sync, slot, phase0, phase1, phase0_free, phased, reuse_k)
        head = _k_slot_ptr(bufs, slot)
        if cached_ori:
            head = bufs.l1_ori
        l1 = tla.make_tensor(head, tla.make_layout_with_tag((D_CHUNK, KV_BLOCK), dtype, tla.arch.nZ))
        src = _matrix_view(l1, 0, 0, D_CHUNK, width)
        dst = tla.make_tensor_like(bufs.l0b0, src)
        tla.wait_flag(sync.ab_free0)
        if private_ready is not None and split_rows:
            tla.wait_flag(private_ready)
        _csa_copy_score_pieces(bufs, dst, src, slot, 0, dtype, split_rows)


@tla.jit
def iterate_bmm1(
    sync, bufs, slot, m, is_last_tile, first_tile, dtype, slot_s=0, q_slot_a=0, q_slot_b=1,
    n_blk=KV_BLOCK, two_q_slots=False, direct_kv=False, vector_query=False, phase0=None,
    phase1=None, phase0_free=None, phased=False, keep_q=False, q_prefix_free=None, cached_ori=False,
    reuse_k=False, unit_sync: tla.Constexpr[bool] = False, pv0=None,
    keep_q_suffix: tla.Constexpr[bool] = False, prefetched_k: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False, k_prefix_ready=None,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK, alias_query_slot=None, split_rows=False,
    chunk64: tla.Constexpr[bool] = False,
):
    c0 = 0
    with tla.cube():
        if direct_kv:
            _wait_both_aiv(
                sync.kv_stage_ready if k_prefix_ready is None else k_prefix_ready, tla.pipes.MTE1,
            )
        elif not prefetched_k:
            _csa_wait_score_k(sync, slot, phase0, phase1, phase0_free, phased, reuse_k)
        if first_tile:
            if two_q_slots:
                if q_slot_a == 0:
                    tla.wait_flag(sync.q_l1_ready)
                elif vector_query:
                    _wait_both_aiv(sync.q_vector_ready, tla.pipes.MTE1)
                else:
                    tla.wait_flag(sync.q_second_ready)
            else:
                tla.wait_flag(sync.q_l1_ready)
        ub_s_dst = _matrix_tensor(
            bufs.ub_s + (0 if one_ub_score else slot_s) * (_bc_rows8(m - m // 2) * KV_BLOCK), m,
            n_blk, KV_BLOCK, 1, tla.arch.RowMajor,
        )
        l0c_s = tla.make_tensor(
            bufs.l0c_s + slot_s * (m * KV_BLOCK),
            tla.make_layout_with_tag((m, n_blk), tla.Float32, tla.arch.L0Clayout),
        )
        if slot_s == 0:
            tla.wait_flag(sync.s_fix_done)
        if slot_s == 1:
            tla.wait_flag(sync.s_fix_done1)
        if tla.const_expr(chunk64):
            # Eight 64-dim chunks over four half-buffer slots. The Q prefix
            # (dims 0..255) stays in the upper halves of l0a0/l0a1, dims
            # 256..383 stream through the lower half of l0a0, and dims
            # 384..511 stay in the lower half of l0a1.
            for c in tla.range_constexpr(8):
                if c == 4:
                    _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
                slot_l0 = c % 4
                if slot_l0 == 0:
                    tla.wait_flag(sync.ab_free0)
                if slot_l0 == 1:
                    tla.wait_flag(sync.ab_free1)
                if slot_l0 == 2:
                    tla.wait_flag(sync.ab_free2)
                if slot_l0 == 3:
                    tla.wait_flag(sync.ab_free3)
                l1q = l1_q_tensor(
                    _q_slot_ptr(bufs, q_slot_a if c < 4 else q_slot_b), dtype, m
                )
                q_chunk = _matrix_view(l1q, c0, c % 4, m, 64)
                q_base = bufs.l0a0
                if c < 4:
                    q_base = (
                        (bufs.l0a0 if c < 2 else bufs.l0a1)
                        + (m + 15) // 16 * 16 * D_CHUNK
                        + (c % 2) * (m * 64)
                    )
                elif c < 6:
                    q_base = bufs.l0a0 + (c - 4) * (m * 64)
                else:
                    q_base = bufs.l0a1 + (c - 6) * (m * 64)
                l0_q = tla.make_tensor(
                    q_base, tla.make_layout_with_tag((m, 64), dtype, tla.arch.zN)
                )
                # One 64-dim K tile: four nZ k-blocks. Deriving it from a
                # (64, KV_BLOCK) base keeps the parent pitch, so a partial
                # n_blk still copies with the nZ fractal stride of the slot.
                head = tla.make_tensor(
                    _k_slot_ptr(bufs, slot)
                    + (c // 2) * (D_CHUNK * KV_BLOCK)
                    + (c % 2) * (4 * KV_BLOCK * 16),
                    tla.make_layout_with_tag((64, KV_BLOCK), dtype, tla.arch.nZ),
                )
                k_chunk = _matrix_view(head, 0, 0, 64, n_blk)
                l0b_ptr = (bufs.l0b0 if slot_l0 < 2 else bufs.l0b1) + (
                    slot_l0 % 2
                ) * (64 * KV_BLOCK)
                l0_k = tla.make_tensor_like(l0b_ptr, k_chunk)
                if (not keep_q) or first_tile or (c >= 4):
                    tla.copy(l0_q, q_chunk)
                if c == 3 and first_tile and q_prefix_free is not None:
                    tla.set_flag(q_prefix_free)
                if c == 7 and keep_q and is_last_tile:
                    # The whole slot-b panel (dims 256..511) is read by chunks
                    # 4..7, so the L1 Q slot may only be refilled afterwards.
                    tla.set_flag(sync.q_l0a_free)
                _csa_copy_score_pieces(bufs, l0_k, k_chunk, slot, c, dtype, split_rows)
                if slot_l0 == 0:
                    tla.set_flag(sync.ab_ready0)
                if slot_l0 == 1:
                    tla.set_flag(sync.ab_ready1)
                if slot_l0 == 2:
                    tla.set_flag(sync.ab_ready2)
                if slot_l0 == 3:
                    tla.set_flag(sync.ab_ready3)
                if slot_l0 == 0:
                    tla.wait_flag(sync.ab_ready0)
                if slot_l0 == 1:
                    tla.wait_flag(sync.ab_ready1)
                if slot_l0 == 2:
                    tla.wait_flag(sync.ab_ready2)
                if slot_l0 == 3:
                    tla.wait_flag(sync.ab_ready3)
                # Signal the score accumulation through the hardware unit flag:
                # the L0C->UB fix then waits on it (unit_flag=3) instead of the
                # per-tile s_mm_ready software round trip.
                tla.mmad(
                    l0c_s, l0_q, l0_k, init_c=c == 0, unit_flag=3 if c == 7 else 2,
                )
                if slot_l0 == 0:
                    tla.set_flag(sync.ab_free0)
                if slot_l0 == 1:
                    tla.set_flag(sync.ab_free1)
                if slot_l0 == 2:
                    tla.set_flag(sync.ab_free2)
                if slot_l0 == 3:
                    tla.set_flag(sync.ab_free3)
        else:
            for c in (0, 1, 2, 3):
                if tla.const_expr(k_prefix_ready is not None and c == _DECODE_K_PREFIX // D_CHUNK):
                    _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
                if phase0 is not None and phased and (c == (2 if unit_sync else 3)):
                    _k_slot_ready_wait(sync, slot)
                if tla.const_expr(alias_query_slot is not None):
                    alias = _k_slot_ptr(bufs, alias_query_slot)
                    offset = (c if c < 3 else 2) * Q_ROWS * D_CHUNK
                    panel = bufs.l1_q if c == 2 else alias + offset
                    q_chunk = tla.make_tensor(panel, tla.make_layout_with_tag((m, D_CHUNK), dtype, tla.arch.zN))
                else:
                    half = c // 2
                    l1q = l1_q_tensor(_q_slot_ptr(bufs, q_slot_a if half == 0 else q_slot_b), dtype, m)
                    q_chunk = _matrix_view(l1q, c0, c % 2, m, D_CHUNK)
                k_base = _k_slot_ptr(bufs, slot)
                if c * D_CHUNK < cached_ori_columns and cached_ori:
                    k_base = bufs.l1_ori
                head = tla.make_tensor(
                    k_base + c * (D_CHUNK * KV_BLOCK),
                    tla.make_layout_with_tag((D_CHUNK, KV_BLOCK), dtype, tla.arch.nZ),
                )
                k_chunk = _matrix_view(head, 0, 0, D_CHUNK, n_blk)
                slot_l0 = c % 2
                l0a_ptr = bufs.l0a0 if slot_l0 == 0 else bufs.l0a1
                l0b_ptr = bufs.l0b0 if slot_l0 == 0 else bufs.l0b1
                if keep_q and c < 2:
                    # L0A operands occupy whole 16-row fractals, so a PV tile with
                    # m < 16 reaches into the next 16-row slot. Keep the retained Q
                    # prefix past that padded region or the PV copy overwrites it.
                    l0a_ptr = l0a_ptr + (m + 15) // 16 * 16 * D_CHUNK
                l0_q = tla.make_tensor_like(l0a_ptr, q_chunk)
                l0_k = tla.make_tensor_like(l0b_ptr, k_chunk)
                if slot_l0 == 0:
                    if c != 0 or not prefetched_k:
                        tla.wait_flag(sync.ab_free0)
                    if not keep_q or c >= 2 or first_tile:
                        tla.copy(l0_q, q_chunk)
                    if keep_q_suffix and c == 2 and is_last_tile:
                        tla.set_flag(sync.q_l0a_free)
                    if c != 0 or not prefetched_k:
                        _csa_copy_score_pieces(bufs, l0_k, k_chunk, slot, c, dtype, split_rows)
                    tla.set_flag(sync.ab_ready0)
                else:
                    tla.wait_flag(sync.ab_free1)
                    if keep_q_suffix:
                        if c == 1 and first_tile:
                            tla.copy(l0_q, q_chunk)
                            if tla.const_expr(alias_query_slot is not None):
                                tail = _k_slot_ptr(bufs, alias_query_slot) + 2 * Q_ROWS * D_CHUNK
                                q3 = tla.make_tensor(
                                    tail,
                                    tla.make_layout_with_tag((m, D_CHUNK), dtype, tla.arch.zN),
                                )
                                tla.copy(tla.make_tensor_like(bufs.l0a1, q3), q3)
                            else:
                                q_suffix = l1_q_tensor(_q_slot_ptr(bufs, q_slot_b), dtype, m)
                                last_q = _matrix_view(q_suffix, 0, 1, m, D_CHUNK)
                                tla.copy(tla.make_tensor_like(bufs.l0a1, last_q), last_q)
                    elif not keep_q or c >= 2 or first_tile:
                        tla.copy(l0_q, q_chunk)
                    if c == 1 and q_prefix_free is not None and first_tile:
                        tla.set_flag(q_prefix_free)
                    if c == 3 and keep_q and (not keep_q_suffix) and is_last_tile:
                        tla.set_flag(sync.q_l0a_free)
                    _csa_copy_score_pieces(bufs, l0_k, k_chunk, slot, c, dtype, split_rows)
                    tla.set_flag(sync.ab_ready1)
                if slot_l0 == 0:
                    tla.wait_flag(sync.ab_ready0)
                else:
                    tla.wait_flag(sync.ab_ready1)
                tla.mmad(
                    l0c_s, l0_q, l0_k, init_c=c == 0,
                    unit_flag=(3 if c == 3 else 2) if unit_sync else 0,
                )
                if slot_l0 == 0:
                    tla.set_flag(sync.ab_free0)
                else:
                    tla.set_flag(sync.ab_free1)
        if pv0 is not None:
            pv_active, pv_slot, pv_count, pv_kind, pv_ori_free, pv_wide = pv0
            if pv_active:
                cached = pv_kind == -1
                if pv_wide and pv_kind == 1 and (pv_count <= 64):
                    width = (pv_count + 15) // 16 * 16
                    _csa_prefetch_first_value(
                        sync, bufs, pv_slot, dtype, width, False, pv_ori_free, HEAD_DIM // 2,
                    )
                elif pv_count > 112:
                    _csa_prefetch_first_value(
                        sync, bufs, pv_slot, dtype, KV_BLOCK, cached, pv_ori_free, D_CHUNK,
                    )
                elif pv_count <= 16:
                    _csa_prefetch_first_value(sync, bufs, pv_slot, dtype, 16, cached, pv_ori_free, D_CHUNK)
                elif pv_count <= 32:
                    _csa_prefetch_first_value(sync, bufs, pv_slot, dtype, 32, cached, pv_ori_free, D_CHUNK)
                else:
                    width = (pv_count + 15) // 16 * 16
                    _csa_prefetch_first_value(sync, bufs, pv_slot, dtype, width, cached, pv_ori_free, D_CHUNK)
        if not unit_sync:
            if slot_s == 0:
                _signal_pipe(sync.s_mm_ready)
            if slot_s == 1:
                _signal_pipe(sync.s_mm_ready1)
        _wait_both_aiv(sync.s_free, tla.pipes.FIX)
        tla.copy(
            ub_s_dst,
            l0c_s,
            tla.params.CopyL0C2DstParams(
                unit_flag=3 if unit_sync else 0, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
            ),
        )
        if slot_s == 0:
            tla.set_flag(sync.s_fix_done)
        if slot_s == 1:
            tla.set_flag(sync.s_fix_done1)
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)
        if is_last_tile and (not keep_q):
            if two_q_slots:
                if q_slot_a == 0:
                    tla.set_flag(sync.q_l0a_free)
                elif vector_query:
                    _set_both_aiv(sync.q_vector_free, tla.pipes.MTE1)
                else:
                    tla.set_flag(sync.q_second_free)
            else:
                tla.set_flag(sync.q_l0a_free)


@tla.jit
def iterate_bmm2_seg(
    sync, bufs, seg, slot_k, m, dtype, slot_p=0, n_k=KV_BLOCK, compact=False, preload_v=False,
    cached_ori=False, ori_free=None, split_fix: tla.Constexpr[bool] = False, single_p_free=None,
    columns: tla.Constexpr[int] = D_CHUNK, first_v_loaded=False, wait_single_p=True,
    signal_single_p=True, single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK, split_rows=False,
    key_columns: tla.Constexpr[int] = HEAD_DIM, seg_slots: tla.Constexpr[bool] = False,
    k64_ab: tla.Constexpr[bool] = False,
):
    c0 = 0
    with tla.cube():
        l1p = l1_p_tensor(bufs.l1_p + (0 if single_p_l1 else slot_p) * bufs.p_stride, dtype, m)
        head = _k_slot_ptr(bufs, slot_k, key_columns)
        if seg * columns < cached_ori_columns and cached_ori:
            head = bufs.l1_ori
        v_seg_full = tla.make_tensor(
            head + seg * (KV_BLOCK * columns),
            tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN),
        )
        p_tile = _matrix_view(l1p, c0, c0, m, n_k)
        v_seg = _matrix_view(v_seg_full, c0, c0, n_k, columns)
        slot = seg % 2
        l0a_ptr = bufs.l0a0 if slot == 0 else bufs.l0a1
        l0b_ptr = bufs.l0b0 if slot == 0 else bufs.l0b1
        l0_p = tla.make_tensor_like(bufs.l0a0 if single_p_free is not None else l0a_ptr, p_tile)
        l0_v = tla.make_tensor_like(l0b_ptr, v_seg)
        if compact or n_k != KV_BLOCK:
            l0_v = tla.make_tensor(l0b_ptr, tla.make_layout_with_tag((n_k, columns), dtype, tla.arch.nZ))
        m_f = (m + 15) // 16 * 16
        if tla.const_expr(seg_slots):
            l0c_seg = tla.make_tensor(
                bufs.l0c_o + slot * (m_f * columns),
                tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
            )
            if slot == 0:
                tla.wait_flag(sync.o_fix_done0)
            else:
                tla.wait_flag(sync.o_fix_done1)
        else:
            l0c_seg = tla.make_tensor(
                bufs.l0c_o + seg * (m_f * columns),
                tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
            )
            if seg == 0:
                tla.wait_flag(sync.o_fix_done0)
            elif seg == HEAD_DIM // (2 * columns) and split_fix:
                tla.wait_flag(sync.o_fix_done1)
        if tla.const_expr(k64_ab):
            # The 64-dim QK loop leaves four half-buffer ab_free events.  PV
            # reuses whole L0A/L0B banks, so drain and release both halves of
            # the bank being overwritten (0/1 for l0a0/l0b0, 2/3 for l0a1/l0b1).
            if slot == 0:
                tla.wait_flag(sync.ab_free0)
                tla.wait_flag(sync.ab_free1)
            else:
                tla.wait_flag(sync.ab_free2)
                tla.wait_flag(sync.ab_free3)
            if seg < 2:
                if seg == 0:
                    if not first_v_loaded:
                        _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
                    if single_p_free is not None and wait_single_p:
                        tla.wait_flag(single_p_free)
                    tla.copy(l0_p, p_tile)
                    if tla.const_expr(single_p_l1):
                        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
                else:
                    if single_p_free is None:
                        tla.copy(l0_p, p_tile)
                    _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            else:
                _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            if slot == 0:
                tla.set_flag(sync.ab_ready0)
                tla.set_flag(sync.ab_ready1)
            else:
                tla.set_flag(sync.ab_ready2)
                tla.set_flag(sync.ab_ready3)
        elif seg < 2:
            if slot == 0:
                if not first_v_loaded:
                    tla.wait_flag(sync.ab_free0)
                if preload_v:
                    if not first_v_loaded:
                        _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                        if cached_ori and cached_ori_columns == columns:
                            tla.set_flag(ori_free)
                    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
                    if single_p_free is not None and wait_single_p:
                        tla.wait_flag(single_p_free)
                    tla.copy(l0_p, p_tile)
                    if tla.const_expr(single_p_l1):
                        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
                else:
                    tla.copy(l0_p, p_tile)
                    _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready0)
            else:
                tla.wait_flag(sync.ab_free1)
                if single_p_free is None:
                    tla.copy(l0_p, p_tile)
                _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready1)
        elif slot == 0:
            tla.wait_flag(sync.ab_free0)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready0)
        else:
            tla.wait_flag(sync.ab_free1)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready1)
        if tla.const_expr(seg > 0 and (seg + 1) * columns == cached_ori_columns):
            if cached_ori:
                tla.set_flag(ori_free)
        if tla.const_expr(k64_ab):
            if slot == 0:
                tla.wait_flag(sync.ab_ready0)
                tla.wait_flag(sync.ab_ready1)
            else:
                tla.wait_flag(sync.ab_ready2)
                tla.wait_flag(sync.ab_ready3)
        else:
            if slot == 0:
                tla.wait_flag(sync.ab_ready0)
            else:
                tla.wait_flag(sync.ab_ready1)
        tla.mmad(l0c_seg, l0_p, l0_v, init_c=True, unit_flag=3 if split_fix else 0)
        if tla.const_expr(k64_ab):
            if slot == 0:
                tla.set_flag(sync.ab_free0)
                tla.set_flag(sync.ab_free1)
            else:
                tla.set_flag(sync.ab_free2)
                tla.set_flag(sync.ab_free3)
        else:
            if slot == 0:
                tla.set_flag(sync.ab_free0)
            else:
                tla.set_flag(sync.ab_free1)
        if seg == HEAD_DIM // columns - 1 and single_p_free is not None and signal_single_p:
            tla.set_flag(single_p_free)


@tla.jit
def iterate_bmm2_fixpipe(sync, bufs, m, start_output=False):
    with tla.cube():
        ub_full = _matrix_tensor(
            bufs.ub_o if start_output else bufs.ub_otmp_full, m, HEAD_DIM, HEAD_DIM, 1,
            tla.arch.RowMajor,
        )
        l0c_full = tla.make_tensor(
            bufs.l0c_o, tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
        )
        _signal_pipe(sync.o_mm_ready0)
        _wait_both_aiv(sync.o_free, tla.pipes.FIX)
        tla.copy(
            ub_full, l0c_full,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.set_flag(sync.o_fix_done0)
        _set_both_aiv(sync.o_ready, tla.pipes.FIX)


@tla.jit
def iterate_bmm2_fixpipe_seg(sync, bufs, seg: tla.Constexpr[int], m, free0, free1, ready0, ready1):
    """Drain one PV segment of the wide-M path into its double-buffered UB panel."""
    with tla.cube():
        rows = m - m // 2
        if tla.const_expr(seg % 2 == 0):
            ub_seg = _matrix_tensor(bufs.ub_otmp_full, m, D_CHUNK, D_CHUNK, 1, tla.arch.RowMajor)
            l0c_seg = tla.make_tensor(
                bufs.l0c_o, tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
            )
            _signal_pipe(sync.o_mm_ready0)
            _wait_both_aiv(free0, tla.pipes.FIX)
            tla.copy(
                ub_seg, l0c_seg,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
            tla.set_flag(sync.o_fix_done0)
            _set_both_aiv(ready0, tla.pipes.FIX)
        else:
            ub_seg = _matrix_tensor(
                bufs.ub_otmp_full + rows * D_CHUNK, m, D_CHUNK, D_CHUNK, 1, tla.arch.RowMajor,
            )
            l0c_seg = tla.make_tensor(
                bufs.l0c_o + m * D_CHUNK,
                tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
            )
            _signal_pipe(sync.o_mm_ready1)
            _wait_both_aiv(free1, tla.pipes.FIX)
            tla.copy(
                ub_seg, l0c_seg,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
            tla.set_flag(sync.o_fix_done1)
            _set_both_aiv(ready1, tla.pipes.FIX)


@tla.jit
def _csa_fix_pv_half(sync, bufs, m, rows, part, fresh, free_flag, ready_flag):
    with tla.cube():
        width = HEAD_DIM // 2
        gm_layout = _matrix_layout(m, width, HEAD_DIM, 1, tla.arch.RowMajor)
        tmp_layout = _matrix_layout(m, width, width, 1, tla.arch.RowMajor)
        acc = tla.make_tensor(
            bufs.l0c_o + part * m * width,
            tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout),
        )
        done = sync.o_fix_done0 if part == 0 else sync.o_fix_done1
        _wait_both_aiv(free_flag, tla.pipes.FIX)
        if fresh:
            result = tla.make_tensor(bufs.ub_o + part * width, gm_layout)
            tla.copy(
                result, acc,
                tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
        else:
            result = tla.make_tensor(bufs.ub_otmp_full + part * rows * width, tmp_layout)
            tla.copy(
                result, acc,
                tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
        tla.set_flag(done)
        _set_both_aiv(ready_flag, tla.pipes.FIX)


@tla.jit
def release_k(sync, slot):
    with tla.cube():
        _k_slot_free(sync, slot)


@tla.jit
def split_g_mte2_pair(sync):
    with tla.cube():
        tla.cross_core_set_flag(sync.s2_mte2, tla.pipes.MTE2)
        tla.cross_core_wait_flag(sync.s2_mte2, tla.pipes.MTE2)


@tla.jit
def pair_rendezvous(sync):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
        tla.cross_core_set_flag(sync.s2_rendezvous, tla.pipes.FIX)
        tla.cross_core_wait_flag(sync.s2_rendezvous, tla.pipes.SCALAR)


VL = 64


@tla.jit
def init_output_gm(sync, bufs, gm, base_elem, total_elem, pop_ele, fill_dtype, use_lse_buf=0):
    src = bufs.ub_init_lse if use_lse_buf == 1 else bufs.ub_init
    ub = _vector_tensor(src, 512, 1)
    _signal_pipe(sync.init_mte3_v)
    with tla.vec.func(mode="simd"):
        zero = tla.full(0.0, dtype=fill_dtype)
        for c in tla.range(512 // VL):
            _vector_view(ub, c, VL).store(zero, params=tla.params.UnalignStoreParams())
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    _signal_pipe(sync.init_v_mte3)
    loop_cnt = total_elem // 512
    tail = total_elem - loop_cnt * 512
    for i in tla.range(loop_cnt):
        gm_blk = _vector_tensor(gm.ptr + base_elem + i * 512, 512, 1)
        tla.copy(gm_blk, ub)
    if tail > 0:
        gm_tail = _vector_tensor(gm.ptr + base_elem + loop_cnt * 512, tail, 1)
        tla.copy(gm_tail, _vector_view(ub, 0, tail))
    _signal_pipe(sync.init_mte3_v)


def _lse_total_len(total_output, total_lse, head_dim):
    d = int(getattr(head_dim, "value", head_dim))
    if d == 0:
        return total_lse
    return total_output // d


@tla.jit
def init_output_single_core(
    sync, bufs, attention_out, lse, total_output, total_lse, enable_lse, dtype_in,
    head_dim: tla.Constexpr[int] = 0,
):
    vec_core_num = tla.arch.block_num() * 2
    vec_idx = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    single = (total_output + vec_core_num - 1) // vec_core_num
    off = vec_idx * single
    if off < total_output:
        actual = total_output - off
        if actual > single:
            actual = single
        init_output_gm(sync, bufs, attention_out, off, actual, INIT_POP_ELE, dtype_in, 0)
    if enable_lse == 1:
        lse_len = _lse_total_len(total_output, total_lse, head_dim)
        single_l = (lse_len + vec_core_num - 1) // vec_core_num
        off_l = vec_idx * single_l
        if off_l < lse_len:
            actual_l = lse_len - off_l
            if actual_l > single_l:
                actual_l = single_l
            init_output_gm(sync, bufs, lse, off_l, actual_l, INIT_POP_ELE, tla.Float32, 1)


@tla.jit
def clean_output(
    sync, bufs, attention_out, lse, need_init, total_output, total_lse, enable_lse, dtype_in,
    head_dim: tla.Constexpr[int] = 0,
):
    with tla.vector():
        if need_init == 1:
            init_output_single_core(
                sync, bufs, attention_out, lse, total_output, total_lse, enable_lse, dtype_in,
                head_dim=head_dim,
            )


@tla.jit
def _ub_s(bufs, rows, slot=0):
    return _matrix_tensor(bufs.ub_s + slot * (_bc_rows8(rows) * KV_BLOCK), rows, KV_BLOCK, KV_BLOCK, 1)


@tla.jit
def _ub_p(bufs, rows):
    ub_rm = _matrix_tensor(bufs.ub_p, rows, KV_BLOCK, KV_BLOCK, 1)
    return tla.make_tensor_like(bufs.ub_p, ub_rm, tla.arch.zN)


@tla.jit
def _dm(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_dm + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _sum(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_sum + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _max(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_max + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _stats(ptr, rows):
    return _vector_tensor(ptr, rows, 1)


@tla.jit
def vec_init_from_sinks(
    sync, bufs, sinks, task, m, rows, dtype_in, sink_off=0, has_sinks=1, sink_cap=0, slot_sum=0,
    slot_max=0, clear_o: tla.Constexpr[int] = 1,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        sink_len = sink_cap if sink_cap > 0 else rows
        ub_sink = _stats(bufs.ub_sink, sink_len)
        gm_sink_all = _vector_tensor(sinks.ptr, sink_len, 1)
        if has_sinks == 1:
            sync.m_sink.lock(pipe=tla.pipes.MTE2)
            if sink_cap == 0:
                s_off = sink_off + sub * rows
                if sub * rows >= m:
                    s_off = sink_off
                gm_sink = _vector_tensor(sinks.ptr + s_off, rows, 1)
                tla.copy(ub_sink, gm_sink)
            else:
                tla.copy(ub_sink, gm_sink_all)
            sync.m_sink.unlock(pipe=tla.pipes.MTE2)
        sync.m_sink.lock(pipe=tla.pipes.VECTOR)
        ub_max = _max(bufs, rows, slot_max)
        ub_sum = _sum(bufs, rows, slot_sum)
        with tla.vec.func(mode="simd"):
            # The elides underscore-prefixed assignments, so keep the original
            # name and silence the unused-local check instead of renaming it.
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)  # noqa: F841
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            zero = tla.full(0.0, dtype=tla.Float32)
            one = tla.full(1.0, dtype=tla.Float32)
            minreg = tla.full(MIN_F, dtype=tla.Float32)
            for r in tla.range(rows):
                ub_max_r = _vector_view(ub_max, r, 1)
                ub_sum_r = _vector_view(ub_sum, r, 1)
                if has_sinks == 1:
                    sink_row = sink_off + sub * rows + r if sink_cap > 0 else r
                    ub_sink_r = _vector_view(ub_sink, sink_row, 1)
                    ub_max_r.store(
                        ub_sink_r.load(params=brc),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_sum_r.store(
                        one,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                else:
                    ub_max_r.store(
                        minreg,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_sum_r.store(
                        zero,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_sink.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def process_vec1(
    sync, bufs, scale, tail_n, m, rows, dtype_in, slot_s=0, slot_p=0,
    preload: tla.Constexpr[int] = 0, slot_sum_rd=0, slot_max_rd=0,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        ub_s = _ub_s(bufs, rows, slot_s)
        ub_p = _ub_p(bufs, rows)
        ub_max = _max(bufs, rows, slot_s)
        ub_max_rd = _max(bufs, rows, slot_max_rd)
        ub_sum = _sum(bufs, rows, slot_s)
        ub_sum_rd = _sum(bufs, rows, slot_sum_rd)
        ub_dm = _dm(bufs, rows, slot_s)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        n0 = tail_n
        if n0 > VL:
            n0 = tla.as_numeric(VL)
        n1 = tail_n - VL
        if n1 > VL:
            n1 = tla.as_numeric(VL)
        if n1 < 0:
            n1 = tla.as_numeric(0)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            preg_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype_in)
            preg0, _ = tla.update_mask(n0, dtype=tla.Float32)
            preg1, _ = tla.update_mask(n1, dtype=tla.Float32)
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            minreg = tla.full(MIN_F, dtype=tla.Float32)
            cast_zero = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            cast_one = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ONE, sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            if tail_n == KV_BLOCK:
                for r in tla.range(rows):
                    s0 = _matrix_view(ub_s, r, 0, 1, VL)
                    s1 = _matrix_view(ub_s, r, 1, 1, VL)
                    v0 = tla.mul(s0.load(), scale, mask=preg)
                    v1 = tla.mul(s1.load(), scale, mask=preg)
                    v0 = tla.where(preg0, v0, minreg)
                    v1 = tla.where(preg1, v1, minreg)
                    s0.store(v0, mask=preg)
                    s1.store(v1, mask=preg)
                    tmax = tla.max(v0, v1, mask=preg).reduce(tla.ReductionOp.MAX, mask=preg)
                    ub_max_r = _vector_view(ub_max, r, 1)
                    ub_dm_r = _vector_view(ub_dm, r, 1)
                    old_max = _vector_view(ub_max_rd, r, 1).load(params=brc)
                    new_max = tla.max(old_max, tmax, mask=preg)
                    ub_max_r.store(
                        new_max,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_dm_r.store(
                        tla.exp(tla.sub(old_max, new_max, mask=preg), mask=preg),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                preg_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
                v = tla.arange(base=0, order="increase", dtype=tla.Int16)
                hi_sel = tla.shift_right(v, 6, mask=preg_i)
                perm_u = tla.sub(
                    tla.mul(v, 2, mask=preg_i), tla.mul(hi_sel, 127, mask=preg_i), mask=preg_i,
                ).bitcast(tla.UInt16)
                block_store = tla.params.BlockStoreParams(block_stride=ub_p.stride[1][1] // ub_p.shape[1][0])
                for r2 in tla.range(rows):
                    ub_max_b = _vector_view(ub_max, r2, 1)
                    ub_sum_b = _vector_view(ub_sum, r2, 1)
                    ub_dm_b = _vector_view(ub_dm, r2, 1)
                    mx = ub_max_b.load(params=brc)
                    dm = ub_dm_b.load(params=brc)
                    ps0 = _matrix_view(ub_s, r2, 0, 1, VL)
                    e0 = tla.exp(tla.sub(ps0.load(), mx, mask=preg), mask=preg)
                    rec0 = e0.reduce(tla.ReductionOp.ADD, mask=preg)
                    ps1 = _matrix_view(ub_s, r2, 1, 1, VL)
                    e1 = tla.exp(tla.sub(ps1.load(), mx, mask=preg), mask=preg)
                    rec1 = e1.reduce(tla.ReductionOp.ADD, mask=preg)
                    tsum = tla.add(rec0, rec1, mask=preg)
                    d0 = e0.to(dtype_in, cast_zero, mask=preg)
                    d1 = e1.to(dtype_in, cast_one, mask=preg)
                    merged = tla.bitwise_or(d0, d1, mask=preg_b16)
                    tight = tla.gather(merged, perm_u)
                    _matrix_view(ub_p, r2, 0, 1, KV_BLOCK).store(tight, params=block_store)
                    old_sum = _vector_view(ub_sum_rd, r2, 1).load(params=brc)
                    new_sum = tla.add(tla.mul(old_sum, dm, mask=preg), tsum, mask=preg)
                    ub_sum_b.store(
                        new_sum,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            elif tail_n <= VL:
                for r in tla.range(rows):
                    s0 = _matrix_view(ub_s, r, 0, 1, VL)
                    v0 = tla.mul(s0.load(), scale, mask=preg)
                    v0 = tla.where(preg0, v0, minreg)
                    s0.store(v0, mask=preg)
                    tmax = v0.reduce(tla.ReductionOp.MAX, mask=preg)
                    ub_max_r = _vector_view(ub_max, r, 1)
                    ub_dm_r = _vector_view(ub_dm, r, 1)
                    old_max = _vector_view(ub_max_rd, r, 1).load(params=brc)
                    new_max = tla.max(old_max, tmax, mask=preg)
                    ub_max_r.store(
                        new_max,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_dm_r.store(
                        tla.exp(tla.sub(old_max, new_max, mask=preg), mask=preg),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                preg_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
                v = tla.arange(base=0, order="increase", dtype=tla.Int16)
                hi_sel = tla.shift_right(v, 6, mask=preg_i)
                perm_u = tla.sub(
                    tla.mul(v, 2, mask=preg_i), tla.mul(hi_sel, 127, mask=preg_i), mask=preg_i,
                ).bitcast(tla.UInt16)
                block_store = tla.params.BlockStoreParams(block_stride=ub_p.stride[1][1] // ub_p.shape[1][0])
                for r2 in tla.range(rows):
                    ub_max_b = _vector_view(ub_max, r2, 1)
                    ub_sum_b = _vector_view(ub_sum, r2, 1)
                    ub_dm_b = _vector_view(ub_dm, r2, 1)
                    mx = ub_max_b.load(params=brc)
                    dm = ub_dm_b.load(params=brc)
                    ps0 = _matrix_view(ub_s, r2, 0, 1, VL)
                    e0 = tla.exp(tla.sub(ps0.load(), mx, mask=preg), mask=preg)
                    rec0 = e0.reduce(tla.ReductionOp.ADD, mask=preg)
                    d0 = e0.to(dtype_in, cast_zero, mask=preg)
                    tight = tla.gather(d0, perm_u)
                    _matrix_view(ub_p, r2, 0, 1, KV_BLOCK).store(tight, params=block_store)
                    old_sum = _vector_view(ub_sum_rd, r2, 1).load(params=brc)
                    new_sum = tla.add(tla.mul(old_sum, dm, mask=preg), rec0, mask=preg)
                    ub_sum_b.store(
                        new_sum,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            else:
                for r in tla.range(rows):
                    s0 = _matrix_view(ub_s, r, 0, 1, VL)
                    s1 = _matrix_view(ub_s, r, 1, 1, VL)
                    v0 = tla.mul(s0.load(), scale, mask=preg)
                    v1 = tla.mul(s1.load(), scale, mask=preg)
                    v1 = tla.where(preg1, v1, minreg)
                    s0.store(v0, mask=preg)
                    s1.store(v1, mask=preg)
                    tmax = tla.max(v0, v1, mask=preg).reduce(tla.ReductionOp.MAX, mask=preg)
                    ub_max_r = _vector_view(ub_max, r, 1)
                    ub_dm_r = _vector_view(ub_dm, r, 1)
                    old_max = _vector_view(ub_max_rd, r, 1).load(params=brc)
                    new_max = tla.max(old_max, tmax, mask=preg)
                    ub_max_r.store(
                        new_max,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_dm_r.store(
                        tla.exp(tla.sub(old_max, new_max, mask=preg), mask=preg),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                preg_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
                v = tla.arange(base=0, order="increase", dtype=tla.Int16)
                hi_sel = tla.shift_right(v, 6, mask=preg_i)
                perm_u = tla.sub(
                    tla.mul(v, 2, mask=preg_i), tla.mul(hi_sel, 127, mask=preg_i), mask=preg_i,
                ).bitcast(tla.UInt16)
                block_store = tla.params.BlockStoreParams(block_stride=ub_p.stride[1][1] // ub_p.shape[1][0])
                for r2 in tla.range(rows):
                    ub_max_b = _vector_view(ub_max, r2, 1)
                    ub_sum_b = _vector_view(ub_sum, r2, 1)
                    ub_dm_b = _vector_view(ub_dm, r2, 1)
                    mx = ub_max_b.load(params=brc)
                    dm = ub_dm_b.load(params=brc)
                    ps0 = _matrix_view(ub_s, r2, 0, 1, VL)
                    e0 = tla.exp(tla.sub(ps0.load(), mx, mask=preg), mask=preg)
                    rec0 = e0.reduce(tla.ReductionOp.ADD, mask=preg)
                    ps1 = _matrix_view(ub_s, r2, 1, 1, VL)
                    e1 = tla.exp(tla.sub(ps1.load(), mx, mask=preg), mask=preg)
                    rec1 = e1.reduce(tla.ReductionOp.ADD, mask=preg)
                    tsum = tla.add(rec0, rec1, mask=preg)
                    d0 = e0.to(dtype_in, cast_zero, mask=preg)
                    d1 = e1.to(dtype_in, cast_one, mask=preg)
                    merged = tla.bitwise_or(d0, d1, mask=preg_b16)
                    tight = tla.gather(merged, perm_u)
                    _matrix_view(ub_p, r2, 0, 1, KV_BLOCK).store(tight, params=block_store)
                    old_sum = _vector_view(ub_sum_rd, r2, 1).load(params=brc)
                    new_sum = tla.add(tla.mul(old_sum, dm, mask=preg), tsum, mask=preg)
                    ub_sum_b.store(
                        new_sum,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        l1p = tla.make_tensor(
            bufs.l1_p + slot_p * bufs.p_stride,
            tla.make_layout_with_tag((m, KV_BLOCK), dtype_in, tla.arch.zN),
        )
        l1p_rows = _matrix_view(l1p, sub, 0, rows, KV_BLOCK)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _signal_pipe(sync.p_data_ready)
        tla.copy(l1p_rows, ub_p)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


_FOLD_CMP_SOURCE = r"""
#include "kernel_operator.h"

using namespace AscendC::MicroAPI;
using AscendC::CMPMODE;
using AscendC::SpecialPurposeReg;
static constexpr CastTrait fold_float_cast = {RegLayout::UNKNOWN, SatMode::UNKNOWN,
    MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

__simd_vf__ void FindRuns(__ubuf__ int32_t* out, __ubuf__ int32_t* source,
                          uint32_t count) {
    auto full = CreateMask<int32_t, MaskPattern::ALL>();
    auto* previous = source - 1;
    UnalignRegForLoad prev_reg;
    UnalignRegForStore out_reg;
    LoadUnAlignPre(prev_reg, previous);
    uint32_t remaining = count;
    uint32_t first = 1;
    auto head = UpdateMask<int32_t>(first);
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t col = 0; col < count; col += 64) {
        RegTensor<int32_t> ids, prev, positions, packed;
        LoadAlign(ids, source + col);
        LoadUnAlign(prev, prev_reg, previous, 64);
        auto active = UpdateMask<int32_t>(remaining);
        MaskReg changed;
        Compare<int32_t, CMPMODE::NE>(changed, ids, prev, active);
        if (col == 0) {
            MaskOr(changed, changed, head, full);
        }
        Arange(positions, (int32_t)col);
        GatherMask<int32_t, GatherMaskMode::STORE_REG>(packed, positions, changed);
        StoreUnAlign(out, packed, out_reg);
    }
    StoreUnAlignPost(out, out_reg);
}

__simd_vf__ void EmitRuns(__ubuf__ int32_t* ids_out, __ubuf__ float* log_out,
                          __ubuf__ int32_t* positions, __ubuf__ int32_t* source,
                          uint32_t groups) {
    auto* next = positions + 1;
    UnalignRegForLoad next_reg;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LocalMemBar<MemType::SCALAR_STORE, MemType::VEC_LOAD>();
    LoadUnAlignPre(next_reg, next);
    uint32_t remaining = groups;
    for (uint16_t col = 0; col < groups; col += 64) {
        RegTensor<int32_t> starts, ends, n, ids;
        RegTensor<float> weights, logs;
        auto active = UpdateMask<int32_t>(remaining);
        LoadAlign(starts, positions + col);
        LoadUnAlign(ends, next_reg, next, 64);
        Gather(ids, source, (RegTensor<uint32_t>&)starts, active);
        Sub(n, ends, starts, active);
        Cast<float, int32_t, fold_float_cast>(weights, n, active);
        Ln(logs, weights, active);
        StoreAlign(ids_out + col, ids, active);
        StoreAlign(log_out + col, logs, active);
    }
}

extern "C" {
[aicore] __attribute__((always_inline)) void fold_one_cmp_row(
    uint64_t ids_in, uint64_t pos, uint64_t ids_out, uint64_t logs,
    uint64_t length, int32_t length_in) {
    auto* source = reinterpret_cast<__ubuf__ int32_t *>(ids_in);
    auto* positions = reinterpret_cast<__ubuf__ int32_t *>(pos);
    auto* count_out = reinterpret_cast<__ubuf__ int32_t *>(length);
    if (length_in == 0) {
        count_out[0] = 0;
        return;
    }
    FindRuns(positions, source, length_in);
    const uint32_t groups = AscendC::GetSpr<SpecialPurposeReg::AR>() / sizeof(int32_t);
    const int32_t count = static_cast<int32_t>(groups);
    count_out[0] = count == length_in ? -count : count;
    positions[groups] = length_in;
    EmitRuns(reinterpret_cast<__ubuf__ int32_t *>(ids_out),
             reinterpret_cast<__ubuf__ float *>(logs), positions, source, groups);
}
}
"""


@tla.extern(source=_FOLD_CMP_SOURCE, name="fold_one_cmp_row")
def _fold_one_cmp_row(
    source: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    log_counts: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    count: tla.Pointer[tla.Int32, tla.AddressSpace.ub], length: tla.Int32,
) -> None: ...


@tla.jit
def _fold_indices_batch(
    source, topk_in, ids, log_counts, topk_out, input_ids, input_lens, positions, output_ids,
    output_log, output_lens, width, start, count, limit, released, input_scalar, input_vector,
    output_scalar, output_vector,
):
    row_shape = _vector_layout(count, 1)
    tile_shape = _vector_layout(count * width, 1)
    tla.wait_flag(released)
    tla.copy(
        tla.make_tensor(input_ids, tile_shape),
        tla.make_tensor(source.ptr + start * width, tile_shape),
    )
    tla.copy(
        tla.make_tensor(input_lens, row_shape), tla.make_tensor(topk_in.ptr + start, row_shape),
    )
    tla.set_flag(input_scalar)
    tla.set_flag(input_vector)
    tla.wait_flag(input_scalar)
    tla.wait_flag(input_vector)
    counts = tla.make_tensor(input_lens, row_shape)
    for r in tla.range(count):
        length = counts[r]
        length = limit if length > limit else length
        length = length if length > 0 else 0
        _fold_one_cmp_row(
            input_ids + r * width, positions + r * (width + 64), output_ids + r * width,
            output_log + r * width, output_lens + r, length,
        )
    tla.set_flag(output_scalar)
    tla.set_flag(output_vector)
    tla.wait_flag(output_scalar)
    tla.wait_flag(output_vector)
    tla.copy(
        tla.make_tensor(ids.ptr + start * width, tile_shape),
        tla.make_tensor(output_ids, tile_shape),
    )
    tla.copy(
        tla.make_tensor(log_counts.ptr + start * width, tile_shape),
        tla.make_tensor(output_log, tile_shape),
    )
    tla.copy(
        tla.make_tensor(topk_out.ptr + start, row_shape), tla.make_tensor(output_lens, row_shape),
    )
    tla.set_flag(released)


@tla.jit
def _fold_cmp_indices(
    source: tla.Tensor, topk_in: tla.Tensor, cu_cmp: tla.Tensor, ids: tla.Tensor,
    log_counts: tla.Tensor, topk_out: tla.Tensor, rows: tla.Constexpr[int],
    width: tla.Constexpr[int], chunk_rows: tla.Constexpr[int], ub_arena,
) -> None:
    size = chunk_rows * width
    record0 = _take_ub(ub_arena, size + 16, tla.Int32, 256) + 8
    record1 = _take_ub(ub_arena, size + 16, tla.Int32, 256) + 8
    lens0 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    lens1 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    positions = _take_ub(ub_arena, chunk_rows * (width + 64), tla.Int32, 256)
    indices0 = _take_ub(ub_arena, size, tla.Int32, 256)
    indices1 = _take_ub(ub_arena, size, tla.Int32, 256)
    weights0 = _take_ub(ub_arena, size, tla.Float32, 256)
    weights1 = _take_ub(ub_arena, size, tla.Float32, 256)
    output0 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    output1 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    released0 = tla.flag("cmp_fold_empty0", tla.pipes.MTE3, tla.pipes.SCALAR, id=0)
    released1 = tla.flag("cmp_fold_empty1", tla.pipes.MTE3, tla.pipes.SCALAR, id=1)
    input_ready = tla.flag("cmp_fold_record_ready", tla.pipes.MTE2, tla.pipes.SCALAR, id=0)
    source_ready = tla.flag("cmp_fold_source_ready", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
    lengths_ready = tla.flag("cmp_fold_lengths_ready", tla.pipes.SCALAR, tla.pipes.MTE3, id=0)
    rows_ready = tla.flag("cmp_fold_rows_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
    with tla.vector():
        limit = cu_cmp[1] - cu_cmp[0]
        limit = limit if limit < width else width
        tla.set_flag(released0)
        tla.set_flag(released1)
        steps = (rows + chunk_rows - 1) // chunk_rows
        core, grid = _vector_work_grid(True)
        per_core = (steps + grid - 1) // grid
        begin = core * per_core
        finish = begin + per_core
        finish = steps if finish > steps else finish
        for chunk in tla.range(begin, finish):
            start = chunk * chunk_rows
            count = rows - start
            count = chunk_rows if count > chunk_rows else count
            if chunk % 2 == 0:
                _fold_indices_batch(
                    source, topk_in, ids, log_counts, topk_out, record0, lens0, positions, indices0,
                    weights0, output0, width, start, count, limit, released0, input_ready,
                    source_ready, lengths_ready, rows_ready,
                )
            else:
                _fold_indices_batch(
                    source, topk_in, ids, log_counts, topk_out, record1, lens1, positions, indices1,
                    weights1, output1, width, start, count, limit, released1, input_ready,
                    source_ready, lengths_ready, rows_ready,
                )
        tla.wait_flag(released0)
        tla.wait_flag(released1)


_CSA_PAIR_PLAN_SOURCE = (
    _FOLD_CMP_SOURCE
    + r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;
using AscendC::CMPMODE;
using AscendC::SpecialPurposeReg;

__simd_vf__ void ClearPairMap(__ubuf__ int32_t* map, int32_t span) {
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> zero;
    Duplicate(zero, 0);
    for (uint16_t k = 0; k < span; k += 64) {
        StoreAlign(map + k, zero, all);
    }
}

__simd_vf__ void FindSortedRuns(__ubuf__ int32_t* out, __ubuf__ float* unordered,
                                __ubuf__ int32_t* source, uint32_t len) {
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t first = 1;
    uint32_t zero_lanes = 0;
    auto head = UpdateMask<int32_t>(first);
    auto bad = UpdateMask<int32_t>(zero_lanes);
    auto* previous = source - 1;
    UnalignRegForLoad prior;
    UnalignRegForStore emitted;
    LoadUnAlignPre(prior, previous);
    uint32_t remaining = len;
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t k = 0; k < len; k += 64) {
        RegTensor<int32_t> ids, prev, positions, packed;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(ids, source + k);
        LoadUnAlign(prev, prior, previous, 64);
        MaskReg changed, backwards;
        Compare<int32_t, CMPMODE::NE>(changed, ids, prev, live);
        Compare<int32_t, CMPMODE::LT>(backwards, ids, prev, live);
        if (k == 0) {
            auto tail = all;
            MaskNot(tail, head, all);
            MaskOr(changed, changed, head, all);
            MaskAnd(backwards, backwards, tail, all);
        }
        MaskOr(bad, bad, backwards, all);
        Arange(positions, static_cast<int32_t>(k));
        GatherMask<int32_t, GatherMaskMode::STORE_REG>(packed, positions, changed);
        StoreUnAlign(out, packed, emitted);
    }
    StoreUnAlignPost(out, emitted);
    RegTensor<float> flags, any;
    Duplicate(flags, 1.0f, bad);
    ReduceMax(any, flags, all);
    StoreAlign(unordered, any, head);
    LocalMemBar<MemType::VEC_STORE, MemType::SCALAR_LOAD>();
}

template <bool First>
__simd_vf__ void EmitPartnerRuns(__ubuf__ int32_t* ids_out, __ubuf__ float* log_out,
                                 __ubuf__ int32_t* positions, __ubuf__ int32_t* source,
                                 __ubuf__ int32_t* map, __ubuf__ int32_t* shared,
                                 int32_t stamp, uint32_t groups) {
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LocalMemBar<MemType::SCALAR_STORE, MemType::VEC_LOAD>();
    auto* next = positions + 1;
    UnalignRegForLoad next_reg;
    LoadUnAlignPre(next_reg, next);
    RegTensor<int32_t> current;
    Duplicate(current, stamp);
    UnalignRegForStore emitted;
    if constexpr (!First) ClearSpr<SpecialPurposeReg::AR>();
    uint32_t remaining = groups;
    for (uint16_t k = 0; k < groups; k += 64) {
        RegTensor<int32_t> starts, ends, n, ids, ordinal;
        RegTensor<float> weights, logs;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(starts, positions + k);
        LoadUnAlign(ends, next_reg, next, 64);
        Gather(ids, source, (RegTensor<uint32_t>&)starts, live);
        Sub(n, ends, starts, live);
        Cast<float, int32_t, fold_float_cast>(weights, n, live);
        Ln(logs, weights, live);
        StoreAlign(ids_out + k, ids, live);
        StoreAlign(log_out + k, logs, live);
        if constexpr (First) {
            Arange(ordinal, static_cast<int32_t>(stamp + k));
            Scatter(map, ordinal, (RegTensor<uint32_t>&)ids, live);
        } else {
            RegTensor<int32_t> found, chosen;
            MaskReg common;
            Gather(found, map, (RegTensor<uint32_t>&)ids, live);
            Compare<int32_t, CMPMODE::GE>(common, found, current, live);
            Arange(ordinal, static_cast<int32_t>(k));
            GatherMask<int32_t, GatherMaskMode::STORE_REG>(chosen, ordinal, common);
            StoreUnAlign(shared, chosen, emitted);
        }
    }
    if constexpr (!First) StoreUnAlignPost(shared, emitted);
}

template <bool First>
[aicore] __attribute__((always_inline)) bool FoldPartner(
    uint64_t raw, uint64_t positions, uint64_t out, uint64_t logs, uint64_t lengths,
    uint64_t map, uint64_t shared, int32_t stamp, int32_t len, int32_t width, int32_t keys,
    int32_t minimum_shared = 128) {
    auto* src = reinterpret_cast<__ubuf__ int32_t*>(raw);
    if (src[0] < 0 || src[len - 1] >= keys) {
        fold_one_cmp_row(raw, positions, out, logs, lengths, len);
        return false;
    }
    auto* starts = reinterpret_cast<__ubuf__ int32_t*>(positions);
    auto* unordered = reinterpret_cast<__ubuf__ float*>(starts + width + 8);
    FindSortedRuns(starts, unordered, src, len);
    const int32_t groups = AscendC::GetSpr<SpecialPurposeReg::AR>() / sizeof(int32_t);
    auto* count = reinterpret_cast<__ubuf__ int32_t*>(lengths);
    count[0] = groups == len ? -groups : groups;
    starts[groups] = len;
    auto* ids_out = reinterpret_cast<__ubuf__ int32_t*>(out);
    auto* log_out = reinterpret_cast<__ubuf__ float*>(logs);
    if (groups < 128 || unordered[0] != 0) {
        EmitRuns(ids_out, log_out, starts, src, groups);
        return false;
    }
    EmitPartnerRuns<First>(ids_out, log_out, starts, src,
                           reinterpret_cast<__ubuf__ int32_t*>(map),
                           reinterpret_cast<__ubuf__ int32_t*>(shared), stamp, groups);
    if constexpr (First) return true;
    return AscendC::GetSpr<SpecialPurposeReg::AR>() >= minimum_shared * sizeof(int32_t);
}

template <int SharedRows = 128>
__simd_vf__ void PutSharedRows(__ubuf__ int32_t* chosen, __ubuf__ int32_t* map,
                               __ubuf__ int32_t* b_ids, __ubuf__ float* a_weights,
                               __ubuf__ float* b_weights, __ubuf__ int32_t* a_out,
                               __ubuf__ int32_t* b_out, __ubuf__ float* a_log,
                               __ubuf__ float* b_log, int32_t stamp) {
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t remaining = SharedRows;
    RegTensor<int32_t> used;
    Duplicate(used, -stamp);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t k = 0; k < SharedRows; k += 64) {
        RegTensor<int32_t> keys, a_pos, b_pos;
        RegTensor<float> aw, bw;
        auto live = all;
        if constexpr (SharedRows % 64 != 0) {
            live = UpdateMask<int32_t>(remaining);
        }
        LoadAlign(b_pos, chosen + k);
        Gather(keys, b_ids, (RegTensor<uint32_t>&)b_pos, live);
        Gather(a_pos, map, (RegTensor<uint32_t>&)keys, live);
        Adds(a_pos, a_pos, -stamp, live);
        Gather(aw, a_weights, (RegTensor<uint32_t>&)a_pos, live);
        Gather(bw, b_weights, (RegTensor<uint32_t>&)b_pos, live);
        StoreAlign(a_out + k, keys, live);
        StoreAlign(b_out + k, keys, live);
        StoreAlign(a_log + k, aw, live);
        StoreAlign(b_log + k, bw, live);
        Scatter(map, used, (RegTensor<uint32_t>&)keys, live);
    }
}

template <int SharedRows = 128, bool CreateGap = false>
__simd_vf__ void PutUniqueRows(__ubuf__ int32_t* ids_out, __ubuf__ float* logs_out,
                               __ubuf__ int32_t* ids, __ubuf__ float* values,
                               __ubuf__ int32_t* map, __ubuf__ int32_t* positions,
                               int32_t len, int32_t stamp) {
    RegTensor<int32_t> used;
    Duplicate(used, -stamp);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t remaining = len;
    UnalignRegForStore emitted;
    auto* dest = positions;
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t k = 0; k < len; k += 64) {
        RegTensor<int32_t> key, ordinal, index, packed;
        MaskReg keep;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(key, ids + k);
        Gather(ordinal, map, (RegTensor<uint32_t>&)key, live);
        Compare<int32_t, CMPMODE::NE>(keep, ordinal, used, live);
        Arange(index, static_cast<int32_t>(k));
        GatherMask<int32_t, GatherMaskMode::STORE_REG>(packed, index, keep);
        StoreUnAlign(dest, packed, emitted);
    }
    StoreUnAlignPost(dest, emitted);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    const uint32_t unique = len - SharedRows;
    remaining = unique;
    for (uint16_t k = 0; k < unique; k += 64) {
        RegTensor<uint32_t> from;
        RegTensor<int32_t> keys;
        RegTensor<float> logs;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(from, reinterpret_cast<__ubuf__ uint32_t*>(positions + k));
        Gather(keys, ids, from, live);
        Gather(logs, values, from, live);
        uint16_t offset = k;
        if constexpr (CreateGap) {
            if (k >= len - 128) offset += SharedRows;
        }
        StoreAlign(ids_out + offset, keys, live);
        StoreAlign(logs_out + offset, logs, live);
    }
}

[aicore] __attribute__((always_inline)) void PlanFoldedPair(
    uint64_t rows, uint64_t logs, uint64_t lens, uint64_t matching,
    uint64_t ids_temp, uint64_t weights_temp, int32_t width, uint64_t maps, int32_t stamp,
    int32_t gap, int32_t mark_gap, uint64_t position_storage) {
    auto* p = reinterpret_cast<__ubuf__ int32_t*>(lens);
    const int32_t a = p[0] < 0 ? -p[0] : p[0];
    const int32_t b = p[mark_gap] < 0 ? -p[mark_gap] : p[mark_gap];
    auto* ia = reinterpret_cast<__ubuf__ int32_t*>(rows);
    auto* ib = ia + width;
    auto* wa = reinterpret_cast<__ubuf__ float*>(logs);
    auto* wb = wa + width;
    auto* shared = reinterpret_cast<__ubuf__ int32_t*>(matching);
    auto* map = reinterpret_cast<__ubuf__ int32_t*>(maps);
    auto* out_a = reinterpret_cast<__ubuf__ int32_t*>(ids_temp);
    auto* out_b = out_a + gap;
    auto* log_a = reinterpret_cast<__ubuf__ float*>(weights_temp);
    auto* log_b = log_a + gap;
    const int32_t first_tail = (a - 128 + 127) / 128 * 128;
    PutSharedRows(shared, map, ib, wa, wb, out_a + first_tail, out_b, log_a + first_tail, log_b, stamp);
    auto* positions = reinterpret_cast<__ubuf__ int32_t*>(position_storage);
    if (a > 128) PutUniqueRows(out_a, log_a, ia, wa, map, positions, a, stamp);
    if (b > 128) PutUniqueRows(out_b + 128, log_b + 128, ib, wb, map, positions, b, stamp);
    p[0] += p[0] < 0 ? -(width + 1) : width + 1;
    p[mark_gap] += p[mark_gap] < 0 ? -(width + 1) : width + 1;
}

[aicore] __attribute__((always_inline)) void PlanPartialSharedPair(
    uint64_t rows, uint64_t logs, uint64_t lens, uint64_t matching,
    uint64_t ids_out, uint64_t weights_out, uint64_t maps, int32_t stamp,
    uint64_t scratch) {
    constexpr int32_t width = 512;
    constexpr int32_t shared = 112;
    auto* mark = reinterpret_cast<__ubuf__ int32_t*>(lens);
    auto* ids_a = reinterpret_cast<__ubuf__ int32_t*>(rows);
    auto* ids_b = ids_a + width;
    auto* log_a = reinterpret_cast<__ubuf__ float*>(logs);
    auto* log_b = log_a + width;
    auto* dst_a = reinterpret_cast<__ubuf__ int32_t*>(ids_out);
    auto* dst_b = dst_a + width;
    auto* dst_log_a = reinterpret_cast<__ubuf__ float*>(weights_out);
    auto* dst_log_b = dst_log_a + width;
    auto* map = reinterpret_cast<__ubuf__ int32_t*>(maps);
    auto* chosen = reinterpret_cast<__ubuf__ int32_t*>(matching);
    auto* positions = reinterpret_cast<__ubuf__ int32_t*>(scratch);
    constexpr int32_t last_tile = width - 128;
    PutSharedRows<shared>(chosen, map, ids_b, log_a, log_b, dst_a + last_tile, dst_b,
                          dst_log_a + last_tile, dst_log_b, stamp);
    PutUniqueRows<shared, true>(dst_a, dst_log_a, ids_a, log_a, map, positions, width, stamp);
    PutUniqueRows<shared>(dst_b + shared, dst_log_b + shared, ids_b, log_b, map, positions, width, stamp);
    mark[0] -= width + 1;
    mark[8] -= width + 1;
    mark[1] = shared;
    mark[9] = shared;
}

__simd_vf__ void CopyFoldedRow(__ubuf__ int32_t* out_ids, __ubuf__ float* out_weights,
                              __ubuf__ int32_t* ids, __ubuf__ float* weights, int32_t count) {
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t remaining = count;
    for (uint16_t i = 0; i < count; i += 64) {
        RegTensor<int32_t> keys;
        RegTensor<float> logs;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(keys, ids + i);
        LoadAlign(logs, weights + i);
        StoreAlign(out_ids + i, keys, live);
        StoreAlign(out_weights + i, logs, live);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void prepare_ring_index_batch(
    uint64_t raw, uint64_t lengths, uint64_t final_ids, uint64_t final_weights, uint64_t marks,
    uint64_t positions, uint64_t pair_ids, uint64_t pair_weights, uint64_t matches, uint64_t maps,
    int32_t width, int32_t count, int32_t span, int32_t keys, int32_t step, int32_t stamp_base,
    int32_t share_partial_rows) {
    auto* input_lens = reinterpret_cast<__ubuf__ int32_t*>(lengths);
    auto* output_lens = reinterpret_cast<__ubuf__ int32_t*>(marks);
    const int32_t limit = keys < width ? keys : width;
    if (step == 2 && stamp_base == 0) ClearPairMap(reinterpret_cast<__ubuf__ int32_t*>(maps), span);
    for (int32_t row = 0; row < count; row += step) {
        const int32_t in_a = input_lens[row];
        const int32_t len_a = in_a > limit ? limit : in_a > 0 ? in_a : 0;
        const int32_t start = row * width;
        auto* ca = output_lens + 8 * row;
        if (share_partial_rows) {
            ca[1] = 0;
        }
        const bool has_b = step == 2 && row + 1 < count;
        const int32_t in_b = has_b ? input_lens[row + 1] : 0;
        const int32_t len_b = in_b > limit ? limit : in_b > 0 ? in_b : 0;
        const int32_t stamp = (stamp_base + row / 2 + 1) * width;
        const uint64_t row_a = raw + start * 4;
        const uint64_t row_b = row_a + width * 4;
        bool mapped = false;
        if (len_a >= 128 && len_b >= 128) {
            mapped = FoldPartner<true>(row_a, positions, pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca),
                                       maps, matches, stamp, len_a, width, keys);
        } else {
            fold_one_cmp_row(row_a, positions, pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca), len_a);
        }
        if (has_b) {
            auto* cb = ca + 8;
            if (share_partial_rows) {
                cb[1] = 0;
            }
            const uint64_t ids_b = pair_ids + width * 4;
            const uint64_t log_b = pair_weights + width * 4;
            if (mapped) {
                const bool can_share_partial_rows = share_partial_rows && width == 512 && ca[0] == -512 && len_b == 512;
                const bool matched = FoldPartner<false>(row_b, positions, ids_b, log_b, reinterpret_cast<uint64_t>(cb),
                                                        maps, matches, stamp, len_b, width, keys, can_share_partial_rows ? 112 : 128);
                if (matched) {
                    if (!share_partial_rows || AscendC::GetSpr<SpecialPurposeReg::AR>() >= 128 * sizeof(int32_t)) {
                        PlanFoldedPair(pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca), matches,
                                       final_ids + start * 4, final_weights + start * 4, width,
                                       maps, stamp, width, 8, positions);
                    } else if (can_share_partial_rows && cb[0] == -512) {
                        PlanPartialSharedPair(pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca), matches,
                                           final_ids + start * 4, final_weights + start * 4, maps, stamp, positions);
                    }
                }
            } else {
                fold_one_cmp_row(row_b, positions, ids_b, log_b, reinterpret_cast<uint64_t>(cb), len_b);
            }
        }
        if (ca[0] <= width && ca[0] >= -width) {
            auto* ids = reinterpret_cast<__ubuf__ int32_t*>(final_ids) + start;
            auto* weights = reinterpret_cast<__ubuf__ float*>(final_weights) + start;
            auto* folded = reinterpret_cast<__ubuf__ int32_t*>(pair_ids);
            auto* logs = reinterpret_cast<__ubuf__ float*>(pair_weights);
            const int32_t len = ca[0] < 0 ? -ca[0] : ca[0];
            CopyFoldedRow(ids, weights, folded, logs, len);
            if (has_b) {
                const int32_t cb = ca[8];
                CopyFoldedRow(ids + width, weights + width, folded + width, logs + width, cb < 0 ? -cb : cb);
            }
        }
    }
}
"""
)


@tla.extern(source=_CSA_PAIR_PLAN_SOURCE, name="prepare_ring_index_batch")
def _prepare_ring_index_batch(
    raw: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    lengths: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    output: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    marks: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    pair_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    pair_weights: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    matches: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    maps: tla.Pointer[tla.Int32, tla.AddressSpace.ub], width: tla.Int32, count: tla.Int32,
    span: tla.Int32, keys: tla.Int32, step: tla.Int32, stamp_base: tla.Int32,
    share_partial_rows: tla.Int32,
) -> None: ...


@tla.jit
def _prepare_ring_io(
    source, topk_in, ids, weights, topk_out, input_ids, input_lens, out_ids, out_weights, out_lens,
    positions, pair_ids, pair_weights, matches, maps, first, width, count, span, keys, step,
    stamp_base, released, input_s, input_v, output_s, output_v, prep_ready=None,
):
    _prefetch_ring_index_batch(
        source, topk_in, input_ids, input_lens, first, width, count, released, input_s, input_v,
        cold=prep_ready is not None,
    )
    if prep_ready is not None:
        tla.wait_flag(prep_ready)
    _consume_ring_index_batch(
        ids, weights, topk_out, input_ids, input_lens, out_ids, out_weights, out_lens, positions,
        pair_ids, pair_weights, matches, maps, first, width, count, span, keys, 1, 0, released,
        input_s, input_v, output_s, output_v,
    )


@tla.jit
def _prefetch_ring_index_batch(
    source, topk_in, input_ids, input_lens, first, width, count, released, input_s, input_v,
    cold: tla.Constexpr[bool] = False,
):
    index_layout = _vector_layout(count * width, 1)
    length_layout = _vector_layout(count, 1)
    if not cold:
        tla.wait_flag(released)
    tla.copy(
        tla.make_tensor(input_ids, index_layout),
        tla.make_tensor(source.ptr + first * width, index_layout),
    )
    tla.copy(
        tla.make_tensor(input_lens, length_layout),
        tla.make_tensor(topk_in.ptr + first, length_layout),
    )
    tla.set_flag(input_s)
    tla.set_flag(input_v)


@tla.jit
def _consume_ring_index_batch(
    ids, weights, topk_out, input_ids, input_lens, out_ids, out_weights, out_lens, positions,
    pair_ids, pair_weights, matches, maps, first, width, count, span, keys, step, stamp_base,
    released, input_s, input_v, output_s, output_v, share_partial_rows: tla.Constexpr[bool] = False,
):
    index_layout = _vector_layout(count * width, 1)
    mark_layout = _vector_layout(count * 8, 1)
    tla.wait_flag(input_s)
    tla.wait_flag(input_v)
    _prepare_ring_index_batch(
        input_ids, input_lens, out_ids, out_weights, out_lens, positions, pair_ids, pair_weights,
        matches, maps, width, count, span, keys, step, stamp_base, int(share_partial_rows),
    )
    tla.set_flag(output_s)
    tla.set_flag(output_v)
    tla.wait_flag(output_s)
    tla.wait_flag(output_v)
    tla.copy(
        tla.make_tensor(ids.ptr + first * width, index_layout),
        tla.make_tensor(out_ids, index_layout),
    )
    tla.copy(
        tla.make_tensor(weights.ptr + first * width, index_layout),
        tla.make_tensor(out_weights, index_layout),
    )
    tla.copy(
        tla.make_tensor(topk_out.ptr + first * 8, mark_layout),
        tla.make_tensor(out_lens, mark_layout),
    )
    tla.set_flag(released)


@tla.jit
def _fold_and_pair_ring_indices(
    source: tla.Tensor, topk: tla.Tensor, cu_cmp: tla.Tensor, ids: tla.Tensor, weights: tla.Tensor,
    counts: tla.Tensor, rows: tla.Constexpr[int], width: tla.Constexpr[int],
    span: tla.Constexpr[int], batch_pairs: tla.Constexpr[int], prefix_rows: tla.Constexpr[int],
    storage, prep_ready=None, prime_second_batch: tla.Constexpr[bool] = False,
    standalone_at_tail: tla.Constexpr[bool] = False, mixed_launch: tla.Constexpr[bool] = False,
    ub_arena=None, local_pairs: tla.Constexpr[bool] = False,
    center_pairs: tla.Constexpr[bool] = False, local_prefix: tla.Constexpr[bool] = False,
    local_tail: tla.Constexpr[bool] = False, leading_singles: tla.Constexpr[bool] = False,
    striped_prefix: tla.Constexpr[bool] = False, share_partial_rows: tla.Constexpr[bool] = False,
):
    size = 2 * batch_pairs * width
    start_raw = 2 * size if prep_ready is not None else 0
    raw0 = storage + start_raw + 8
    raw1 = storage + start_raw + size + 24
    lens0 = _take_ub(ub_arena, 2 * batch_pairs, tla.Int32, 256)
    lens1 = _take_ub(ub_arena, 2 * batch_pairs, tla.Int32, 256)
    start_out = 0 if prep_ready is not None else 2 * size + 64
    index0 = storage + start_out
    index1 = storage + start_out + size
    weights0 = _take_ub(ub_arena, size, tla.Float32, 256)
    weights1 = _take_ub(ub_arena, size, tla.Float32, 256)
    out0 = _take_ub(ub_arena, 16 * batch_pairs, tla.Int32, 256)
    out1 = _take_ub(ub_arena, 16 * batch_pairs, tla.Int32, 256)
    positions = _take_ub(ub_arena, width + 64, tla.Int32, 256)
    pair_ids = _take_ub(ub_arena, 2 * width + 16, tla.Int32, 256) + 8
    pair_weights = _take_ub(ub_arena, 2 * width, tla.Float32, 256)
    matches = _take_ub(ub_arena, width, tla.Int32, 256)
    maps = _take_ub(ub_arena, span, tla.Int32, 256)
    event0 = 0 if prep_ready is None else 4
    event1 = event0 + 1
    released0 = tla.flag("fold_pair_buffer0", tla.pipes.MTE3, tla.pipes.SCALAR, id=event0)
    released1 = tla.flag("fold_pair_buffer1", tla.pipes.MTE3, tla.pipes.SCALAR, id=event1)
    input_s = tla.flag("fold_pair_source", tla.pipes.MTE2, tla.pipes.SCALAR, id=event0)
    input_v = tla.flag("fold_pair_vector_source", tla.pipes.MTE2, tla.pipes.VECTOR, id=event0)
    input_s1 = tla.flag("fold_pair_source1", tla.pipes.MTE2, tla.pipes.SCALAR, id=event1)
    input_v1 = tla.flag("fold_pair_vector_source1", tla.pipes.MTE2, tla.pipes.VECTOR, id=event1)
    output_s = tla.flag("fold_pair_marks", tla.pipes.SCALAR, tla.pipes.MTE3, id=event0)
    output_v = tla.flag("fold_pair_results", tla.pipes.VECTOR, tla.pipes.MTE3, id=event0)
    with tla.vector():
        keys = cu_cmp[1] - cu_cmp[0]
        if prep_ready is None:
            tla.set_flag(released0)
        tla.set_flag(released1)
        batch_rows = 2 * batch_pairs
        core, grid = _vector_work_grid(mixed_launch)
        prefix_blocks = (prefix_rows + batch_rows - 1) // batch_rows
        used0 = tla.as_numeric(0)
        owns_prefix = False
        if tla.const_expr(local_prefix or local_tail):
            prefix_blocks = tla.as_numeric(0)
            prefix_core = tla.arch.block_idx()
            owns_prefix = tla.arch.sub_block_idx() == 0
            singleton = prefix_core
            if tla.const_expr(local_tail):
                prefix_grid = tla.arch.block_num()
                if standalone_at_tail:
                    singleton = rows - prefix_grid + prefix_core
                    owns_prefix = owns_prefix and prefix_core >= prefix_grid - prefix_rows
                elif leading_singles:
                    owns_prefix = owns_prefix and prefix_core < prefix_rows
                else:
                    singleton = (prefix_core * prefix_rows + prefix_grid // 2) // prefix_grid
                    next_singleton = ((prefix_core + 1) * prefix_rows + prefix_grid // 2) // prefix_grid
                    owns_prefix = owns_prefix and next_singleton > singleton
            if owns_prefix:
                used0 = tla.as_numeric(1)
                _prepare_ring_io(
                    source, topk, ids, weights, counts, raw0, lens0, index0, weights0, out0,
                    positions, pair_ids, pair_weights, matches, maps, singleton, width,
                    tla.as_numeric(1), span, keys, 1, 0, released0, input_s, input_v, output_s,
                    output_v, prep_ready,
                )
        if core < prefix_blocks:
            used0 = tla.as_numeric(1)
            single_first = core * batch_rows
            count = prefix_rows - single_first
            count = count if count < batch_rows else batch_rows
            first = rows - prefix_rows + single_first if standalone_at_tail else single_first
            _prepare_ring_io(
                source, topk, ids, weights, counts, raw0, lens0, index0, weights0, out0, positions,
                pair_ids, pair_weights, matches, maps, first, width, count, span, keys, 1, 0,
                released0, input_s, input_v, output_s, output_v, prep_ready,
            )
        else:
            paired_core = core - prefix_blocks
            paired_grid = grid - prefix_blocks
            num_pairs = (rows - prefix_rows + 1) // 2
            if tla.const_expr(local_pairs):
                cube = tla.arch.block_idx()
                cubes = tla.arch.block_num()
                sub = tla.arch.sub_block_idx()
                if tla.const_expr(striped_prefix):
                    # The first AIV folds the full stripe and its leading singleton.
                    # The second AIV folds the remaining pair range.
                    pairs_per_core = 32
                    first_pair = cube * pairs_per_core
                    pairs = tla.as_numeric(pairs_per_core)
                    if sub == 1:
                        full = cubes * pairs_per_core
                        tail = num_pairs - full
                        begin = cube * tail // cubes
                        first_pair = full + begin
                        pairs = (cube + 1) * tail // cubes - begin
                else:
                    bias = cubes // 2 if center_pairs else 0
                    begin = (cube * num_pairs + bias) // cubes
                    limit = ((cube + 1) * num_pairs + bias) // cubes
                    n = limit - begin
                    half = sub * n // 2
                    first_pair = begin + half
                    pairs = (sub + 1) * n // 2 - half
            else:
                base_pairs = num_pairs // paired_grid
                remainder = num_pairs % paired_grid
                first_pair = paired_core * base_pairs + (paired_core if paired_core < remainder else remainder)
                pairs = base_pairs + (1 if paired_core < remainder else 0)
            pair_offset = 0 if standalone_at_tail else prefix_rows
            pair_end = rows - prefix_rows if standalone_at_tail else rows
            first_row = pair_offset + 2 * first_pair
            end = first_row + 2 * pairs
            end = end if end < pair_end else pair_end
            groups = (pairs + batch_pairs - 1) // batch_pairs
            if groups > 0:
                used0 = tla.as_numeric(1)
                primed_count = end - first_row
                primed_count = primed_count if primed_count < batch_rows else batch_rows
                if tla.const_expr((local_prefix or local_tail) and prep_ready is not None):
                    if owns_prefix:
                        tla.wait_flag(released0)
                _prefetch_ring_index_batch(
                    source, topk, raw0, lens0, first_row, width, primed_count, released0, input_s,
                    input_v, cold=prep_ready is not None,
                )
            if prep_ready is not None:
                if prime_second_batch and groups > 1:
                    second_row = first_row + batch_rows
                    second_count = end - second_row
                    second_count = second_count if second_count < batch_rows else batch_rows
                    _prefetch_ring_index_batch(
                        source, topk, raw1, lens1, second_row, width, second_count, released1,
                        input_s1, input_v1,
                    )
                if not (local_prefix or local_tail) or not owns_prefix:
                    tla.wait_flag(prep_ready)
            for p in tla.range(groups):
                first = first_row + p * batch_rows
                left = end - first
                count = left if left < batch_rows else batch_rows
                next_first = first + batch_rows
                next_left = end - next_first
                next_count = next_left if next_left < batch_rows else batch_rows
                stamp_base = p % 64 * batch_pairs
                if p % 2 == 0:
                    prime_next = (
                        p > 0 and p + 1 < groups if prime_second_batch and prep_ready is not None else p + 1 < groups
                    )
                    if prime_next:
                        _prefetch_ring_index_batch(
                            source, topk, raw1, lens1, next_first, width, next_count, released1,
                            input_s1, input_v1,
                        )
                    _consume_ring_index_batch(
                        ids, weights, counts, raw0, lens0, index0, weights0, out0, positions,
                        pair_ids, pair_weights, matches, maps, first, width, count, span, keys, 2,
                        stamp_base, released0, input_s, input_v, output_s, output_v,
                        share_partial_rows,
                    )
                else:
                    if p + 1 < groups:
                        _prefetch_ring_index_batch(
                            source, topk, raw0, lens0, next_first, width, next_count, released0,
                            input_s, input_v,
                        )
                    _consume_ring_index_batch(
                        ids, weights, counts, raw1, lens1, index1, weights1, out1, positions,
                        pair_ids, pair_weights, matches, maps, first, width, count, span, keys, 2,
                        stamp_base, released1, input_s1, input_v1, output_s, output_v,
                        share_partial_rows,
                    )
        if prep_ready is None:
            tla.wait_flag(released0)
        elif used0 == 1:
            tla.wait_flag(released0)
        tla.wait_flag(released1)


@tla.jit
def _prepare_csa_phase(
    preparation, ori_kv, cmp_kv, cu_cmp, idx, weights, topk, storage,
    overlap_cube: tla.Constexpr[bool], local_pairs: tla.Constexpr[bool],
    center_pairs: tla.Constexpr[bool], local_prefix: tla.Constexpr[bool],
    local_tail: tla.Constexpr[bool], leading_singles: tla.Constexpr[bool],
    striped_prefix: tla.Constexpr[bool], share_partial_rows: tla.Constexpr[bool] = False,
):
    fold = preparation.fold
    if tla.const_expr(fold is not None):
        cfg = fold.config
        arena = _phase_view(storage)
        if cfg.paired:
            work = arena.take(8 * cfg.batch_pairs * cfg.width + 64, tla.Int32, 256)
            _fold_and_pair_ring_indices(
                fold.indices, fold.lengths, cu_cmp, idx, weights, topk, cfg.rows, cfg.width,
                cfg.span, cfg.batch_pairs, cfg.prefix_rows, work,
                standalone_at_tail=cfg.standalone_at_tail, mixed_launch=True, ub_arena=arena,
            )
        else:
            _fold_cmp_indices(
                fold.indices, fold.lengths, cu_cmp, idx, weights, topk, cfg.rows, cfg.width,
                cfg.batch_pairs, arena,
            )
    if not overlap_cube:
        _wait_for_csa_preprocessing(local_pairs)


_FOLD_GATHER_SOURCE = r"""
#include "kernel_operator.h"

[aicore] __attribute__((always_inline)) uint64_t fold_kv_offset(
    __ubuf__ int32_t* table, int32_t logical, uint32_t shift, uint32_t mask) {
    uint32_t pos = logical >= 0 ? (uint32_t)logical : 0;
    int32_t page = table[pos >> shift];
    uint64_t physical = page >= 0 ? (uint64_t)page : 0ULL;
    return ((physical << shift) + (pos & mask)) * 1024;
}

extern "C" {
[aicore] __attribute__((always_inline)) void fold_gather_rows(
    uint64_t dst, uint64_t pool, uint64_t index, uint64_t table, int32_t first,
    int32_t valid, int32_t rows, uint32_t page_shift) {
    auto* out = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* in = reinterpret_cast<__gm__ uint8_t *>(pool);
    auto* ids = reinterpret_cast<__ubuf__ int32_t *>(index);
    auto* bt = reinterpret_cast<__ubuf__ int32_t *>(table);
    constexpr uint32_t row_bytes = 1024;
    const uint32_t mask = (1U << page_shift) - 1;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    int32_t available = valid - first;
    available = available < rows ? available : rows;
    const int32_t paired = available > 0 ? available & ~1 : 0;
    auto* pairs = reinterpret_cast<__ubuf__ uint64_t*>(ids + first);
    #pragma unroll 4
    for (int32_t i = 0; i < paired; i += 2) {
        const uint64_t keys = pairs[i / 2];
        const uint64_t a = fold_kv_offset(bt, static_cast<int32_t>(keys), page_shift, mask);
        const uint64_t b = fold_kv_offset(bt, static_cast<int32_t>(keys >> 32), page_shift, mask);
        auto* dest = out + i * row_bytes;
        if (b > a && b - a < (1ULL << 30)) {
            copy_gm_to_ubuf_align_v2(dest, in + a, 0, 2, row_bytes, 0, 0,
                                      false, 0, b - a, row_bytes);
        } else {
            copy_gm_to_ubuf_align_v2(dest, in + a, 0, 1, row_bytes, 0, 0,
                                      false, 0, row_bytes, row_bytes);
            copy_gm_to_ubuf_align_v2(dest + row_bytes, in + b, 0, 1, row_bytes, 0, 0,
                                      false, 0, row_bytes, row_bytes);
        }
    }
    if (paired < rows) {
        const int32_t tail = first + paired;
        const int32_t last_index = tail < valid ? tail : valid - 1;
        const uint64_t last = fold_kv_offset(bt, ids[last_index], page_shift, mask);
        for (int32_t i = paired; i < rows; ++i) {
            copy_gm_to_ubuf_align_v2(out + i * row_bytes, in + last, 0, 1, row_bytes, 0, 0,
                                      false, 0, row_bytes, row_bytes);
        }
    }
}
}
"""


@tla.extern(source=_FOLD_GATHER_SOURCE, name="fold_gather_rows")
def _fold_gather_rows(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    pool: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    table: tla.Pointer[tla.Int32, tla.AddressSpace.ub], start: tla.Int32, valid: tla.Int32,
    rows: tla.Int32, page_shift: tla.Int32,
) -> None: ...


@tla.jit
def gather_folded_to_workspace(
    sync, bufs, ws, kv, ids, offset, valid, stored, slot, ws_base, shift,
    alignment: tla.Constexpr[int] = 8, first_ready=None,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        half = ((stored + 1) // 2 + (alignment - 1)) // alignment * alignment
        start = sub * half
        count = half if sub == 0 else stored - half
        local_start = start
        local_valid = valid
        if count > 0:
            if valid > 0:
                ids_offset = offset + start
                if start < valid:
                    local_valid = valid - start
                    if local_valid > count:
                        local_valid = count
                    ids_offset = offset + start
                else:
                    local_valid = tla.as_numeric(1)
                    ids_offset = offset + valid - 1
                local_start = tla.as_numeric(0)
                ids_layout = _vector_layout(local_valid, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_idx, ids_layout),
                    tla.make_tensor(ids.ptr + ids_offset, ids_layout),
                )
            else:
                ids_layout = _vector_layout(KV_BLOCK, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_idx, ids_layout),
                    tla.make_tensor(ids.ptr + offset, ids_layout),
                )
            _signal_pipe(sync.idx_m2s0)
        chunk_rows = 2 * KV_UNIT
        output_lock = sync.m_o16
        first_rows = count if count < chunk_rows else chunk_rows
        if first_rows > 0:
            tla.wait_flag(sync.kv_mte3_mte2_0)
            _fold_gather_rows(
                tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8),
                tla.recast_ptr(kv.ptr, dtype=tla.UInt8), bufs.ub_phy_idx, bufs.ub_phy_bt,
                local_start, local_valid, first_rows, shift,
            )
            _signal_pipe(sync.kv_mte2_mte3_0)
            first_view = _vector_layout(first_rows * HEAD_DIM, 1)
            first_dst = tla.make_tensor(ws.ptr + ws_base + slot * KV_STAGE_STRIDE + start * HEAD_DIM, first_view)
            tla.copy(first_dst, tla.make_tensor(bufs.ub_kv0, first_view))
            tla.set_flag(sync.kv_mte3_mte2_0)
        if tla.const_expr(first_ready is not None):
            if valid > 64:
                _set_both_aiv(first_ready, tla.pipes.MTE3)
        last_rows = count - first_rows
        if last_rows > 0:
            start_last = start + chunk_rows
            output_lock.lock(pipe=tla.pipes.MTE2)
            _fold_gather_rows(
                tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt8),
                tla.recast_ptr(kv.ptr, dtype=tla.UInt8), bufs.ub_phy_idx, bufs.ub_phy_bt,
                local_start + chunk_rows, local_valid, last_rows, shift,
            )
            output_lock.unlock(pipe=tla.pipes.MTE2)
            output_lock.lock(pipe=tla.pipes.MTE3)
            last_view = _vector_layout(last_rows * HEAD_DIM, 1)
            last_dst = tla.make_tensor(
                ws.ptr + ws_base + slot * KV_STAGE_STRIDE + start_last * HEAD_DIM, last_view,
            )
            tla.copy(last_dst, tla.make_tensor(bufs.ub_kv1, last_view))
            output_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


_CSA_VEC1_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

static constexpr CastTrait csa_probs = {RegLayout::ZERO, SatMode::SAT,
                                MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

enum class CsaWidth { Narrow, Tail, Full };

template <typename T, bool Weighted, CsaWidth Width>
__simd_vf__ void CsaSoftmaxRows(
    __ubuf__ float* scores, __ubuf__ T* prob,
    __ubuf__ float* max_read, __ubuf__ float* sum_read,
    __ubuf__ float* max_write, __ubuf__ float* sum_write,
    __ubuf__ float* decay_write, __ubuf__ float* weights,
    int32_t count, float scale) {
    auto full = CreateMask<float, MaskPattern::ALL>();
    auto prob_mask = CreateMask<T, MaskPattern::ALL>();
    uint32_t left = 1;
    auto one = UpdateMask<float>(left);
    uint32_t n0 = count < 64 ? count : 64;
    uint32_t n1 = count > 64 ? count - 64 : 0;
    auto mask0 = UpdateMask<float>(n0);
    auto mask1 = UpdateMask<float>(n1);
    RegTensor<float> neg_inf, scale_reg, w0, w1;
    Duplicate(neg_inf, -3.4028234663852886e38f);
    Duplicate(scale_reg, scale);
    if constexpr (Weighted) {
        LoadAlign(w0, weights);
        if constexpr (Width != CsaWidth::Narrow) {
            LoadAlign(w1, weights + 64);
        }
    }
    UnalignRegForStore max_out, sum_out, decay_out;
    for (uint16_t row = 0; row < 32; ++row) {
        RegTensor<float> prev_max, prev_sum, s0, s1, l0, l1;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(prev_max, max_read + row);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(prev_sum, sum_read + row);
        LoadAlign(s0, scores + row * 128);
        if constexpr (Weighted) {
            l0 = w0;
            MulAddDst(l0, s0, scale_reg, full);
        } else {
            Muls(l0, s0, scale, full);
        }
        if constexpr (Width == CsaWidth::Narrow) {
            Select(l0, l0, neg_inf, mask0);
        } else {
            LoadAlign(s1, scores + row * 128 + 64);
            if constexpr (Weighted) {
                l1 = w1;
                MulAddDst(l1, s1, scale_reg, full);
            } else {
                Muls(l1, s1, scale, full);
            }
            if constexpr (Width == CsaWidth::Tail) {
                Select(l1, l1, neg_inf, mask1);
            }
        }
        RegTensor<float> peak, decay, a, b, denom;
        if constexpr (Width == CsaWidth::Narrow) {
            ReduceMax(peak, l0, full);
        } else {
            Max(peak, l0, l1, full);
            ReduceMax(peak, peak, full);
        }
        Duplicate(peak, peak, full);
        Max(peak, peak, prev_max, full);
        ExpSub(decay, prev_max, peak, one);
        ExpSub(a, l0, peak, mask0);
        RegTensor<T> pa, pb, packed, unused;
        Cast<T, float, csa_probs>(pa, a, prob_mask);
        if constexpr (Width == CsaWidth::Narrow) {
            Duplicate(pb, 0);
            ReduceSum(denom, a, full);
        } else {
            ExpSub(b, l1, peak, mask1);
            Cast<T, float, csa_probs>(pb, b, prob_mask);
            Add(a, a, b, full);
            ReduceSum(denom, a, full);
        }
        MulAddDst(denom, prev_sum, decay, one);
        DeInterleave(packed, unused, pa, pb);
        auto* dst_row = prob + row * 16;
        StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dst_row, packed, 32, 1, prob_mask);
        StoreUnAlign(max_write, peak, max_out, 1);
        StoreUnAlign(sum_write, denom, sum_out, 1);
        StoreUnAlign(decay_write, decay, decay_out, 1);
    }
    StoreUnAlignPost(max_write, max_out, 0);
    StoreUnAlignPost(sum_write, sum_out, 0);
    StoreUnAlignPost(decay_write, decay_out, 0);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

template <typename T, bool Weighted>
[aicore] __attribute__((always_inline)) void CsaSelectSoftmax(
    __ubuf__ float* s, __ubuf__ T* p, __ubuf__ float* mr, __ubuf__ float* sr,
    __ubuf__ float* mw, __ubuf__ float* sw, __ubuf__ float* dm, __ubuf__ float* w,
    int32_t count, float scale) {
    if (count == 128) {
        CsaSoftmaxRows<T, Weighted, CsaWidth::Full>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    } else if (count <= 64) {
        CsaSoftmaxRows<T, Weighted, CsaWidth::Narrow>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    } else {
        CsaSoftmaxRows<T, Weighted, CsaWidth::Tail>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void csa_vec1(
    uint64_t scores, uint64_t probs, uint64_t max_read, uint64_t sum_read,
    uint64_t max_write, uint64_t sum_write, uint64_t decay, uint64_t weights,
    int32_t count, float scale, int32_t weighted) {
    auto* s = reinterpret_cast<__ubuf__ float*>(scores);
    auto* p = reinterpret_cast<__ubuf__ bfloat16_t*>(probs);
    auto* mr = reinterpret_cast<__ubuf__ float*>(max_read);
    auto* sr = reinterpret_cast<__ubuf__ float*>(sum_read);
    auto* mw = reinterpret_cast<__ubuf__ float*>(max_write);
    auto* sw = reinterpret_cast<__ubuf__ float*>(sum_write);
    auto* dm = reinterpret_cast<__ubuf__ float*>(decay);
    auto* w = reinterpret_cast<__ubuf__ float*>(weights);
    if (weighted != 0) {
        CsaSelectSoftmax<bfloat16_t, true>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    } else {
        CsaSelectSoftmax<bfloat16_t, false>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void csa_vec1_f16(
    uint64_t scores, uint64_t probs, uint64_t max_read, uint64_t sum_read,
    uint64_t max_write, uint64_t sum_write, uint64_t decay, uint64_t weights,
    int32_t count, float scale, int32_t weighted) {
    auto* s = reinterpret_cast<__ubuf__ float*>(scores);
    auto* p = reinterpret_cast<__ubuf__ half*>(probs);
    auto* mr = reinterpret_cast<__ubuf__ float*>(max_read);
    auto* sr = reinterpret_cast<__ubuf__ float*>(sum_read);
    auto* mw = reinterpret_cast<__ubuf__ float*>(max_write);
    auto* sw = reinterpret_cast<__ubuf__ float*>(sum_write);
    auto* dm = reinterpret_cast<__ubuf__ float*>(decay);
    auto* w = reinterpret_cast<__ubuf__ float*>(weights);
    if (weighted != 0) {
        CsaSelectSoftmax<half, true>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    } else {
        CsaSelectSoftmax<half, false>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    }
}
"""
_CSA_FIXED_VEC1_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

constexpr CastTrait csa_fixed_probs = {RegLayout::ZERO, SatMode::SAT,
                                MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// The bound check uses the unsigned magnitude bits of IEEE FP32. NaNs and
// infinities exceed the limit, so this also selects the stable replay for them.
// For |score| <= 32, subtracting 64*ln(2) keeps every live BF16 weight normal
// and keeps the sum of weights below 1 even at the maximum tile count.
constexpr float csa_fixed_anchor = 44.36141956f;

template <bool FullMask = false>
__simd_callee__ inline void TrackMagnitude(RegTensor<int32_t>& upper,
    RegTensor<float>& value, RegTensor<int32_t>& signless, RegTensor<int32_t>& zero,
    MaskReg& valid, MaskReg& full) {
    RegTensor<int32_t> bits;
    And(bits, reinterpret_cast<RegTensor<int32_t>&>(value), signless, full);
    if constexpr (!FullMask) {
        Select(bits, bits, zero, valid);
    }
    Max(upper, upper, bits, full);
}

__simd_callee__ inline void TrackMagnitude(RegTensor<int32_t>& upper,
    RegTensor<float>& value, MaskReg& valid, MaskReg& full) {
    RegTensor<int32_t> signless, zero;
    Duplicate(signless, 0x7fffffff);
    Duplicate(zero, 0);
    TrackMagnitude<false>(upper, value, signless, zero, valid, full);
}

__simd_callee__ inline void CommitMagnitude(__ubuf__ int32_t* flag, RegTensor<int32_t>& upper) {
    auto full = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t lanes = 1;
    auto one = UpdateMask<int32_t>(lanes);
    RegTensor<int32_t> limit, zero, bad, prev;
    Duplicate(limit, 0x42200000); // 40.0 in FP32
    Duplicate(zero, 0);
    Duplicate(bad, 1);
    ReduceMax(upper, upper, full);
    MaskReg outside;
    Compare<int32_t, AscendC::CMPMODE::GT>(outside, upper, limit, one);
    Select(bad, bad, zero, outside);
    LoadAlign(prev, flag);
    Max(prev, prev, bad, one);
    StoreAlign(flag, prev, one);
}

__simd_vf__ void CsaFixedInitialSums(__ubuf__ float* sinks, __ubuf__ float* sums,
                                    __ubuf__ float* maxima, int32_t has_sinks, __ubuf__ int32_t* guard) {
    uint32_t rows = 32;
    auto live = UpdateMask<float>(rows);
    auto full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> anchor, values, initial;
    Duplicate(anchor, csa_fixed_anchor);
    if (has_sinks) {
        LoadAlign(values, sinks);
        RegTensor<int32_t> magnitude;
        Duplicate(magnitude, 0);
        TrackMagnitude(magnitude, values, live, full);
        CommitMagnitude(guard, magnitude);
        ExpSub(initial, values, anchor, live);
        StoreAlign(sums, initial, live);
    } else {
        Duplicate(initial, 0.0f);
        StoreAlign(sums, initial, live);
    }
    StoreAlign(maxima, anchor, live);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_fixed_init(
    uint64_t sinks, uint64_t sums, uint64_t maxima, int32_t has_sinks, uint64_t guard) {
    CsaFixedInitialSums(reinterpret_cast<__ubuf__ float*>(sinks),
                        reinterpret_cast<__ubuf__ float*>(sums),
                        reinterpret_cast<__ubuf__ float*>(maxima), has_sinks,
                        reinterpret_cast<__ubuf__ int32_t*>(guard));
}

template <typename T, bool Wide, bool Masked = false, bool Columns = false, bool First = false, bool Last = true,
          bool DescriptorMask = false, bool Full128 = false>
__simd_vf__ void CsaFixedExponentRows(
    __ubuf__ float* scores, __ubuf__ T* prob, __ubuf__ float* sum_read,
    __ubuf__ float* sum_write, __ubuf__ float* max_write,
    int32_t count, float scale,
    __ubuf__ int32_t* guard, __ubuf__ float* weights = nullptr, __ubuf__ float* columns = nullptr) {
    auto full = CreateMask<float, MaskPattern::ALL>();
    auto prob_mask = CreateMask<T, MaskPattern::ALL>();
    uint32_t left = 1;
    auto one = UpdateMask<float>(left);
    uint32_t n0 = count < 64 ? count : 64;
    uint32_t n1 = count > 64 ? count - 64 : 0;
    auto mask0 = UpdateMask<float>(n0);
    auto mask1 = UpdateMask<float>(n1);
    RegTensor<float> anchor;
    Duplicate(anchor, csa_fixed_anchor);
    if constexpr (Masked && DescriptorMask) {
        RegTensor<uint32_t> w0, w1, invalid;
        auto* descriptors = reinterpret_cast<__ubuf__ uint32_t*>(weights);
        LoadAlign(w0, descriptors);
        LoadAlign(w1, descriptors + 64);
        Duplicate(invalid, uint32_t{0xffffffff});
        Compare<uint32_t, AscendC::CMPMODE::NE>(mask0, w0, invalid, full);
        Compare<uint32_t, AscendC::CMPMODE::NE>(mask1, w1, invalid, full);
    } else if constexpr (Masked) {
        RegTensor<float> w0, w1, zero;
        LoadAlign(w0, weights);
        LoadAlign(w1, weights + 64);
        Duplicate(zero, 0.0f);
        Compare<float, AscendC::CMPMODE::EQ>(mask0, w0, zero, full);
        Compare<float, AscendC::CMPMODE::EQ>(mask1, w1, zero, full);
    }
    UnalignRegForStore sum_out;
    RegTensor<int32_t> magnitude, signless, zero;
    Duplicate(magnitude, 0);
    Duplicate(signless, 0x7fffffff);
    if constexpr (!Full128) {
        Duplicate(zero, 0);
    }
    for (uint16_t row = 0; row < 32; ++row) {
        RegTensor<float> prev, s0, s1, a, b, denom;
        if constexpr (!Columns || Last) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(prev, sum_read + row);
        }
        LoadAlign(s0, scores + row * 128);
        Muls(s0, s0, scale, full);
        TrackMagnitude<Full128>(magnitude, s0, signless, zero, mask0, full);
        ExpSub(a, s0, anchor, Full128 ? full : mask0);
        RegTensor<T> pa, pb, packed, unused;
        Cast<T, float, csa_fixed_probs>(pa, a, prob_mask);
        if constexpr (Wide) {
            LoadAlign(s1, scores + row * 128 + 64);
            Muls(s1, s1, scale, full);
            TrackMagnitude<Full128>(magnitude, s1, signless, zero, mask1, full);
            ExpSub(b, s1, anchor, Full128 ? full : mask1);
            Cast<T, float, csa_fixed_probs>(pb, b, prob_mask);
            Add(a, a, b, full);
        } else {
            Duplicate(pb, 0);
        }
        if constexpr (Columns && !First) {
            RegTensor<float> saved;
            LoadAlign(saved, columns + row * 64);
            Add(a, a, saved, full);
        }
        if constexpr (!Columns || Last) {
            ReduceSum(denom, a, full);
            Add(denom, denom, prev, one);
        } else {
            StoreAlign(columns + row * 64, a, full);
        }
        DeInterleave(packed, unused, pa, pb);
        auto* dst_row = prob + row * 16;
        StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dst_row, packed, 32, 1, prob_mask);
        if constexpr (!Columns || Last) {
            StoreUnAlign(sum_write, denom, sum_out, 1);
        }
    }
    if constexpr (!Columns || Last) {
        StoreUnAlignPost(sum_write, sum_out, 0);
        uint32_t rows = 32;
        auto live = UpdateMask<float>(rows);
        StoreAlign(max_write, anchor, live);
    }
    CommitMagnitude(guard, magnitude);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_fixed_exp(
    uint64_t scores, uint64_t probs, uint64_t sum_read, uint64_t sum_write,
    uint64_t max_write, int32_t count, float scale, uint64_t status) {
    auto* s = reinterpret_cast<__ubuf__ float*>(scores);
    auto* p = reinterpret_cast<__ubuf__ bfloat16_t*>(probs);
    auto* sr = reinterpret_cast<__ubuf__ float*>(sum_read);
    auto* sw = reinterpret_cast<__ubuf__ float*>(sum_write);
    auto* guard = reinterpret_cast<__ubuf__ int32_t*>(status);
    auto* mw = reinterpret_cast<__ubuf__ float*>(max_write);
    if (count == 128) CsaFixedExponentRows<bfloat16_t, true, false, false, false, true, false, true>(s, p, sr, sw, mw, count, scale, guard);
    else if (count > 64) CsaFixedExponentRows<bfloat16_t, true>(s, p, sr, sw, mw, count, scale, guard);
    else CsaFixedExponentRows<bfloat16_t, false>(s, p, sr, sw, mw, count, scale, guard);
}

extern "C" [aicore] __attribute__((always_inline)) void csa_fixed_exp_f16(
    uint64_t scores, uint64_t probs, uint64_t sum_read, uint64_t sum_write,
    uint64_t max_write, int32_t count, float scale, uint64_t status) {
    auto* s = reinterpret_cast<__ubuf__ float*>(scores);
    auto* p = reinterpret_cast<__ubuf__ half*>(probs);
    auto* sr = reinterpret_cast<__ubuf__ float*>(sum_read);
    auto* sw = reinterpret_cast<__ubuf__ float*>(sum_write);
    auto* guard = reinterpret_cast<__ubuf__ int32_t*>(status);
    auto* mw = reinterpret_cast<__ubuf__ float*>(max_write);
    if (count > 64) CsaFixedExponentRows<half, true>(s, p, sr, sw, mw, count, scale, guard);
    else CsaFixedExponentRows<half, false>(s, p, sr, sw, mw, count, scale, guard);
}
"""


@tla.extern(source=_CSA_VEC1_SOURCE, name="csa_vec1")
def _csa_vec1(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    max_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    max_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.Float32, tla.AddressSpace.ub], count: tla.Int32, scale: tla.Float32,
    weighted: tla.Int32,
) -> None: ...


@tla.extern(source=_CSA_VEC1_SOURCE, name="csa_vec1_f16")
def _csa_vec1_f16(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    max_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    max_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.Float32, tla.AddressSpace.ub], count: tla.Int32, scale: tla.Float32,
    weighted: tla.Int32,
) -> None: ...


@tla.extern(source=_CSA_FIXED_VEC1_SOURCE, name="csa_fixed_init")
def _csa_fixed_init(
    sinks: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub], has_sinks: tla.Int32,
    guard: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
) -> None: ...


@tla.extern(source=_CSA_FIXED_VEC1_SOURCE, name="csa_fixed_exp")
def _csa_fixed_exp(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    sum_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    max_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub], count: tla.Int32, scale: tla.Float32,
    guard: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
) -> None: ...


@tla.extern(source=_CSA_FIXED_VEC1_SOURCE, name="csa_fixed_exp_f16")
def _csa_fixed_exp_f16(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    sum_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    max_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub], count: tla.Int32, scale: tla.Float32,
    guard: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _csa_copy_prob_width(source, target, rows, sub, width: tla.Constexpr[int]):
    shape = tla.make_shape(rows, width)
    src = tla.tile_view(source, shape, tla.make_coord(0, 0))
    dst = tla.tile_view(target, shape, tla.make_coord(sub, 0))
    tla.copy(dst, src)


@tla.jit
def process_vec1_csa(
    sync, bufs, scale, tail_n, m, rows, dtype_in, slot_s, slot_p, slot_rd, weights, weight_offset,
    is_cmp, use_weights: tla.Constexpr[bool] = True, cached_initial: tla.Constexpr[bool] = False,
    first_tile=False, compact_probabilities: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False, single_p_l1: tla.Constexpr[bool] = False,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        ub_s = _ub_s(bufs, rows, 0 if one_ub_score else slot_s)
        ub_p = _ub_p(bufs, rows)
        ub_max = _max(bufs, rows, slot_s)
        max_read = _max(bufs, rows, slot_rd).ptr
        ub_sum = _sum(bufs, rows, slot_s)
        sum_read = _sum(bufs, rows, slot_rd).ptr
        if cached_initial and first_tile:
            max_read = bufs.ub_sink
            sum_read = bufs.ub_sum + 2 * rows
        ub_dm = _dm(bufs, rows, slot_s)
        weight_ptr = tla.recast_ptr(bufs.ub_phy_addr, dtype=tla.Float32)
        weight_shape = _matrix_layout(1, KV_BLOCK, KV_BLOCK, 1)
        weight = tla.make_tensor(weight_ptr, weight_shape)
        if use_weights:
            sync.m_sink.lock(pipe=tla.pipes.MTE2)
            if is_cmp:
                tla.copy(weight, tla.make_tensor(weights.ptr + weight_offset, weight_shape))
            sync.m_sink.unlock(pipe=tla.pipes.MTE2)
            sync.m_sink.lock(pipe=tla.pipes.VECTOR)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        if dtype_in == tla.Float16:
            _csa_vec1_f16(
                ub_s.ptr, ub_p.ptr, max_read, sum_read, ub_max.ptr, ub_sum.ptr, ub_dm.ptr, weight.ptr,
                tail_n, scale, is_cmp.to(tla.Int32) if use_weights else tla.as_numeric(0),
            )
        else:
            _csa_vec1(
                ub_s.ptr, ub_p.ptr, max_read, sum_read, ub_max.ptr, ub_sum.ptr, ub_dm.ptr, weight.ptr,
                tail_n, scale, is_cmp.to(tla.Int32) if use_weights else tla.as_numeric(0),
            )
        if use_weights:
            sync.m_sink.unlock(pipe=tla.pipes.VECTOR)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        l1p = l1_p_tensor(
            bufs.l1_p + (0 if single_p_l1 else slot_p) * (Q_ROWS * KV_BLOCK), dtype_in, m,
        )
        sink = _matrix_view(l1p, sub, 0, rows, KV_BLOCK)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _signal_pipe(sync.p_data_ready)
        if tla.const_expr(single_p_l1):
            _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
        if compact_probabilities:
            if tail_n <= 16:
                _csa_copy_prob_width(ub_p, l1p, rows, sub, 16)
            elif tail_n <= 32:
                _csa_copy_prob_width(ub_p, l1p, rows, sub, 32)
            elif tail_n <= 64:
                _csa_copy_prob_width(ub_p, l1p, rows, sub, 64)
            else:
                tla.copy(sink, ub_p)
        else:
            tla.copy(sink, ub_p)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


_CSA_PV_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

constexpr CastTrait csa_narrow = {RegLayout::ZERO, SatMode::SAT,
                                 MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <typename T, bool AddPrevious, bool WriteOutput, bool WriteLse>
__simd_vf__ void FinishCsaPv(__ubuf__ float* previous, __ubuf__ float* tile,
                            __ubuf__ T* output, __ubuf__ float* decay,
                            __ubuf__ float* sums, __ubuf__ float* maxima,
                            __ubuf__ float* inverse, __ubuf__ float* lse) {
    constexpr uint16_t rows = 32;
    constexpr uint16_t width = 512;
    auto full = CreateMask<float, MaskPattern::ALL>();
    auto out_mask = CreateMask<T, MaskPattern::ALL>();
    if constexpr (WriteOutput) {
        uint32_t length = rows;
        auto active = UpdateMask<float>(length);
        RegTensor<float> divisor, one, inv;
        LoadAlign(divisor, sums);
        Duplicate(one, 1.0f);
        Div(inv, one, divisor, active);
        StoreAlign(inverse, inv, active);
        if constexpr (WriteLse) {
            RegTensor<float> maximum, logsum;
            LoadAlign(maximum, maxima);
            Ln(logsum, divisor, active);
            Add(logsum, logsum, maximum, active);
            StoreAlign(lse, logsum, active);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t row = 0; row < rows; ++row) {
        RegTensor<float> weight, inv;
        if constexpr (AddPrevious) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, decay + row);
        }
        if constexpr (WriteOutput) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(inv, inverse + row);
        }
        #pragma unroll
        for (uint16_t col = 0; col < width; col += 64) {
            RegTensor<float> result;
            uint32_t offset = (uint32_t)row * width + col;
            LoadAlign(result, tile + offset);
            if constexpr (AddPrevious) {
                RegTensor<float> old;
                LoadAlign(old, previous + offset);
                MulAddDst(result, old, weight, full);
            }
            if constexpr (WriteOutput) {
                RegTensor<T> out;
                Mul(result, result, inv, full);
                Cast<T, float, csa_narrow>(out, result, out_mask);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(output + offset, out, out_mask);
            } else {
                StoreAlign(previous + offset, result, full);
            }
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv(
    uint64_t previous, uint64_t current, uint64_t output, uint64_t decay,
    uint64_t sums, uint64_t maxima, uint64_t scratch, int32_t mode) {
    auto* prev = reinterpret_cast<__ubuf__ float*>(previous);
    auto* tile = reinterpret_cast<__ubuf__ float*>(current);
    auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(output);
    auto* alpha = reinterpret_cast<__ubuf__ float*>(decay);
    auto* denominator = reinterpret_cast<__ubuf__ float*>(sums);
    auto* maximum = reinterpret_cast<__ubuf__ float*>(maxima);
    auto* inverse = reinterpret_cast<__ubuf__ float*>(scratch);
    auto* lse = inverse + 64;
    switch (mode) {
      case 0:
          FinishCsaPv<bfloat16_t, true, false, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 1:
          FinishCsaPv<bfloat16_t, true, true, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 2:
          FinishCsaPv<bfloat16_t, true, true, true>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 3:
          FinishCsaPv<bfloat16_t, false, true, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 4:
          FinishCsaPv<bfloat16_t, false, true, true>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
    }
}

extern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_f16(
    uint64_t previous, uint64_t current, uint64_t output, uint64_t decay,
    uint64_t sums, uint64_t maxima, uint64_t scratch, int32_t mode) {
    auto* prev = reinterpret_cast<__ubuf__ float*>(previous);
    auto* tile = reinterpret_cast<__ubuf__ float*>(current);
    auto* out = reinterpret_cast<__ubuf__ half*>(output);
    auto* alpha = reinterpret_cast<__ubuf__ float*>(decay);
    auto* denominator = reinterpret_cast<__ubuf__ float*>(sums);
    auto* maximum = reinterpret_cast<__ubuf__ float*>(maxima);
    auto* inverse = reinterpret_cast<__ubuf__ float*>(scratch);
    auto* lse = inverse + 64;
    switch (mode) {
      case 0:
          FinishCsaPv<half, true, false, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 1:
          FinishCsaPv<half, true, true, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 2:
          FinishCsaPv<half, true, true, true>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 3:
          FinishCsaPv<half, false, true, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 4:
          FinishCsaPv<half, false, true, true>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
    }
}

template <typename T, bool AddPrevious, bool Output>
__simd_vf__ void FinishCsaPvHalf(__ubuf__ float* previous, __ubuf__ float* tile,
                                __ubuf__ T* output, __ubuf__ float* decay,
                                __ubuf__ float* sums, __ubuf__ float* maxima,
                                __ubuf__ float* inv, __ubuf__ float* lse,
                                uint16_t part, bool write_lse) {
    constexpr uint16_t rows = 32;
    constexpr uint16_t width = 256;
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto out_mask = CreateMask<T, MaskPattern::ALL>();
    if constexpr (Output) {
        if (part == 0) {
            uint32_t count = rows;
            auto active = UpdateMask<float>(count);
            RegTensor<float> den, one, inverse;
            LoadAlign(den, sums);
            Duplicate(one, 1.0f);
            Div(inverse, one, den, active);
            StoreAlign(inv, inverse, active);
            if (write_lse) {
                RegTensor<float> peak, logsum;
                LoadAlign(peak, maxima);
                Ln(logsum, den, active);
                Add(logsum, logsum, peak, active);
                StoreAlign(lse, logsum, active);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
    }
    for (uint16_t row = 0; row < rows; ++row) {
        RegTensor<float> weight, inverse;
        if constexpr (AddPrevious) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, decay + row);
        }
        if constexpr (Output) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(inverse, inv + row);
        }
        #pragma unroll
        for (uint16_t col = 0; col < width; col += 64) {
            const uint32_t loc = row * 512 + part * width + col;
            const uint32_t temp = AddPrevious ? row * width + col : loc;
            RegTensor<float> value;
            LoadAlign(value, tile + temp);
            if constexpr (AddPrevious) {
                RegTensor<float> old;
                LoadAlign(old, previous + loc);
                MulAddDst(value, old, weight, all);
            }
            if constexpr (Output) {
                RegTensor<T> narrowed;
                Mul(value, value, inverse, all);
                Cast<T, float, csa_narrow>(narrowed, value, out_mask);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(output + loc, narrowed, out_mask);
            } else {
                StoreAlign(previous + loc, value, all);
            }
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_half(
    uint64_t previous, uint64_t current, uint64_t output, uint64_t decay, uint64_t sums,
    uint64_t maxima, uint64_t scratch, int32_t part, int32_t mode, int32_t write_lse) {
    auto* prev = reinterpret_cast<__ubuf__ float*>(previous);
    auto* tile = reinterpret_cast<__ubuf__ float*>(current);
    auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(output);
    auto* alpha = reinterpret_cast<__ubuf__ float*>(decay);
    auto* den = reinterpret_cast<__ubuf__ float*>(sums);
    auto* peak = reinterpret_cast<__ubuf__ float*>(maxima);
    auto* inv = reinterpret_cast<__ubuf__ float*>(scratch);
    if (mode == 0) {
        FinishCsaPvHalf<bfloat16_t, true, false>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, false);
    } else if (mode == 1) {
        FinishCsaPvHalf<bfloat16_t, true, true>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, write_lse != 0);
    } else {
        FinishCsaPvHalf<bfloat16_t, false, true>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, write_lse != 0);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_half_f16(
    uint64_t previous, uint64_t current, uint64_t output, uint64_t decay, uint64_t sums,
    uint64_t maxima, uint64_t scratch, int32_t part, int32_t mode, int32_t write_lse) {
    auto* prev = reinterpret_cast<__ubuf__ float*>(previous);
    auto* tile = reinterpret_cast<__ubuf__ float*>(current);
    auto* out = reinterpret_cast<__ubuf__ half*>(output);
    auto* alpha = reinterpret_cast<__ubuf__ float*>(decay);
    auto* den = reinterpret_cast<__ubuf__ float*>(sums);
    auto* peak = reinterpret_cast<__ubuf__ float*>(maxima);
    auto* inv = reinterpret_cast<__ubuf__ float*>(scratch);
    if (mode == 0) {
        FinishCsaPvHalf<half, true, false>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, false);
    } else if (mode == 1) {
        FinishCsaPvHalf<half, true, true>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, write_lse != 0);
    } else {
        FinishCsaPvHalf<half, false, true>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, write_lse != 0);
    }
}

"""


@tla.extern(source=_CSA_PV_SOURCE, name="csa_finish_pv")
def _csa_finish_pv(
    running: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    tile: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub], mode: tla.Int32,
) -> None: ...


@tla.extern(source=_CSA_PV_SOURCE, name="csa_finish_pv_f16")
def _csa_finish_pv_f16(
    running: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    tile: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    output: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub], mode: tla.Int32,
) -> None: ...


@tla.jit
def _csa_pv_rows(
    bufs, source, rows, slot, dtype, add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool], emit_lse: tla.Constexpr[bool] = False,
):
    mode = (1 if add_previous else 3) + int(emit_lse) if write_output else 0
    if dtype == tla.Float16:
        _csa_finish_pv_f16(
            bufs.ub_o, source, bufs.ub_o16, _dm(bufs, rows, slot).ptr, _sum(bufs, rows, slot).ptr,
            _max(bufs, rows, slot).ptr, bufs.ub_pv_stats, tla.as_numeric(mode),
        )
    else:
        _csa_finish_pv(
            bufs.ub_o, source, bufs.ub_o16, _dm(bufs, rows, slot).ptr, _sum(bufs, rows, slot).ptr,
            _max(bufs, rows, slot).ptr, bufs.ub_pv_stats, tla.as_numeric(mode),
        )


@tla.jit
def _csa_pv_update(
    sync, bufs, out, lse, task, m, rows, slot, dtype, first_tile, write_output, bypass_cache,
    emit_lse: tla.Constexpr[bool],
):
    with tla.vector():
        output_lock = sync.m_o16
        _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        if write_output:
            output_lock.lock(pipe=tla.pipes.VECTOR)
            if first_tile:
                _csa_pv_rows(bufs, bufs.ub_o, rows, slot, dtype, False, True, emit_lse)
            else:
                _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, dtype, True, True, emit_lse)
            output_lock.unlock(pipe=tla.pipes.VECTOR)
        elif not first_tile:
            _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, dtype, True, False)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        if write_output:
            sub = tla.arch.sub_block_idx()
            row = task * m + sub * rows
            layout = tla.make_layout_with_tag((rows, HEAD_DIM), dtype, tla.arch.RowMajor)
            gm = tla.make_tensor(out.ptr + row * HEAD_DIM, layout)
            ub = tla.make_tensor(bufs.ub_o16, layout)
            output_lock.lock(pipe=tla.pipes.MTE3)
            if bypass_cache:
                tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.DISABLE)
            else:
                tla.copy(gm, ub)
            if emit_lse:
                ld = _vector_layout(rows, 1)
                gm_lse = tla.make_tensor(lse.ptr + row, ld)
                tla.copy(gm_lse, _stats(bufs.ub_pv_stats + VL, rows))
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.extern(source=_CSA_PV_SOURCE, name="csa_finish_pv_half")
def _csa_finish_pv_half(
    previous: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    current: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    peak: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub], part: tla.Int32, mode: tla.Int32,
    write_lse: tla.Int32,
) -> None: ...


@tla.extern(source=_CSA_PV_SOURCE, name="csa_finish_pv_half_f16")
def _csa_finish_pv_half_f16(
    previous: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    current: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    peak: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub], part: tla.Int32, mode: tla.Int32,
    write_lse: tla.Int32,
) -> None: ...


_CSA_PV_TERMINAL_SOURCE = _CSA_PV_SOURCE.replace(
    '    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();\n}\n\nextern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_half(',
    '    if (!Output) {\n        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();\n    }\n}\n\nextern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_half(',
)


@tla.extern(source=_CSA_PV_TERMINAL_SOURCE, name="csa_finish_pv_half")
def _csa_finish_pv_half_terminal(
    previous: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    current: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    peak: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub], part: tla.Int32, mode: tla.Int32,
    write_lse: tla.Int32,
) -> None: ...


@tla.extern(source=_CSA_PV_TERMINAL_SOURCE, name="csa_finish_pv_half_f16")
def _csa_finish_pv_half_terminal_f16(
    previous: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    current: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    peak: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub], part: tla.Int32, mode: tla.Int32,
    write_lse: tla.Int32,
) -> None: ...


@tla.jit
def _csa_consume_pv_half(
    sync, bufs, out, lse, task, m, rows, slot, dtype, part, first, last, emit_lse, free_flag,
    ready_flag, stream_output: tla.Constexpr[bool] = False, early_lse: tla.Constexpr[bool] = False,
    terminal_output_event: tla.Constexpr[bool] = False,
    bypass_output_cache: tla.Constexpr[bool] = True,
):
    with tla.vector():
        output_lock = sync.m_o16
        _wait_both_aiv(ready_flag, tla.pipes.VECTOR)
        if last or not first:
            current = bufs.ub_o if first else bufs.ub_otmp_full + part * rows * (HEAD_DIM // 2)
            mode = 2 if first else 1 if last else 0
            acquire_output = last and part == 0 if stream_output else last
            if acquire_output:
                output_lock.lock(pipe=tla.pipes.VECTOR)
            if terminal_output_event:
                if dtype == tla.Float16:
                    _csa_finish_pv_half_terminal_f16(
                        bufs.ub_o, current, bufs.ub_o16, _dm(bufs, rows, slot).ptr,
                        _sum(bufs, rows, slot).ptr, _max(bufs, rows, slot).ptr, bufs.ub_pv_stats, part,
                        mode, tla.as_numeric(int(emit_lse)),
                    )
                else:
                    _csa_finish_pv_half_terminal(
                        bufs.ub_o, current, bufs.ub_o16, _dm(bufs, rows, slot).ptr,
                        _sum(bufs, rows, slot).ptr, _max(bufs, rows, slot).ptr, bufs.ub_pv_stats, part,
                        mode, tla.as_numeric(int(emit_lse)),
                    )
            else:
                if dtype == tla.Float16:
                    _csa_finish_pv_half_f16(
                        bufs.ub_o, current, bufs.ub_o16, _dm(bufs, rows, slot).ptr,
                        _sum(bufs, rows, slot).ptr, _max(bufs, rows, slot).ptr, bufs.ub_pv_stats, part,
                        mode, tla.as_numeric(int(emit_lse)),
                    )
                else:
                    _csa_finish_pv_half(
                        bufs.ub_o, current, bufs.ub_o16, _dm(bufs, rows, slot).ptr,
                        _sum(bufs, rows, slot).ptr, _max(bufs, rows, slot).ptr, bufs.ub_pv_stats, part,
                        mode, tla.as_numeric(int(emit_lse)),
                    )
            release_output = last and part == 1 if stream_output else last
            if release_output:
                output_lock.unlock(pipe=tla.pipes.VECTOR)
        _set_both_aiv(free_flag, tla.pipes.VECTOR)
        if stream_output and part == 0 and last:
            left_row = task * m + tla.arch.sub_block_idx() * rows
            _signal_pipe(sync.lse_v_mte3)
            if emit_lse and early_lse:
                early_lse_layout = _vector_layout(rows, 1)
                tla.copy(
                    tla.make_tensor(lse.ptr + left_row, early_lse_layout),
                    _stats(bufs.ub_pv_stats + VL, rows),
                )
            left_layout = _matrix_layout(rows, HEAD_DIM // 2, HEAD_DIM, 1)
            tla.copy(
                tla.make_tensor(out.ptr + left_row * HEAD_DIM, left_layout),
                tla.make_tensor(bufs.ub_o16, left_layout),
                cache_policy=tla.params.CachePolicy.DISABLE if bypass_output_cache else tla.params.CachePolicy.NORMAL,
            )
        if part == 1 and last:
            row = task * m + tla.arch.sub_block_idx() * rows
            if stream_output:
                output_lock.lock(pipe=tla.pipes.MTE3)
                layout = _matrix_layout(rows, HEAD_DIM // 2, HEAD_DIM, 1)
                tla.copy(
                    tla.make_tensor(out.ptr + row * HEAD_DIM + HEAD_DIM // 2, layout),
                    tla.make_tensor(bufs.ub_o16 + HEAD_DIM // 2, layout),
                    cache_policy=tla.params.CachePolicy.DISABLE
                    if bypass_output_cache
                    else tla.params.CachePolicy.NORMAL,
                )
            else:
                layout = tla.make_layout_with_tag((rows, HEAD_DIM), dtype, tla.arch.RowMajor)
                output_lock.lock(pipe=tla.pipes.MTE3)
                tla.copy(
                    tla.make_tensor(out.ptr + row * HEAD_DIM, layout),
                    tla.make_tensor(bufs.ub_o16, layout),
                    cache_policy=tla.params.CachePolicy.DISABLE
                    if bypass_output_cache
                    else tla.params.CachePolicy.NORMAL,
                )
            if emit_lse and (not early_lse):
                ld = _vector_layout(rows, 1)
                tla.copy(
                    tla.make_tensor(lse.ptr + row, ld), _stats(bufs.ub_pv_stats + VL, rows),
                )
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def process_vec2_seg(sync, bufs, seg, m, rows, dtype_in, fresh=0, slot_dm=0):
    with tla.vector():
        # Keep the arch query call and silence the unused-local check.
        sub = tla.arch.sub_block_idx()  # noqa: F841
        ub_o = _matrix_tensor(bufs.ub_o, rows, HEAD_DIM, HEAD_DIM, 1)
        ub_dm = _dm(bufs, rows, slot_dm)
        ub_otmp = _matrix_tensor(bufs.ub_otmp_full, rows, HEAD_DIM, HEAD_DIM, 1)
        if seg == 0:
            _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            if fresh:
                for r in tla.range(rows):
                    for c in tla.range(D_CHUNK // VL):
                        col = seg * (D_CHUNK // VL) + c
                        dst = _matrix_view(ub_o, r, col, 1, VL)
                        ot = _matrix_view(ub_otmp, r, col, 1, VL)
                        dst.store(ot.load(), mask=preg)
            else:
                for r in tla.range(rows):
                    dm = _vector_view(ub_dm, r, 1).load(params=brc)
                    for c in tla.range(D_CHUNK // VL):
                        col = seg * (D_CHUNK // VL) + c
                        dst = _matrix_view(ub_o, r, col, 1, VL)
                        ot = _matrix_view(ub_otmp, r, col, 1, VL)
                        acc = dst.load()
                        acc = tla.mul(acc, dm, mask=preg)
                        acc = tla.add(acc, ot.load(), mask=preg)
                        dst.store(acc, mask=preg)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        if seg == 3:
            _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


@tla.jit
def process_vec2_seg_wide(
    sync, bufs, seg: tla.Constexpr[int], m, rows, dtype_in, out_tensor, task, slot_sum=0,
    free0=None, free1=None, ready0=None, ready1=None,
):
    """Normalize, cast and store one PV segment for the wide-M SWA path."""
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        if tla.const_expr(seg % 2 == 0):
            ub_seg = _matrix_tensor(bufs.ub_otmp_full, rows, D_CHUNK, D_CHUNK, 1)
            _wait_both_aiv(ready0, tla.pipes.VECTOR)
        else:
            ub_seg = _matrix_tensor(bufs.ub_otmp_full + rows * D_CHUNK, rows, D_CHUNK, D_CHUNK, 1)
            _wait_both_aiv(ready1, tla.pipes.VECTOR)
        ub_o16 = _matrix_tensor(bufs.ub_o16, rows, D_CHUNK, D_CHUNK, 1, tla.arch.RowMajor)
        ub_sum = _sum(bufs, rows, slot_sum)
        sync.m_o16.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            preg_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype_in)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            cast_zero = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            for rf in tla.range(rows):
                denf = _vector_view(ub_sum, rf, 1).load(params=brc)
                for cf in tla.range(D_CHUNK // VL):
                    srcf = _matrix_view(ub_seg, rf, cf, 1, VL)
                    d16f = _matrix_view(ub_o16, rf, cf, 1, VL)
                    d16f.store(
                        tla.div(srcf.load(), denf, mask=preg).to(dtype_in, cast_zero, mask=preg),
                        pack_store, mask=preg_b16,
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_o16.unlock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(seg % 2 == 0):
            _set_both_aiv(free0, tla.pipes.VECTOR)
        else:
            _set_both_aiv(free1, tla.pipes.VECTOR)
        sync.m_o16.lock(pipe=tla.pipes.MTE3)
        gm_o = tla.make_tensor(
            out_tensor.ptr + task * (m * HEAD_DIM) + sub * rows * HEAD_DIM + seg * D_CHUNK,
            _matrix_layout(rows, D_CHUNK, HEAD_DIM, 1, tla.arch.RowMajor),
        )
        tla.copy(gm_o, ub_o16)
        sync.m_o16.unlock(pipe=tla.pipes.MTE3)


def _bc_rows8(rows):
    return (rows + 7) // 8 * 8


@tla.jit
def bmm2_data_copy_out(
    sync, bufs, out_tensor, task, m, rows, dtype_in, row_base=None, valid_rows=None, odd_mode=0,
    slot_sum=0, fresh_from_cube=False,
):
    c0 = 0
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        if fresh_from_cube:
            _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        ub_o = _matrix_tensor(
            bufs.ub_otmp_full if fresh_from_cube else bufs.ub_o, rows, HEAD_DIM, HEAD_DIM, 1,
        )
        ub_o16 = tla.make_tensor(
            bufs.ub_o16, tla.make_layout_with_tag((rows, HEAD_DIM), dtype_in, tla.arch.RowMajor),
        )
        ub_sum = _sum(bufs, rows, slot_sum)
        sync.m_o16.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            preg_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype_in)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            cast_zero = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            for rf in tla.range(rows):
                denf = _vector_view(ub_sum, rf, 1).load(params=brc)
                for cf in tla.range(HEAD_DIM // VL):
                    srcf = _matrix_view(ub_o, rf, cf, 1, VL)
                    d16f = _matrix_view(ub_o16, rf, cf, 1, VL)
                    d16f.store(
                        tla.div(srcf.load(), denf, mask=preg).to(dtype_in, cast_zero, mask=preg),
                        pack_store, mask=preg_b16,
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_o16.unlock(pipe=tla.pipes.VECTOR)
        if fresh_from_cube:
            _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        sync.m_o16.lock(pipe=tla.pipes.MTE3)
        if odd_mode == 0:
            if sub * rows < m:
                gm_o = tla.make_tensor(
                    out_tensor.ptr + task * (m * HEAD_DIM) + sub * rows * HEAD_DIM,
                    tla.make_layout_with_tag((rows, HEAD_DIM), dtype_in, tla.arch.RowMajor),
                )
                if fresh_from_cube:
                    tla.copy(gm_o, ub_o16, cache_policy=tla.params.CachePolicy.DISABLE)
                else:
                    tla.copy(gm_o, ub_o16)
        else:
            n_rows = valid_rows - sub * rows
            if n_rows > rows:
                n_rows = tla.as_numeric(rows)
            if n_rows < 0:
                n_rows = tla.as_numeric(0)
            for r in tla.range(n_rows):
                gm_r = tla.make_tensor(
                    out_tensor.ptr + (row_base + sub * rows + r) * HEAD_DIM,
                    tla.make_layout_with_tag((1, HEAD_DIM), dtype_in, tla.arch.RowMajor),
                )
                src_r = _matrix_view(ub_o16, r, c0, 1, HEAD_DIM)
                tla.copy(gm_r, src_r)
        sync.m_o16.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def lse_copy_out(sync, bufs, lse_tensor, task, m, rows, slot=0, row_base=None, valid_rows=None):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        ub_max = _max(bufs, rows, slot)
        ub_sum = _sum(bufs, rows, slot)
        ub_lse = _dm(bufs, rows, slot)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            for r in tla.range(rows):
                s = _vector_view(ub_sum, r, 1).load(params=brc)
                mx = _vector_view(ub_max, r, 1).load(params=brc)
                val = tla.add(tla.log(s, mask=preg), mx, mask=preg)
                _vector_view(ub_lse, r, 1).store(
                    val,
                    params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        _signal_pipe(sync.lse_v_mte3)
        base = task * m if row_base is None else row_base
        if valid_rows is None and m % 2 == 0:
            gm_lse = _vector_tensor(lse_tensor.ptr + base + sub * rows, rows, 1)
            tla.copy(gm_lse, ub_lse)
        else:
            n_rows = (m if valid_rows is None else valid_rows) - sub * rows
            if n_rows > rows:
                n_rows = tla.as_numeric(rows)
            if n_rows < 0:
                n_rows = tla.as_numeric(0)
            for r in tla.range(n_rows):
                gm_r = _vector_tensor(lse_tensor.ptr + base + sub * rows + r, 1, 1)
                src_r = _vector_view(ub_lse, r, 1)
                tla.copy(gm_r, src_r)
        _signal_pipe(sync.lse_mte3_v)


_PAIR_ELEM_BYTES = 2
# Paired-address sentinel: two row offsets are packed as lo | hi << 30.
_PAIR_ADDR_HI = 1073741824


class TraceFidelityError(RuntimeError):
    pass


_TRACE_OWNER = None
_TRACE_GSPLIT = 0
_TRACE_PAIRED = False
_TRACE_STAGE = False
_TRACE_QUARTER = False
_TRACE_SLOTS = 0
_TRACE_EMITS = 0


def configure_trace(g_split, share_stage, share_quarter, kv_slots, owner):
    global _TRACE_OWNER, _TRACE_GSPLIT, _TRACE_PAIRED
    global _TRACE_STAGE, _TRACE_QUARTER, _TRACE_SLOTS, _TRACE_EMITS
    _TRACE_OWNER = None
    _TRACE_GSPLIT = 0
    _TRACE_PAIRED = False
    _TRACE_STAGE = False
    _TRACE_QUARTER = False
    _TRACE_SLOTS = 0
    _TRACE_EMITS = 0
    if g_split not in (1, 2):
        raise TraceFidelityError(f"[{owner}] 拒绝编译：g_split={g_split}，本工程只定义 1/2 两类配对语义")
    paired = g_split == 2
    if not paired and (share_stage or share_quarter):
        raise TraceFidelityError(
            f"[{owner}] 拒绝编译：共享槽臂在 g_split={g_split} 下被请求（share_stage={share_stage}, share_quarter={share_quarter}）。共享暂存要求相邻两核处理同一 token：g_split=1 时发射会把每核 4 个 AIV 的写入裁成 1/4 行，并把槽环撑到跨核别名（F45：《#044 bit 1.0→0.0019》）。若确需在 g_split=1 下共享，必须先单独实现配平与槽环，不得复用本机制。"
        )
    if share_quarter and (not share_stage):
        raise TraceFidelityError(f"[{owner}] 拒绝编译：象限切分依赖共享暂存（share_quarter=True 而 share_stage=False）")
    _TRACE_OWNER = owner
    _TRACE_GSPLIT = g_split
    _TRACE_PAIRED = paired
    _TRACE_STAGE = bool(share_stage) and paired
    _TRACE_QUARTER = bool(share_quarter) and paired
    _TRACE_SLOTS = kv_slots * 2 if _TRACE_STAGE else kv_slots


def require_configured(site):
    if _TRACE_OWNER is None:
        raise TraceFidelityError(f"{site} 调用方未调用 configure_trace：共用本 gather 的 kernel 必须在体首声明配对意图")


def require_share(site):
    global _TRACE_EMITS
    if not (_TRACE_PAIRED and _TRACE_STAGE):
        raise TraceFidelityError(
            f"[{_TRACE_OWNER or '未配置'}] {site}: 共享槽路径在非配对/未开臂实例中被追踪（paired={_TRACE_PAIRED}, stage={_TRACE_STAGE}）"
        )
    _TRACE_EMITS += 1




_PAIR_SOURCE = r"""
#include <cstdint>
#include "kernel_operator.h"

extern "C" {

// 与 OT CopyInKvSparse 合并分支同形（blockCount=2 / dstStride=0 / 运行期 srcStride）。
// 按**字节**视图实现：OT 侧 KV_T 是模板（csa 族 fp16、稠密路径 bf16），
// 两者 blockLen 都是 dSizeVInput*sizeof(KV_T) 字节；用 uint8 视图 + 字节长度
// 可让同一份 extern 覆盖两种 dtype，发出的 DataCopyPad 描述符逐字段相同。
[aicore] __attribute__((always_inline)) void tla_pair_gm_to_ub(
    uint64_t src_gm_addr, uint64_t dst_ub_addr, int64_t block_len_bytes,
    int64_t src_stride_bytes, int64_t dst_byte_off, int64_t block_count) {
  AscendC::DataCopyExtParams intri;
  // OT：主路径 blockCount=2；尾块只剩首行时 blockCount=1（off1=-1）
  intri.blockCount = static_cast<uint32_t>(block_count);
  intri.blockLen = static_cast<uint32_t>(block_len_bytes);
  intri.dstStride = 0;
  intri.srcStride = src_stride_bytes;  // dav-c310: int64_t 字段
  AscendC::DataCopyPadExtParams<uint8_t> padParams;
  padParams.isPad = true;
  padParams.leftPadding = 0;
  padParams.rightPadding = 0;   // blockLen（一行 dSizeVInput*sizeof(KV_T)）已 32B 对齐
  padParams.paddingValue = 0;
  AscendC::LocalTensor<uint8_t> dst(
      AscendC::TPosition::VECCALC,
      static_cast<uint32_t>(dst_ub_addr) + static_cast<uint32_t>(dst_byte_off),
      static_cast<uint32_t>(block_len_bytes));
  AscendC::GlobalTensor<uint8_t> src;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(src_gm_addr),
                      static_cast<uint32_t>(block_len_bytes));
  AscendC::DataCopyPad(dst, src, intri, padParams);
}

}
"""


@tla.extern(source=_PAIR_SOURCE, name="tla_pair_gm_to_ub")
def pair_gm_to_ub(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst_base: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], block_len_bytes: tla.Int64,
    src_stride_bytes: tla.Int64, dst_byte_off: tla.Int64, block_count: tla.Int64,
) -> None: ...


@tla.jit
def _gather_partition(n_rows):
    sub = tla.arch.sub_block_idx()
    first = (n_rows + 1) // 2
    if _TRACE_QUARTER:
        par = tla.arch.block_idx() % 2
        h0 = (first + 1) // 2
        h1 = first - h0
        second = n_rows - first
        s0 = (second + 1) // 2
        s1 = second - s0
        my_start = tla.as_numeric(0)
        my_rows = h0
        if sub == 1:
            my_start = h0
            my_rows = h1
        if par == 1:
            my_start = first
            my_rows = s0
            if sub == 1:
                my_start = first + s0
                my_rows = s1
    else:
        my_start = tla.as_numeric(0)
        my_rows = first
        if sub == 1:
            my_start = first
            my_rows = n_rows - first
    return (my_start, my_rows)


@tla.jit
def _chunk_span(my_start, my_rows, c):
    line0 = my_start + c * KV_UNIT
    rows_out = my_rows - c * KV_UNIT
    if rows_out > KV_UNIT:
        rows_out = tla.as_numeric(KV_UNIT)
    if rows_out < 0:
        rows_out = tla.as_numeric(0)
    return line0, rows_out


@tla.jit
def _stage_chunk_out(ub_kv, ws, ws_base, slot, slot_stride, line0, rows_out, buffer_free):
    gm_chunk = _matrix_tensor(
        ws.ptr + ws_base + slot * slot_stride + line0 * HEAD_DIM, rows_out, HEAD_DIM, HEAD_DIM, 1,
        tla.arch.RowMajor,
    )
    tla.copy(gm_chunk, _matrix_view(ub_kv, 0, 0, rows_out, HEAD_DIM))
    tla.set_flag(buffer_free)


@tla.jit
def _stage_indexed_kv_chunk(
    tile_buffer, buffer_free, tile_ready, rows_out, line0, idx, pa_block_size, n_rows, row_base,
    block_table, base_line, pa_stride, kv_tensor, ws_base, slot, slot_stride, token_row, width,
    bt_seq, bt_max, ws, topk_value_mode=1,
):
    ub_kv = _matrix_tensor(tile_buffer, KV_UNIT, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.wait_flag(buffer_free)
    for i in static_range(KV_UNIT):
        line = line0 + i
        if line > n_rows - 1:
            line = n_rows - 1
        if line < 0:
            line = 0
        src = idx[token_row * width + base_line + line]
        if src < 0:
            src = 0
        row_off = (row_base + src) * HEAD_DIM
        if pa_block_size > 0:
            blk = src // pa_block_size
            off = src - blk * pa_block_size
            phys = blk
            if topk_value_mode != 2:
                phys = block_table[bt_seq * bt_max + blk]
            if phys < 0:
                phys = 0
            row_off = phys * pa_stride + off * HEAD_DIM
        else:
            row_off = (row_base + src) * HEAD_DIM
        gm_row = _matrix_tensor(kv_tensor.ptr + row_off, 1, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
        tla.copy(_matrix_view(ub_kv, i, 0, 1, HEAD_DIM), gm_row)
    _signal_pipe(tile_ready)
    _stage_chunk_out(ub_kv, ws, ws_base, slot, slot_stride, line0, rows_out, buffer_free)


@tla.jit
def _stage_paged_kv_chunk(
    tile_buffer, buffer_free, kv_tensor, idx, token_row, width, base_line, n_rows, line0,
    block_table, bt_seq, bt_max, pa_block_size, pa_stride, pair_zero, pair_one, pair_hi, tile_ready,
    rows_out, ws_base, slot, slot_stride, ws, topk_value_mode=1,
):
    ub_kv = _matrix_tensor(tile_buffer, KV_UNIT, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.wait_flag(buffer_free)
    _pa_pairwise_fill(
        ub_kv, tile_buffer, kv_tensor, idx, token_row, width, base_line, n_rows, line0, block_table,
        bt_seq, bt_max, pa_block_size, pa_stride, topk_value_mode, pair_zero, pair_one, pair_hi,
    )
    _signal_pipe(tile_ready)
    _stage_chunk_out(ub_kv, ws, ws_base, slot, slot_stride, line0, rows_out, buffer_free)


@tla.jit
def _stage_ring_kv_chunk(
    tile_buffer, buffer_free, tile_ready, rows_out, last_row, ring_t, line0, ring_o, ws_base, slot,
    slot_stride, n_rows, ws, kv_tensor, row_base,
):
    ub_kv = _matrix_tensor(tile_buffer, KV_UNIT, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.wait_flag(buffer_free)
    for blk in static_range(KV_UNIT // 8):
        blk_base = 8 * blk
        addr_t = ()
        for ai in static_range(8):
            aline = line0 + blk_base + ai
            if aline > last_row:
                aline = last_row
            if aline < 0:
                aline = 0
            v = ring_t[ring_o + aline]
            if v < 0:
                v = 0
            addr_t = addr_t + ((row_base + v).to(tla.Int64) * tla.Int64(HEAD_DIM),)
        pair_lo = tla.Int64(HEAD_DIM)
        pair_hi = tla.Int64(_PAIR_ADDR_HI)
        pair_zero = tla.Int64(0)
        for p in static_range(4):
            row_a = blk_base + 2 * p
            off_a = addr_t[2 * p]
            off_b = addr_t[2 * p + 1]
            pair_delta = off_b - off_a
            valid_a = row_a <= n_rows - 1 - line0
            valid_b = valid_a and row_a + 1 <= n_rows - 1 - line0
            if valid_b and pair_delta >= pair_lo and (pair_delta < pair_hi):
                pair_gm_to_ub(
                    tla.recast_ptr(kv_tensor.ptr + off_a, dtype=tla.UInt8),
                    tla.recast_ptr(tile_buffer, dtype=tla.UInt8), HEAD_DIM * _PAIR_ELEM_BYTES,
                    pair_delta * tla.Int64(_PAIR_ELEM_BYTES) - tla.Int64(HEAD_DIM * _PAIR_ELEM_BYTES),
                    tla.Int64(row_a * HEAD_DIM * _PAIR_ELEM_BYTES), tla.Int64(2),
                )
            elif valid_b and pair_zero - pair_delta >= pair_lo and (pair_zero - pair_delta < pair_hi):
                # 降序相邻对：DataCopyPad 的 srcStride 只能正向递增，整对拷贝会把
                # 两行写到相反的目标行；当分块尾行只保留首行（奇数量行）时就会丢行/
                # 重复行，导致结果随索引排列变化。这里按目标行序分两次单行拷贝。
                for ri in static_range(2):
                    row_off = addr_t[2 * p + ri]
                    gm_row = _matrix_tensor(
                        kv_tensor.ptr + row_off, 1, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor,
                    )
                    tla.copy(_matrix_view(ub_kv, row_a + ri, 0, 1, HEAD_DIM), gm_row)
            elif valid_b:
                for ri in static_range(2):
                    row_off = addr_t[2 * p + ri]
                    gm_row = _matrix_tensor(
                        kv_tensor.ptr + row_off, 1, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor,
                    )
                    tla.copy(_matrix_view(ub_kv, row_a + ri, 0, 1, HEAD_DIM), gm_row)
            elif valid_a:
                pair_gm_to_ub(
                    tla.recast_ptr(kv_tensor.ptr + off_a, dtype=tla.UInt8),
                    tla.recast_ptr(tile_buffer, dtype=tla.UInt8), HEAD_DIM * _PAIR_ELEM_BYTES,
                    pair_zero, tla.Int64(row_a * HEAD_DIM * _PAIR_ELEM_BYTES), tla.Int64(1),
                )
    _signal_pipe(tile_ready)
    _stage_chunk_out(ub_kv, ws, ws_base, slot, slot_stride, line0, rows_out, buffer_free)


@tla.jit
def gather_kv_rows(
    sync, bufs, ws, kv_tensor, idx, token_row, width, base_line, n_rows, row_base, slot,
    slot_stride, ws_base=0, block_table=None, bt_seq=0, bt_max=0, pa_block_size=0, pa_stride=0,
    topk_value_mode=1,
):
    require_configured("gather_kv_rows")
    if _TRACE_STAGE:
        require_share("gather_kv_rows")
    with tla.vector():
        my_start, my_rows = _gather_partition(n_rows)
        n_chunks = (my_rows + KV_UNIT - 1) // KV_UNIT
        for c in tla.range(n_chunks):
            line0, rows_out = _chunk_span(my_start, my_rows, c)
            if c % 2 == 0:
                _stage_indexed_kv_chunk(
                    bufs.ub_kv0, sync.kv_mte3_mte2_0, sync.kv_mte2_mte3_0, rows_out, line0, idx,
                    pa_block_size, n_rows, row_base, block_table, base_line, pa_stride, kv_tensor,
                    ws_base, slot, slot_stride, token_row, width, bt_seq, bt_max, ws,
                    topk_value_mode,
                )
            else:
                _stage_indexed_kv_chunk(
                    bufs.ub_kv1, sync.kv_mte3_mte2_1, sync.kv_mte2_mte3_1, rows_out, line0, idx,
                    pa_block_size, n_rows, row_base, block_table, base_line, pa_stride, kv_tensor,
                    ws_base, slot, slot_stride, token_row, width, bt_seq, bt_max, ws,
                    topk_value_mode,
                )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def gather_kv_rows_pa_pairwise(
    sync, bufs, ws, kv_tensor, idx, token_row, width, base_line, n_rows, slot, slot_stride,
    ws_base=0, block_table=None, bt_seq=0, bt_max=0, pa_block_size=0, pa_stride=0,
    topk_value_mode=1,
):
    require_configured("gather_kv_rows_pa_pairwise")
    if _TRACE_STAGE:
        require_share("gather_kv_rows_pa_pairwise")
    with tla.vector():
        my_start, my_rows = _gather_partition(n_rows)
        n_chunks = (my_rows + KV_UNIT - 1) // KV_UNIT
        pair_zero = tla.Int64(0)
        pair_one = tla.Int64(1)
        pair_hi = tla.Int64(_PAIR_ADDR_HI)
        for c in tla.range(n_chunks):
            line0, rows_out = _chunk_span(my_start, my_rows, c)
            if c % 2 == 0:
                _stage_paged_kv_chunk(
                    bufs.ub_kv0, sync.kv_mte3_mte2_0, kv_tensor, idx, token_row, width, base_line,
                    n_rows, line0, block_table, bt_seq, bt_max, pa_block_size, pa_stride, pair_zero,
                    pair_one, pair_hi, sync.kv_mte2_mte3_0, rows_out, ws_base, slot, slot_stride,
                    ws, topk_value_mode,
                )
            else:
                _stage_paged_kv_chunk(
                    bufs.ub_kv1, sync.kv_mte3_mte2_1, kv_tensor, idx, token_row, width, base_line,
                    n_rows, line0, block_table, bt_seq, bt_max, pa_block_size, pa_stride, pair_zero,
                    pair_one, pair_hi, sync.kv_mte2_mte3_1, rows_out, ws_base, slot, slot_stride,
                    ws, topk_value_mode,
                )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)






@tla.jit
def _pa_pairwise_fill(
    ub_kv, ub_base, kv_tensor, idx, token_row, width, base_line, n_rows, line0, block_table, bt_seq,
    bt_max, pa_block_size, pa_stride, topk_value_mode, pair_zero, pair_one, pair_hi,
):
    for blk in static_range(KV_UNIT // 8):
        blk_base = 8 * blk
        addr_t = ()
        for ai in static_range(8):
            line = line0 + blk_base + ai
            if line > n_rows - 1:
                line = n_rows - 1
            src_raw = idx[token_row * width + base_line + line]
            src = src_raw
            if src < 0:
                src = 0
            blk_i = src // pa_block_size
            off_i = src - blk_i * pa_block_size
            # topk_value_mode=2：稀疏索引即物理行号，blk_i 本身就是物理页号，
            # 无需再查块表；块表仍服务窗口/密集 KV 寻址。
            phys = blk_i
            if topk_value_mode != 2:
                phys = block_table[bt_seq * bt_max + blk_i]
            if phys < 0:
                phys = 0
            off = phys * pa_stride + off_i * HEAD_DIM
            if src_raw < 0:
                off = -1
            if line0 + blk_base + ai > n_rows - 1:
                off = -1
            addr_t = addr_t + (off.to(tla.Int64),)
        for p in static_range(4):
            row_a = blk_base + 2 * p
            off0 = addr_t[2 * p]
            off1 = addr_t[2 * p + 1]
            v0 = (off0 >= pair_zero).to(tla.Int64)
            v1 = (off1 >= pair_zero).to(tla.Int64)
            if v0 + v1 > pair_zero:
                pair_delta = off1 - off0
                c_desc = (pair_delta < pair_zero).to(tla.Int64)
                pair_abs = pair_delta * (pair_one - c_desc - c_desc)
                sel = v1 * c_desc
                pair_base = off0 + sel * pair_delta
                block_count = pair_one + v1
                pair_stride = pair_abs * tla.Int64(_PAIR_ELEM_BYTES) - tla.Int64(HEAD_DIM * _PAIR_ELEM_BYTES)
                if pair_stride >= pair_zero and pair_stride < pair_hi:
                    pair_gm_to_ub(
                        tla.recast_ptr(kv_tensor.ptr + pair_base, dtype=tla.UInt8),
                        tla.recast_ptr(ub_base, dtype=tla.UInt8), HEAD_DIM * _PAIR_ELEM_BYTES,
                        pair_stride, tla.Int64(row_a * HEAD_DIM * _PAIR_ELEM_BYTES), block_count,
                    )
                else:
                    if off0 >= pair_zero:
                        gm_row_a = _matrix_tensor(
                            kv_tensor.ptr + off0, 1, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor,
                        )
                        tla.copy(_matrix_view(ub_kv, row_a, 0, 1, HEAD_DIM), gm_row_a)
                    if off1 >= pair_zero:
                        gm_row_b = _matrix_tensor(
                            kv_tensor.ptr + off1, 1, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor,
                        )
                        tla.copy(_matrix_view(ub_kv, row_a + 1, 0, 1, HEAD_DIM), gm_row_b)


@tla.jit
def gather_kv_rows_ring(
    sync, bufs, ws, kv_tensor, idx, token_row, idx_width, row_base, base_line, n_rows, slot,
    slot_stride, idx_slot, ws_base=0,
):
    require_configured("gather_kv_rows_ring")
    if _TRACE_STAGE:
        require_share("gather_kv_rows_ring")
    with tla.vector():
        my_start, my_rows = _gather_partition(n_rows)
        n_chunks = (my_rows + KV_UNIT - 1) // KV_UNIT
        a0_abs = token_row * idx_width + base_line + my_start
        rem = a0_abs - a0_abs // 8 * 8
        a0 = a0_abs - rem
        cover = n_chunks * KV_UNIT
        if cover > my_rows:
            cover = my_rows
        cover = (cover + 7) // 8 * 8
        room = idx_width - (base_line + my_start)
        if cover > room:
            cover = room
        need = rem + cover
        if n_chunks > 0:
            if idx_slot == 0:
                tla.wait_flag(sync.idx_s2m0)
            else:
                tla.wait_flag(sync.idx_s2m1)
            tla.copy(
                _vector_view(
                    _vector_tensor(
                        bufs.ub_idx_ring + idx_slot * IDX_RING_STRIDE, IDX_RING_STRIDE, 1,
                    ),
                    0,
                    need,
                ),
                _vector_tensor(idx.ptr + a0, need, 1),
            )
            if idx_slot == 0:
                _signal_pipe(sync.idx_m2s0)
            else:
                _signal_pipe(sync.idx_m2s1)
        ring_t = _vector_tensor(bufs.ub_idx_ring, IDX_RING_SLOTS * IDX_RING_STRIDE, 1)
        ring_o = idx_slot * IDX_RING_STRIDE + rem - my_start
        last_row = my_start + cover - 1
        if last_row > n_rows - 1:
            last_row = n_rows - 1
        for c in tla.range(n_chunks):
            line0, rows_out = _chunk_span(my_start, my_rows, c)
            if c % 2 == 0:
                _stage_ring_kv_chunk(
                    bufs.ub_kv0, sync.kv_mte3_mte2_0, sync.kv_mte2_mte3_0, rows_out, last_row,
                    ring_t, line0, ring_o, ws_base, slot, slot_stride, n_rows, ws, kv_tensor,
                    row_base,
                )
            else:
                _stage_ring_kv_chunk(
                    bufs.ub_kv1, sync.kv_mte3_mte2_1, sync.kv_mte2_mte3_1, rows_out, last_row,
                    ring_t, line0, ring_o, ws_base, slot, slot_stride, n_rows, ws, kv_tensor,
                    row_base,
                )
        if n_chunks > 0:
            if idx_slot == 0:
                tla.set_flag(sync.idx_s2m0)
            else:
                tla.set_flag(sync.idx_s2m1)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


KV_STAGE_STRIDE = KV_BLOCK * 512
WS_BLOCKS = 32
CSA_PRELOAD_NUM = 3


@tla.jit
def _publish_decode_partition(sync, bufs, partial, partial_stats, pair, rows, slot, nonempty):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        head_base = (pair * 2 + sub) * rows
        shape = _matrix_layout(rows, HEAD_DIM, HEAD_DIM, 1)
        stat_layout = _vector_layout(rows, 1)
        gm_o = tla.make_tensor(partial.ptr + head_base * HEAD_DIM, shape)
        gm_m = tla.make_tensor(partial_stats.ptr + 2 * head_base, stat_layout)
        gm_z = tla.make_tensor(partial_stats.ptr + 2 * head_base + rows, stat_layout)
        local_o = tla.make_tensor(bufs.ub_o, shape)
        local_m = _max(bufs, rows, slot)
        local_z = _sum(bufs, rows, slot)
        if not nonempty:
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                active, _ = tla.update_mask(rows, dtype=tla.Float32)
                zero = tla.full(0.0, dtype=tla.Float32)
                local_m.store(tla.full(MIN_F, dtype=tla.Float32), mask=active)
                local_z.store(zero, mask=active)
                for r in tla.range(rows):
                    for v in tla.range(HEAD_DIM // VL):
                        _matrix_view(local_o, r, v, 1, VL).store(zero, mask=mask)
        _signal_pipe(sync.lse_v_mte3)
        tla.copy(gm_o, local_o)
        tla.copy(gm_m, local_m)
        tla.copy(gm_z, local_z)


@tla.jit
def _merge_decode_partition(sync, bufs, partial, partial_stats, out, lse, pair, task, rows, slot, has_lse, dtype):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        head_base = (pair * 2 + sub) * rows
        shape = _matrix_layout(rows, HEAD_DIM, HEAD_DIM, 1)
        stat_layout = _vector_layout(rows, 1)
        remote_o = tla.make_tensor(bufs.ub_otmp_full, shape)
        remote_m = tla.make_tensor(bufs.ub_init_lse, stat_layout)
        remote_z = tla.make_tensor(bufs.ub_init_lse + rows, stat_layout)
        both_stats = _vector_layout(2 * rows, 1)
        gm_o = tla.make_tensor(partial.ptr + head_base * HEAD_DIM, shape)
        pv_consumed = tla.flag("decode_local_pv_consumed", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
        _signal_pipe(pv_consumed)
        tla.copy(remote_o, gm_o)
        tla.copy(
            tla.make_tensor(bufs.ub_init_lse, both_stats),
            tla.make_tensor(partial_stats.ptr + 2 * head_base, both_stats),
        )
        _signal_pipe(sync.phy_m2v)
        local_o = tla.make_tensor(bufs.ub_o, shape)
        local_m = _max(bufs, rows, slot)
        local_z = _sum(bufs, rows, slot)
        answer = tla.make_tensor(bufs.ub_o16, shape)
        log_z = _dm(bufs, rows, slot)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            mask_out = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            cast = _cast_slot(tla.params.RegSlot.ZERO)
            pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            m0 = local_m.load()
            m1 = remote_m.load()
            z0 = local_z.load()
            z1 = remote_z.load()
            mx = tla.max(m0, m1, mask=active)
            e0 = tla.exp(tla.sub(m0, mx, mask=active), mask=active)
            e1 = tla.exp(tla.sub(m1, mx, mask=active), mask=active)
            den = tla.add(tla.mul(z0, e0, mask=active), tla.mul(z1, e1, mask=active), mask=active)
            remote_m.store(tla.div(e0, den, mask=active), mask=active)
            remote_z.store(tla.div(e1, den, mask=active), mask=active)
            if has_lse:
                log_z.store(tla.add(tla.log(den, mask=active), mx, mask=active), mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            for r in tla.range(rows):
                w0 = _vector_view(remote_m, r, 1).load(params=brc)
                w1 = _vector_view(remote_z, r, 1).load(params=brc)
                for v in tla.range(HEAD_DIM // VL):
                    where = tla.make_coord(r, v)
                    a = tla.tile_view(local_o, tla.make_shape(1, VL), where).load()
                    b = tla.tile_view(remote_o, tla.make_shape(1, VL), where).load()
                    value = tla.add(tla.mul(a, w0, mask=mask), tla.mul(b, w1, mask=mask), mask=mask)
                    tla.tile_view(answer, tla.make_shape(1, VL), where).store(
                        value.to(dtype, cast, mask=mask), pack, mask=mask_out
                    )
        _signal_pipe(sync.lse_v_mte3)
        row = task * 2 * rows + sub * rows
        tla.copy(tla.make_tensor(out.ptr + row * HEAD_DIM, shape), answer)
        if has_lse:
            tla.copy(tla.make_tensor(lse.ptr + row, stat_layout), log_z)


@tla.jit
def _publish_split_kv(sync, bufs, partial, partial_stats, slot_idx, rows, slot, nonempty):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        head_base = (slot_idx * 2 + sub) * rows
        shape = _matrix_layout(rows, HEAD_DIM, HEAD_DIM, 1)
        stat_layout = _vector_layout(rows, 1)
        gm_o = tla.make_tensor(partial.ptr + head_base * HEAD_DIM, shape)
        gm_m = tla.make_tensor(partial_stats.ptr + 2 * head_base, stat_layout)
        gm_z = tla.make_tensor(partial_stats.ptr + 2 * head_base + rows, stat_layout)
        local_o = tla.make_tensor(bufs.ub_o, shape)
        local_m = _max(bufs, rows, slot)
        local_z = _sum(bufs, rows, slot)
        if not nonempty:
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                active, _ = tla.update_mask(rows, dtype=tla.Float32)
                zero = tla.full(0.0, dtype=tla.Float32)
                local_m.store(tla.full(MIN_F, dtype=tla.Float32), mask=active)
                local_z.store(zero, mask=active)
                for r in tla.range(rows):
                    for v in tla.range(HEAD_DIM // VL):
                        _matrix_view(local_o, r, v, 1, VL).store(zero, mask=mask)
        _signal_pipe(sync.lse_v_mte3)
        tla.copy(gm_o, local_o)
        tla.copy(gm_m, local_m)
        tla.copy(gm_z, local_z)


@tla.jit
def _merge_split_kv(
    sync, bufs, partial, partial_stats, out, lse, q_task, split_kv: tla.Constexpr[int],
    rows, slot, has_lse, dtype, out_task=None,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        shape = _matrix_layout(rows, HEAD_DIM, HEAD_DIM, 1)
        stat_layout = _vector_layout(rows, 1)
        both_stats = _vector_layout(2 * rows, 1)
        remote_o = tla.make_tensor(bufs.ub_otmp_full, shape)
        remote_m = tla.make_tensor(bufs.ub_init_lse, stat_layout)
        remote_z = tla.make_tensor(bufs.ub_init_lse + rows, stat_layout)
        local_o = tla.make_tensor(bufs.ub_o, shape)
        local_m = _max(bufs, rows, slot)
        local_z = _sum(bufs, rows, slot)
        answer = tla.make_tensor(bufs.ub_o16, shape)
        log_z = _dm(bufs, rows, slot)
        pv_consumed = tla.flag("decode_split_kv_consumed", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
        for p in tla.range_constexpr(split_kv - 1):
            slot_idx = q_task * (split_kv - 1) + p
            head_base = (slot_idx * 2 + sub) * rows
            gm_o = tla.make_tensor(partial.ptr + head_base * HEAD_DIM, shape)
            _signal_pipe(pv_consumed)
            tla.copy(remote_o, gm_o)
            tla.copy(
                tla.make_tensor(bufs.ub_init_lse, both_stats),
                tla.make_tensor(partial_stats.ptr + 2 * head_base, both_stats),
            )
            _signal_pipe(sync.phy_m2v)
            is_last = p == split_kv - 2
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                active, _ = tla.update_mask(rows, dtype=tla.Float32)
                m0 = local_m.load()
                m1 = remote_m.load()
                z0 = local_z.load()
                z1 = remote_z.load()
                mx = tla.max(m0, m1, mask=active)
                e0 = tla.exp(tla.sub(m0, mx, mask=active), mask=active)
                e1 = tla.exp(tla.sub(m1, mx, mask=active), mask=active)
                den = tla.add(tla.mul(z0, e0, mask=active), tla.mul(z1, e1, mask=active), mask=active)
                if is_last:
                    remote_m.store(tla.div(e0, den, mask=active), mask=active)
                    remote_z.store(tla.div(e1, den, mask=active), mask=active)
                    if has_lse:
                        log_z.store(tla.add(tla.log(den, mask=active), mx, mask=active), mask=active)
                else:
                    local_m.store(mx, mask=active)
                    local_z.store(den, mask=active)
                    remote_m.store(e0, mask=active)
                    remote_z.store(e1, mask=active)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                if is_last:
                    mask_out = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype)
                    cast = _cast_slot(tla.params.RegSlot.ZERO)
                    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                    for r in tla.range(rows):
                        w0 = _vector_view(remote_m, r, 1).load(params=brc)
                        w1 = _vector_view(remote_z, r, 1).load(params=brc)
                        for v in tla.range(HEAD_DIM // VL):
                            where = tla.make_coord(r, v)
                            a = tla.tile_view(local_o, tla.make_shape(1, VL), where).load()
                            b = tla.tile_view(remote_o, tla.make_shape(1, VL), where).load()
                            value = tla.add(tla.mul(a, w0, mask=mask), tla.mul(b, w1, mask=mask), mask=mask)
                            tla.tile_view(answer, tla.make_shape(1, VL), where).store(
                                value.to(dtype, cast, mask=mask), pack, mask=mask_out
                            )
                else:
                    for r in tla.range(rows):
                        w0 = _vector_view(remote_m, r, 1).load(params=brc)
                        w1 = _vector_view(remote_z, r, 1).load(params=brc)
                        for v in tla.range(HEAD_DIM // VL):
                            where = tla.make_coord(r, v)
                            a = tla.tile_view(local_o, tla.make_shape(1, VL), where).load()
                            b = tla.tile_view(remote_o, tla.make_shape(1, VL), where).load()
                            value = tla.add(tla.mul(a, w0, mask=mask), tla.mul(b, w1, mask=mask), mask=mask)
                            tla.tile_view(local_o, tla.make_shape(1, VL), where).store(value, mask=mask)
        _signal_pipe(sync.lse_v_mte3)
        row = (q_task if out_task is None else out_task) * 2 * rows + sub * rows
        tla.copy(tla.make_tensor(out.ptr + row * HEAD_DIM, shape), answer)
        if has_lse:
            tla.copy(tla.make_tensor(lse.ptr + row, stat_layout), log_z)


@tla.jit
def _csa_prefetch_q_half(sync, bufs, q, task, slot, finish: tla.Constexpr[bool], q_prefix_free=None):
    with tla.cube():
        if finish:
            tla.wait_flag(sync.q_l0a_free)
        elif q_prefix_free is not None:
            tla.wait_flag(q_prefix_free)
        dtype = q.ptr.dtype
        column = Q_HALF if finish else 0
        gm = _matrix_tensor(
            q.ptr + task * Q_ROWS * HEAD_DIM + column, Q_ROWS, Q_HALF, HEAD_DIM, 1,
            tla.arch.RowMajor,
        )
        target = l1_q_tensor(_q_slot_ptr(bufs, slot), dtype, Q_ROWS)
        tla.copy(target, gm, cache_policy=tla.params.CachePolicy.DISABLE)
        if finish:
            tla.set_flag(sync.q_l1_ready)


@tla.jit
def _csa_load_full_ori(sync, bufs, kv, bt, start, slot, dtype, bs, stride):
    with tla.cube():
        _k_slot_wait(sync, slot)
        dst = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        length = KV_BLOCK
        copied = tla.as_numeric(0)
        for _ in (0, 1):
            if copied < length:
                pos = start + copied
                page = pos // bs
                within = pos % bs
                real = bt[page]
                real = real if real >= 0 else 0
                remaining = length - copied
                count = bs - within
                count = count if count < remaining else remaining
                shape = tla.make_shape(HEAD_DIM, count)
                gm = tla.make_tensor(
                    kv.ptr + real * stride + within * HEAD_DIM,
                    tla.make_layout(
                        shape, tla.make_stride(1, HEAD_DIM), layoutTag=tla.arch.ColumnMajor,
                    ),
                )
                tla.copy(tla.get_tile(dst, tla.make_coord(0, copied), shape), gm)
                copied = copied + count
        _k_slot_ready_set(sync, slot)


_CSA_COPY_K_COLUMNS_SOURCE = r"""
#include "kernel_operator.h"

extern "C" [aicore] __attribute__((always_inline)) void csa_copy_k_columns(
    uint64_t dst, uint64_t src, int32_t keys, int32_t width) {
    constexpr uint64_t pitch = 128;
    constexpr uint64_t row_bytes = 512 * 2;
    set_mte2_nz_para((pitch << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(reinterpret_cast<__cbuf__ half *>(dst),
        reinterpret_cast<__gm__ half *>(src), 0, row_bytes, 0, keys, width, 0, false);
}
"""


@tla.extern(source=_CSA_COPY_K_COLUMNS_SOURCE, name="csa_copy_k_columns")
def _csa_copy_k_columns(
    dst: tla.Pointer[tla.Float16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.Float16, tla.AddressSpace.gm], keys: tla.Int32, width: tla.Int32,
) -> None: ...


@tla.jit
def _csa_load_k_head_halves(
    sync, bufs, gm, count, slot, dtype, phase0, phase1, phase0_free,
    prefix: tla.Constexpr[int] = 384, split_columns: tla.Constexpr[bool] = False,
    split_prefix: tla.Constexpr[bool] = False,
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        k_base = tla.recast_ptr(_k_slot_ptr(bufs, slot), dtype=tla.Float16)
        gm_base = tla.recast_ptr(gm, dtype=tla.Float16)
        parts = (
            (0, D_CHUNK), (D_CHUNK, D_CHUNK), (2 * D_CHUNK, D_CHUNK), (3 * D_CHUNK, D_CHUNK),
        )
        prefix_parts = (
            (0, D_CHUNK), (D_CHUNK, prefix - D_CHUNK), (prefix, HEAD_DIM - prefix),
        )
        segments = (
            prefix_parts if split_prefix else parts if split_columns else ((0, prefix), (prefix, HEAD_DIM - prefix))
        )
        for pos, width in segments:
            _csa_copy_k_columns(k_base + pos * KV_BLOCK, gm_base + pos, count, tla.as_numeric(width))
            prefix_ready = pos + width == prefix if split_columns or split_prefix else pos == 0
            if prefix_ready:
                if slot == 1:
                    tla.set_flag(phase1)
                else:
                    tla.wait_flag(phase0_free)
                    tla.set_flag(phase0)
        _k_slot_ready_set(sync, slot)


_CSA_COPY_PRIVATE_K_SOURCE = r"""
#include "kernel_operator.h"

extern "C" [aicore] __attribute__((always_inline)) void csa_copy_private_k(uint64_t dst, uint64_t src) {
    constexpr uint64_t keys = 16;
    constexpr uint64_t row_bytes = 512 * 2;
    set_mte2_nz_para((keys << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(reinterpret_cast<__cbuf__ half*>(dst),
        reinterpret_cast<__gm__ half*>(src), 0, row_bytes, 0, keys, 512, 0, false);
}
"""


@tla.extern(source=_CSA_COPY_PRIVATE_K_SOURCE, name="csa_copy_private_k")
def _csa_copy_private_k(
    dst: tla.Pointer[tla.Float16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.Float16, tla.AddressSpace.gm],
) -> None: ...


@tla.jit
def _csa_load_pair_private_rows(sync, bufs, gm, slot, ready):
    with tla.cube():
        _k_slot_wait(sync, slot)
        _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE2)
        dst = _k_slot_ptr(bufs, slot) + 3 * Q_ROWS * D_CHUNK
        _csa_copy_private_k(
            tla.recast_ptr(dst, dtype=tla.Float16), tla.recast_ptr(gm, dtype=tla.Float16),
        )
        tla.set_flag(ready)


@tla.jit
def _csa_load_staged_rows(
    sync, bufs, gm, count, slot, phase0, phase1, phase0_free, first_ready,
    alignment: tla.Constexpr[int],
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        dst = tla.recast_ptr(_k_slot_ptr(bufs, slot), dtype=tla.Float16)
        src = tla.recast_ptr(gm, dtype=tla.Float16)
        prefix = HEAD_DIM // 2
        half = ((count + 1) // 2 + (alignment - 1)) // alignment * alignment
        chunk = 2 * KV_UNIT
        _wait_both_aiv(first_ready, tla.pipes.MTE2)
        for sub in tla.range_constexpr(2):
            start = sub * half
            rows = half if sub == 0 else count - half
            first = rows if rows < chunk else chunk
            if first > 0:
                _csa_copy_k_columns(
                    dst + start * 16, src + start * HEAD_DIM, first, tla.as_numeric(prefix),
                )
        _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE2)
        for sub in tla.range_constexpr(2):
            start = sub * half + chunk
            rows = (half if sub == 0 else count - half) - chunk
            if rows > 0:
                _csa_copy_k_columns(
                    dst + start * 16, src + start * HEAD_DIM, rows, tla.as_numeric(prefix),
                )
        if slot == 1:
            tla.set_flag(phase1)
        else:
            tla.wait_flag(phase0_free)
            tla.set_flag(phase0)
        _csa_copy_k_columns(
            dst + prefix * KV_BLOCK, src + prefix, count, tla.as_numeric(HEAD_DIM - prefix),
        )
        _k_slot_ready_set(sync, slot)


@tla.jit
def _csa_copy_cyclic_ori(
    l1, kv, bt, begin, end, bs, stride, head_begin: tla.Constexpr[int],
    head_width: tla.Constexpr[int], dst_head: tla.Constexpr[int],
):
    pos = begin
    for _ in (0, 1):
        if pos < end:
            offset = pos % KV_BLOCK
            page = pos // bs
            in_page = pos % bs
            physical = bt[page]
            physical = physical if physical >= 0 else 0
            remaining = end - pos
            capacity = KV_BLOCK - offset
            count = remaining if remaining < capacity else capacity
            shape = tla.make_shape(head_width, count)
            gm_ptr = kv.ptr + physical * stride + in_page * HEAD_DIM + head_begin
            gm = tla.make_tensor(
                gm_ptr,
                tla.make_layout(shape, tla.make_stride(1, HEAD_DIM), layoutTag=tla.arch.ColumnMajor),
            )
            tla.copy(tla.get_tile(l1, tla.make_coord(dst_head, offset), shape), gm)
            pos = pos + count


@tla.jit
def _csa_load_alias_query(sync, bufs, query, task, slot, rows, borrow: tla.Constexpr[bool]):
    if tla.const_expr(borrow):
        # The prior query has copied all three aliased panels before releasing Q2.
        tla.wait_flag(sync.q_l0a_free)
    panel = Q_ROWS * D_CHUNK
    alias = _k_slot_ptr(bufs, slot)
    gm = _matrix_tensor(query.ptr + task * rows * HEAD_DIM, rows, Q_HALF, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.copy(
        l1_q_tensor(alias, query.ptr.dtype, rows), gm, cache_policy=tla.params.CachePolicy.DISABLE,
    )
    _copy_csa_query_panel(alias + 2 * panel, query, task, 3 * D_CHUNK, rows, False)
    if tla.const_expr(not borrow):
        tla.wait_flag(sync.q_l0a_free)
    _copy_csa_query_panel(bufs.l1_q, query, task, Q_HALF, rows, False)
    tla.set_flag(sync.q_l1_ready)


@tla.jit
def _csa_load_original_with_borrowed_query(
    sync, bufs, kv, bt, start, slot, bs, stride, q, task, rows, query_slot,
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        dest = l1_k_tensor(_k_slot_ptr(bufs, slot), q.ptr.dtype)
        _csa_copy_cyclic_ori(dest, kv, bt, start, start + KV_BLOCK, bs, stride, 0, HEAD_DIM, 0)
        _k_slot_ready_set(sync, slot)
        _csa_load_alias_query(sync, bufs, q, task, query_slot, rows, True)


@tla.jit
def _csa_load_cyclic_ori(
    sync, bufs, kv, bt, start, previous_end, slot, dtype, bs, stride, ori_free,
    active_head: tla.Constexpr[int] = D_CHUNK, query_panels=None, reserved_slot=False,
):
    with tla.cube():
        end = start + KV_BLOCK
        loaded = previous_end if previous_end > start else start
        dst = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        rolling = tla.make_tensor(
            bufs.l1_ori, tla.make_layout_with_tag((active_head, KV_BLOCK), dtype, tla.arch.nZ),
        )
        if not reserved_slot:
            _k_slot_wait(sync, slot)
        if tla.const_expr(query_panels is not None):
            query, task, rows, preloaded = query_panels
            if not preloaded:
                _csa_load_alias_query(sync, bufs, query, task, slot, rows, False)
        tla.wait_flag(ori_free)
        _csa_copy_cyclic_ori(rolling, kv, bt, loaded, end, bs, stride, 0, active_head, 0)
        _csa_copy_cyclic_ori(
            dst, kv, bt, start, end, bs, stride, active_head, HEAD_DIM - active_head, active_head,
        )
        _k_slot_ready_set(sync, slot)


@tla.jit
def _csa_blocked_query(
    step, task0, warm_steps, paired_prefix, pair_chunk, stripe_pairs, complete, tail_start,
):
    position = step - warm_steps
    group = position // (2 * pair_chunk)
    within = position - group * (2 * pair_chunk)
    first_pair = group * stripe_pairs + task0 * pair_chunk
    if group == complete:
        first_pair = tail_start
    task = paired_prefix + 2 * first_pair + within
    if paired_prefix and step == 0:
        task = task0
    return task


@tla.jit
def _swa_cache_sinks(sync, bufs, sinks, rows, has_sinks: tla.Constexpr[int]):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        dst = _stats(bufs.ub_sink, rows)
        if has_sinks:
            src = _stats(sinks.ptr + sub * rows, rows)
            tla.copy(dst, src)
            _signal_pipe(sync.phy_m2v)
        else:
            with tla.vec.func(mode="simd"):
                live, _ = tla.update_mask(rows, dtype=tla.Float32)
                dst.store(tla.full(MIN_F, dtype=tla.Float32), mask=live)


@tla.jit
def _csa_cache_initial_stats(sync, bufs, sinks, rows, has_sinks: tla.Constexpr[int]):
    _swa_cache_sinks(sync, bufs, sinks, rows, has_sinks)
    with tla.vector():
        base = _stats(bufs.ub_sum + 2 * rows, VL)
        with tla.vec.func(mode="simd"):
            start = tla.full(1.0 if has_sinks else 0.0, dtype=tla.Float32)
            base.store(start)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


_DECODE_RANGE_READ_AIC = r"""
#include "kernel_operator.h"
extern "C" [aicore] __attribute__((always_inline)) void refresh_decode_guard_aic(uint64_t base) {
    auto* address = reinterpret_cast<__gm__ float*>(base);
    AscendC::GlobalTensor<float> cell;
    cell.SetGlobalBuffer(address, 16);
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(cell);
}
"""
_DECODE_RANGE_READ_AIV = _DECODE_RANGE_READ_AIC.replace("refresh_decode_guard_aic", "refresh_decode_guard_aiv")


@tla.extern(source=_DECODE_RANGE_READ_AIC, name="refresh_decode_guard_aic")
def _refresh_decode_guard_aic(
    addr: tla.Pointer[tla.Float32, tla.AddressSpace.gm],
) -> None: ...


@tla.extern(source=_DECODE_RANGE_READ_AIV, name="refresh_decode_guard_aiv")
def _refresh_decode_guard_aiv(
    addr: tla.Pointer[tla.Float32, tla.AddressSpace.gm],
) -> None: ...


@tla.jit
def _store_decode_guard(guard, shared, from_vector, ready):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        view = _vector_layout(8, 1)
        out = tla.recast_ptr(shared + 8 * sub, dtype=tla.Int32)
        _signal_pipe(ready)
        tla.copy(tla.make_tensor(out, view), tla.make_tensor(guard, view))
        _set_both_aiv(from_vector, tla.pipes.MTE3)


@tla.jit
def _wait_decode_guard(shared, from_vector, to_vector):
    with tla.cube():
        _wait_both_aiv(from_vector, tla.pipes.SCALAR)
        _refresh_decode_guard_aic(shared)
        _set_both_aiv(to_vector, tla.pipes.SCALAR)
    with tla.vector():
        _wait_both_aiv(to_vector, tla.pipes.SCALAR)
        _refresh_decode_guard_aiv(shared)


@tla.jit
def _csa_init_fixed_decode(sync, bufs, sinks, rows, slot, has_sinks, guard):
    # 每个 query 只把常量 sinks 复制一次（见 _csa_decode_schedule 开头），
    # 这里仅按当前 slot 重置 max/sum，避免每 token 一次 MTE2 往返 + 排水。
    with tla.vector():
        _csa_fixed_init(
            bufs.ub_sink, _sum(bufs, rows, slot).ptr, _max(bufs, rows, slot).ptr,
            has_sinks.to(tla.Int32), guard,
        )


@tla.jit
def _csa_decode_fixed_vec1(
    sync, bufs, scale, count, slot, previous_slot, guard, dtype, single_score: tla.Constexpr[bool] = False,
):
    with tla.vector():
        rows = Q_ROWS // 2
        sub = tla.arch.sub_block_idx()
        score = _ub_s(bufs, rows, 0 if single_score else slot)
        prob = _ub_p(bufs, rows)
        maximum = _max(bufs, rows, slot)
        total = _sum(bufs, rows, slot)
        previous = _sum(bufs, rows, previous_slot)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        if dtype == tla.Float16:
            _csa_fixed_exp_f16(
                score.ptr, prob.ptr, previous.ptr, total.ptr, maximum.ptr, count, scale, guard,
            )
        else:
            _csa_fixed_exp(
                score.ptr, prob.ptr, previous.ptr, total.ptr, maximum.ptr, count, scale, guard,
            )
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        target = l1_p_tensor(bufs.l1_p + slot * Q_ROWS * KV_BLOCK, dtype, Q_ROWS)
        target_half = _matrix_view(target, sub, 0, rows, KV_BLOCK)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        tla.copy(target_half, prob)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.jit
def _csa_decode_fixed_pv(
    sync, bufs, seg: tla.Constexpr[int], k_slot, p_slot, width, first, dtype,
    compact: tla.Constexpr[bool] = False, key_columns: tla.Constexpr[int] = HEAD_DIM,
    swap_l0: tla.Constexpr[bool] = False,
):
    with tla.cube():
        m = Q_ROWS
        probs = l1_p_tensor(bufs.l1_p + p_slot * Q_ROWS * KV_BLOCK, dtype, m)
        p_slice = _matrix_view(probs, 0, 0, m, width)
        v_base = _k_slot_ptr(bufs, k_slot, key_columns) + seg * KV_BLOCK * D_CHUNK
        values = l1_v_seg_tensor(v_base, dtype)
        v_slice = _matrix_view(values, 0, 0, width, D_CHUNK)
        bank = (seg + int(swap_l0)) % 2
        a = bufs.l0a0 if bank == 0 else bufs.l0a1
        b = bufs.l0b0 if bank == 0 else bufs.l0b1
        free = sync.ab_free0 if bank == 0 else sync.ab_free1
        ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
        p_l0 = tla.make_tensor_like(a, p_slice)
        v_l0 = tla.make_tensor_like(b, v_slice)
        if compact:
            v_l0 = tla.make_tensor(b, tla.make_layout_with_tag((width, D_CHUNK), dtype, tla.arch.nZ))
        output = tla.make_tensor(
            bufs.l0c_o + seg * m * D_CHUNK,
            tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
        )
        if seg == 0:
            if first:
                tla.wait_flag(sync.o_fix_done0)
        tla.wait_flag(free)
        if seg == 0:
            tla.copy(v_l0, v_slice)
            _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
            tla.copy(p_l0, p_slice)
        else:
            if seg == 1:
                tla.copy(p_l0, p_slice)
            tla.copy(v_l0, v_slice)
        _signal_pipe(ready)
        tla.mmad(output, p_l0, v_l0, init_c=first, unit_flag=0)
        tla.set_flag(free)


@tla.jit
def _csa_decode_tiled_pv(
    sync, bufs, k_slot, p_slot, key_width, first, last, segment: tla.Constexpr[int],
    two_panels: tla.Constexpr[bool], dtype, k64: tla.Constexpr[bool] = False,
):
    with tla.cube():
        columns = HEAD_DIM // 2
        panel = KV_BLOCK // 2
        m = Q_ROWS
        probs = l1_p_tensor(bufs.l1_p + p_slot * m * KV_BLOCK, dtype, m)
        if first:
            done = sync.o_fix_done0 if segment == 0 else sync.o_fix_done1
            tla.wait_flag(done)
        v_base = _k_slot_ptr(bufs, k_slot) + segment * KV_BLOCK * columns
        values = tla.make_tensor(v_base, tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN))
        output = tla.make_tensor(
            bufs.l0c_o + segment * m * columns,
            tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
        )
        for key_panel in tla.range_constexpr(2 if two_panels else 1):
            width = panel if two_panels and key_panel == 0 else key_width - key_panel * panel
            p_src = _matrix_tile(probs, 0, key_panel * panel, m, width)
            v_src = _matrix_tile(values, key_panel * panel, 0, width, columns)
            bank = key_panel if two_panels else segment
            # Both P panels fit below the resident Q prefix in L0A0.
            # The low half of L0A1 holds the last Q panel. With 64-dim score
            # chunks the lower half of each L0A buffer is streaming Q, so the
            # second P panel moves to L0A1 (free once chunks 6/7 are consumed).
            a = (bufs.l0a0 if bank == 0 else bufs.l0a1) if tla.const_expr(k64) else (bufs.l0a0 + bank * m * panel)
            b = bufs.l0b0 if bank == 0 else bufs.l0b1
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            p_l0 = tla.make_tensor(a, tla.make_layout_with_tag((m, width), dtype, tla.arch.zN))
            v_l0 = tla.make_tensor(b, tla.make_layout_with_tag((width, columns), dtype, tla.arch.nZ))
            if tla.const_expr(k64):
                # A whole L0B buffer is overwritten, so both halves must be free.
                if bank == 0:
                    tla.wait_flag(sync.ab_free0)
                    tla.wait_flag(sync.ab_free1)
                else:
                    tla.wait_flag(sync.ab_free2)
                    tla.wait_flag(sync.ab_free3)
            else:
                tla.wait_flag(free)
            tla.copy(v_l0, v_src)
            if segment == 0 and key_panel == 0:
                _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
            if segment == 0 or not two_panels:
                tla.copy(p_l0, p_src)
            if tla.const_expr(k64):
                _signal_pipe(sync.ab_ready0 if bank == 0 else sync.ab_ready2)
                _signal_pipe(sync.ab_ready1 if bank == 0 else sync.ab_ready3)
            else:
                _signal_pipe(ready)
            final_panel = not two_panels or key_panel == 1
            unit = 3 if final_panel and last else 2
            tla.mmad(output, p_l0, v_l0, init_c=first and key_panel == 0, unit_flag=unit)
            if tla.const_expr(k64):
                if bank == 0:
                    tla.set_flag(sync.ab_free0)
                    tla.set_flag(sync.ab_free1)
                else:
                    tla.set_flag(sync.ab_free2)
                    tla.set_flag(sync.ab_free3)
            else:
                tla.set_flag(free)


@tla.jit
def _decode_raw_banks(bufs, record_bytes: tla.Constexpr[int] = REC_BYTES):
    # The fixed pass accumulates PV in L0C and writes it to ub_o.
    # Its drained input buffers can share ub_otmp_full with the online replay.
    workspace = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt8)
    chunk_bytes = 32 * record_bytes
    return (
        workspace, workspace + chunk_bytes, workspace + 2 * chunk_bytes,
        workspace + 3 * chunk_bytes,
    )


@tla.jit
def _preload_decode_indices(sync, bufs, idx, bt, seq, table_pages, base, count,
                            page=1, physical_mode=0, copy_bt=True):
    # Stage a whole task's sparse indices and block table once.  Every later
    # tile then reads them straight from UB, so no per-tile MTE2 drain is
    # needed and the scalar address loop overlaps the previous gather.
    with tla.vector():
        if count > 0:
            view = _vector_layout((count + 7) // 8 * 8, 1)
            tla.copy(tla.make_tensor(bufs.ub_phy_idx, view),
                     tla.make_tensor(idx.ptr + base, view))
            if not bufs.bt_in_gm and copy_bt:
                bt_view = _vector_layout(table_pages, 1)
                tla.copy(tla.make_tensor(bufs.ub_phy_bt, bt_view),
                         tla.make_tensor(bt.ptr + seq * table_pages, bt_view))
            _signal_pipe(sync.idx_m2s0)
            # 整任务索引已驻 UB：一次性用 Vector 批量算出各 tile 半块的逻辑
            # 行号（Pow2 page + UB 块表），后续 gather 直接读行号，避免每 tile
            # 的 V->S 同步阻塞 pack 向量流水。
            if bufs.ub_pow2_rows is not None:
                shift = (
                    int(page).bit_length() - 1
                    if int(page) & (int(page) - 1) == 0 else 0
                )
                if shift > 0 and (not bufs.bt_in_gm or physical_mode == 1):
                    mask = int(page) - 1
                    n_tiles = (count + KV_BLOCK - 1) // KV_BLOCK
                    sub = tla.arch.sub_block_idx()
                    for t in tla.range(n_tiles):
                        col = t * KV_BLOCK
                        valid = count - col
                        valid = valid if valid < KV_BLOCK else tla.as_numeric(KV_BLOCK)
                        half = (valid + 15) // 16 * 8
                        first = sub * half
                        cnt = valid - first
                        cnt = cnt if cnt < half else half
                        if cnt > 0:
                            _precompute_pow2_rows(
                                bufs.ub_phy_idx + col + first,
                                bufs.ub_phy_bt,
                                bufs.ub_pow2_rows + t * (KV_BLOCK // 2),
                                cnt, shift, mask, physical_mode,
                            )
                    tla.set_flag(sync.phy_vs)


@tla.jit
def _prefetch_decode_half(
    sync, bufs, kv, indices, table, table_pages, page, offset, leaf, valid, sparse, left, right,
    slot_lock, fp4: tla.Constexpr[bool] = False, idx_ub=0, copy_idx: tla.Constexpr[bool] = True,
    record_bytes: tla.Constexpr[int] = REC_BYTES,
    topk_value_mode: tla.Constexpr[int] = 1,
    page_stride: tla.Constexpr[int] = 0,
):
    half = (valid + 15) // 16 * 8
    first = tla.arch.sub_block_idx() * half
    count = valid - first
    count = count if count < half else half
    count = count if count > 0 else 0
    source = tla.recast_ptr(kv.ptr, dtype=tla.UInt8)
    index_ptr = bufs.ub_phy_idx
    if sparse:
        # The index/block-table staging touches only this AIV's own UB, so issue
        # it (and its MTE2 drain) before taking the raw-record bank lock: the
        # copy then overlaps the wait for the other bank's consumer.
        if tla.const_expr(copy_idx):
            if count > 0:
                view = _vector_layout((count + 7) // 8 * 8, 1)
                src = tla.make_tensor(indices.ptr + offset + first, view)
                tla.copy(tla.make_tensor(bufs.ub_phy_idx, view), src)
                if tla.const_expr(fp4) and not bufs.bt_in_gm:
                    bt_view = _vector_layout(table_pages, 1)
                    tla.copy(tla.make_tensor(bufs.ub_phy_bt, bt_view),
                             tla.make_tensor(table, bt_view))
                _signal_pipe(sync.idx_m2s0)
        else:
            index_ptr = bufs.ub_phy_idx + idx_ub + first
    slot_lock.lock(pipe=tla.pipes.MTE2)
    if sparse:
        if count > 0:
            count0 = count if count < 32 else 32
            shift = int(page).bit_length() - 1 if int(page) & (int(page) - 1) == 0 else 0
            mask = int(page) - 1
            scratch = tla.recast_ptr(bufs.ub_ori_scale, dtype=tla.Int32)
            precomp_on = 0
            if tla.const_expr(fp4) and tla.const_expr(not copy_idx) and bufs.ub_pow2_rows is not None:
                if int(page) > 1 and (int(page) & (int(page) - 1)) == 0:
                    if (not bufs.bt_in_gm) or int(topk_value_mode == 2) == 1:
                        scratch = bufs.ub_pow2_rows + (idx_ub // KV_BLOCK) * (KV_BLOCK // 2)
                        precomp_on = 1
            if tla.const_expr(fp4):
                # FP4 GM 记录 288B，按 FP4_RAW_PITCH=512 写入 UB 连续 bank。
                # 块表常驻 UB，逐行寻址无需 GM load / divide。
                _gather_fp4_run_or_pairs(left, source, index_ptr, table,
                                         bufs.ub_phy_bt, count, page, shift, mask, count,
                                         FP4_RAW_PITCH, int(bufs.bt_in_gm),
                                         int(topk_value_mode == 2), scratch, precomp_on,
                                         tla.Int64(page_stride))
            else:
                # 528B ORI 记录按稀疏索引 gather：左右各 32 行（与稠密读取的
                # 32x raw-bank 切分一致）。ORI 块表页数大，直接读 GM 块表。
                _gather_ori_run_or_pairs(left, source, index_ptr, table,
                                         bufs.ub_phy_bt, count0, page, shift, mask, count0,
                                         record_bytes, 1, int(topk_value_mode == 2),
                                         scratch, precomp_on, tla.Int64(page_stride))
                if count > 32:
                    _gather_ori_run_or_pairs(right, source, index_ptr + 32, table,
                                             bufs.ub_phy_bt, count - 32, page, shift, mask,
                                             count - 32, record_bytes, 1,
                                             int(topk_value_mode == 2),
                                             scratch + 32, precomp_on, tla.Int64(page_stride))
    else:
        if tla.const_expr(fp4):
            # Dense FP4 GM 记录 288B/行，写入 UB 时按 512B 行距（与
            # convert/pack 的 in_pitch 一致），整半区块存到 `left` 连续 bank。
            _single_query_load_records32(left, source, table, leaf + first, count, page, tla.Int64(page_stride))
        else:
            rows0 = count if count < 32 else 32
            _single_query_load_ori_records(left, source, table, leaf + first, rows0, page, tla.Int64(page_stride))
            if count > 32:
                _single_query_load_ori_records(
                    right, source, table, leaf + first + 32, count - 32, page, tla.Int64(page_stride))
    slot_lock.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _prefetch_decode_tile(
    sync, bufs, banks, kv, idx, idx0, bt, seq, table_width, page, leaf, valid, sparse, bank,
    fp4: tla.Constexpr[bool] = False, idx_ub=0, copy_idx: tla.Constexpr[bool] = True,
    record_bytes: tla.Constexpr[int] = REC_BYTES,
    topk_value_mode: tla.Constexpr[int] = 1,
    page_stride: tla.Constexpr[int] = 0,
):
    with tla.vector():
        table = bt.ptr + seq * table_width
        if bank == 0:
            _prefetch_decode_half(
                sync, bufs, kv, idx, table, table_width, page, idx0, leaf, valid, sparse, banks[0],
                banks[1], sync.m_dq_rec0, fp4, idx_ub, copy_idx, record_bytes,
                topk_value_mode=topk_value_mode, page_stride=page_stride,
            )
        else:
            _prefetch_decode_half(
                sync, bufs, kv, idx, table, table_width, page, idx0, leaf, valid, sparse, banks[2],
                banks[3], sync.m_dq_rec1, fp4, idx_ub, copy_idx, record_bytes,
                topk_value_mode=topk_value_mode, page_stride=page_stride,
            )


@tla.jit
def _insert_prefetched_decode_tile(sync, bufs, valid, slot, record, slot_lock, prefix_ready, dtype,
                                   fp4: tla.Constexpr[bool] = False, is_cmp=1,
                                   record_bytes: tla.Constexpr[int] = REC_BYTES):
    half = (valid + 15) // 16 * 8
    first = tla.arch.sub_block_idx() * half
    target = _k_slot_ptr(bufs, slot)
    count = _clamp_row_count(valid - first, half)
    head = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
    head_lock = sync.m_dq_out0
    slot_lock.lock(pipe=tla.pipes.VECTOR)
    # Scale conversion touches only the raw record bank / ub_ori_scale, never
    # `head` (ub_kv1); run it before waiting for the previous tile's MTE3 to free
    # ub_kv1 so it overlaps the suffix store to L1.
    if tla.const_expr(fp4):
        if is_cmp:
            _convert_fp4_scales_batch(record, count, FP4_RAW_PITCH)
        else:
            _convert_ori_scales_batch(record, bufs.ub_ori_scale, count)
    else:
        _convert_ori_scales_batch(record, bufs.ub_ori_scale, count)
    head_lock.lock(pipe=tla.pipes.VECTOR)
    if dtype == tla.Float16:
        if tla.const_expr(fp4):
            if is_cmp:
                _pack_fp4_k_prefix_f16(head, record, count, FP4_RAW_PITCH)
            else:
                _pack_ori_decode_k_prefix_f16(head, record, bufs.ub_ori_scale, count)
        else:
            _pack_ori_decode_k_prefix_f16(head, record, bufs.ub_ori_scale, count)
    else:
        if tla.const_expr(fp4):
            if is_cmp:
                _pack_fp4_k_prefix(head, record, count, FP4_RAW_PITCH)
            else:
                _pack_ori_decode_k_prefix(head, record, bufs.ub_ori_scale, count)
        else:
            _pack_ori_decode_k_prefix(head, record, bufs.ub_ori_scale, count)
    head_lock.unlock(pipe=tla.pipes.VECTOR)
    head_lock.lock(pipe=tla.pipes.MTE3)
    _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
    l1_prefix = tla.recast_ptr(target + first * 16, dtype=tla.UInt16)
    _single_query_insert_nz(l1_prefix, head, half, KV_BLOCK, 65, _DECODE_K_PREFIX)
    head_lock.unlock(pipe=tla.pipes.MTE3)
    _set_both_aiv(prefix_ready, tla.pipes.MTE3)
    for chunk in tla.range_constexpr(2):
        offset = chunk * 32
        rows = _clamp_row_count(half - offset, 32)
        if rows > 0:
            live = _clamp_row_count(count - offset, rows)
            dst = tla.recast_ptr(bufs.ub_o16 if chunk == 0 else bufs.ub_kv1, dtype=tla.UInt16)
            lock = sync.m_o16 if chunk == 0 else sync.m_dq_out0
            lock.lock(pipe=tla.pipes.VECTOR)
            if dtype == tla.Float16:
                if tla.const_expr(fp4):
                    if is_cmp:
                        _pack_fp4_k_suffix_f16(dst, record + offset * FP4_RAW_PITCH, live,
                                               FP4_RAW_PITCH)
                    else:
                        _pack_ori_decode_k_suffix_f16(
                            dst, record + offset * record_bytes,
                            bufs.ub_ori_scale + offset * 16, live)
                else:
                    _pack_ori_decode_k_suffix_f16(
                        dst, record + offset * record_bytes,
                        bufs.ub_ori_scale + offset * 16, live)
            else:
                if tla.const_expr(fp4):
                    if is_cmp:
                        _pack_fp4_k_suffix(dst, record + offset * FP4_RAW_PITCH, live,
                                           FP4_RAW_PITCH)
                    else:
                        _pack_ori_decode_k_suffix(
                            dst, record + offset * record_bytes,
                            bufs.ub_ori_scale + offset * 16, live)
                else:
                    _pack_ori_decode_k_suffix(
                        dst, record + offset * record_bytes,
                        bufs.ub_ori_scale + offset * 16, live)
            lock.unlock(pipe=tla.pipes.VECTOR)
            lock.lock(pipe=tla.pipes.MTE3)
            l1 = tla.recast_ptr(
                target + _DECODE_K_PREFIX * KV_BLOCK + (first + offset) * 16, dtype=tla.UInt16,
            )
            _single_query_insert_nz(l1, dst, rows, KV_BLOCK, 33, HEAD_DIM - _DECODE_K_PREFIX)
            lock.unlock(pipe=tla.pipes.MTE3)
    slot_lock.unlock(pipe=tla.pipes.VECTOR)
    _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _pack_prefetched_decode_tile(sync, bufs, banks, valid, slot, bank, ready, dtype,
                                 fp4: tla.Constexpr[bool] = False, is_cmp=1,
                                 record_bytes: tla.Constexpr[int] = REC_BYTES):
    with tla.vector():
        if bank == 0:
            _insert_prefetched_decode_tile(sync, bufs, valid, slot, banks[0], sync.m_dq_rec0, ready, dtype,
                                           fp4, is_cmp, record_bytes)
        else:
            _insert_prefetched_decode_tile(sync, bufs, valid, slot, banks[2], sync.m_dq_rec1, ready, dtype,
                                           fp4, is_cmp, record_bytes)


@tla.jit
def _prefetch_next_decode_input(
    sync, bufs, banks, cmp_kv, ori_kv, idx, topk, cmp_bt, ori_bt, cu_kv, ori_span, task, next_task,
    before_next, i, tiles, bank, seq, cmp_count, hi, ori_tiles, q_span: tla.Constexpr[int],
    idx_width: tla.Constexpr[int], uniform_ori: tla.Constexpr[bool], cmp_page: tla.Constexpr[int],
    cmp_pages: tla.Constexpr[int], ori_page: tla.Constexpr[int], ori_pages: tla.Constexpr[int],
    fp4: tla.Constexpr[bool] = False, full_ori: tla.Constexpr[bool] = False,
    dense_cmp: tla.Constexpr[bool] = False, dense_ori: tla.Constexpr[bool] = False,
    record_bytes: tla.Constexpr[int] = REC_BYTES, win_span: tla.Constexpr[int] = KV_BLOCK,
    topk_value_mode: tla.Constexpr[int] = 1, ori_tile_start=0, ori_lo=0,
    ori_win_right: tla.Constexpr[int] = 0, cmp_skip=0,
    force_copy_idx: tla.Constexpr[bool] = False,
    ori_page_stride: tla.Constexpr[int] = 0, cmp_page_stride: tla.Constexpr[int] = 0,
):
    if tla.const_expr(full_ori):
        nt = i + 1
        if nt < tiles:
            if nt < ori_tiles:
                leaf = ori_lo + nt * KV_BLOCK
                valid = hi - nt * KV_BLOCK
                valid = valid if valid < KV_BLOCK else KV_BLOCK
                _prefetch_decode_tile(
                    sync, bufs, banks, ori_kv, idx, 0, ori_bt, seq, ori_pages, ori_page, leaf,
                    valid, False, bank, record_bytes=record_bytes, topk_value_mode=topk_value_mode, page_stride=ori_page_stride,
                )
            else:
                column = (nt - ori_tiles) * KV_BLOCK
                count = cmp_count - column
                count = count if count < KV_BLOCK else KV_BLOCK
                _prefetch_decode_tile(
                    sync, bufs, banks, cmp_kv, idx, task * idx_width + column, cmp_bt, seq,
                    cmp_pages, cmp_page, column, count, True, bank, fp4, column, not fp4,
                    record_bytes, topk_value_mode=topk_value_mode, page_stride=cmp_page_stride,
                )
        elif before_next:
            next_seq = next_task // q_span
            next_row = next_task % q_span
            ori_length = ori_span if uniform_ori else cu_kv[next_seq + 1] - cu_kv[next_seq]
            if tla.const_expr(dense_ori):
                next_hi = ori_length
            else:
                next_hi = ori_length - q_span + next_row + 1
            leaf = tla.as_numeric(0)
            valid = next_hi if next_hi < KV_BLOCK else KV_BLOCK
            _prefetch_decode_tile(
                sync, bufs, banks, ori_kv, idx, 0, ori_bt, next_seq, ori_pages, ori_page, leaf,
                valid, False, bank, record_bytes=record_bytes, topk_value_mode=topk_value_mode, page_stride=ori_page_stride,
            )
    elif tla.const_expr(ori_win_right > 0):
        nt = i + 1
        if nt < tiles and nt >= ori_tiles:
            column = (nt - ori_tiles) * KV_BLOCK
            count = cmp_count - column
            count = count if count < KV_BLOCK else KV_BLOCK
            _prefetch_decode_tile(
                sync, bufs, banks, cmp_kv, idx, task * idx_width + column, cmp_bt, seq,
                cmp_pages, cmp_page, column, count, True, bank, fp4, column, not fp4,
                record_bytes, topk_value_mode=topk_value_mode, page_stride=cmp_page_stride,
            )
        elif (nt < tiles and nt < ori_tiles) or before_next:
            p_seq = seq
            p_leaf = ori_lo + nt * KV_BLOCK
            p_valid = hi - nt * KV_BLOCK
            if nt >= tiles:
                p_seq = next_task // q_span
                next_row = next_task % q_span
                ori_length = ori_span if uniform_ori else cu_kv[p_seq + 1] - cu_kv[p_seq]
                next_hi = ori_length - q_span + next_row + 1
                d_lo = next_hi - win_span
                p_leaf = d_lo * (d_lo > 0).to(tla.Int32)
                r_bound = next_hi + ori_win_right
                d_hi = ori_length - r_bound
                next_hi_r = r_bound + d_hi * (d_hi < 0).to(tla.Int32)
                p_valid = next_hi_r - p_leaf
                p_valid = p_valid * (p_valid > 0).to(tla.Int32)
            p_valid = p_valid if p_valid < KV_BLOCK else KV_BLOCK
            _prefetch_decode_tile(
                sync, bufs, banks, ori_kv, idx, 0, ori_bt, p_seq, ori_pages, ori_page, p_leaf,
                p_valid, False, bank, record_bytes=record_bytes, topk_value_mode=topk_value_mode, page_stride=ori_page_stride,
            )
    else:
        if i + 1 < tiles:
            column = cmp_skip + (i + 1 - ori_tiles) * KV_BLOCK
            count = cmp_count - column
            count = count if count < KV_BLOCK else KV_BLOCK
            _prefetch_decode_tile(
                sync, bufs, banks, cmp_kv, idx, task * idx_width + column, cmp_bt, seq, cmp_pages,
                cmp_page, 0, count, True, bank, fp4, column, True if force_copy_idx else (not fp4), record_bytes, topk_value_mode=topk_value_mode, page_stride=cmp_page_stride,
            )
        elif before_next:
            # The batched route guarantees a full original window for each query.
            next_seq = next_task // q_span
            next_row = next_task % q_span
            ori_length = ori_span if uniform_ori else cu_kv[next_seq + 1] - cu_kv[next_seq]
            next_hi = ori_length - q_span + next_row + 1
            next_valid = next_hi if next_hi < win_span else win_span
            leaf = next_hi - next_valid
            _prefetch_decode_tile(
                sync, bufs, banks, ori_kv, idx, 0, ori_bt, next_seq, ori_pages, ori_page, leaf,
                next_valid, False, bank, record_bytes=record_bytes, topk_value_mode=topk_value_mode, page_stride=ori_page_stride,
            )


@tla.jit
def _csa_decode_schedule(
    sync, bufs, q, ori_kv, cmp_kv, ori_bt, cmp_bt, idx, topk, cu_q, cu_kv, cu_cmp, sinks, out, lse,
    stats, scale, task0, core_count, split_cores, q_prefix_free, guard, guard_data, guard_written,
    fixed: tla.Constexpr[bool], num_seqs: tla.Constexpr[int], idx_width: tla.Constexpr[int],
    ori_page: tla.Constexpr[int], ori_pages: tla.Constexpr[int], cmp_page: tla.Constexpr[int],
    cmp_pages: tla.Constexpr[int], has_sinks: tla.Constexpr[int], enable_lse: tla.Constexpr[bool],
    q_span: tla.Constexpr[int], uniform_ori: tla.Constexpr[bool], uniform_cmp: tla.Constexpr[bool],
    batched: tla.Constexpr[bool] = False, cmp_fp4: tla.Constexpr[bool] = False,
    kv_prefix_ready=None, right_free=None, right_ready=None, full_ori: tla.Constexpr[bool] = False,
    dense_cmp: tla.Constexpr[bool] = False, dense_ori: tla.Constexpr[bool] = False,
    cmp_ratio: tla.Constexpr[int] = 1,
    record_bytes: tla.Constexpr[int] = REC_BYTES, win_span: tla.Constexpr[int] = KV_BLOCK,
    topk_value_mode: tla.Constexpr[int] = 1, skip_first_out: tla.Constexpr[bool] = False,
    split_kv: tla.Constexpr[int] = 1, ori_win_right: tla.Constexpr[int] = 0,
    rem_split_phase: tla.Constexpr[bool] = False, rem_split: tla.Constexpr[int] = 1,
    guard_stored=None, emit_guard: tla.Constexpr[bool] = True,
    ori_page_stride: tla.Constexpr[int] = 0, cmp_page_stride: tla.Constexpr[int] = 0,
):
    m = Q_ROWS
    rows = Q_ROWS // 2
    dtype = q.ptr.dtype
    odd = task0 % 2 == 1
    split_query = core_count + task0 // 2
    takes_split = task0 < split_cores if not batched else False
    kv_part = task0 % split_kv if tla.const_expr(split_kv > 1) else tla.as_numeric(0)
    if tla.const_expr(batched):
        if tla.const_expr(rem_split_phase):
            total = num_seqs * q_span
            base = total // core_count
            rem = total % core_count
            q_idx = task0 // rem_split
            kv_part = task0 % rem_split
            steps = 1 if q_idx < rem else 0
            task_start = base * core_count + q_idx
        elif tla.const_expr(split_kv > 1):
            total = num_seqs * q_span
            q_idx = task0 // split_kv
            steps = 1 if q_idx < total else 0
            task_start = q_idx
        elif tla.const_expr(rem_split > 1):
            total = num_seqs * q_span
            steps = total // core_count
            task_start = task0 * steps
        else:
            total = num_seqs * q_span
            # 连续块分配：同一序列的 q_span 行落在同一个 core 上，相邻行的 128 窗口
            # 只平移一行，ORI 读取可在 L2 内复用（`ORI 走普通缓存`），显著降低 MTE2 字节。
            base = total // core_count
            rem = total % core_count
            steps = base + (1 if task0 < rem else 0)
            task_start = task0 * base + (task0 if task0 < rem else rem)
    else:
        total = cu_q[num_seqs]
        steps = 2 if takes_split else 1
    bulk = kv_prefix_ready is not None
    input_ahead = fixed and bulk
    precomp_active = (
        tla.const_expr(not rem_split_phase)
        and tla.const_expr(cmp_fp4) and tla.const_expr(not dense_cmp)
        and bufs.ub_pow2_rows is not None
        and int(cmp_page) > 1 and (int(cmp_page) & (int(cmp_page) - 1)) == 0
        and ((not bufs.bt_in_gm) or int(topk_value_mode == 2) == 1)
    )
    raw_banks = _decode_raw_banks(bufs, record_bytes) if input_ahead else None
    ori_span = cu_kv[1] if uniform_ori else 0
    cmp_span = cu_cmp[1] if uniform_cmp else 0
    if tla.const_expr(fixed):
        # sinks 在整个 kernel 内是常量：每个 AIV 只搬一次到 UB，之后每个 query
        # 只在本 slot 上重置 max/sum（原先每 token 都要一次 MTE2 搬运 + 排水）。
        with tla.vector():
            if has_sinks:
                sink_head = tla.arch.sub_block_idx() * rows
                sink_layout = _vector_layout(rows, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_sink, sink_layout),
                    tla.make_tensor(sinks.ptr + sink_head, sink_layout),
                )
                _signal_pipe(sync.phy_m2v)
    qk_task = tla.as_numeric(0)
    qk_index = tla.as_numeric(0)
    qk_tiles = tla.as_numeric(1)
    qk_count = tla.as_numeric(0)
    pv_task = tla.as_numeric(0)
    pv_index = tla.as_numeric(0)
    pv_tiles = tla.as_numeric(1)
    pv_count = tla.as_numeric(0)
    done = tla.as_numeric(0)
    local_slot = tla.as_numeric(0)
    has_partial = tla.as_numeric(0)
    for step in tla.range(steps + 1):
        if tla.const_expr(batched):
            task = task_start + step
        else:
            task = task0 if step == 0 else split_query
        tiles = tla.as_numeric(0)
        seq = tla.as_numeric(0)
        lo = tla.as_numeric(0)
        visible = tla.as_numeric(0)
        ori_tiles = tla.as_numeric(0)
        ori_tile_start = tla.as_numeric(0)
        cmp_count = tla.as_numeric(0)
        cmp_skip = tla.as_numeric(0)
        row = tla.as_numeric(0)
        if step < steps:
            row = task
            q_length = tla.as_numeric(0)
            if q_span:
                seq = task // q_span
                row = task - seq * q_span
                q_length = tla.as_numeric(q_span)
            else:
                for b in static_range(1, num_seqs):
                    if task >= cu_q[b]:
                        seq = tla.as_numeric(b)
                        row = task - cu_q[b]
                q_length = cu_q[seq + 1] - cu_q[seq]
            ori_length = ori_span if uniform_ori else cu_kv[seq + 1] - cu_kv[seq]
            cmp_length = cmp_span if uniform_cmp else cu_cmp[seq + 1] - cu_cmp[seq]
            hi = ori_length - q_length + row + 1
            if tla.const_expr(full_ori):
                # Full original window: all tokens for mask 0, or the causal
                # prefix for mask 3.  Reuse `visible` as the carried window end.
                if tla.const_expr(dense_ori):
                    visible = ori_length + tla.as_numeric(0)
                else:
                    visible = hi + tla.as_numeric(0)
                ori_tiles = (visible + KV_BLOCK - 1) // KV_BLOCK
                if tla.const_expr(split_kv > 1):
                    t_base = ori_tiles // split_kv
                    t_rem = ori_tiles % split_kv
                    ori_tile_start = kv_part * t_base + (kv_part if kv_part < t_rem else t_rem)
                    ori_tiles = t_base + (1 if kv_part < t_rem else 0)
            elif tla.const_expr(ori_win_right > 0):
                lo = hi - win_span
                if lo < 0:
                    lo = tla.as_numeric(0)
                hi_r = hi + ori_win_right
                if hi_r > ori_length:
                    hi_r = ori_length + tla.as_numeric(0)
                visible = hi_r - lo
                if visible < 0:
                    visible = tla.as_numeric(0)
                ori_tiles = (visible + KV_BLOCK - 1) // KV_BLOCK
            else:
                visible = hi if hi < win_span else win_span
                lo = hi - visible
                ori_tiles = tla.as_numeric(1)
            if tla.const_expr(dense_cmp):
                # mask_mode=3 keeps the compressed KV in causal order instead of
                # top-k selection: the visible window is the prefix that ends at
                # the query position, capped by the sparse block count (the
                # cmp_sparse_indices width / per-query top-k length).
                cmp_end = (row + 1 - q_length + cmp_length * cmp_ratio) // cmp_ratio
                cmp_count = cmp_end if cmp_end < cmp_length else cmp_length
                cap = topk[task]
                cap = cap if cap < idx_width else idx_width
                cmp_count = cmp_count if cmp_count < cap else cap
            else:
                count = topk[task]
                count = count if count > 0 else 0
                count = count if count < idx_width else idx_width
                cmp_count = count if count < cmp_length else cmp_length
            if not batched and step == 1:
                key_budget = cmp_count - visible // 2
                left_count = (key_budget + 32) // 64 * 32
                left_count = left_count if left_count > 0 else 0
                left_count = left_count if left_count < cmp_count else cmp_count
                if odd:
                    cmp_skip = left_count
                    cmp_count = cmp_count - left_count
                    ori_tiles = tla.as_numeric(0)
                    has_partial = (cmp_count > 0).to(tla.Int32)
                else:
                    cmp_count = left_count
            if tla.const_expr(rem_split_phase):
                total_tiles = ori_tiles + (cmp_count + KV_BLOCK - 1) // KV_BLOCK
                t_base = total_tiles // rem_split
                t_rem = total_tiles % rem_split
                t_start = kv_part * t_base + (kv_part if kv_part < t_rem else t_rem)
                t_cnt = t_base + (1 if kv_part < t_rem else 0)
                if t_start == 0:
                    ori_tiles = tla.as_numeric(1) if t_cnt > 0 else tla.as_numeric(0)
                    cmp_skip = tla.as_numeric(0)
                else:
                    ori_tiles = tla.as_numeric(0)
                    cmp_skip = (t_start - 1) * KV_BLOCK
                tiles = t_cnt
            else:
                tiles = ori_tiles + (cmp_count + KV_BLOCK - 1) // KV_BLOCK
        iterations = 2 if step == steps else tiles
        for i in tla.range(iterations):
            x = done + i
            current_count = tla.as_numeric(0)
            if i < tiles:
                if x == 0:
                    load_q(sync, bufs, q, task, m, dtype)
                slot = x % KV_SLOTS
                if tla.const_expr(input_ahead):
                    if tla.const_expr(full_ori):
                        current_count = visible - (ori_tile_start + i) * KV_BLOCK
                        current_count = current_count if current_count < KV_BLOCK else KV_BLOCK
                    elif tla.const_expr(ori_win_right > 0):
                        current_count = visible - (tla.as_numeric(0) + i) * KV_BLOCK
                        current_count = current_count if current_count < KV_BLOCK else KV_BLOCK
                    else:
                        current_count = visible
                    if i >= ori_tiles:
                        remaining = cmp_count - cmp_skip - (i - ori_tiles) * KV_BLOCK
                        current_count = remaining if remaining < KV_BLOCK else KV_BLOCK
                    bank = x % 2
                    if x == 0:
                        if tla.const_expr(full_ori):
                            _prefetch_decode_tile(
                                sync, bufs, raw_banks, ori_kv, idx, 0, ori_bt, seq, ori_pages,
                                ori_page, ori_tile_start * KV_BLOCK, current_count, False, bank,
                                record_bytes=record_bytes, topk_value_mode=topk_value_mode,
                            )
                        elif tla.const_expr(rem_split_phase):
                            if i < ori_tiles:
                                _prefetch_decode_tile(
                                    sync, bufs, raw_banks, ori_kv, idx, 0, ori_bt, seq, ori_pages,
                                    ori_page, lo, current_count, False, bank, record_bytes=record_bytes, topk_value_mode=topk_value_mode, page_stride=ori_page_stride,
                                )
                            else:
                                _prefetch_decode_tile(
                                    sync, bufs, raw_banks, cmp_kv, idx, task * idx_width + cmp_skip, cmp_bt, seq, cmp_pages,
                                    cmp_page, 0, current_count, True, bank, cmp_fp4, cmp_skip, True, record_bytes=record_bytes, topk_value_mode=topk_value_mode, page_stride=cmp_page_stride,
                                )
                        else:
                            _prefetch_decode_tile(
                                sync, bufs, raw_banks, ori_kv, idx, 0, ori_bt, seq, ori_pages,
                                ori_page, lo, current_count, False, bank, record_bytes=record_bytes, topk_value_mode=topk_value_mode, page_stride=ori_page_stride,
                            )
                    if tla.const_expr(not rem_split_phase) and tla.const_expr(cmp_fp4) and tla.const_expr(not dense_cmp):
                        if i == 0:
                            _preload_decode_indices(
                                sync, bufs, idx, cmp_bt, seq, cmp_pages, task * idx_width,
                                cmp_count, page=cmp_page,
                                physical_mode=int(topk_value_mode == 2),
                                copy_bt=(step == 0 or row == 0) if tla.const_expr(q_span > 1) else True,
                            )
                    if x > 0 and not (precomp_active and i == 0):
                        _prefetch_next_decode_input(
                            sync, bufs, raw_banks, cmp_kv, ori_kv, idx, topk, cmp_bt, ori_bt, cu_kv,
                            ori_span, task, task + (1 if tla.const_expr(batched) else core_count),
                            step + 1 < steps, i, tiles, 1 - bank, seq, cmp_count, visible, ori_tiles,
                            q_span, idx_width, uniform_ori, cmp_page, cmp_pages, ori_page, ori_pages,
                            cmp_fp4, full_ori, dense_cmp, dense_ori, record_bytes, win_span, topk_value_mode=topk_value_mode,
                            ori_tile_start=ori_tile_start, ori_lo=lo, ori_win_right=ori_win_right,
                            cmp_skip=cmp_skip, force_copy_idx=rem_split_phase, ori_page_stride=ori_page_stride, cmp_page_stride=cmp_page_stride,
                        )
                    _pack_prefetched_decode_tile(
                        sync, bufs, raw_banks, current_count, slot, bank, kv_prefix_ready, dtype,
                        cmp_fp4, i >= ori_tiles, record_bytes,
                    )
                    if (x == 0 and not precomp_active) or (precomp_active and i == 0):
                        if precomp_active and i == 0 and cmp_count > 0:
                            with tla.vector():
                                tla.wait_flag(sync.phy_vs)
                        _prefetch_next_decode_input(
                            sync, bufs, raw_banks, cmp_kv, ori_kv, idx, topk, cmp_bt, ori_bt, cu_kv,
                            ori_span, task, task + (1 if tla.const_expr(batched) else core_count),
                            step + 1 < steps, i, tiles, 1 - bank, seq, cmp_count, visible, ori_tiles,
                            q_span, idx_width, uniform_ori, cmp_page, cmp_pages, ori_page, ori_pages,
                            cmp_fp4, full_ori, dense_cmp, dense_ori, record_bytes, win_span, topk_value_mode=topk_value_mode,
                            ori_tile_start=ori_tile_start, ori_lo=lo, ori_win_right=ori_win_right,
                            cmp_skip=cmp_skip, force_copy_idx=rem_split_phase, ori_page_stride=ori_page_stride, cmp_page_stride=cmp_page_stride,
                        )
                else:
                    if i < ori_tiles:
                        if tla.const_expr(full_ori):
                            o_lo = (ori_tile_start + i) * KV_BLOCK
                            o_cnt = visible - o_lo
                            o_cnt = o_cnt if o_cnt < KV_BLOCK else KV_BLOCK
                            current_count = o_cnt
                            gather_decode_kv_to_l1(
                                sync, bufs, ori_kv, idx, 0, ori_bt, seq, ori_pages, ori_page, o_lo,
                                o_cnt, slot, False, chunk_rows=32 if bulk else 16,
                                record_bytes=record_bytes, prefix_ready=kv_prefix_ready, topk_value_mode=topk_value_mode,
                                dtype=dtype,
                            )
                        elif tla.const_expr(ori_win_right > 0):
                            o_off = (tla.as_numeric(0) + i) * KV_BLOCK
                            o_cnt = visible - o_off
                            o_cnt = o_cnt if o_cnt < KV_BLOCK else KV_BLOCK
                            current_count = o_cnt
                            gather_decode_kv_to_l1(
                                sync, bufs, ori_kv, idx, 0, ori_bt, seq, ori_pages, ori_page,
                                lo + o_off, o_cnt, slot, False, chunk_rows=32 if bulk else 16,
                                record_bytes=record_bytes, prefix_ready=kv_prefix_ready, topk_value_mode=topk_value_mode,
                                dtype=dtype,
                            )
                        else:
                            current_count = visible
                            gather_decode_kv_to_l1(
                                sync, bufs, ori_kv, idx, 0, ori_bt, seq, ori_pages, ori_page, lo,
                                visible, slot, False, chunk_rows=32 if bulk else 16,
                                record_bytes=record_bytes, prefix_ready=kv_prefix_ready, topk_value_mode=topk_value_mode,
                                dtype=dtype,
                            )
                    else:
                        column = (i - ori_tiles) * KV_BLOCK
                        current_count = cmp_count - column
                        current_count = current_count if current_count < KV_BLOCK else KV_BLOCK
                        gather_decode_kv_to_l1(
                            sync, bufs, cmp_kv, idx, task * idx_width + column + cmp_skip, cmp_bt,
                            seq, cmp_pages, cmp_page, 0, current_count, slot, True,
                            use_run_dma=batched, chunk_rows=32 if bulk else 16,
                            record_bytes=record_bytes, fp4=cmp_fp4, prefix_ready=kv_prefix_ready, topk_value_mode=topk_value_mode,
                            dtype=dtype,
                        )
            if x >= 1 and i < tiles + 1:
                score_slot = (x - 1) % P_SLOTS
                sum_slot = score_slot if qk_index == 0 else 1 - score_slot
                first = qk_index == 0
                last = qk_index + 1 == qk_tiles
                if tla.const_expr(batched):
                    next_task = qk_task + 1
                    before_next = next_task < task_start + steps
                else:
                    next_task = split_query
                    before_next = takes_split and qk_task < core_count
                if first:
                    split_tail = not batched and odd and qk_task >= core_count
                    if fixed:
                        owns_sink = tla.as_numeric(has_sinks) == 1 and (not split_tail) and (kv_part == 0)
                        _csa_init_fixed_decode(sync, bufs, sinks, rows, score_slot, owns_sink, guard)
                    elif split_tail and has_sinks == 1:
                        vec_init_from_sinks(
                            sync, bufs, sinks, qk_task, m, rows, dtype, 0, 0, slot_sum=score_slot,
                            slot_max=score_slot, clear_o=0,
                        )
                    elif kv_part != 0:
                        vec_init_from_sinks(
                            sync, bufs, sinks, qk_task, m, rows, dtype, 0, 0,
                            slot_sum=score_slot, slot_max=score_slot, clear_o=0,
                        )
                    else:
                        vec_init_from_sinks(
                            sync, bufs, sinks, qk_task, m, rows, dtype, 0, has_sinks,
                            slot_sum=score_slot, slot_max=score_slot, clear_o=0,
                        )
                if fixed:
                    _csa_decode_fixed_vec1(sync, bufs, scale, qk_count, score_slot, sum_slot, guard, dtype, bulk)
                else:
                    process_vec1_csa(
                        sync, bufs, scale, qk_count, m, rows, dtype, score_slot, score_slot,
                        sum_slot, stats, 0, False, use_weights=False, one_ub_score=bulk,
                    )
                qk_width = (qk_count + 15) // 16 * 16
                iterate_bmm1(
                    sync, bufs, (x - 1) % KV_SLOTS, m, last, first, dtype, slot_s=score_slot,
                    n_blk=qk_width, direct_kv=True, keep_q=True, q_prefix_free=q_prefix_free,
                    one_ub_score=bulk, chunk64=True, unit_sync=True, k_prefix_ready=kv_prefix_ready,
                    keep_q_suffix=input_ahead,
                )
                if first:
                    if before_next:
                        _csa_prefetch_q_half(sync, bufs, q, next_task, 0, False, q_prefix_free)
                    else:
                        with tla.cube():
                            tla.wait_flag(q_prefix_free)
                if last and i < tiles:
                    _csa_prefetch_q_half(sync, bufs, q, task, 1, True)
            if tla.const_expr(fixed and emit_guard):
                if step == steps and i == 0:
                    _store_decode_guard(guard, guard_data, guard_written, guard_stored)
            if x >= 2:
                value_slot = (x - 2) % KV_SLOTS
                prob_slot = (x - 2) % P_SLOTS
                start = pv_index == 0
                end = pv_index + 1 == pv_tiles
                if tla.const_expr(input_ahead):
                    pv_width = (pv_count + 15) // 16 * 16
                    for half in tla.range_constexpr(2):
                        if pv_width > KV_BLOCK // 2:
                            _csa_decode_tiled_pv(
                                sync, bufs, value_slot, prob_slot, pv_width, start, end, half, True,
                                dtype, k64=True,
                            )
                        else:
                            _csa_decode_tiled_pv(
                                sync, bufs, value_slot, prob_slot, pv_width, start, end, half,
                                False, dtype, k64=True,
                            )
                        if end:
                            free = sync.o_free if half == 0 else right_free
                            ready = sync.o_ready if half == 0 else right_ready
                            _csa_fix_pv_half(sync, bufs, m, rows, half, True, free, ready)
                            if tla.const_expr(split_kv > 1):
                                with tla.vector():
                                    _wait_both_aiv(ready, tla.pipes.VECTOR)
                                    _set_both_aiv(free, tla.pipes.VECTOR)
                            else:
                                _csa_consume_pv_half(
                                    sync, bufs, out, lse, pv_task, m, rows, prob_slot, dtype, half,
                                    True, True, enable_lse, free, ready, stream_output=True,
                                    terminal_output_event=True, bypass_output_cache=batched,
                                )
                else:
                    for seg in (0, 1, 2, 3):
                        if fixed:
                            if pv_count <= 112:
                                pv_width = (pv_count + 15) // 16 * 16
                                _csa_decode_fixed_pv(
                                    sync, bufs, seg, value_slot, prob_slot, pv_width, start, dtype,
                                    compact=True,
                                )
                            else:
                                _csa_decode_fixed_pv(
                                    sync, bufs, seg, value_slot, prob_slot, KV_BLOCK, start, dtype,
                                )
                        elif pv_count <= 112:
                            replay_width = (pv_count + 15) // 16 * 16
                            iterate_bmm2_seg(
                                sync, bufs, seg, value_slot, m, dtype, slot_p=prob_slot,
                                n_k=replay_width, compact=True, preload_v=True,
                                k64_ab=True,
                            )
                        else:
                            iterate_bmm2_seg(
                                sync, bufs, seg, value_slot, m, dtype, slot_p=prob_slot,
                                preload_v=True, k64_ab=True,
                            )
                with tla.cube():
                    _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                write_output = False if tla.const_expr(split_kv > 1) else (end if batched else end and pv_task < core_count)
                if fixed:
                    if end and not input_ahead and not skip_first_out:
                        iterate_bmm2_fixpipe(sync, bufs, m, start_output=True)
                        _csa_pv_update(
                            sync, bufs, out, lse, pv_task, m, rows, prob_slot, dtype, True,
                            write_output, False, enable_lse,
                        )
                else:
                    iterate_bmm2_fixpipe(sync, bufs, m, start_output=start)
                    _csa_pv_update(
                        sync, bufs, out, lse, pv_task, m, rows, prob_slot, dtype, start,
                        write_output, False, enable_lse,
                    )
                if (not batched or tla.const_expr(split_kv > 1)) and end and (pv_task >= core_count or tla.const_expr(split_kv > 1)):
                    local_slot = prob_slot
            pv_task = qk_task
            pv_index = qk_index
            pv_tiles = qk_tiles
            pv_count = qk_count
            if i < tiles:
                qk_task = task
                qk_index = i
                qk_tiles = tiles
                qk_count = current_count
        done = done + tiles
    return (local_slot, has_partial)


@tla.kernel
def sparse_flash_mla_csa_batched_kernel(
    q: tla.Tensor, ori_kv: tla.Tensor, cmp_kv: tla.Tensor, ori_bt: tla.Tensor, cmp_bt: tla.Tensor,
    idx: tla.Tensor, topk: tla.Tensor, cu_q: tla.Tensor, cu_kv: tla.Tensor, cu_cmp: tla.Tensor,
    sinks: tla.Tensor, out: tla.Tensor, lse: tla.Tensor, partials: tla.Tensor, stats: tla.Tensor,
    scale: tla.Float32, num_seqs: tla.Constexpr[int], idx_width: tla.Constexpr[int],
    ori_page: tla.Constexpr[int], ori_pages: tla.Constexpr[int], cmp_page: tla.Constexpr[int],
    cmp_pages: tla.Constexpr[int], has_sinks: tla.Constexpr[int], enable_lse: tla.Constexpr[bool],
    q_span: tla.Constexpr[int], uniform_ori: tla.Constexpr[bool], uniform_cmp: tla.Constexpr[bool],
    batched: tla.Constexpr[bool] = False, cmp_fp4: tla.Constexpr[bool] = False,
    full_ori: tla.Constexpr[bool] = False, dense_cmp: tla.Constexpr[bool] = False,
    dense_ori: tla.Constexpr[bool] = False,
    cmp_ratio: tla.Constexpr[int] = 1, record_bytes: tla.Constexpr[int] = REC_BYTES,
    win_span: tla.Constexpr[int] = KV_BLOCK,
    topk_value_mode: tla.Constexpr[int] = 1,
    split_kv: tla.Constexpr[int] = 1,
    ori_win_right: tla.Constexpr[int] = 0,
    rem_split: tla.Constexpr[int] = 1,
    ori_page_stride: tla.Constexpr[int] = 0,
    cmp_page_stride: tla.Constexpr[int] = 0,
):
    """CSA 记录直供 + 批量内联反量化 kernel。

    直接消费 528B/288B 记录并在 L1 内联反量化，按 query 行批量调度；覆盖
    decode、MTP draft 与 prefill / 长 q（每序列多行，总行数受上限约束），
    不再局限于单行 decode。
    """
    rows = Q_ROWS // 2
    dtype = q.ptr.dtype
    _FP16_REPLAY = dtype == tla.Float16
    configure_trace(1, False, False, KV_SLOTS, "csa")
    sync = declare_sync(
        need_idx_ring=True, need_lse_war=enable_lse, need_fused_dequant=True, direct_kv=True,
    )
    bulk = batched and (
        cmp_fp4 or num_seqs >= 128 or (num_seqs == 64 and q_span == 4) or ori_win_right > 0
    )
    bufs = alloc_buffers(
        dtype, phy=idx_width if cmp_fp4 else KV_BLOCK // 2, phy_bt=cmp_pages, bt_gm_ok=True,
        kv_pad=2, sink_cap=VL, kv_raw_pad=_DECODE_RAW_ROWS - KV_UNIT, stat_pad=VL - rows,
        keep_q=True, one_ub_score=bulk, split_decode_k=bulk, decode_scales=True,
        pow2_rows=(
            ((idx_width + KV_BLOCK - 1) // KV_BLOCK) * (KV_BLOCK // 2)
            if cmp_fp4 else 0
        ),
    )
    init_sync(sync, pre_phy_vs=False, pre_idx_ring=False)
    # The 64-dim score loop and its PV ping-pong use the two extra CUBE->MTE1
    # flags; only this kernel reaches them, so keep the shared init untouched
    # (id 6 is the folded kernel's single-P event).
    with tla.cube():
        tla.set_flag(sync.ab_free2)
        tla.set_flag(sync.ab_free3)
    if tla.const_expr(not bulk):
        init_sync_preload(sync)
    q_prefix_free = tla.flag("csa_q_prefix_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4)
    with tla.cube():
        for _ in tla.range_constexpr(KV_SLOTS):
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    guard = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    kv_prefix_ready = tla.cross_flag("decode_kv_prefix_ready", mode=4) if bulk else None
    right_free = tla.cross_flag("decode_right_output_free", mode=4) if bulk else None
    right_ready = tla.cross_flag("decode_right_output_ready", mode=4) if bulk else None
    if tla.const_expr(bulk):
        with tla.vector():
            _set_both_aiv(right_free, tla.pipes.VECTOR)
    guard_written = tla.cross_flag("decode_range_written", mode=4)
    guard_visible = tla.cross_flag("decode_range_visible", mode=4)
    guard_stored = tla.flag("decode_guard_stored", tla.pipes.VECTOR, tla.pipes.MTE3, id=7)
    with tla.vector():
        guard_view = _vector_tensor(guard, 64, 1)
        with tla.vec.func(mode="simd"):
            guard_view.store(tla.full(0, dtype=tla.Int32))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    core_count = tla.arch.block_num()
    task = tla.arch.block_idx()
    splits = (num_seqs * q_span * (split_kv - 1)) if (batched and split_kv > 1) else ((((num_seqs * q_span) % core_count) * (rem_split - 1)) if (batched and rem_split > 1) else (0 if batched else cu_q[num_seqs] - core_count))
    split_cores = 2 * splits
    guard_data = stats.ptr + splits * (2 * Q_ROWS) + task * 16
    if tla.const_expr(_FP16_REPLAY):
        slot, has_partial = _csa_decode_schedule(
            sync, bufs, q, ori_kv, cmp_kv, ori_bt, cmp_bt, idx, topk, cu_q, cu_kv, cu_cmp, sinks,
            out, lse, stats, scale, task, core_count, split_cores, q_prefix_free, guard, guard_data,
            guard_written, False, num_seqs, idx_width, ori_page, ori_pages, cmp_page, cmp_pages,
            has_sinks, enable_lse, q_span, uniform_ori, uniform_cmp, batched, cmp_fp4,
            kv_prefix_ready, right_free, right_ready, full_ori, dense_cmp, dense_ori,
            cmp_ratio, record_bytes, win_span, topk_value_mode=topk_value_mode, skip_first_out=False,
            split_kv=split_kv, ori_win_right=ori_win_right, rem_split=rem_split, ori_page_stride=ori_page_stride, cmp_page_stride=cmp_page_stride,
        )
        if tla.const_expr(batched and rem_split > 1):
            slot, has_partial = _csa_decode_schedule(
                sync, bufs, q, ori_kv, cmp_kv, ori_bt, cmp_bt, idx, topk, cu_q, cu_kv, cu_cmp, sinks,
                out, lse, stats, scale, task, core_count, split_cores, q_prefix_free, guard, guard_data,
                guard_written, False, num_seqs, idx_width, ori_page, ori_pages, cmp_page, cmp_pages,
                has_sinks, enable_lse, q_span, uniform_ori, uniform_cmp, batched, cmp_fp4,
                kv_prefix_ready, right_free, right_ready, full_ori, dense_cmp, dense_ori,
                cmp_ratio, record_bytes, win_span, topk_value_mode=topk_value_mode, skip_first_out=False,
                split_kv=rem_split, ori_win_right=ori_win_right, rem_split_phase=True, rem_split=rem_split, ori_page_stride=ori_page_stride, cmp_page_stride=cmp_page_stride,
            )
    else:
        slot, has_partial = _csa_decode_schedule(
            sync, bufs, q, ori_kv, cmp_kv, ori_bt, cmp_bt, idx, topk, cu_q, cu_kv, cu_cmp, sinks,
            out, lse, stats, scale, task, core_count, split_cores, q_prefix_free, guard, guard_data,
            guard_written, True, num_seqs, idx_width, ori_page, ori_pages, cmp_page, cmp_pages,
            has_sinks, enable_lse, q_span, uniform_ori, uniform_cmp, batched, cmp_fp4,
            kv_prefix_ready, right_free, right_ready, full_ori, dense_cmp, dense_ori,
            cmp_ratio, record_bytes, win_span, topk_value_mode=topk_value_mode, skip_first_out=False,
            split_kv=split_kv, ori_win_right=ori_win_right, rem_split=rem_split, ori_page_stride=ori_page_stride, cmp_page_stride=cmp_page_stride,
            guard_stored=guard_stored, emit_guard=not (batched and rem_split > 1),
        )
        if tla.const_expr(batched and rem_split > 1):
            slot, has_partial = _csa_decode_schedule(
                sync, bufs, q, ori_kv, cmp_kv, ori_bt, cmp_bt, idx, topk, cu_q, cu_kv, cu_cmp, sinks,
                out, lse, stats, scale, task, core_count, split_cores, q_prefix_free, guard, guard_data,
                guard_written, True, num_seqs, idx_width, ori_page, ori_pages, cmp_page, cmp_pages,
                has_sinks, enable_lse, q_span, uniform_ori, uniform_cmp, batched, cmp_fp4,
                kv_prefix_ready, right_free, right_ready, full_ori, dense_cmp, dense_ori,
                cmp_ratio, record_bytes, win_span, topk_value_mode=topk_value_mode, skip_first_out=False,
                split_kv=rem_split, ori_win_right=ori_win_right, rem_split_phase=True, rem_split=rem_split, ori_page_stride=ori_page_stride, cmp_page_stride=cmp_page_stride,
                guard_stored=guard_stored, emit_guard=True,
            )
        # The provisional result uses one exponent anchor for the entire query.
        # A core with out-of-range scores replays its query range with online softmax.
        _wait_decode_guard(guard_data, guard_written, guard_visible)
        guard_gm = _vector_tensor(tla.recast_ptr(guard_data, dtype=tla.Int32), 16, 1)
        if guard_gm[0] | guard_gm[8] != 0:
            slot, has_partial = _csa_decode_schedule(
                sync, bufs, q, ori_kv, cmp_kv, ori_bt, cmp_bt, idx, topk, cu_q, cu_kv, cu_cmp,
                sinks, out, lse, stats, scale, task, core_count, split_cores, q_prefix_free, guard,
                guard_data, guard_written, False, num_seqs, idx_width, ori_page, ori_pages,
                cmp_page, cmp_pages, has_sinks, enable_lse, q_span, uniform_ori, uniform_cmp,
                batched, cmp_fp4, kv_prefix_ready, right_free, right_ready, full_ori, dense_cmp,
                dense_ori, cmp_ratio, record_bytes, win_span, topk_value_mode=topk_value_mode,
                skip_first_out=False, split_kv=split_kv, ori_win_right=ori_win_right, rem_split=rem_split, ori_page_stride=ori_page_stride, cmp_page_stride=cmp_page_stride,
            )
            if tla.const_expr(batched and rem_split > 1):
                slot, has_partial = _csa_decode_schedule(
                    sync, bufs, q, ori_kv, cmp_kv, ori_bt, cmp_bt, idx, topk, cu_q, cu_kv, cu_cmp,
                    sinks, out, lse, stats, scale, task, core_count, split_cores, q_prefix_free, guard,
                    guard_data, guard_written, False, num_seqs, idx_width, ori_page, ori_pages,
                    cmp_page, cmp_pages, has_sinks, enable_lse, q_span, uniform_ori, uniform_cmp,
                    batched, cmp_fp4, kv_prefix_ready, right_free, right_ready, full_ori, dense_cmp,
                    dense_ori, cmp_ratio, record_bytes, win_span, topk_value_mode=topk_value_mode,
                    skip_first_out=False, split_kv=rem_split, ori_win_right=ori_win_right,
                    rem_split_phase=True, rem_split=rem_split,
                )
    if tla.const_expr(batched and rem_split > 1):
        rem_q = (num_seqs * q_span) % core_count
        r_idx = task // rem_split
        kv_part = task % rem_split
        if r_idx < rem_q and kv_part > 0:
            slot_idx = r_idx * (rem_split - 1) + (kv_part - 1)
            _publish_split_kv(sync, bufs, partials, stats, slot_idx, rows, slot, has_partial == 1)
        with tla.vector():
            tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE2)
        if r_idx < rem_q and kv_part == 0:
            _merge_split_kv(
                sync, bufs, partials, stats, out, lse, r_idx, rem_split, rows, slot,
                enable_lse, dtype, out_task=(num_seqs * q_span // core_count) * core_count + r_idx,
            )
    elif tla.const_expr(batched and split_kv > 1):
        q_idx = task // split_kv
        kv_part = task % split_kv
        if kv_part > 0:
            slot_idx = q_idx * (split_kv - 1) + (kv_part - 1)
            _publish_split_kv(sync, bufs, partials, stats, slot_idx, rows, slot, True)
        with tla.vector():
            tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE2)
        if kv_part == 0:
            _merge_split_kv(
                sync, bufs, partials, stats, out, lse, q_idx, split_kv, rows, slot,
                enable_lse, dtype,
            )
    elif tla.const_expr(not batched):
        pair = task // 2
        if task < split_cores and task % 2 == 1:
            _publish_decode_partition(sync, bufs, partials, stats, pair, rows, slot, has_partial == 1)
        with tla.vector():
            tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE2)
        if task < split_cores and task % 2 == 0:
            _merge_decode_partition(
                sync, bufs, partials, stats, out, lse, pair, core_count + pair, rows, slot,
                enable_lse, dtype,
            )


@tla.jit
def _csa_issue_folded_pv_tile(
    sync, bufs, out, lse, task, m, rows, dtype, k_slot, p_slot, width, compact: tla.Constexpr[bool],
    cached_ori, ori_free, first, last, enable_lse: tla.Constexpr[bool], free_right, ready_right,
    single_p_free, columns: tla.Constexpr[int] = D_CHUNK, first_v_loaded=False, wait_single_p=True,
    signal_single_p=True, early_lse: tla.Constexpr[bool] = False,
    terminal_output_event: tla.Constexpr[bool] = False, single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK, split_rows=False,
):
    segs_per_half = HEAD_DIM // (2 * columns)
    for seg in static_range(HEAD_DIM // columns):
        iterate_bmm2_seg(
            sync, bufs, seg, k_slot, m, dtype, slot_p=p_slot, n_k=width, compact=compact,
            preload_v=True, cached_ori=cached_ori, ori_free=ori_free, split_fix=True,
            single_p_free=single_p_free, columns=columns, first_v_loaded=first_v_loaded,
            wait_single_p=wait_single_p, signal_single_p=signal_single_p, single_p_l1=single_p_l1,
            cached_ori_columns=cached_ori_columns, split_rows=split_rows,
        )
        if seg % segs_per_half == segs_per_half - 1:
            part = seg // segs_per_half
            free_flag = sync.o_free if part == 0 else free_right
            ready_flag = sync.o_ready if part == 0 else ready_right
            _csa_fix_pv_half(sync, bufs, m, rows, part, first, free_flag, ready_flag)
            _csa_consume_pv_half(
                sync, bufs, out, lse, task, m, rows, p_slot, dtype, part, first, last, enable_lse,
                free_flag, ready_flag, stream_output=single_p_free is not None, early_lse=early_lse,
                terminal_output_event=terminal_output_event,
            )


@tla.kernel(core_ratio=tla.arch.C1V2)
def sparse_flash_mla_csa_kernel(
    q: tla.Tensor, ori_kv: tla.Tensor, cmp_kv: tla.Tensor, ori_bt: tla.Tensor, cmp_bt: tla.Tensor,
    idx: tla.Tensor, topk: tla.Tensor, cu_q: tla.Tensor, cu_kv: tla.Tensor, cu_cmp: tla.Tensor,
    resid: tla.Tensor, sinks: tla.Tensor, out: tla.Tensor, lse: tla.Tensor, tiling: tla.Tensor,
    ws: tla.Tensor, cmp_phy: tla.Tensor, softmax_scale: tla.Float32, head_num: tla.Constexpr[int],
    head_dim: tla.Constexpr[int], num_seqs: tla.Constexpr[int], idx_width: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int], ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int], cmp_mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int], ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int], ori_pa_max_blocks: tla.Constexpr[int],
    ori_pa_pages: tla.Constexpr[int], cmp_pa_block_size: tla.Constexpr[int],
    cmp_pa_stride: tla.Constexpr[int], cmp_pa_max_blocks: tla.Constexpr[int],
    g_split: tla.Constexpr[int], has_sinks: tla.Constexpr[int], enable_lse: tla.Constexpr[int],
    topk_value_mode: tla.Constexpr[int], kv_layout: tla.Constexpr[int],
    is_vec_s2phyaddr: tla.Constexpr[int], cmp_phy_width: tla.Constexpr[int],
    fused_dequant: tla.Constexpr[int] = 0, local_init: tla.Constexpr[bool] = False,
    direct_kv: tla.Constexpr[bool] = False, folded: tla.Constexpr[bool] = False,
    fold_page_shift: tla.Constexpr[int] = 0, split_decode: tla.Constexpr[bool] = False,
    paired_fold: tla.Constexpr[bool] = False, paired_prefix: tla.Constexpr[int] = 0,
    overlap_folded_pv: tla.Constexpr[bool] = False,
    compact_probabilities: tla.Constexpr[bool] = False,
    single_probability_bank: tla.Constexpr[bool] = False,
    contiguous_pairs: tla.Constexpr[bool] = False,
    keep_folded_q_suffix: tla.Constexpr[bool] = False,
    prefetch_folded_v: tla.Constexpr[bool] = False, linear_pair_rows: tla.Constexpr[int] = 0,
    linear_ori_rows: tla.Constexpr[int] = 0, linear_cmp_rows: tla.Constexpr[int] = 0,
    split_tail_queries: tla.Constexpr[bool] = False, center_pair_tail: tla.Constexpr[bool] = False,
    leading_tail_queries: tla.Constexpr[bool] = False,
    arithmetic_tail_setup: tla.Constexpr[bool] = False,
    trailing_tail_queries: tla.Constexpr[bool] = False, q_span: tla.Constexpr[int] = 0,
    cmp_fp4: tla.Constexpr[bool] = False, record_bytes: tla.Constexpr[int] = REC_BYTES,
    preprocessing: _KvPreparation | None = None,
) -> None:
    dtype_in = q.ptr.dtype
    batched_decode = direct_kv and q_span * num_seqs > _FUSED_MAX_Q_ROWS
    bulk_record = batched_decode and num_seqs >= 128
    fold_config = preprocessing.fold.config if preprocessing is not None and folded else None
    known_lengths = fold_config is not None
    m = head_num // g_split
    rows = m - m // 2
    half_g = head_num // g_split if head_num % g_split == 0 else head_num // g_split + 1
    use_vec_gather = is_vec_s2phyaddr == 1 and kv_layout != 2
    idx_ring_on = use_vec_gather and kv_layout != 2
    # decode（g_split=2）下配对两核处理同一 token：cmp tile 由 4 个 AIV 象限切分后
    # 写入同一共享 ws 槽，两个 64 头任务共享一份 KV 暂存，消除 GM 双读。
    shared_pair = g_split == 2 and not folded and not direct_kv and use_vec_gather
    configure_trace(g_split, shared_pair, shared_pair, KV_SLOTS, "csa")
    sync = declare_sync(
        need_idx_ring=idx_ring_on or direct_kv or folded, need_lse_war=enable_lse == 1,
        need_fused_dequant=fused_dequant & 1 == 1, direct_kv=direct_kv, need_rendezvous=shared_pair,
    )
    overlap_cube = (
        preprocessing is not None and paired_fold and (linear_pair_rows > 0 or contiguous_pairs or local_init)
    )
    local_prefix = (
        known_lengths
        and paired_fold
        and local_init
        and paired_prefix > 0
        and not contiguous_pairs
        and not linear_pair_rows
        and 64 * paired_prefix <= fold_config.rows - paired_prefix < 128 * paired_prefix
    )
    local_tail = known_lengths and paired_fold and (split_tail_queries or trailing_tail_queries)
    local_pairs = (
        False
        and known_lengths
        and paired_fold
        and (contiguous_pairs and not paired_prefix or local_prefix or local_tail)
    )
    local_prefix = local_pairs and local_prefix
    local_tail = local_pairs and local_tail
    # Keep two separate stripes when each AIV gets at least 31 pairs.
    striped_prefix = local_prefix and fold_config.rows >= 127 * paired_prefix
    contiguous_prefix = local_prefix and not striped_prefix
    # Borrow 112 rows across adjacent queries and stage the other 16 separately.
    share_partial_rows = (
        local_pairs
        and overlap_cube
        and known_lengths
        and fold_config.width == 512
        and fold_config.compressed_rows == 2048
        and linear_pair_rows == 4096
        and linear_ori_rows == 8192
        and ori_pa_block_size == KV_BLOCK
        and g_split == 1
        and not split_tail_queries
        and not trailing_tail_queries
        and not paired_prefix
        and not local_init
        and not prefetch_folded_v
        and keep_folded_q_suffix
        and single_probability_bank
    )
    ub_storage = None
    if tla.const_expr(preprocessing is not None):
        ub_storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _prepare_csa_phase(
            preprocessing, ori_kv, cmp_kv, cu_cmp, idx, cmp_phy, topk, ub_storage, overlap_cube,
            local_pairs, center_pair_tail, local_prefix, local_tail, leading_tail_queries,
            striped_prefix, share_partial_rows,
        )
    compact_capacity = (
        folded
        and overlap_folded_pv
        and not direct_kv
        and not local_init
        and not prefetch_folded_v
        and keep_folded_q_suffix
        and single_probability_bank
        and linear_pair_rows > 0
        and linear_pair_rows % KV_BLOCK == 0
        and ori_pa_block_size == KV_BLOCK
    )
    alias_query = compact_capacity and overlap_cube and g_split == 1 and linear_ori_rows >= linear_pair_rows
    single_p_l1 = alias_query
    cached_ori_columns = 384 if alias_query else D_CHUNK
    bufs = alloc_buffers(
        dtype_in,
        phy=KV_BLOCK if folded else KV_BLOCK // 2 if direct_kv else cmp_phy_width if use_vec_gather else 0,
        phy_bt=cmp_pa_max_blocks if use_vec_gather or folded else 0, idx_ring=idx_ring_on,
        one_ub_score=bulk_record, kv_pad=17 if bulk_record else 2 if direct_kv else 0,
        kv_raw_pad=_DECODE_RAW_ROWS - KV_UNIT if direct_kv else 0,
        stat_pad=VL - rows if folded or direct_kv else 0, keep_q=folded or shared_pair,
        gather32=folded, cache_ori=folded, ub_arena=_phase_view(ub_storage),
        single_p_l1=single_p_l1, cached_ori_columns=cached_ori_columns, alias_query=alias_query,
        decode_scales=direct_kv,
    )
    init_sync(
        sync, pre_phy_vs=use_vec_gather and (not idx_ring_on), pre_idx_ring=idx_ring_on,
    )
    if tla.const_expr(not bulk_record):
        init_sync_preload(sync)
    if tla.const_expr(single_p_l1):
        with tla.cube():
            _set_both_aiv(sync.p_free, tla.pipes.MTE1)
    o_free_right = tla.cross_flag("csa_o_free_right", mode=4) if overlap_folded_pv else None
    o_ready_right = tla.cross_flag("csa_o_ready_right", mode=4) if overlap_folded_pv else None
    single_p_free = (
        tla.flag("csa_single_p_free", tla.pipes.CUBE, tla.pipes.MTE1, id=6) if single_probability_bank else None
    )
    early_lse = single_probability_bank and enable_lse == 1
    if single_probability_bank and (not linear_pair_rows):
        with tla.cube():
            tla.set_flag(single_p_free)
    if overlap_folded_pv:
        with tla.vector():
            _set_both_aiv(o_free_right, tla.pipes.VECTOR)
    q_prefix_free = (
        tla.flag("csa_q_prefix_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4) if folded and not alias_query else None
    )
    ori_free = tla.flag("csa_ori_free", tla.pipes.MTE1, tla.pipes.MTE2, id=5) if folded else None
    if folded:
        with tla.cube():
            tla.set_flag(ori_free)
    phase0 = tla.flag("csa_k_first_half0", tla.pipes.MTE2, tla.pipes.MTE1, id=6) if folded else None
    phase1 = tla.flag("csa_k_first_half1", tla.pipes.MTE2, tla.pipes.MTE1, id=7) if folded else None
    phase0_free = tla.flag("csa_k_first_half_free", tla.pipes.MTE1, tla.pipes.MTE2, id=6) if folded else None
    private_ready = (
        tla.flag("csa_pair_private_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=4) if share_partial_rows else None
    )
    first_gather_ready = tla.cross_flag("csa_first_gather_rows_ready", mode=4) if overlap_folded_pv else None
    if folded:
        with tla.cube():
            tla.set_flag(phase0_free)
    if folded:
        _csa_cache_initial_stats(sync, bufs, sinks, rows, has_sinks)
        with tla.vector():
            if not bufs.bt_in_gm:
                bt_view = _vector_layout(cmp_pa_max_blocks, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_bt, bt_view), tla.make_tensor(cmp_bt.ptr, bt_view),
                )
            _signal_pipe(sync.idx_m2s0)
    if direct_kv:
        with tla.cube():
            for _ in tla.range_constexpr(KV_SLOTS):
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    if not local_init and not known_lengths:
        need_init = compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, 0)
        clean_output(
            sync, bufs, out, lse, need_init, cu_q[num_seqs] * head_num * 512, 0, enable_lse,
            dtype_in, head_dim=512,
        )
        if need_init == 1:
            with tla.cube():
                tla.sync_all()
            with tla.vector():
                tla.sync_all()
    if tla.const_expr(known_lengths):
        total_tasks = tla.as_numeric(fold_config.rows * g_split)
    else:
        total_tasks = tla.as_numeric(linear_pair_rows) if linear_pair_rows else cu_q[num_seqs] * g_split
    task0 = tla.arch.block_idx()
    q_bn = tla.arch.block_num()
    s2_budget = tla.as_numeric(0)
    c_one = 1
    if g_split == 2:
        s2_budget = tiling[c_one]
    r0_task = tla.as_numeric(0)
    r0_j = tla.as_numeric(0)
    r0_nt = tla.as_numeric(1)
    r0_nvalid = tla.as_numeric(0)
    r0_nload = tla.as_numeric(0)
    r0_kvrow0 = tla.as_numeric(0)
    r0_iscmp = tla.as_numeric(0)
    r0_seq = tla.as_numeric(0)
    r0_start = tla.as_numeric(0)
    r1_task = tla.as_numeric(0)
    r1_j = tla.as_numeric(0)
    r1_nt = tla.as_numeric(1)
    r1_nvalid = tla.as_numeric(0)
    r1_nload = tla.as_numeric(0)
    r1_kvrow0 = tla.as_numeric(0)
    r1_iscmp = tla.as_numeric(0)
    r1_seq = tla.as_numeric(0)
    r1_start = tla.as_numeric(0)
    r2_task = tla.as_numeric(0)
    r2_j = tla.as_numeric(0)
    r2_nt = tla.as_numeric(1)
    r2_nvalid = tla.as_numeric(0)
    r2_kvrow0 = tla.as_numeric(0)
    r2_iscmp = tla.as_numeric(0)
    r2_start = tla.as_numeric(0)
    r3_task = tla.as_numeric(0)
    r3_j = tla.as_numeric(0)
    r3_nt = tla.as_numeric(1)
    r3_nvalid = tla.as_numeric(0)
    r3_iscmp = tla.as_numeric(0)
    g_done = tla.as_numeric(0)
    k_cursor = tla.as_numeric(0)
    r0_slot = tla.as_numeric(0)
    r1_slot = tla.as_numeric(0)
    r2_slot = tla.as_numeric(0)
    r3_slot = tla.as_numeric(0)
    r0_link = tla.as_numeric(0)
    r1_link = tla.as_numeric(0)
    r2_link = tla.as_numeric(0)
    r3_link = tla.as_numeric(0)
    stage_ahead = linear_pair_rows > 0 and linear_pair_rows % KV_BLOCK == 0
    # The workspace can stage one tile beyond the Cube's three L1 slots.
    stage_slots = KV_SLOTS + int(stage_ahead)
    # 共享暂存：配对两核（2k/2k+1）共用一个 2*stage_slots 槽的 ws 区。
    share_slots = 2 * stage_slots if shared_pair else stage_slots
    ws_base = tla.arch.block_idx() * (stage_slots * KV_STAGE_STRIDE)
    if shared_pair:
        ws_base = tla.arch.block_idx() // 2 * (share_slots * KV_STAGE_STRIDE)
    n_steps = (total_tasks - task0 + q_bn - 1) // q_bn
    if n_steps < 0:
        n_steps = tla.as_numeric(0)
    pair_chunk = 128 if contiguous_pairs or contiguous_prefix else 32 if overlap_folded_pv else 8
    stripe_pairs = pair_chunk * q_bn
    complete = tla.as_numeric(0)
    tail_start = tla.as_numeric(0)
    tail_end = tla.as_numeric(0)
    first_single = (
        task0 - (q_bn - paired_prefix)
        if trailing_tail_queries
        else (task0 if leading_tail_queries else (task0 * paired_prefix + q_bn // 2) // q_bn)
        if split_tail_queries
        else 0
    )
    warm_steps = (
        (first_single >= 0).to(tla.Int32)
        if trailing_tail_queries
        else (
            (task0 < paired_prefix).to(tla.Int32)
            if leading_tail_queries
            else ((task0 + 1) * paired_prefix + q_bn // 2) // q_bn - first_single
        )
        if split_tail_queries
        else 1
        if paired_prefix
        else 0
    )
    linear_begin = tla.as_numeric(0)
    if trailing_tail_queries:
        paired_queries = (linear_pair_rows - paired_prefix) // q_bn
        linear_begin = task0 * paired_queries
        n_steps = warm_steps + paired_queries
    elif split_tail_queries:
        paired_queries = (linear_pair_rows - paired_prefix) // q_bn
        linear_begin = paired_prefix + task0 * paired_queries
        n_steps = warm_steps + paired_queries
    elif linear_pair_rows:
        pairs = (linear_pair_rows + 1) // 2
        linear_begin = 2 * (task0 * pairs // q_bn)
        limit = 2 * ((task0 + 1) * pairs // q_bn)
        limit = limit if limit < linear_pair_rows else linear_pair_rows
        n_steps = limit - linear_begin
    elif paired_fold:
        pair_rows = total_tasks - paired_prefix
        complete = pair_rows // (2 * stripe_pairs)
        tail_pairs = (pair_rows - 2 * complete * stripe_pairs + 1) // 2
        if center_pair_tail:
            pair_bias = q_bn // 2
            tail_start = complete * stripe_pairs + (task0 * tail_pairs + pair_bias) // q_bn
            tail_end = complete * stripe_pairs + ((task0 + 1) * tail_pairs + pair_bias) // q_bn
        else:
            tail_start = complete * stripe_pairs + task0 * tail_pairs // q_bn
            tail_end = complete * stripe_pairs + (task0 + 1) * tail_pairs // q_bn
        tail_limit = 2 * tail_end if 2 * tail_end < pair_rows else pair_rows
        tail_rows = tail_limit - 2 * tail_start
        n_steps = warm_steps + 2 * complete * pair_chunk + (tail_rows if tail_rows > 0 else 0)
    cached_ori_end = tla.as_numeric(-1)
    local_slot = tla.as_numeric(0)
    second_partition_nonempty = tla.as_numeric(0)
    split_cores = 2 * (total_tasks - q_bn)
    if split_decode:
        n_steps = tla.as_numeric(1)
        if task0 < split_cores:
            n_steps = tla.as_numeric(2)
    preload_q = overlap_cube and not local_init
    if tla.const_expr(preload_q):
        first_task = linear_begin
        if n_steps > 0:
            if trailing_tail_queries or linear_pair_rows and not split_tail_queries:
                first_task = linear_begin
            elif split_tail_queries:
                first_task = first_single if warm_steps > 0 else linear_begin
            else:
                first_task = _csa_blocked_query(
                    0, task0, warm_steps, paired_prefix, pair_chunk, stripe_pairs, complete,
                    tail_start,
                )
            if tla.const_expr(alias_query):
                with tla.cube():
                    _csa_load_alias_query(sync, bufs, q, first_task, 0, m, False)
            else:
                load_q(sync, bufs, q, first_task, m, dtype_in)
    if tla.const_expr(overlap_cube):
        _wait_for_csa_preprocessing(local_pairs)
    qk_lag = 1 if direct_kv else CSA_PRELOAD_NUM - 1
    for step in tla.range(n_steps + 1):
        task = task0 + step * q_bn
        next_query_hint = total_tasks
        if trailing_tail_queries:
            paired_task = linear_begin + step
            paired_steps_this_core = n_steps - warm_steps
            single_query = linear_pair_rows - paired_prefix + first_single
            is_single = (step >= paired_steps_this_core).to(tla.Int32)
            task = paired_task + is_single * (single_query - paired_task)
        elif arithmetic_tail_setup:
            paired_task = linear_begin + step - warm_steps
            is_single = (step < warm_steps).to(tla.Int32)
            task = paired_task + is_single * (task0 - paired_task)
        elif split_tail_queries:
            task = linear_begin + step - warm_steps
            if step < warm_steps:
                task = first_single
            if step + 1 < n_steps:
                next_query_hint = linear_begin + step + 1 - warm_steps
        elif linear_pair_rows:
            task = linear_begin + step
            if step + 1 < n_steps:
                next_query_hint = task + 1
        elif paired_fold:
            task = _csa_blocked_query(
                step, task0, warm_steps, paired_prefix, pair_chunk, stripe_pairs, complete,
                tail_start,
            )
            if step + 1 < n_steps:
                next_query_hint = _csa_blocked_query(
                    step + 1, task0, warm_steps, paired_prefix, pair_chunk, stripe_pairs, complete,
                    tail_start,
                )
        if split_decode and step == 1:
            task = q_bn + task0 // 2
        n_tiles = tla.as_numeric(0)
        has_multiplicities = tla.as_numeric(0)
        pair_role = tla.as_numeric(0)
        seq = tla.as_numeric(0)
        tok = tla.as_numeric(0)
        rowq = tla.as_numeric(0)
        start_idx = tla.as_numeric(0)
        vis = tla.as_numeric(0)
        kv_len = tla.as_numeric(0)
        n_ori_tiles = tla.as_numeric(0)
        ori_tile_start = tla.as_numeric(0)
        cmp_lines = tla.as_numeric(0)
        cmp_skip = tla.as_numeric(0)
        kv_row0 = tla.as_numeric(0)
        cmp_row0 = tla.as_numeric(0)
        if step < n_steps:
            if linear_pair_rows:
                tok = task
                end = tok + (linear_ori_rows - linear_pair_rows + 1)
                vis = end if end < KV_BLOCK else KV_BLOCK
                start_idx = end - vis
                n_ori_tiles = tla.as_numeric(1)
                marked = topk[tok * 8]
                has_multiplicities = (marked > 0).to(tla.Int32)
                sparse_count = marked if marked >= 0 else -marked
                if trailing_tail_queries:
                    matched = (sparse_count > idx_width).to(tla.Int32)
                    pair_role = matched * (1 + step % 2)
                    cmp_lines = sparse_count - matched * (idx_width + 1)
                elif arithmetic_tail_setup:
                    matched = (sparse_count > idx_width).to(tla.Int32)
                    cmp_lines = sparse_count - matched * (idx_width + 1)
                    pair_role = matched * (1 + (step - warm_steps) % 2)
                else:
                    if sparse_count > idx_width:
                        sparse_count = sparse_count - idx_width - 1
                        pair_step = step - warm_steps if split_tail_queries else step
                        pair_role = 1 + pair_step % 2
                    cmp_lines = sparse_count if sparse_count < linear_cmp_rows else linear_cmp_rows
                n_tiles = 1 + (cmp_lines + KV_BLOCK - 1) // KV_BLOCK
            else:
                tok = task // g_split
                rowq = tok
                if tla.const_expr(known_lengths):
                    cmp_len = tla.as_numeric(fold_config.compressed_rows)
                    q_len = tla.as_numeric(fold_config.rows)
                    disp = fold_config.original_rows - fold_config.rows
                    end_idx = rowq + (disp + 1)
                    if disp < 0:
                        end_idx = end_idx if end_idx > 0 else 0
                    vis = end_idx if end_idx < KV_BLOCK else KV_BLOCK
                    start_idx = end_idx - vis
                    n_ori_tiles = tla.as_numeric(1) if disp >= 0 else (vis > 0).to(tla.Int32)
                else:
                    if tla.const_expr(q_span > 0):
                        seq = tok // q_span
                        rowq = tok % q_span
                        q_len = tla.as_numeric(q_span)
                    else:
                        seq, rowq = _locate_seq(cu_q, tok, num_seqs)
                        q_len = cu_q[seq + 1] - cu_q[seq]
                    kv_len = cu_kv[seq + 1] - cu_kv[seq]
                    cmp_len = cu_cmp[seq + 1] - cu_cmp[seq]
                    start_idx, end_idx, vis = _original_window(
                        rowq, q_len, kv_len, ori_mask_mode, ori_win_left, ori_win_right,
                    )
                    n_ori_tiles = (vis + KV_BLOCK - 1) // KV_BLOCK
                sparse_count = topk[tok * 8] if paired_fold else topk[tok]
                if folded:
                    has_multiplicities = (sparse_count > 0).to(tla.Int32)
                    if sparse_count < 0:
                        sparse_count = -sparse_count
                    if paired_fold and sparse_count > idx_width:
                        sparse_count = sparse_count - idx_width - 1
                        pair_role = 1 + (step - (1 if paired_prefix else 0)) % 2
                if sparse_count > idx_width:
                    sparse_count = tla.as_numeric(idx_width)
                if sparse_count < 0:
                    sparse_count = tla.as_numeric(0)
                if tla.const_expr(known_lengths):
                    cmp_lines = cmp_len
                else:
                    next_cmp = cmp_len * cmp_ratio
                    if cmp_mask_mode != 0:
                        next_cmp = cmp_len * cmp_ratio + resid[seq] - q_len
                    cmp_end = (rowq + 1 + next_cmp) // cmp_ratio
                    cmp_lines = _clamp_row_count(cmp_end, cmp_len)
                if cmp_lines > sparse_count:
                    cmp_lines = sparse_count
                if split_decode and step == 1:
                    key_budget = cmp_lines - vis // 2
                    half_cmp = (key_budget + 32) // 64 * 32
                    half_cmp = half_cmp if half_cmp > 0 else 0
                    half_cmp = half_cmp if half_cmp < cmp_lines else cmp_lines
                    if task0 % 2 == 0:
                        cmp_lines = half_cmp
                    else:
                        cmp_skip = half_cmp
                        cmp_lines = cmp_lines - half_cmp if cmp_lines > half_cmp else 0
                        n_ori_tiles = tla.as_numeric(0)
                        second_partition_nonempty = (cmp_lines > 0).to(tla.Int32)
                n_tiles = n_ori_tiles + (cmp_lines + KV_BLOCK - 1) // KV_BLOCK
                if tla.const_expr(known_lengths):
                    kv_row0 = start_idx
                else:
                    kv_row0 = cu_kv[seq] + start_idx
                    cmp_row0 = cu_cmp[seq]
            if local_init:
                if n_tiles == 0:
                    with tla.vector():
                        head_base = task * m + tla.arch.sub_block_idx() * rows
                        init_output_gm(
                            sync, bufs, out, head_base * HEAD_DIM, rows * HEAD_DIM, INIT_POP_ELE,
                            dtype_in,
                        )
                        if enable_lse == 1:
                            init_output_gm(
                                sync, bufs, lse, head_base, rows, INIT_POP_ELE, tla.Float32,
                                use_lse_buf=1,
                            )
        partially_shared = False
        if tla.const_expr(share_partial_rows):
            if step < n_steps and pair_role == 2:
                partially_shared = topk[tok * 8 + 1] == 112
        n_body = n_tiles
        if step == n_steps:
            if g_done > 0:
                n_body = n_tiles + qk_lag + 1
        for i in tla.range(n_body):
            x = g_done + i
            if i < n_tiles:
                j0 = i
                nv0 = tla.as_numeric(0)
                nl0 = tla.as_numeric(0)
                is_ori_tile = j0 < n_ori_tiles
                cmp_tile = j0 - n_ori_tiles
                ori_tile = j0
                if folded and pair_role == 2:
                    is_ori_tile = j0 > 0 and j0 <= n_ori_tiles
                    cmp_tile = 0 if j0 == 0 else j0 - n_ori_tiles
                    ori_tile = j0 - 1
                if is_ori_tile:
                    if tla.const_expr(known_lengths):
                        # The folded path has at most one visible original tile.
                        nv0 = vis
                        nl0 = vis
                    else:
                        nv0 = vis - ori_tile * KV_BLOCK
                        if nv0 > KV_BLOCK:
                            nv0 = tla.as_numeric(KV_BLOCK)
                        nl0 = vis - ori_tile * KV_BLOCK
                        nl0 = _clamp_row_count(nl0, KV_BLOCK)
                else:
                    nv0 = cmp_lines - cmp_tile * KV_BLOCK
                    if folded and pair_role == 1:
                        nv0 = tla.as_numeric(KV_BLOCK) if j0 + 1 == n_tiles else nv0 - KV_BLOCK
                    if nv0 > KV_BLOCK:
                        nv0 = tla.as_numeric(KV_BLOCK)
                    nl0 = nv0
                    if nl0 < 0:
                        nl0 = tla.as_numeric(0)
                r0_task = task
                r0_j = j0
                r0_nt = n_tiles
                r0_nvalid = nv0
                r0_nload = nl0
                if not arithmetic_tail_setup and (not trailing_tail_queries):
                    r0_kvrow0 = next_query_hint if paired_fold else kv_row0
                r0_start = start_idx
                r0_seq = seq
                r0_iscmp = tla.as_numeric(0)
                if (
                    folded
                    and is_ori_tile
                    and (alias_query or cmp_lines > 0 and (pair_role != 2 or cmp_lines > KV_BLOCK))
                ):
                    r0_iscmp = tla.as_numeric(-1)
                    if tla.const_expr(alias_query):
                        # Adjacent original tiles cannot share the resident cache before PV consumes it.
                        if x > 0 and r1_iscmp == -1:
                            r0_iscmp = tla.as_numeric(-2)
                if folded:
                    r0_link = tla.as_numeric(0)
                    if pair_role == 1 and j0 + 1 == n_tiles:
                        r0_link = tla.as_numeric(1)
                    # Link 3 borrows a tile prefix. Link 4 keeps the slot reserved
                    # for the private rows until the original tile is consumed.
                    if pair_role == 2 and j0 == 0:
                        r0_link = tla.as_numeric(3) if partially_shared else tla.as_numeric(2)
                        r0_slot = (k_cursor + KV_SLOTS - 1) % KV_SLOTS
                    else:
                        if partially_shared and is_ori_tile:
                            r0_link = tla.as_numeric(4)
                        r0_slot = k_cursor
                        k_cursor = (k_cursor + 1) % KV_SLOTS
                if not is_ori_tile:
                    r0_iscmp = tla.as_numeric(1)
                    if folded:
                        r0_start = cmp_tile * KV_BLOCK if has_multiplicities == 1 else -1
                        r0_nload = KV_BLOCK if x < KV_SLOTS else nv0
                if direct_kv:
                    if x == 0:
                        q_first = 2 * ((task - task0) // q_bn)
                        load_q(
                            sync, bufs, q, task, m, dtype_in, slot_a=q_first % 3,
                            slot_b=(q_first + 1) % 3,
                        )
                    slot0 = x % KV_SLOTS
                    if j0 >= n_ori_tiles:
                        idx0 = tok * idx_width + (j0 - n_ori_tiles) * KV_BLOCK + cmp_skip
                        gather_decode_kv_to_l1(
                            sync, bufs, cmp_kv, idx, idx0, cmp_bt, seq, cmp_pa_max_blocks,
                            cmp_pa_block_size, 0, nl0, slot0, True, use_run_dma=batched_decode,
                            chunk_rows=32 if bulk_record else 16, topk_value_mode=topk_value_mode,
                            record_bytes=record_bytes, fp4=cmp_fp4, dtype=dtype_in,
                            page_stride=cmp_pa_stride,
                        )
                    else:
                        gather_decode_kv_to_l1(
                            sync, bufs, ori_kv, idx, 0, ori_bt, seq, ori_pa_max_blocks,
                            ori_pa_block_size, start_idx + j0 * KV_BLOCK, nl0, slot0, False,
                            chunk_rows=32 if bulk_record else 16, topk_value_mode=topk_value_mode,
                            record_bytes=record_bytes, dtype=dtype_in,
                            page_stride=ori_pa_stride,
                        )
                elif not is_ori_tile:
                    base_line0 = cmp_tile * KV_BLOCK
                    slot0 = r0_slot if folded else (x - x // share_slots * share_slots if shared_pair else x % KV_SLOTS)
                    islot = x - x // 2 * 2
                    if folded:
                        if r0_link != 2:
                            if not stage_ahead or i == 0:
                                gather_offset = base_line0
                                gather_valid = nv0
                                gather_count = r0_nload
                                if share_partial_rows and r0_link == 3:
                                    gather_offset = gather_offset + 112
                                    gather_valid = tla.as_numeric(16)
                                    gather_count = gather_valid
                                gather_folded_to_workspace(
                                    sync, bufs, ws, cmp_kv, idx, tok * idx_width + gather_offset,
                                    gather_valid, gather_count,
                                    x % stage_slots if stage_ahead else slot0, ws_base,
                                    fold_page_shift, alignment=2 if center_pair_tail else 8,
                                    first_ready=first_gather_ready,
                                )
                    elif kv_layout == 2 and (not use_vec_gather):
                        gather_kv_rows_pa_pairwise(
                            sync, bufs, ws, cmp_kv, idx, tok, idx_width, base_line0, nl0, slot0,
                            KV_STAGE_STRIDE, ws_base, block_table=cmp_bt, bt_seq=seq,
                            bt_max=cmp_pa_max_blocks, pa_block_size=cmp_pa_block_size,
                            pa_stride=cmp_pa_stride, topk_value_mode=topk_value_mode,
                        )
                    elif is_vec_s2phyaddr == 1:
                        gather_kv_rows_ring(
                            sync, bufs, ws, cmp_kv, idx, tok, idx_width, cmp_row0, base_line0, nl0,
                            slot0, KV_STAGE_STRIDE, islot, ws_base,
                        )
                    else:
                        gather_kv_rows(
                            sync, bufs, ws, cmp_kv, idx, tok, idx_width, base_line0, nl0, cmp_row0,
                            slot0, KV_STAGE_STRIDE, ws_base, block_table=cmp_bt, bt_seq=seq,
                            bt_max=cmp_pa_max_blocks, pa_block_size=cmp_pa_block_size,
                            pa_stride=cmp_pa_stride, topk_value_mode=topk_value_mode,
                        )
                if stage_ahead:
                    staged_tile = j0 + 1
                    if staged_tile < n_tiles:
                        have_compressed = staged_tile >= n_ori_tiles
                        if pair_role == 2:
                            have_compressed = staged_tile > n_ori_tiles
                        if have_compressed:
                            staged_cmp_tile = staged_tile - n_ori_tiles
                            staged_valid = cmp_lines - staged_cmp_tile * KV_BLOCK
                            if pair_role == 1:
                                staged_valid = (
                                    tla.as_numeric(KV_BLOCK) if staged_tile + 1 == n_tiles else staged_valid - KV_BLOCK
                                )
                            if staged_valid > KV_BLOCK:
                                staged_valid = tla.as_numeric(KV_BLOCK)
                            staged_rows = KV_BLOCK if x + 1 < KV_SLOTS else staged_valid
                            gather_folded_to_workspace(
                                sync, bufs, ws, cmp_kv, idx,
                                tok * idx_width + staged_cmp_tile * KV_BLOCK, staged_valid,
                                staged_rows, (x + 1) % stage_slots, ws_base, fold_page_shift,
                                alignment=2 if center_pair_tail else 8,
                                first_ready=first_gather_ready,
                            )
            if not direct_kv and x >= 1:
                if i < n_tiles + 1:
                    xg1 = x - 1
                    slot_k1 = r1_slot if folded else xg1 % KV_SLOTS
                    if xg1 == 0 and not preload_q:
                        qn1 = (r1_task - task0) // q_bn
                        qa1, qb1 = _query_half_slots(qn1)
                        load_q(
                            sync, bufs, q, r1_task, m, dtype_in, slot_a=0 if folded else qa1,
                            slot_b=1 if folded else qb1,
                        )
                    if g_split == 2:
                        if s2_budget > 0:
                            s2_budget = s2_budget - 1
                            if not shared_pair:
                                split_g_mte2_pair(sync)
                    if r1_iscmp == 1:
                        if share_partial_rows and r1_link == 3:
                            gm_private = ws.ptr + ws_base + (xg1 % stage_slots) * KV_STAGE_STRIDE
                            private_slot = (slot_k1 + 1) % KV_SLOTS
                            _csa_load_pair_private_rows(sync, bufs, gm_private, private_slot, private_ready)
                        elif not folded or r1_link != 2:
                            stage_slot = (
                                xg1 - xg1 // stage_slots * stage_slots
                                if stage_ahead
                                else (xg1 - xg1 // share_slots * share_slots if shared_pair else slot_k1)
                            )
                            gm = ws.ptr + ws_base + stage_slot * KV_STAGE_STRIDE
                            if first_gather_ready is not None and r1_nvalid > 64:
                                _csa_load_staged_rows(
                                    sync, bufs, gm, r1_nload, slot_k1, phase0, phase1, phase0_free,
                                    first_gather_ready, 2 if center_pair_tail else 8,
                                )
                            else:
                                wait_kv_stage(sync)
                                if shared_pair:
                                    # 已确认本核 MTE3 写完成，再与配对核汇合，
                                    # 保证读取共享槽时对方半区也已落盘。
                                    split_g_mte2_pair(sync)
                                if folded and r1_nvalid > 64:
                                    _csa_load_k_head_halves(
                                        sync, bufs, gm, r1_nload, slot_k1, dtype_in, phase0, phase1,
                                        phase0_free, 256 if overlap_folded_pv else 384,
                                        split_columns=center_pair_tail,
                                        split_prefix=trailing_tail_queries,
                                    )
                                else:
                                    load_k_ptr(sync, bufs, gm, r1_nload, slot_k1, dtype_in)
                    elif folded and r1_iscmp == -1:
                        _csa_load_cyclic_ori(
                            sync, bufs, ori_kv, ori_bt, r1_start, cached_ori_end, slot_k1, dtype_in,
                            ori_pa_block_size, ori_pa_stride, ori_free, cached_ori_columns,
                            query_panels=(q, r1_task, m, xg1 == 0) if alias_query else None,
                            reserved_slot=share_partial_rows and r1_link == 4,
                        )
                        cached_ori_end = r1_start + KV_BLOCK
                    elif alias_query and r1_iscmp == -2:
                        _csa_load_original_with_borrowed_query(
                            sync, bufs, ori_kv, ori_bt, r1_start, slot_k1, ori_pa_block_size,
                            ori_pa_stride, q, r1_task, m, r2_slot,
                        )
                    elif folded:
                        _csa_load_full_ori(
                            sync, bufs, ori_kv, ori_bt, r1_start, slot_k1, dtype_in,
                            ori_pa_block_size, ori_pa_stride,
                        )
                    elif ori_pa_block_size > 0:
                        load_k_pa(
                            sync, bufs, ori_kv, ori_bt, r1_seq, r1_start + r1_j * KV_BLOCK,
                            r1_nload, slot_k1, dtype_in, ori_pa_block_size, ori_pa_stride,
                            ori_pa_max_blocks, ori_pa_pages,
                            fill_tail=(xg1 < KV_SLOTS).to(tla.Int32) if folded else tla.as_numeric(0),
                        )
                    else:
                        load_k(
                            sync, bufs, ori_kv, r1_kvrow0, r1_j, r1_nload, slot_k1, dtype_in,
                        )
                elif g_split == 2:
                    if s2_budget > 0:
                        s2_budget = s2_budget - 1
                        split_g_mte2_pair(sync)
            if x >= qk_lag:
                if i < n_tiles + qk_lag:
                    xg2 = x - qk_lag
                    slot_s2 = xg2 - xg2 // P_SLOTS * P_SLOTS
                    slot_k2 = r2_slot if folded else xg2 % KV_SLOTS
                    slot_sum_rd = slot_s2
                    if r2_j > 0:
                        slot_sum_rd = 1 - slot_s2
                    q_nta2 = (r2_task >= q_bn).to(tla.Int32) if split_decode else (r2_task - task0) // q_bn
                    qa2, qb2 = _query_half_slots(q_nta2)
                    if r2_j == 0 and (not folded):
                        goff2 = (r2_task - r2_task // g_split * g_split) * m
                        if split_decode and has_sinks == 1 and (r2_task >= q_bn) and (task0 % 2 == 1):
                            vec_init_from_sinks(
                                sync, bufs, sinks, r2_task, m, rows, dtype_in, goff2, 0,
                                slot_sum=slot_s2, slot_max=slot_s2, clear_o=0,
                            )
                        else:
                            vec_init_from_sinks(
                                sync, bufs, sinks, r2_task, m, rows, dtype_in, goff2, has_sinks,
                                slot_sum=slot_s2, slot_max=slot_s2, clear_o=0,
                            )
                    if folded:
                        process_vec1_csa(
                            sync, bufs, softmax_scale, r2_nvalid, m, rows, dtype_in, slot_s2,
                            slot_s2, slot_sum_rd, cmp_phy,
                            r2_task * idx_width + (r2_start if r2_start >= 0 else tla.as_numeric(0)),
                            r2_iscmp == 1 and r2_start >= 0, cached_initial=True,
                            first_tile=r2_j == 0, compact_probabilities=compact_probabilities,
                            single_p_l1=single_p_l1,
                        )
                    elif direct_kv:
                        process_vec1_csa(
                            sync, bufs, softmax_scale, r2_nvalid, m, rows, dtype_in, slot_s2,
                            slot_s2, slot_sum_rd, cmp_phy, 0, False, use_weights=False,
                            one_ub_score=bulk_record,
                        )
                    else:
                        process_vec1(
                            sync, bufs, softmax_scale, r2_nvalid, m, rows, dtype_in, slot_s=slot_s2,
                            slot_p=slot_s2, preload=1, slot_sum_rd=slot_sum_rd,
                            slot_max_rd=slot_sum_rd,
                        )
                    phased = (
                        folded
                        and r2_iscmp == 1
                        and (r2_nvalid > 64)
                        and (r2_link < 2 if share_partial_rows else r2_link != 2)
                    )
                    alias_query_slot = None
                    if tla.const_expr(alias_query):
                        alias_query_slot = (
                            r1_slot
                            if r2_link == 2 or (share_partial_rows and r2_link == 3)
                            else r3_slot
                            if r2_iscmp == -2
                            else r2_slot
                        )
                    prefetched_k = overlap_folded_pv and not prefetch_folded_v
                    pv0 = (
                        (
                            x >= qk_lag + 1, r3_slot, r3_nvalid, r3_iscmp, ori_free,
                            single_probability_bank,
                        )
                        if prefetch_folded_v
                        else None
                    )
                    if r2_nvalid <= 112:
                        width_2 = (r2_nvalid + 15) // 16 * 16
                        iterate_bmm1(
                            sync, bufs, slot_k2, m, r2_j + 1 == r2_nt, r2_j == 0, dtype_in,
                            slot_s=slot_s2, q_slot_a=0 if folded else qa2,
                            q_slot_b=1 if folded else qb2, n_blk=width_2, direct_kv=direct_kv,
                            phase0_free=phase0_free, phase0=phase0, phase1=phase1, phased=phased,
                            keep_q=folded or shared_pair,
                            reuse_k=folded and (r2_link == 2 or (share_partial_rows and r2_link == 3)),
                            q_prefix_free=q_prefix_free, cached_ori=folded and r2_iscmp == -1,
                            unit_sync=overlap_folded_pv, pv0=pv0,
                            keep_q_suffix=keep_folded_q_suffix, prefetched_k=prefetched_k,
                            one_ub_score=bulk_record, cached_ori_columns=cached_ori_columns,
                            alias_query_slot=alias_query_slot, split_rows=False,
                        )
                    else:
                        iterate_bmm1(
                            sync, bufs, slot_k2, m, r2_j + 1 == r2_nt, r2_j == 0, dtype_in,
                            slot_s=slot_s2, q_slot_a=0 if folded else qa2,
                            q_slot_b=1 if folded else qb2, direct_kv=direct_kv,
                            phase0_free=phase0_free, phase0=phase0, phase1=phase1, phased=phased,
                            keep_q=folded or shared_pair,
                            reuse_k=folded and (r2_link == 2 or (share_partial_rows and r2_link == 3)),
                            q_prefix_free=q_prefix_free, cached_ori=folded and r2_iscmp == -1,
                            unit_sync=overlap_folded_pv, pv0=pv0,
                            keep_q_suffix=keep_folded_q_suffix, prefetched_k=prefetched_k,
                            one_ub_score=bulk_record, cached_ori_columns=cached_ori_columns,
                            alias_query_slot=alias_query_slot,
                            split_rows=share_partial_rows and r2_link == 3,
                        )
                    following_task = total_tasks
                    if trailing_tail_queries:
                        last_paired_query = linear_begin + n_steps - warm_steps - 1
                        following_single = total_tasks - paired_prefix + first_single
                        following_task = (
                            r2_task + 1
                            if r2_task < last_paired_query
                            else following_single
                            if warm_steps > 0 and r2_task == last_paired_query
                            else total_tasks
                        )
                    else:
                        following_task = (
                            (linear_begin if r2_task < paired_prefix else r2_task + 1)
                            if arithmetic_tail_setup
                            else r2_kvrow0
                            if paired_fold
                            else r2_task + q_bn
                        )
                    prefetch_limit = linear_begin + n_steps - warm_steps if arithmetic_tail_setup else total_tasks
                    if folded and not alias_query and r2_j == 0 and (following_task < prefetch_limit):
                        _csa_prefetch_q_half(sync, bufs, q, following_task, 0, False, q_prefix_free)
                    if not alias_query and r2_j + 1 == r2_nt:
                        if i < n_tiles + qk_lag - 1:
                            next_task = r1_task if split_decode else following_task
                            qn_p = q_nta2 + 1
                            if direct_kv:
                                next_task = r0_task
                                if not split_decode:
                                    qn_p = (next_task - task0) // q_bn
                            qap, qbp = _query_half_slots(qn_p)
                            if folded:
                                _csa_prefetch_q_half(sync, bufs, q, next_task, 1, True)
                            else:
                                load_q(
                                    sync, bufs, q, next_task, m, dtype_in, slot_a=qap, slot_b=qbp,
                                )
            if x >= qk_lag + 1:
                xg3 = x - (qk_lag + 1)
                slot_k3 = r3_slot if folded else xg3 % KV_SLOTS
                slot_p3 = xg3 - xg3 // P_SLOTS * P_SLOTS
                if not folded:
                    wait_p_ready(sync)
                first_pv = r3_j == 0
                finish_pv = r3_j + 1 == r3_nt and (not split_decode or r3_task < q_bn)
                if overlap_folded_pv:
                    first_v_loaded = i < n_tiles + qk_lag if prefetch_folded_v else False
                    wait_single_p = True
                    signal_single_p = True
                    if linear_pair_rows:
                        drain_pair = step == n_steps and g_done > 1
                        wait_single_p = drain_pair and i == n_body - 1
                        signal_single_p = drain_pair and i == n_body - 2

                    def issue_pv(width, compact, cached, columns=D_CHUNK, split_rows=False):
                        _csa_issue_folded_pv_tile(
                            sync, bufs, out, lse, r3_task, m, rows, dtype_in, slot_k3, slot_p3,
                            width, compact, cached, ori_free, first_pv, finish_pv, enable_lse == 1,
                            o_free_right, o_ready_right, single_p_free, columns=columns,
                            first_v_loaded=first_v_loaded, wait_single_p=wait_single_p,
                            signal_single_p=signal_single_p, early_lse=early_lse,
                            terminal_output_event=single_probability_bank, single_p_l1=single_p_l1,
                            cached_ori_columns=cached_ori_columns, split_rows=split_rows,
                        )

                    if single_probability_bank and r3_iscmp == 1 and r3_nvalid <= 64:
                        width = (r3_nvalid + 15) // 16 * 16
                        issue_pv(width, True, False, HEAD_DIM // 2)
                    elif r3_nvalid > 112:
                        issue_pv(
                            KV_BLOCK, False, r3_iscmp == -1,
                            split_rows=share_partial_rows and r3_link == 3,
                        )
                    elif r3_nvalid <= 16:
                        issue_pv(16, True, r3_iscmp == -1)
                    elif r3_nvalid <= 32:
                        issue_pv(32, True, r3_iscmp == -1)
                    else:
                        width = (r3_nvalid + 15) // 16 * 16
                        issue_pv(width, True, r3_iscmp == -1)
                else:
                    for ordinary_pv_segment in (0, 1, 2, 3):
                        if folded and r3_nvalid <= 16:
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, n_k=16, compact=True, preload_v=True,
                                cached_ori=r3_iscmp == -1, ori_free=ori_free,
                            )
                        elif folded and r3_nvalid <= 32:
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, n_k=32, compact=True, preload_v=True,
                                cached_ori=r3_iscmp == -1, ori_free=ori_free,
                            )
                        elif (folded or direct_kv) and r3_nvalid <= 112:
                            width_3 = (r3_nvalid + 15) // 16 * 16
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, n_k=width_3, compact=True, preload_v=folded,
                                cached_ori=folded and r3_iscmp == -1, ori_free=ori_free,
                            )
                        else:
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, preload_v=folded,
                                cached_ori=folded and r3_iscmp == -1, ori_free=ori_free,
                            )
                if direct_kv:
                    with tla.cube():
                        _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                if folded or direct_kv:
                    if folded and r3_link != 1:
                        release_k(sync, slot_k3)
                    if not overlap_folded_pv:
                        iterate_bmm2_fixpipe(sync, bufs, m, start_output=first_pv)
                        _csa_pv_update(
                            sync, bufs, out, lse, r3_task, m, rows, slot_p3, dtype_in, first_pv,
                            finish_pv, folded, enable_lse == 1,
                        )
                else:
                    iterate_bmm2_fixpipe(sync, bufs, m)
                    fresh_v3 = r3_j == 0
                    for seg in (0, 1, 2, 3):
                        process_vec2_seg(
                            sync, bufs, seg, m, rows, dtype_in, fresh_v3, slot_dm=slot_p3,
                        )
                    release_k(sync, slot_k3)
                if r3_j + 1 == r3_nt:
                    if split_decode and r3_task >= q_bn:
                        local_slot = slot_p3
                    else:
                        if not (folded or direct_kv):
                            bmm2_data_copy_out(
                                sync, bufs, out, r3_task, m, rows, dtype_in, slot_sum=slot_p3,
                            )
                        if enable_lse == 1 and (not (folded or direct_kv)):
                            lse_copy_out(
                                sync,
                                bufs,
                                lse,
                                r3_task,
                                m,
                                rows,
                                slot=slot_p3,
                                row_base=r3_task // g_split * head_num
                                + (r3_task - r3_task // g_split * g_split) * half_g,
                            )
            if overlap_folded_pv and not prefetch_folded_v:
                if x >= 1 and i < n_tiles + 1:
                    early_phase = (
                        (r1_iscmp == 1) and (r1_nvalid > 64) and (r1_link < 2 if share_partial_rows else r1_link != 2)
                    )
                    if r1_nvalid > 112:
                        _csa_prefetch_score_k(
                            sync, bufs, r1_slot, KV_BLOCK, dtype_in, phase0, phase1, phase0_free,
                            early_phase, r1_link == 2 or (share_partial_rows and r1_link == 3),
                            r1_iscmp == -1, split_rows=share_partial_rows and r1_link == 3,
                            private_ready=private_ready,
                        )
                    else:
                        early_width = (r1_nvalid + 15) // 16 * 16
                        _csa_prefetch_score_k(
                            sync, bufs, r1_slot, early_width, dtype_in, phase0, phase1, phase0_free,
                            early_phase, r1_link == 2 or (share_partial_rows and r1_link == 3),
                            r1_iscmp == -1, split_rows=False,
                        )
            rt = r2_task
            r3_task = rt
            rt = r2_j
            r3_j = rt
            rt = r2_nt
            r3_nt = rt
            rt = r2_nvalid
            r3_nvalid = rt
            rt = r2_iscmp
            r3_iscmp = rt
            r3_slot = r2_slot
            r3_link = r2_link
            if direct_kv:
                if i < n_tiles:
                    r2_task = r0_task
                    r2_j = r0_j
                    r2_nt = r0_nt
                    r2_nvalid = r0_nvalid
            else:
                r2_task = r1_task
                r2_j = r1_j
                r2_nt = r1_nt
                r2_nvalid = r1_nvalid
                r2_kvrow0 = r1_kvrow0
                r2_start = r1_start
                r2_iscmp = r1_iscmp
                r2_slot = r1_slot
                r2_link = r1_link
                if i < n_tiles:
                    r1_task = r0_task
                    r1_j = r0_j
                    r1_nt = r0_nt
                    r1_nvalid = r0_nvalid
                    r1_nload = r0_nload
                    r1_kvrow0 = r0_kvrow0
                    r1_start = r0_start
                    r1_iscmp = r0_iscmp
                    r1_slot = r0_slot
                    r1_link = r0_link
                    r1_seq = r0_seq
        g_done = g_done + n_tiles
    if split_decode:
        pair = task0 // 2
        if task0 < split_cores and task0 % 2 == 1:
            _publish_decode_partition(
                sync, bufs, ws, cmp_phy, pair, rows, local_slot, second_partition_nonempty == 1,
            )
        with tla.vector():
            tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE2)
        if task0 < split_cores and task0 % 2 == 0:
            _merge_decode_partition(
                sync, bufs, ws, cmp_phy, out, lse, pair, q_bn + pair, rows, local_slot,
                enable_lse == 1, dtype_in,
            )
    if g_split == 2:
        for _k in tla.range(s2_budget):
            if shared_pair:
                # 共享槽收尾：整核屏障，确保配对两核的 ws 读写全部完成后才退出。
                pair_rendezvous(sync)
            else:
                split_g_mte2_pair(sync)


@tla.kernel(core_ratio=tla.arch.C1V2)
def sparse_flash_mla_swa_fused_kernel(
    q: tla.Tensor, ori_kv: tla.Tensor, cmp_kv: tla.Tensor, ori_bt: tla.Tensor, cmp_bt: tla.Tensor,
    idx: tla.Tensor, topk: tla.Tensor, cu_q: tla.Tensor, cu_kv: tla.Tensor, cu_cmp: tla.Tensor,
    resid: tla.Tensor, sinks: tla.Tensor, out: tla.Tensor, lse: tla.Tensor, tiling: tla.Tensor,
    ws: tla.Tensor, cmp_phy: tla.Tensor, softmax_scale: tla.Float32, head_num: tla.Constexpr[int],
    head_dim: tla.Constexpr[int], num_seqs: tla.Constexpr[int], idx_width: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int], ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int], cmp_mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int], ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int], ori_pa_max_blocks: tla.Constexpr[int],
    ori_pa_pages: tla.Constexpr[int], cmp_pa_block_size: tla.Constexpr[int],
    cmp_pa_stride: tla.Constexpr[int], cmp_pa_max_blocks: tla.Constexpr[int],
    g_split: tla.Constexpr[int], has_sinks: tla.Constexpr[int], enable_lse: tla.Constexpr[int],
    topk_value_mode: tla.Constexpr[int], kv_layout: tla.Constexpr[int],
    is_vec_s2phyaddr: tla.Constexpr[int], cmp_phy_width: tla.Constexpr[int],
    fused_dequant: tla.Constexpr[int] = 0, local_init: tla.Constexpr[bool] = False,
    direct_kv: tla.Constexpr[bool] = False, folded: tla.Constexpr[bool] = False,
    fold_page_shift: tla.Constexpr[int] = 0, split_decode: tla.Constexpr[bool] = False,
    paired_fold: tla.Constexpr[bool] = False, paired_prefix: tla.Constexpr[int] = 0,
    overlap_folded_pv: tla.Constexpr[bool] = False,
    compact_probabilities: tla.Constexpr[bool] = False,
    single_probability_bank: tla.Constexpr[bool] = False,
    contiguous_pairs: tla.Constexpr[bool] = False,
    keep_folded_q_suffix: tla.Constexpr[bool] = False,
    prefetch_folded_v: tla.Constexpr[bool] = False, linear_pair_rows: tla.Constexpr[int] = 0,
    linear_ori_rows: tla.Constexpr[int] = 0, linear_cmp_rows: tla.Constexpr[int] = 0,
    split_tail_queries: tla.Constexpr[bool] = False, center_pair_tail: tla.Constexpr[bool] = False,
    leading_tail_queries: tla.Constexpr[bool] = False,
    arithmetic_tail_setup: tla.Constexpr[bool] = False,
    trailing_tail_queries: tla.Constexpr[bool] = False, q_span: tla.Constexpr[int] = 0,
    cmp_fp4: tla.Constexpr[bool] = False, record_bytes: tla.Constexpr[int] = REC_BYTES,
    preprocessing: _KvPreparation | None = None,
) -> None:
    dtype_in = q.ptr.dtype
    batched_decode = direct_kv and q_span * num_seqs > _FUSED_MAX_Q_ROWS
    bulk_record = batched_decode and num_seqs >= 128
    fold_config = preprocessing.fold.config if preprocessing is not None and folded else None
    known_lengths = fold_config is not None
    m = head_num // g_split
    rows = m - m // 2
    half_g = head_num // g_split if head_num % g_split == 0 else head_num // g_split + 1
    use_vec_gather = is_vec_s2phyaddr == 1 and kv_layout != 2
    idx_ring_on = use_vec_gather and kv_layout != 2
    # decode（g_split=2）下配对两核处理同一 token：cmp tile 由 4 个 AIV 象限切分后
    # 写入同一共享 ws 槽，两个 64 头任务共享一份 KV 暂存，消除 GM 双读。
    shared_pair = g_split == 2 and not folded and not direct_kv and use_vec_gather
    configure_trace(g_split, shared_pair, shared_pair, KV_SLOTS, "csa")
    sync = declare_sync(
        need_idx_ring=idx_ring_on or direct_kv or folded, need_lse_war=enable_lse == 1,
        need_fused_dequant=fused_dequant & 1 == 1, direct_kv=direct_kv, need_rendezvous=shared_pair,
    )
    overlap_cube = (
        preprocessing is not None and paired_fold and (linear_pair_rows > 0 or contiguous_pairs or local_init)
    )
    local_prefix = (
        known_lengths
        and paired_fold
        and local_init
        and paired_prefix > 0
        and not contiguous_pairs
        and not linear_pair_rows
        and 64 * paired_prefix <= fold_config.rows - paired_prefix < 128 * paired_prefix
    )
    local_tail = known_lengths and paired_fold and (split_tail_queries or trailing_tail_queries)
    local_pairs = (
        False
        and known_lengths
        and paired_fold
        and (contiguous_pairs and not paired_prefix or local_prefix or local_tail)
    )
    local_prefix = local_pairs and local_prefix
    local_tail = local_pairs and local_tail
    # Keep two separate stripes when each AIV gets at least 31 pairs.
    striped_prefix = local_prefix and fold_config.rows >= 127 * paired_prefix
    contiguous_prefix = local_prefix and not striped_prefix
    # Borrow 112 rows across adjacent queries and stage the other 16 separately.
    share_partial_rows = (
        local_pairs
        and overlap_cube
        and known_lengths
        and fold_config.width == 512
        and fold_config.compressed_rows == 2048
        and linear_pair_rows == 4096
        and linear_ori_rows == 8192
        and ori_pa_block_size == KV_BLOCK
        and g_split == 1
        and not split_tail_queries
        and not trailing_tail_queries
        and not paired_prefix
        and not local_init
        and not prefetch_folded_v
        and keep_folded_q_suffix
        and single_probability_bank
    )
    ub_storage = None
    if tla.const_expr(preprocessing is not None):
        ub_storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _prepare_csa_phase(
            preprocessing, ori_kv, cmp_kv, cu_cmp, idx, cmp_phy, topk, ub_storage, overlap_cube,
            local_pairs, center_pair_tail, local_prefix, local_tail, leading_tail_queries,
            striped_prefix, share_partial_rows,
        )
    compact_capacity = (
        folded
        and overlap_folded_pv
        and not direct_kv
        and not local_init
        and not prefetch_folded_v
        and keep_folded_q_suffix
        and single_probability_bank
        and linear_pair_rows > 0
        and linear_pair_rows % KV_BLOCK == 0
        and ori_pa_block_size == KV_BLOCK
    )
    alias_query = compact_capacity and overlap_cube and g_split == 1 and linear_ori_rows >= linear_pair_rows
    single_p_l1 = alias_query
    cached_ori_columns = 384 if alias_query else D_CHUNK
    bufs = alloc_buffers(
        dtype_in,
        phy=KV_BLOCK if folded else KV_BLOCK // 2 if direct_kv else cmp_phy_width if use_vec_gather else 0,
        phy_bt=cmp_pa_max_blocks if use_vec_gather or folded else 0, idx_ring=idx_ring_on,
        one_ub_score=bulk_record, kv_pad=17 if bulk_record else 2 if direct_kv else 0,
        kv_raw_pad=_DECODE_RAW_ROWS - KV_UNIT if direct_kv else 0,
        stat_pad=VL - rows if folded or direct_kv else 0, keep_q=folded or shared_pair,
        gather32=folded, cache_ori=folded, ub_arena=_phase_view(ub_storage),
        single_p_l1=single_p_l1, cached_ori_columns=cached_ori_columns, alias_query=alias_query,
        decode_scales=direct_kv,
    )
    init_sync(
        sync, pre_phy_vs=use_vec_gather and (not idx_ring_on), pre_idx_ring=idx_ring_on,
    )
    if tla.const_expr(not bulk_record):
        init_sync_preload(sync)
    if tla.const_expr(single_p_l1):
        with tla.cube():
            _set_both_aiv(sync.p_free, tla.pipes.MTE1)
    o_free_right = tla.cross_flag("csa_o_free_right", mode=4) if overlap_folded_pv else None
    o_ready_right = tla.cross_flag("csa_o_ready_right", mode=4) if overlap_folded_pv else None
    single_p_free = (
        tla.flag("csa_single_p_free", tla.pipes.CUBE, tla.pipes.MTE1, id=6) if single_probability_bank else None
    )
    early_lse = single_probability_bank and enable_lse == 1
    if single_probability_bank and (not linear_pair_rows):
        with tla.cube():
            tla.set_flag(single_p_free)
    if overlap_folded_pv:
        with tla.vector():
            _set_both_aiv(o_free_right, tla.pipes.VECTOR)
    q_prefix_free = (
        tla.flag("csa_q_prefix_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4) if folded and not alias_query else None
    )
    ori_free = tla.flag("csa_ori_free", tla.pipes.MTE1, tla.pipes.MTE2, id=5) if folded else None
    if folded:
        with tla.cube():
            tla.set_flag(ori_free)
    phase0 = tla.flag("csa_k_first_half0", tla.pipes.MTE2, tla.pipes.MTE1, id=6) if folded else None
    phase1 = tla.flag("csa_k_first_half1", tla.pipes.MTE2, tla.pipes.MTE1, id=7) if folded else None
    phase0_free = tla.flag("csa_k_first_half_free", tla.pipes.MTE1, tla.pipes.MTE2, id=6) if folded else None
    private_ready = (
        tla.flag("csa_pair_private_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=4) if share_partial_rows else None
    )
    first_gather_ready = tla.cross_flag("csa_first_gather_rows_ready", mode=4) if overlap_folded_pv else None
    if folded:
        with tla.cube():
            tla.set_flag(phase0_free)
    if folded:
        _csa_cache_initial_stats(sync, bufs, sinks, rows, has_sinks)
        with tla.vector():
            if not bufs.bt_in_gm:
                bt_view = _vector_layout(cmp_pa_max_blocks, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_bt, bt_view), tla.make_tensor(cmp_bt.ptr, bt_view),
                )
            _signal_pipe(sync.idx_m2s0)
    if direct_kv:
        with tla.cube():
            for _ in tla.range_constexpr(KV_SLOTS):
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    if not local_init and not known_lengths:
        need_init = compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, 0)
        clean_output(
            sync, bufs, out, lse, need_init, cu_q[num_seqs] * head_num * 512, 0, enable_lse,
            dtype_in, head_dim=512,
        )
        if need_init == 1:
            with tla.cube():
                tla.sync_all()
            with tla.vector():
                tla.sync_all()
    if tla.const_expr(known_lengths):
        total_tasks = tla.as_numeric(fold_config.rows * g_split)
    else:
        total_tasks = tla.as_numeric(linear_pair_rows) if linear_pair_rows else cu_q[num_seqs] * g_split
    task0 = tla.arch.block_idx()
    q_bn = tla.arch.block_num()
    s2_budget = tla.as_numeric(0)
    c_one = 1
    if g_split == 2:
        s2_budget = tiling[c_one]
    r0_task = tla.as_numeric(0)
    r0_j = tla.as_numeric(0)
    r0_nt = tla.as_numeric(1)
    r0_nvalid = tla.as_numeric(0)
    r0_nload = tla.as_numeric(0)
    r0_kvrow0 = tla.as_numeric(0)
    r0_iscmp = tla.as_numeric(0)
    r0_seq = tla.as_numeric(0)
    r0_start = tla.as_numeric(0)
    r1_task = tla.as_numeric(0)
    r1_j = tla.as_numeric(0)
    r1_nt = tla.as_numeric(1)
    r1_nvalid = tla.as_numeric(0)
    r1_nload = tla.as_numeric(0)
    r1_kvrow0 = tla.as_numeric(0)
    r1_iscmp = tla.as_numeric(0)
    r1_seq = tla.as_numeric(0)
    r1_start = tla.as_numeric(0)
    r2_task = tla.as_numeric(0)
    r2_j = tla.as_numeric(0)
    r2_nt = tla.as_numeric(1)
    r2_nvalid = tla.as_numeric(0)
    r2_kvrow0 = tla.as_numeric(0)
    r2_iscmp = tla.as_numeric(0)
    r2_start = tla.as_numeric(0)
    r3_task = tla.as_numeric(0)
    r3_j = tla.as_numeric(0)
    r3_nt = tla.as_numeric(1)
    r3_nvalid = tla.as_numeric(0)
    r3_iscmp = tla.as_numeric(0)
    g_done = tla.as_numeric(0)
    k_cursor = tla.as_numeric(0)
    r0_slot = tla.as_numeric(0)
    r1_slot = tla.as_numeric(0)
    r2_slot = tla.as_numeric(0)
    r3_slot = tla.as_numeric(0)
    r0_link = tla.as_numeric(0)
    r1_link = tla.as_numeric(0)
    r2_link = tla.as_numeric(0)
    r3_link = tla.as_numeric(0)
    stage_ahead = linear_pair_rows > 0 and linear_pair_rows % KV_BLOCK == 0
    # The workspace can stage one tile beyond the Cube's three L1 slots.
    stage_slots = KV_SLOTS + int(stage_ahead)
    # 共享暂存：配对两核（2k/2k+1）共用一个 2*stage_slots 槽的 ws 区。
    share_slots = 2 * stage_slots if shared_pair else stage_slots
    ws_base = tla.arch.block_idx() * (stage_slots * KV_STAGE_STRIDE)
    if shared_pair:
        ws_base = tla.arch.block_idx() // 2 * (share_slots * KV_STAGE_STRIDE)
    n_steps = (total_tasks - task0 + q_bn - 1) // q_bn
    if n_steps < 0:
        n_steps = tla.as_numeric(0)
    pair_chunk = 128 if contiguous_pairs or contiguous_prefix else 32 if overlap_folded_pv else 8
    stripe_pairs = pair_chunk * q_bn
    complete = tla.as_numeric(0)
    tail_start = tla.as_numeric(0)
    tail_end = tla.as_numeric(0)
    first_single = (
        task0 - (q_bn - paired_prefix)
        if trailing_tail_queries
        else (task0 if leading_tail_queries else (task0 * paired_prefix + q_bn // 2) // q_bn)
        if split_tail_queries
        else 0
    )
    warm_steps = (
        (first_single >= 0).to(tla.Int32)
        if trailing_tail_queries
        else (
            (task0 < paired_prefix).to(tla.Int32)
            if leading_tail_queries
            else ((task0 + 1) * paired_prefix + q_bn // 2) // q_bn - first_single
        )
        if split_tail_queries
        else 1
        if paired_prefix
        else 0
    )
    linear_begin = tla.as_numeric(0)
    if trailing_tail_queries:
        paired_queries = (linear_pair_rows - paired_prefix) // q_bn
        linear_begin = task0 * paired_queries
        n_steps = warm_steps + paired_queries
    elif split_tail_queries:
        paired_queries = (linear_pair_rows - paired_prefix) // q_bn
        linear_begin = paired_prefix + task0 * paired_queries
        n_steps = warm_steps + paired_queries
    elif linear_pair_rows:
        pairs = (linear_pair_rows + 1) // 2
        linear_begin = 2 * (task0 * pairs // q_bn)
        limit = 2 * ((task0 + 1) * pairs // q_bn)
        limit = limit if limit < linear_pair_rows else linear_pair_rows
        n_steps = limit - linear_begin
    elif paired_fold:
        pair_rows = total_tasks - paired_prefix
        complete = pair_rows // (2 * stripe_pairs)
        tail_pairs = (pair_rows - 2 * complete * stripe_pairs + 1) // 2
        if center_pair_tail:
            pair_bias = q_bn // 2
            tail_start = complete * stripe_pairs + (task0 * tail_pairs + pair_bias) // q_bn
            tail_end = complete * stripe_pairs + ((task0 + 1) * tail_pairs + pair_bias) // q_bn
        else:
            tail_start = complete * stripe_pairs + task0 * tail_pairs // q_bn
            tail_end = complete * stripe_pairs + (task0 + 1) * tail_pairs // q_bn
        tail_limit = 2 * tail_end if 2 * tail_end < pair_rows else pair_rows
        tail_rows = tail_limit - 2 * tail_start
        n_steps = warm_steps + 2 * complete * pair_chunk + (tail_rows if tail_rows > 0 else 0)
    cached_ori_end = tla.as_numeric(-1)
    local_slot = tla.as_numeric(0)
    second_partition_nonempty = tla.as_numeric(0)
    split_cores = 2 * (total_tasks - q_bn)
    if split_decode:
        n_steps = tla.as_numeric(1)
        if task0 < split_cores:
            n_steps = tla.as_numeric(2)
    preload_q = overlap_cube and not local_init
    if tla.const_expr(preload_q):
        first_task = linear_begin
        if n_steps > 0:
            if trailing_tail_queries or linear_pair_rows and not split_tail_queries:
                first_task = linear_begin
            elif split_tail_queries:
                first_task = first_single if warm_steps > 0 else linear_begin
            else:
                first_task = _csa_blocked_query(
                    0, task0, warm_steps, paired_prefix, pair_chunk, stripe_pairs, complete,
                    tail_start,
                )
            if tla.const_expr(alias_query):
                with tla.cube():
                    _csa_load_alias_query(sync, bufs, q, first_task, 0, m, False)
            else:
                load_q(sync, bufs, q, first_task, m, dtype_in)
    if tla.const_expr(overlap_cube):
        _wait_for_csa_preprocessing(local_pairs)
    qk_lag = 1 if direct_kv else CSA_PRELOAD_NUM - 1
    for step in tla.range(n_steps + 1):
        task = task0 + step * q_bn
        next_query_hint = total_tasks
        if trailing_tail_queries:
            paired_task = linear_begin + step
            paired_steps_this_core = n_steps - warm_steps
            single_query = linear_pair_rows - paired_prefix + first_single
            is_single = (step >= paired_steps_this_core).to(tla.Int32)
            task = paired_task + is_single * (single_query - paired_task)
        elif arithmetic_tail_setup:
            paired_task = linear_begin + step - warm_steps
            is_single = (step < warm_steps).to(tla.Int32)
            task = paired_task + is_single * (task0 - paired_task)
        elif split_tail_queries:
            task = linear_begin + step - warm_steps
            if step < warm_steps:
                task = first_single
            if step + 1 < n_steps:
                next_query_hint = linear_begin + step + 1 - warm_steps
        elif linear_pair_rows:
            task = linear_begin + step
            if step + 1 < n_steps:
                next_query_hint = task + 1
        elif paired_fold:
            task = _csa_blocked_query(
                step, task0, warm_steps, paired_prefix, pair_chunk, stripe_pairs, complete,
                tail_start,
            )
            if step + 1 < n_steps:
                next_query_hint = _csa_blocked_query(
                    step + 1, task0, warm_steps, paired_prefix, pair_chunk, stripe_pairs, complete,
                    tail_start,
                )
        if split_decode and step == 1:
            task = q_bn + task0 // 2
        n_tiles = tla.as_numeric(0)
        has_multiplicities = tla.as_numeric(0)
        pair_role = tla.as_numeric(0)
        seq = tla.as_numeric(0)
        tok = tla.as_numeric(0)
        rowq = tla.as_numeric(0)
        start_idx = tla.as_numeric(0)
        vis = tla.as_numeric(0)
        kv_len = tla.as_numeric(0)
        n_ori_tiles = tla.as_numeric(0)
        ori_tile_start = tla.as_numeric(0)
        cmp_lines = tla.as_numeric(0)
        cmp_skip = tla.as_numeric(0)
        kv_row0 = tla.as_numeric(0)
        cmp_row0 = tla.as_numeric(0)
        if step < n_steps:
            if linear_pair_rows:
                tok = task
                end = tok + (linear_ori_rows - linear_pair_rows + 1)
                vis = end if end < KV_BLOCK else KV_BLOCK
                start_idx = end - vis
                n_ori_tiles = tla.as_numeric(1)
                marked = topk[tok * 8]
                has_multiplicities = (marked > 0).to(tla.Int32)
                sparse_count = marked if marked >= 0 else -marked
                if trailing_tail_queries:
                    matched = (sparse_count > idx_width).to(tla.Int32)
                    pair_role = matched * (1 + step % 2)
                    cmp_lines = sparse_count - matched * (idx_width + 1)
                elif arithmetic_tail_setup:
                    matched = (sparse_count > idx_width).to(tla.Int32)
                    cmp_lines = sparse_count - matched * (idx_width + 1)
                    pair_role = matched * (1 + (step - warm_steps) % 2)
                else:
                    if sparse_count > idx_width:
                        sparse_count = sparse_count - idx_width - 1
                        pair_step = step - warm_steps if split_tail_queries else step
                        pair_role = 1 + pair_step % 2
                    cmp_lines = sparse_count if sparse_count < linear_cmp_rows else linear_cmp_rows
                n_tiles = 1 + (cmp_lines + KV_BLOCK - 1) // KV_BLOCK
            else:
                tok = task // g_split
                rowq = tok
                if tla.const_expr(known_lengths):
                    cmp_len = tla.as_numeric(fold_config.compressed_rows)
                    q_len = tla.as_numeric(fold_config.rows)
                    disp = fold_config.original_rows - fold_config.rows
                    end_idx = rowq + (disp + 1)
                    if disp < 0:
                        end_idx = end_idx if end_idx > 0 else 0
                    vis = end_idx if end_idx < KV_BLOCK else KV_BLOCK
                    start_idx = end_idx - vis
                    n_ori_tiles = tla.as_numeric(1) if disp >= 0 else (vis > 0).to(tla.Int32)
                else:
                    if tla.const_expr(q_span > 0):
                        seq = tok // q_span
                        rowq = tok % q_span
                        q_len = tla.as_numeric(q_span)
                    else:
                        seq, rowq = _locate_seq(cu_q, tok, num_seqs)
                        q_len = cu_q[seq + 1] - cu_q[seq]
                    kv_len = cu_kv[seq + 1] - cu_kv[seq]
                    cmp_len = cu_cmp[seq + 1] - cu_cmp[seq]
                    start_idx, end_idx, vis = _original_window(
                        rowq, q_len, kv_len, ori_mask_mode, ori_win_left, ori_win_right,
                    )
                    n_ori_tiles = (vis + KV_BLOCK - 1) // KV_BLOCK
                sparse_count = topk[tok * 8] if paired_fold else topk[tok]
                if folded:
                    has_multiplicities = (sparse_count > 0).to(tla.Int32)
                    if sparse_count < 0:
                        sparse_count = -sparse_count
                    if paired_fold and sparse_count > idx_width:
                        sparse_count = sparse_count - idx_width - 1
                        pair_role = 1 + (step - (1 if paired_prefix else 0)) % 2
                if sparse_count > idx_width:
                    sparse_count = tla.as_numeric(idx_width)
                if sparse_count < 0:
                    sparse_count = tla.as_numeric(0)
                if tla.const_expr(known_lengths):
                    cmp_lines = cmp_len
                else:
                    next_cmp = cmp_len * cmp_ratio
                    if cmp_mask_mode != 0:
                        next_cmp = cmp_len * cmp_ratio + resid[seq] - q_len
                    cmp_end = (rowq + 1 + next_cmp) // cmp_ratio
                    cmp_lines = _clamp_row_count(cmp_end, cmp_len)
                if cmp_lines > sparse_count:
                    cmp_lines = sparse_count
                if split_decode and step == 1:
                    key_budget = cmp_lines - vis // 2
                    half_cmp = (key_budget + 32) // 64 * 32
                    half_cmp = half_cmp if half_cmp > 0 else 0
                    half_cmp = half_cmp if half_cmp < cmp_lines else cmp_lines
                    if task0 % 2 == 0:
                        cmp_lines = half_cmp
                    else:
                        cmp_skip = half_cmp
                        cmp_lines = cmp_lines - half_cmp if cmp_lines > half_cmp else 0
                        n_ori_tiles = tla.as_numeric(0)
                        second_partition_nonempty = (cmp_lines > 0).to(tla.Int32)
                n_tiles = n_ori_tiles + (cmp_lines + KV_BLOCK - 1) // KV_BLOCK
                if tla.const_expr(known_lengths):
                    kv_row0 = start_idx
                else:
                    kv_row0 = cu_kv[seq] + start_idx
                    cmp_row0 = cu_cmp[seq]
            if local_init:
                if n_tiles == 0:
                    with tla.vector():
                        head_base = task * m + tla.arch.sub_block_idx() * rows
                        init_output_gm(
                            sync, bufs, out, head_base * HEAD_DIM, rows * HEAD_DIM, INIT_POP_ELE,
                            dtype_in,
                        )
                        if enable_lse == 1:
                            init_output_gm(
                                sync, bufs, lse, head_base, rows, INIT_POP_ELE, tla.Float32,
                                use_lse_buf=1,
                            )
        partially_shared = False
        if tla.const_expr(share_partial_rows):
            if step < n_steps and pair_role == 2:
                partially_shared = topk[tok * 8 + 1] == 112
        n_body = n_tiles
        if step == n_steps:
            if g_done > 0:
                n_body = n_tiles + qk_lag + 1
        for i in tla.range(n_body):
            x = g_done + i
            if i < n_tiles:
                j0 = i
                nv0 = tla.as_numeric(0)
                nl0 = tla.as_numeric(0)
                is_ori_tile = j0 < n_ori_tiles
                cmp_tile = j0 - n_ori_tiles
                ori_tile = j0
                if folded and pair_role == 2:
                    is_ori_tile = j0 > 0 and j0 <= n_ori_tiles
                    cmp_tile = 0 if j0 == 0 else j0 - n_ori_tiles
                    ori_tile = j0 - 1
                if is_ori_tile:
                    if tla.const_expr(known_lengths):
                        # The folded path has at most one visible original tile.
                        nv0 = vis
                        nl0 = vis
                    else:
                        nv0 = vis - ori_tile * KV_BLOCK
                        if nv0 > KV_BLOCK:
                            nv0 = tla.as_numeric(KV_BLOCK)
                        nl0 = vis - ori_tile * KV_BLOCK
                        nl0 = _clamp_row_count(nl0, KV_BLOCK)
                else:
                    nv0 = cmp_lines - cmp_tile * KV_BLOCK
                    if folded and pair_role == 1:
                        nv0 = tla.as_numeric(KV_BLOCK) if j0 + 1 == n_tiles else nv0 - KV_BLOCK
                    if nv0 > KV_BLOCK:
                        nv0 = tla.as_numeric(KV_BLOCK)
                    nl0 = nv0
                    if nl0 < 0:
                        nl0 = tla.as_numeric(0)
                r0_task = task
                r0_j = j0
                r0_nt = n_tiles
                r0_nvalid = nv0
                r0_nload = nl0
                if not arithmetic_tail_setup and (not trailing_tail_queries):
                    r0_kvrow0 = next_query_hint if paired_fold else kv_row0
                r0_start = start_idx
                r0_seq = seq
                r0_iscmp = tla.as_numeric(0)
                if (
                    folded
                    and is_ori_tile
                    and (alias_query or cmp_lines > 0 and (pair_role != 2 or cmp_lines > KV_BLOCK))
                ):
                    r0_iscmp = tla.as_numeric(-1)
                    if tla.const_expr(alias_query):
                        # Adjacent original tiles cannot share the resident cache before PV consumes it.
                        if x > 0 and r1_iscmp == -1:
                            r0_iscmp = tla.as_numeric(-2)
                if folded:
                    r0_link = tla.as_numeric(0)
                    if pair_role == 1 and j0 + 1 == n_tiles:
                        r0_link = tla.as_numeric(1)
                    # Link 3 borrows a tile prefix. Link 4 keeps the slot reserved
                    # for the private rows until the original tile is consumed.
                    if pair_role == 2 and j0 == 0:
                        r0_link = tla.as_numeric(3) if partially_shared else tla.as_numeric(2)
                        r0_slot = (k_cursor + KV_SLOTS - 1) % KV_SLOTS
                    else:
                        if partially_shared and is_ori_tile:
                            r0_link = tla.as_numeric(4)
                        r0_slot = k_cursor
                        k_cursor = (k_cursor + 1) % KV_SLOTS
                if not is_ori_tile:
                    r0_iscmp = tla.as_numeric(1)
                    if folded:
                        r0_start = cmp_tile * KV_BLOCK if has_multiplicities == 1 else -1
                        r0_nload = KV_BLOCK if x < KV_SLOTS else nv0
                if direct_kv:
                    if x == 0:
                        q_first = 2 * ((task - task0) // q_bn)
                        load_q(
                            sync, bufs, q, task, m, dtype_in, slot_a=q_first % 3,
                            slot_b=(q_first + 1) % 3,
                        )
                    slot0 = x % KV_SLOTS
                    if j0 >= n_ori_tiles:
                        idx0 = tok * idx_width + (j0 - n_ori_tiles) * KV_BLOCK + cmp_skip
                        gather_decode_kv_to_l1(
                            sync, bufs, cmp_kv, idx, idx0, cmp_bt, seq, cmp_pa_max_blocks,
                            cmp_pa_block_size, 0, nl0, slot0, True, use_run_dma=batched_decode,
                            chunk_rows=32 if bulk_record else 16, topk_value_mode=topk_value_mode,
                            record_bytes=record_bytes, fp4=cmp_fp4, dtype=dtype_in,
                            page_stride=cmp_pa_stride,
                        )
                    else:
                        gather_decode_kv_to_l1(
                            sync, bufs, ori_kv, idx, 0, ori_bt, seq, ori_pa_max_blocks,
                            ori_pa_block_size, start_idx + j0 * KV_BLOCK, nl0, slot0, False,
                            chunk_rows=32 if bulk_record else 16, topk_value_mode=topk_value_mode,
                            record_bytes=record_bytes, dtype=dtype_in,
                            page_stride=ori_pa_stride,
                        )
                elif not is_ori_tile:
                    base_line0 = cmp_tile * KV_BLOCK
                    slot0 = r0_slot if folded else (x - x // share_slots * share_slots if shared_pair else x % KV_SLOTS)
                    islot = x - x // 2 * 2
                    if folded:
                        if r0_link != 2:
                            if not stage_ahead or i == 0:
                                gather_offset = base_line0
                                gather_valid = nv0
                                gather_count = r0_nload
                                if share_partial_rows and r0_link == 3:
                                    gather_offset = gather_offset + 112
                                    gather_valid = tla.as_numeric(16)
                                    gather_count = gather_valid
                                gather_folded_to_workspace(
                                    sync, bufs, ws, cmp_kv, idx, tok * idx_width + gather_offset,
                                    gather_valid, gather_count,
                                    x % stage_slots if stage_ahead else slot0, ws_base,
                                    fold_page_shift, alignment=2 if center_pair_tail else 8,
                                    first_ready=first_gather_ready,
                                )
                    elif kv_layout == 2 and (not use_vec_gather):
                        gather_kv_rows_pa_pairwise(
                            sync, bufs, ws, cmp_kv, idx, tok, idx_width, base_line0, nl0, slot0,
                            KV_STAGE_STRIDE, ws_base, block_table=cmp_bt, bt_seq=seq,
                            bt_max=cmp_pa_max_blocks, pa_block_size=cmp_pa_block_size,
                            pa_stride=cmp_pa_stride, topk_value_mode=topk_value_mode,
                        )
                    elif is_vec_s2phyaddr == 1:
                        gather_kv_rows_ring(
                            sync, bufs, ws, cmp_kv, idx, tok, idx_width, cmp_row0, base_line0, nl0,
                            slot0, KV_STAGE_STRIDE, islot, ws_base,
                        )
                    else:
                        gather_kv_rows(
                            sync, bufs, ws, cmp_kv, idx, tok, idx_width, base_line0, nl0, cmp_row0,
                            slot0, KV_STAGE_STRIDE, ws_base, block_table=cmp_bt, bt_seq=seq,
                            bt_max=cmp_pa_max_blocks, pa_block_size=cmp_pa_block_size,
                            pa_stride=cmp_pa_stride, topk_value_mode=topk_value_mode,
                        )
                if stage_ahead:
                    staged_tile = j0 + 1
                    if staged_tile < n_tiles:
                        have_compressed = staged_tile >= n_ori_tiles
                        if pair_role == 2:
                            have_compressed = staged_tile > n_ori_tiles
                        if have_compressed:
                            staged_cmp_tile = staged_tile - n_ori_tiles
                            staged_valid = cmp_lines - staged_cmp_tile * KV_BLOCK
                            if pair_role == 1:
                                staged_valid = (
                                    tla.as_numeric(KV_BLOCK) if staged_tile + 1 == n_tiles else staged_valid - KV_BLOCK
                                )
                            if staged_valid > KV_BLOCK:
                                staged_valid = tla.as_numeric(KV_BLOCK)
                            staged_rows = KV_BLOCK if x + 1 < KV_SLOTS else staged_valid
                            gather_folded_to_workspace(
                                sync, bufs, ws, cmp_kv, idx,
                                tok * idx_width + staged_cmp_tile * KV_BLOCK, staged_valid,
                                staged_rows, (x + 1) % stage_slots, ws_base, fold_page_shift,
                                alignment=2 if center_pair_tail else 8,
                                first_ready=first_gather_ready,
                            )
            if not direct_kv and x >= 1:
                if i < n_tiles + 1:
                    xg1 = x - 1
                    slot_k1 = r1_slot if folded else xg1 % KV_SLOTS
                    if xg1 == 0 and not preload_q:
                        qn1 = (r1_task - task0) // q_bn
                        qa1, qb1 = _query_half_slots(qn1)
                        load_q(
                            sync, bufs, q, r1_task, m, dtype_in, slot_a=0 if folded else qa1,
                            slot_b=1 if folded else qb1,
                        )
                    if g_split == 2:
                        if s2_budget > 0:
                            s2_budget = s2_budget - 1
                            if not shared_pair:
                                split_g_mte2_pair(sync)
                    if r1_iscmp == 1:
                        if share_partial_rows and r1_link == 3:
                            gm_private = ws.ptr + ws_base + (xg1 % stage_slots) * KV_STAGE_STRIDE
                            private_slot = (slot_k1 + 1) % KV_SLOTS
                            _csa_load_pair_private_rows(sync, bufs, gm_private, private_slot, private_ready)
                        elif not folded or r1_link != 2:
                            stage_slot = (
                                xg1 - xg1 // stage_slots * stage_slots
                                if stage_ahead
                                else (xg1 - xg1 // share_slots * share_slots if shared_pair else slot_k1)
                            )
                            gm = ws.ptr + ws_base + stage_slot * KV_STAGE_STRIDE
                            if first_gather_ready is not None and r1_nvalid > 64:
                                _csa_load_staged_rows(
                                    sync, bufs, gm, r1_nload, slot_k1, phase0, phase1, phase0_free,
                                    first_gather_ready, 2 if center_pair_tail else 8,
                                )
                            else:
                                wait_kv_stage(sync)
                                if shared_pair:
                                    # 已确认本核 MTE3 写完成，再与配对核汇合，
                                    # 保证读取共享槽时对方半区也已落盘。
                                    split_g_mte2_pair(sync)
                                if folded and r1_nvalid > 64:
                                    _csa_load_k_head_halves(
                                        sync, bufs, gm, r1_nload, slot_k1, dtype_in, phase0, phase1,
                                        phase0_free, 256 if overlap_folded_pv else 384,
                                        split_columns=center_pair_tail,
                                        split_prefix=trailing_tail_queries,
                                    )
                                else:
                                    load_k_ptr(sync, bufs, gm, r1_nload, slot_k1, dtype_in)
                    elif folded and r1_iscmp == -1:
                        _csa_load_cyclic_ori(
                            sync, bufs, ori_kv, ori_bt, r1_start, cached_ori_end, slot_k1, dtype_in,
                            ori_pa_block_size, ori_pa_stride, ori_free, cached_ori_columns,
                            query_panels=(q, r1_task, m, xg1 == 0) if alias_query else None,
                            reserved_slot=share_partial_rows and r1_link == 4,
                        )
                        cached_ori_end = r1_start + KV_BLOCK
                    elif alias_query and r1_iscmp == -2:
                        _csa_load_original_with_borrowed_query(
                            sync, bufs, ori_kv, ori_bt, r1_start, slot_k1, ori_pa_block_size,
                            ori_pa_stride, q, r1_task, m, r2_slot,
                        )
                    elif folded:
                        _csa_load_full_ori(
                            sync, bufs, ori_kv, ori_bt, r1_start, slot_k1, dtype_in,
                            ori_pa_block_size, ori_pa_stride,
                        )
                    elif ori_pa_block_size > 0:
                        load_k_pa(
                            sync, bufs, ori_kv, ori_bt, r1_seq, r1_start + r1_j * KV_BLOCK,
                            r1_nload, slot_k1, dtype_in, ori_pa_block_size, ori_pa_stride,
                            ori_pa_max_blocks, ori_pa_pages,
                            fill_tail=(xg1 < KV_SLOTS).to(tla.Int32) if folded else tla.as_numeric(0),
                        )
                    else:
                        load_k(
                            sync, bufs, ori_kv, r1_kvrow0, r1_j, r1_nload, slot_k1, dtype_in,
                        )
                elif g_split == 2:
                    if s2_budget > 0:
                        s2_budget = s2_budget - 1
                        split_g_mte2_pair(sync)
            if x >= qk_lag:
                if i < n_tiles + qk_lag:
                    xg2 = x - qk_lag
                    slot_s2 = xg2 - xg2 // P_SLOTS * P_SLOTS
                    slot_k2 = r2_slot if folded else xg2 % KV_SLOTS
                    slot_sum_rd = slot_s2
                    if r2_j > 0:
                        slot_sum_rd = 1 - slot_s2
                    q_nta2 = (r2_task >= q_bn).to(tla.Int32) if split_decode else (r2_task - task0) // q_bn
                    qa2, qb2 = _query_half_slots(q_nta2)
                    if r2_j == 0 and (not folded):
                        goff2 = (r2_task - r2_task // g_split * g_split) * m
                        if split_decode and has_sinks == 1 and (r2_task >= q_bn) and (task0 % 2 == 1):
                            vec_init_from_sinks(
                                sync, bufs, sinks, r2_task, m, rows, dtype_in, goff2, 0,
                                slot_sum=slot_s2, slot_max=slot_s2, clear_o=0,
                            )
                        else:
                            vec_init_from_sinks(
                                sync, bufs, sinks, r2_task, m, rows, dtype_in, goff2, has_sinks,
                                slot_sum=slot_s2, slot_max=slot_s2, clear_o=0,
                            )
                    if folded:
                        process_vec1_csa(
                            sync, bufs, softmax_scale, r2_nvalid, m, rows, dtype_in, slot_s2,
                            slot_s2, slot_sum_rd, cmp_phy,
                            r2_task * idx_width + (r2_start if r2_start >= 0 else tla.as_numeric(0)),
                            r2_iscmp == 1 and r2_start >= 0, cached_initial=True,
                            first_tile=r2_j == 0, compact_probabilities=compact_probabilities,
                            single_p_l1=single_p_l1,
                        )
                    elif direct_kv:
                        process_vec1_csa(
                            sync, bufs, softmax_scale, r2_nvalid, m, rows, dtype_in, slot_s2,
                            slot_s2, slot_sum_rd, cmp_phy, 0, False, use_weights=False,
                            one_ub_score=bulk_record,
                        )
                    else:
                        process_vec1(
                            sync, bufs, softmax_scale, r2_nvalid, m, rows, dtype_in, slot_s=slot_s2,
                            slot_p=slot_s2, preload=1, slot_sum_rd=slot_sum_rd,
                            slot_max_rd=slot_sum_rd,
                        )
                    phased = (
                        folded
                        and r2_iscmp == 1
                        and (r2_nvalid > 64)
                        and (r2_link < 2 if share_partial_rows else r2_link != 2)
                    )
                    alias_query_slot = None
                    if tla.const_expr(alias_query):
                        alias_query_slot = (
                            r1_slot
                            if r2_link == 2 or (share_partial_rows and r2_link == 3)
                            else r3_slot
                            if r2_iscmp == -2
                            else r2_slot
                        )
                    prefetched_k = overlap_folded_pv and not prefetch_folded_v
                    pv0 = (
                        (
                            x >= qk_lag + 1, r3_slot, r3_nvalid, r3_iscmp, ori_free,
                            single_probability_bank,
                        )
                        if prefetch_folded_v
                        else None
                    )
                    if r2_nvalid <= 112:
                        width_2 = (r2_nvalid + 15) // 16 * 16
                        iterate_bmm1(
                            sync, bufs, slot_k2, m, r2_j + 1 == r2_nt, r2_j == 0, dtype_in,
                            slot_s=slot_s2, q_slot_a=0 if folded else qa2,
                            q_slot_b=1 if folded else qb2, n_blk=width_2, direct_kv=direct_kv,
                            phase0_free=phase0_free, phase0=phase0, phase1=phase1, phased=phased,
                            keep_q=folded or shared_pair,
                            reuse_k=folded and (r2_link == 2 or (share_partial_rows and r2_link == 3)),
                            q_prefix_free=q_prefix_free, cached_ori=folded and r2_iscmp == -1,
                            unit_sync=overlap_folded_pv, pv0=pv0,
                            keep_q_suffix=keep_folded_q_suffix, prefetched_k=prefetched_k,
                            one_ub_score=bulk_record, cached_ori_columns=cached_ori_columns,
                            alias_query_slot=alias_query_slot, split_rows=False,
                        )
                    else:
                        iterate_bmm1(
                            sync, bufs, slot_k2, m, r2_j + 1 == r2_nt, r2_j == 0, dtype_in,
                            slot_s=slot_s2, q_slot_a=0 if folded else qa2,
                            q_slot_b=1 if folded else qb2, direct_kv=direct_kv,
                            phase0_free=phase0_free, phase0=phase0, phase1=phase1, phased=phased,
                            keep_q=folded or shared_pair,
                            reuse_k=folded and (r2_link == 2 or (share_partial_rows and r2_link == 3)),
                            q_prefix_free=q_prefix_free, cached_ori=folded and r2_iscmp == -1,
                            unit_sync=overlap_folded_pv, pv0=pv0,
                            keep_q_suffix=keep_folded_q_suffix, prefetched_k=prefetched_k,
                            one_ub_score=bulk_record, cached_ori_columns=cached_ori_columns,
                            alias_query_slot=alias_query_slot,
                            split_rows=share_partial_rows and r2_link == 3,
                        )
                    following_task = total_tasks
                    if trailing_tail_queries:
                        last_paired_query = linear_begin + n_steps - warm_steps - 1
                        following_single = total_tasks - paired_prefix + first_single
                        following_task = (
                            r2_task + 1
                            if r2_task < last_paired_query
                            else following_single
                            if warm_steps > 0 and r2_task == last_paired_query
                            else total_tasks
                        )
                    else:
                        following_task = (
                            (linear_begin if r2_task < paired_prefix else r2_task + 1)
                            if arithmetic_tail_setup
                            else r2_kvrow0
                            if paired_fold
                            else r2_task + q_bn
                        )
                    prefetch_limit = linear_begin + n_steps - warm_steps if arithmetic_tail_setup else total_tasks
                    if folded and not alias_query and r2_j == 0 and (following_task < prefetch_limit):
                        _csa_prefetch_q_half(sync, bufs, q, following_task, 0, False, q_prefix_free)
                    if not alias_query and r2_j + 1 == r2_nt:
                        if i < n_tiles + qk_lag - 1:
                            next_task = r1_task if split_decode else following_task
                            qn_p = q_nta2 + 1
                            if direct_kv:
                                next_task = r0_task
                                if not split_decode:
                                    qn_p = (next_task - task0) // q_bn
                            qap, qbp = _query_half_slots(qn_p)
                            if folded:
                                _csa_prefetch_q_half(sync, bufs, q, next_task, 1, True)
                            else:
                                load_q(
                                    sync, bufs, q, next_task, m, dtype_in, slot_a=qap, slot_b=qbp,
                                )
            if x >= qk_lag + 1:
                xg3 = x - (qk_lag + 1)
                slot_k3 = r3_slot if folded else xg3 % KV_SLOTS
                slot_p3 = xg3 - xg3 // P_SLOTS * P_SLOTS
                if not folded:
                    wait_p_ready(sync)
                first_pv = r3_j == 0
                finish_pv = r3_j + 1 == r3_nt and (not split_decode or r3_task < q_bn)
                if overlap_folded_pv:
                    first_v_loaded = i < n_tiles + qk_lag if prefetch_folded_v else False
                    wait_single_p = True
                    signal_single_p = True
                    if linear_pair_rows:
                        drain_pair = step == n_steps and g_done > 1
                        wait_single_p = drain_pair and i == n_body - 1
                        signal_single_p = drain_pair and i == n_body - 2

                    def issue_pv(width, compact, cached, columns=D_CHUNK, split_rows=False):
                        _csa_issue_folded_pv_tile(
                            sync, bufs, out, lse, r3_task, m, rows, dtype_in, slot_k3, slot_p3,
                            width, compact, cached, ori_free, first_pv, finish_pv, enable_lse == 1,
                            o_free_right, o_ready_right, single_p_free, columns=columns,
                            first_v_loaded=first_v_loaded, wait_single_p=wait_single_p,
                            signal_single_p=signal_single_p, early_lse=early_lse,
                            terminal_output_event=single_probability_bank, single_p_l1=single_p_l1,
                            cached_ori_columns=cached_ori_columns, split_rows=split_rows,
                        )

                    if single_probability_bank and r3_iscmp == 1 and r3_nvalid <= 64:
                        width = (r3_nvalid + 15) // 16 * 16
                        issue_pv(width, True, False, HEAD_DIM // 2)
                    elif r3_nvalid > 112:
                        issue_pv(
                            KV_BLOCK, False, r3_iscmp == -1,
                            split_rows=share_partial_rows and r3_link == 3,
                        )
                    elif r3_nvalid <= 16:
                        issue_pv(16, True, r3_iscmp == -1)
                    elif r3_nvalid <= 32:
                        issue_pv(32, True, r3_iscmp == -1)
                    else:
                        width = (r3_nvalid + 15) // 16 * 16
                        issue_pv(width, True, r3_iscmp == -1)
                else:
                    for ordinary_pv_segment in (0, 1, 2, 3):
                        if folded and r3_nvalid <= 16:
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, n_k=16, compact=True, preload_v=True,
                                cached_ori=r3_iscmp == -1, ori_free=ori_free,
                            )
                        elif folded and r3_nvalid <= 32:
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, n_k=32, compact=True, preload_v=True,
                                cached_ori=r3_iscmp == -1, ori_free=ori_free,
                            )
                        elif (folded or direct_kv) and r3_nvalid <= 112:
                            width_3 = (r3_nvalid + 15) // 16 * 16
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, n_k=width_3, compact=True, preload_v=folded,
                                cached_ori=folded and r3_iscmp == -1, ori_free=ori_free,
                            )
                        else:
                            iterate_bmm2_seg(
                                sync, bufs, ordinary_pv_segment, slot_k3, m, dtype_in,
                                slot_p=slot_p3, preload_v=folded,
                                cached_ori=folded and r3_iscmp == -1, ori_free=ori_free,
                            )
                if direct_kv:
                    with tla.cube():
                        _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                if folded or direct_kv:
                    if folded and r3_link != 1:
                        release_k(sync, slot_k3)
                    if not overlap_folded_pv:
                        iterate_bmm2_fixpipe(sync, bufs, m, start_output=first_pv)
                        _csa_pv_update(
                            sync, bufs, out, lse, r3_task, m, rows, slot_p3, dtype_in, first_pv,
                            finish_pv, folded, enable_lse == 1,
                        )
                else:
                    iterate_bmm2_fixpipe(sync, bufs, m)
                    fresh_v3 = r3_j == 0
                    for seg in (0, 1, 2, 3):
                        process_vec2_seg(
                            sync, bufs, seg, m, rows, dtype_in, fresh_v3, slot_dm=slot_p3,
                        )
                    release_k(sync, slot_k3)
                if r3_j + 1 == r3_nt:
                    if split_decode and r3_task >= q_bn:
                        local_slot = slot_p3
                    else:
                        if not (folded or direct_kv):
                            bmm2_data_copy_out(
                                sync, bufs, out, r3_task, m, rows, dtype_in, slot_sum=slot_p3,
                            )
                        if enable_lse == 1 and (not (folded or direct_kv)):
                            lse_copy_out(
                                sync,
                                bufs,
                                lse,
                                r3_task,
                                m,
                                rows,
                                slot=slot_p3,
                                row_base=r3_task // g_split * head_num
                                + (r3_task - r3_task // g_split * g_split) * half_g,
                            )
            if overlap_folded_pv and not prefetch_folded_v:
                if x >= 1 and i < n_tiles + 1:
                    early_phase = (
                        (r1_iscmp == 1) and (r1_nvalid > 64) and (r1_link < 2 if share_partial_rows else r1_link != 2)
                    )
                    if r1_nvalid > 112:
                        _csa_prefetch_score_k(
                            sync, bufs, r1_slot, KV_BLOCK, dtype_in, phase0, phase1, phase0_free,
                            early_phase, r1_link == 2 or (share_partial_rows and r1_link == 3),
                            r1_iscmp == -1, split_rows=share_partial_rows and r1_link == 3,
                            private_ready=private_ready,
                        )
                    else:
                        early_width = (r1_nvalid + 15) // 16 * 16
                        _csa_prefetch_score_k(
                            sync, bufs, r1_slot, early_width, dtype_in, phase0, phase1, phase0_free,
                            early_phase, r1_link == 2 or (share_partial_rows and r1_link == 3),
                            r1_iscmp == -1, split_rows=False,
                        )
            rt = r2_task
            r3_task = rt
            rt = r2_j
            r3_j = rt
            rt = r2_nt
            r3_nt = rt
            rt = r2_nvalid
            r3_nvalid = rt
            rt = r2_iscmp
            r3_iscmp = rt
            r3_slot = r2_slot
            r3_link = r2_link
            if direct_kv:
                if i < n_tiles:
                    r2_task = r0_task
                    r2_j = r0_j
                    r2_nt = r0_nt
                    r2_nvalid = r0_nvalid
            else:
                r2_task = r1_task
                r2_j = r1_j
                r2_nt = r1_nt
                r2_nvalid = r1_nvalid
                r2_kvrow0 = r1_kvrow0
                r2_start = r1_start
                r2_iscmp = r1_iscmp
                r2_slot = r1_slot
                r2_link = r1_link
                if i < n_tiles:
                    r1_task = r0_task
                    r1_j = r0_j
                    r1_nt = r0_nt
                    r1_nvalid = r0_nvalid
                    r1_nload = r0_nload
                    r1_kvrow0 = r0_kvrow0
                    r1_start = r0_start
                    r1_iscmp = r0_iscmp
                    r1_slot = r0_slot
                    r1_link = r0_link
                    r1_seq = r0_seq
        g_done = g_done + n_tiles
    if split_decode:
        pair = task0 // 2
        if task0 < split_cores and task0 % 2 == 1:
            _publish_decode_partition(
                sync, bufs, ws, cmp_phy, pair, rows, local_slot, second_partition_nonempty == 1,
            )
        with tla.vector():
            tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE2)
        if task0 < split_cores and task0 % 2 == 0:
            _merge_decode_partition(
                sync, bufs, ws, cmp_phy, out, lse, pair, q_bn + pair, rows, local_slot,
                enable_lse == 1, dtype_in,
            )
    if g_split == 2:
        for _k in tla.range(s2_budget):
            if shared_pair:
                # 共享槽收尾：整核屏障，确保配对两核的 ws 读写全部完成后才退出。
                pair_rendezvous(sync)
            else:
                split_g_mte2_pair(sync)



SWA_PRELOAD_NUM = 2


@tla.jit
def _original_window(
    rowq, q_len, kv_len, mask_mode: tla.Constexpr[int], left: tla.Constexpr[int],
    right: tla.Constexpr[int],
):
    """Return the clipped original-KV interval and its visible row count."""
    causal_offset = kv_len - q_len
    next_tok = kv_len
    pre_tok = q_len
    if mask_mode == 3:
        next_tok = causal_offset
        pre_tok = q_len
    elif mask_mode == 4:
        if left == -1:
            pre_tok = q_len
        else:
            pre_tok = left - causal_offset
        if right == -1:
            next_tok = kv_len
        else:
            next_tok = causal_offset + right
        if pre_tok > q_len:
            pre_tok = q_len
    end_idx = rowq + next_tok + 1
    end_idx = _clamp_row_count(end_idx, kv_len)
    start_idx = rowq - pre_tok
    start_idx = _clamp_row_count(start_idx, kv_len)
    vis = end_idx - start_idx
    if vis < 0:
        vis = tla.as_numeric(0)
    return (start_idx, end_idx, vis)


@tla.jit
def _task_vis(
    cu_q, cu_kv, ct, g_split: tla.Constexpr[int], num_seqs: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int], ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int],
):
    tok = ct // g_split
    seq, rowq = _locate_seq(cu_q, tok, num_seqs)
    q_len = cu_q[seq + 1] - cu_q[seq]
    kv_len = cu_kv[seq + 1] - cu_kv[seq]
    _, _, vis = _original_window(rowq, q_len, kv_len, ori_mask_mode, ori_win_left, ori_win_right)
    return vis


@tla.jit
def _swa_load_tile(
    sync, bufs, kv, ori_bt, q, task, m, dtype_in, x, i, vis, seq, start_idx, end_idx, kv_row0,
    slots, rolling: tla.Constexpr[bool] = False, rolling_records: tla.Constexpr[bool] = False,
    reuse_initial_window: tla.Constexpr[bool] = False, any_after=0,
    ori_pa_block_size: tla.Constexpr[int] = 0, ori_pa_stride: tla.Constexpr[int] = 0,
    ori_pa_max_blocks: tla.Constexpr[int] = 0, ori_pa_pages: tla.Constexpr[int] = 0,
):
    """Fetch one KV tile (and its query panel when rolling) into its L1 slot."""
    n_load0 = vis - i * KV_BLOCK
    n_load0 = _clamp_row_count(n_load0, KV_BLOCK)
    slot_k0 = x - x // slots * slots
    if rolling:
        if slot_k0 == 0:
            load_rolling_q(sync, bufs, q, task, m, 0, bypass_cache=rolling_records)
        else:
            _swa_load_query_vector(sync, bufs, q, task, slot_k0)
        if tla.const_expr(rolling_records):
            gather_decode_kv_to_l1(
                sync, bufs, kv, ori_bt, 0, ori_bt, seq, ori_pa_max_blocks, ori_pa_block_size,
                start_idx + i * KV_BLOCK, n_load0, slot_k0, False, chunk_rows=16,
                record_bytes=REC_BYTES, fp4=False,
                dtype=dtype_in, page_stride=ori_pa_stride,
            )
        else:
            load_rolling_window(
                sync, bufs, kv, ori_bt, end_idx, n_load0, slot_k0, x >= slots, ori_pa_block_size,
                ori_pa_stride,
            )
    elif ori_pa_block_size > 0 and tla.const_expr(rolling_records):
        gather_decode_kv_to_l1(
            sync, bufs, kv, ori_bt, 0, ori_bt, seq, ori_pa_max_blocks, ori_pa_block_size,
            start_idx + i * KV_BLOCK, n_load0, slot_k0, False, chunk_rows=16,
            record_bytes=REC_BYTES, fp4=False,
            dtype=dtype_in, page_stride=ori_pa_stride,
        )
    elif ori_pa_block_size > 0:
        ft = 1
        if i > 0:
            ft = tla.as_numeric(0)
        load_k_pa(
            sync, bufs, kv, ori_bt, seq, start_idx + i * KV_BLOCK, n_load0, slot_k0, dtype_in,
            ori_pa_block_size, ori_pa_stride, ori_pa_max_blocks, ori_pa_pages, fill_tail=ft,
        )
    else:
        load_k(sync, bufs, kv, kv_row0, i, n_load0, slot_k0, dtype_in)


@tla.jit
def _swa_load_tile_dim(
    sync, bufs, kv, ori_bt, seq, row_base, start_idx, n_load, slot, dtype_in,
    dim: tla.Constexpr[int] = 0, last: tla.Constexpr[bool] = False,
    ori_pa_block_size: tla.Constexpr[int] = 0, ori_pa_stride: tla.Constexpr[int] = 0,
    ori_pa_max_blocks: tla.Constexpr[int] = 0, ori_pa_pages: tla.Constexpr[int] = 0,
):
    """Load one 128-wide dim panel of a tile; the caller has already drained it.

    The wide-M path emits these right after the matching bmm2 segment, which is
    the point where that dim panel stops being read, so no KV free flag is used.
    """
    with tla.cube():
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype_in)
        if ori_pa_block_size > 0:
            done = tla.as_numeric(0)
            cur = start_idx
            for _p in static_range(ori_pa_pages):
                if done < n_load:
                    page = cur // ori_pa_block_size
                    rem = cur - page * ori_pa_block_size
                    phys = ori_bt[seq * ori_pa_max_blocks + page]
                    if phys < 0:
                        phys = tla.as_numeric(0)
                    cnt = ori_pa_block_size - rem
                    if done + cnt > n_load:
                        cnt = n_load - done
                    gm_k = _matrix_tensor(
                        kv.ptr
                        + phys.to(tla.Int64) * tla.Int64(ori_pa_stride)
                        + rem.to(tla.Int64) * tla.Int64(HEAD_DIM)
                        + dim * D_CHUNK,
                        D_CHUNK,
                        cnt,
                        1,
                        HEAD_DIM,
                        tla.arch.ColumnMajor,
                    )
                    tla.copy(_matrix_tile(l1k, dim * D_CHUNK, done, D_CHUNK, cnt), gm_k)
                    done = done + cnt
                    cur = cur + cnt
        else:
            gm_k = _matrix_tensor(
                kv.ptr + row_base * HEAD_DIM + dim * D_CHUNK, D_CHUNK, n_load, 1, HEAD_DIM,
                tla.arch.ColumnMajor,
            )
            tla.copy(_matrix_view(l1k, dim, 0, D_CHUNK, n_load), gm_k)
        if last:
            _k_slot_ready_set(sync, slot)


@tla.kernel
def sparse_flash_mla_swa_kernel(
    q: tla.Tensor, kv: tla.Tensor, ori_bt: tla.Tensor, sinks: tla.Tensor, cu_q: tla.Tensor,
    cu_kv: tla.Tensor, out: tla.Tensor, lse: tla.Tensor, tiling: tla.Tensor, bc_ws: tla.Tensor,
    softmax_scale: tla.Float32, head_num: tla.Constexpr[int], head_dim: tla.Constexpr[int],
    num_seqs: tla.Constexpr[int], ori_mask_mode: tla.Constexpr[int],
    ori_win_left: tla.Constexpr[int], ori_win_right: tla.Constexpr[int],
    ori_pa_block_size: tla.Constexpr[int], ori_pa_stride: tla.Constexpr[int],
    ori_pa_max_blocks: tla.Constexpr[int], ori_pa_pages: tla.Constexpr[int],
    g_split: tla.Constexpr[int], has_sinks: tla.Constexpr[int], enable_lse: tla.Constexpr[int],
    rolling: tla.Constexpr[bool] = False, rolling_records: tla.Constexpr[bool] = False,
    balance_task_ranges: tla.Constexpr[bool] = False,
    reuse_initial_window: tla.Constexpr[bool] = False, preprocessing: _KvPreparation | None = None,
) -> None:
    c1 = 1
    c2 = 2
    dtype_in = q.ptr.dtype
    m = head_num // g_split
    rows = m - m // 2
    # Wide-M path: one task owns every head and exactly one KV tile per query,
    # so each PV segment can drain straight to GM without an FP32 accumulator.
    wide = g_split == 1 and head_num == 128 and not rolling and not rolling_records
    # The plain dense SWA path keeps the Q prefix resident in L0A across the
    # tile loop, so the QK pipeline re-reads only the Q suffix from L1 each tile.
    keep_q_dense = (not rolling) and (not rolling_records) and (not wide)
    half_g = head_num // g_split if head_num % g_split == 0 else head_num // g_split + 1
    sync = declare_sync(
        need_lse_war=enable_lse == 1, two_q_slots=rolling, vector_query=rolling,
        need_fused_dequant=rolling or rolling_records, direct_kv=rolling_records,
    )
    ub_storage = None
    if tla.const_expr(preprocessing is not None):
        ub_storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _wait_for_preprocessed_kv()
    bufs = alloc_buffers(
        dtype_in, rolling=rolling, kv_pad=1 if rolling_records else 0,
        kv_raw_pad=_DECODE_RAW_ROWS - KV_UNIT if rolling_records else 0,
        stat_pad=VL if rolling_records else 0, ub_arena=_phase_view(ub_storage),
        reuse_initial_window=reuse_initial_window, row_cap=rows if tla.const_expr(wide) else None,
        q_rows=m if tla.const_expr(wide) else Q_ROWS,
        kv_slots=2 if tla.const_expr(wide) else KV_SLOTS, keep_q=keep_q_dense, seg_out=wide,
        decode_scales=rolling_records,
    )
    o_free_a = tla.cross_flag("smla_wa_o_free_a", mode=4) if tla.const_expr(wide) else None
    o_free_b = tla.cross_flag("smla_wa_o_free_b", mode=4) if tla.const_expr(wide) else None
    o_ready_a = tla.cross_flag("smla_wa_o_ready_a", mode=4) if tla.const_expr(wide) else None
    o_ready_b = tla.cross_flag("smla_wa_o_ready_b", mode=4) if tla.const_expr(wide) else None
    init_sync(sync)
    init_sync_preload(sync)
    if tla.const_expr(rolling_records):
        with tla.cube():
            for _ in tla.range_constexpr(KV_SLOTS):
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    if tla.const_expr(wide):
        with tla.vector():
            _set_both_aiv(o_free_a, tla.pipes.VECTOR)
            _set_both_aiv(o_free_b, tla.pipes.VECTOR)
    if rolling:
        with tla.cube():
            _set_both_aiv(sync.q_vector_free, tla.pipes.MTE1)
    if rolling_records:
        _swa_cache_sinks(sync, bufs, sinks, rows, has_sinks)
    need_init = compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, 0)
    clean_output(
        sync, bufs, out, lse, need_init, cu_q[num_seqs] * head_num * 512, 0, enable_lse, dtype_in,
        head_dim=512,
    )
    if need_init == 1:
        with tla.cube():
            sync_all_cores()
        with tla.vector():
            sync_all_cores()
    total_tasks = cu_q[num_seqs] * g_split
    task0 = tla.arch.block_idx()
    q_bn = tla.arch.block_num()
    if balance_task_ranges:
        end_task = total_tasks * (task0 + 1) // q_bn
        task0 = total_tasks * task0 // q_bn
        total_tasks = end_task
        q_bn = tla.as_numeric(1)
    elif rolling:
        tasks_per_core = (total_tasks + q_bn - 1) // q_bn
        task0 = task0 * tasks_per_core
        end_task = task0 + tasks_per_core
        if end_task < total_tasks:
            total_tasks = end_task
        q_bn = tla.as_numeric(1)
    task_range = tla.range(task0, total_tasks, q_bn)
    g_k = tla.as_numeric(0)
    p_task = task0
    p_nt = tla.as_numeric(1)
    p_vis = tla.as_numeric(KV_BLOCK)
    p_goff = tla.as_numeric(0)
    pp_task = task0
    pp_nt = tla.as_numeric(1)
    pp_vis = tla.as_numeric(KV_BLOCK)
    for task in task_range:
        tok, seq, rowq = _locate_query(cu_q, task, g_split, num_seqs)
        q_len = cu_q[seq + 1] - cu_q[seq]
        kv_len = cu_kv[seq + 1] - cu_kv[seq]
        start_idx, end_idx, vis = _original_window(rowq, q_len, kv_len, ori_mask_mode, ori_win_left, ori_win_right)
        num_tiles = (vis + KV_BLOCK - 1) // KV_BLOCK
        kv_row0 = cu_kv[seq] + start_idx
        g_off = (task - tok * g_split) * m
        any_after = 0
        nx_task = task + q_bn
        nx_done = 0
        if rolling:
            if nx_task < total_tasks:
                nx_done = 1
                any_after = 1
        elif tla.const_expr(wide):
            # The window guarantee makes every query visible, so the next task
            # in the core stride is the next contributor.
            if nx_task < total_tasks:
                nx_done = 1
                any_after = 1
        else:
            n_probe = (total_tasks - task + q_bn - 1) // q_bn
            for k in tla.range(1, n_probe):
                if nx_done == 0:
                    ct_p = task + k * q_bn
                    if ct_p < total_tasks:
                        if (
                            _task_vis(
                                cu_q, cu_kv, ct_p, g_split, num_seqs, ori_mask_mode, ori_win_left,
                                ori_win_right,
                            )
                            > 0
                        ):
                            nx_task = ct_p
                            nx_done = 1
                            any_after = 1
        n_task = (task - task0) // q_bn
        q_slot_a, q_slot_b = _query_half_slots(n_task)
        if not rolling and g_k == 0:
            if num_tiles > 0:
                load_q(sync, bufs, q, task, m, dtype_in, slot_a=q_slot_a, slot_b=q_slot_b)
        drain = 0
        if num_tiles > 0:
            if any_after == 0:
                drain = SWA_PRELOAD_NUM
        slots = 2 if rolling else bufs.kv_slots
        for i in tla.range(num_tiles + drain):
            x = g_k + i
            if i < num_tiles:
                if not tla.const_expr(wide):
                    _swa_load_tile(
                        sync, bufs, kv, ori_bt, q, task, m, dtype_in, x, i, vis, seq, start_idx,
                        end_idx, kv_row0, slots, rolling, rolling_records, reuse_initial_window,
                        any_after, ori_pa_block_size, ori_pa_stride, ori_pa_max_blocks,
                        ori_pa_pages,
                    )
                else:
                    if x < c2:
                        # Pipeline startup: the slot is still untouched, so all
                        # four dim panels can go out back to back.
                        for dim_i in tla.range_constexpr(4):
                            _swa_load_tile_dim(
                                sync, bufs, kv, ori_bt, seq, kv_row0 + i * KV_BLOCK,
                                start_idx + i * KV_BLOCK,
                                _clamp_row_count(vis - i * KV_BLOCK, KV_BLOCK),
                                x - x // slots * slots, dtype_in, dim=dim_i, last=dim_i == 3,
                                ori_pa_block_size=ori_pa_block_size, ori_pa_stride=ori_pa_stride,
                                ori_pa_max_blocks=ori_pa_max_blocks, ori_pa_pages=ori_pa_pages,
                            )
            if x >= c1:
                if i != num_tiles + c1:
                    j1 = i - c1
                    nt1 = num_tiles
                    vis1 = vis
                    goff1 = g_off
                    task1 = task
                    nta1 = n_task
                    pft_task = nx_task
                    pft_ok = nx_done
                    if i < c1:
                        j1 = p_nt - 1
                        nt1 = p_nt
                        vis1 = p_vis
                        goff1 = p_goff
                        task1 = p_task
                        nta1 = (p_task - task0) // q_bn
                        pft_task = task
                        pft_ok = 1
                    q_slot_a1, q_slot_b1 = _query_half_slots(nta1)
                    n_valid1 = vis1 - j1 * KV_BLOCK
                    if n_valid1 > KV_BLOCK:
                        n_valid1 = tla.as_numeric(KV_BLOCK)
                    xg1 = x - c1
                    slot_k1 = xg1 - xg1 // slots * slots
                    if rolling:
                        q_slot_a1 = slot_k1 * 2
                        q_slot_b1 = q_slot_a1 + 1
                    slot_s1 = xg1 - xg1 // SWA_PRELOAD_NUM * SWA_PRELOAD_NUM
                    slot_sum_rd = slot_s1
                    if j1 != 0:
                        slot_sum_rd = slot_s1 + 1
                        if slot_sum_rd > 1:
                            slot_sum_rd = slot_sum_rd - 2
                    is_first1 = j1 == 0
                    is_last1 = j1 + c1 == nt1
                    if is_first1:
                        # rolling_records 的归一化同样读取 ub_sink，必须先把 sinks
                        # 搬进 UB；否则必选 sinks 会出现未初始化值导致整行输出错误。
                        vec_init_from_sinks(
                            sync, bufs, sinks, task1, m, rows, dtype_in, goff1, has_sinks,
                            slot_sum=slot_s1, slot_max=slot_s1, clear_o=0,
                        )
                    process_vec1(
                        sync, bufs, softmax_scale, n_valid1, m, rows, dtype_in, slot_s=slot_s1,
                        slot_p=slot_s1, preload=1, slot_sum_rd=slot_sum_rd,
                        slot_max_rd=slot_sum_rd,
                    )
                    iterate_bmm1(
                        sync, bufs, slot_k1, m, is_last1, is_first1, dtype_in, slot_s=slot_s1,
                        q_slot_a=q_slot_a1, q_slot_b=q_slot_b1, two_q_slots=rolling,
                        vector_query=rolling, direct_kv=rolling_records, keep_q=keep_q_dense,
                    )
                    if not rolling and is_last1:
                        if pft_ok == 1:
                            pft_n = (pft_task - task0) // q_bn
                            pft_sa, pft_sb = _query_half_slots(pft_n)
                            load_q(
                                sync, bufs, q, pft_task, m, dtype_in, slot_a=pft_sa, slot_b=pft_sb,
                            )
            if x >= c2:
                j2 = i - c2
                nt2 = num_tiles
                vis2 = vis
                task2 = task
                if i < c2:
                    if i == c1:
                        j2 = p_nt - 1
                        nt2 = p_nt
                        vis2 = p_vis
                        task2 = p_task
                    elif p_nt >= 2:
                        j2 = p_nt - 2
                        nt2 = p_nt
                        vis2 = p_vis
                        task2 = p_task
                    else:
                        j2 = pp_nt - 1
                        nt2 = pp_nt
                        vis2 = pp_vis
                        task2 = pp_task
                n_valid2 = vis2 - j2 * KV_BLOCK
                if n_valid2 > KV_BLOCK:
                    n_valid2 = tla.as_numeric(KV_BLOCK)
                xg2 = x - c2
                slot_k2 = xg2 - xg2 // slots * slots
                slot_p2 = xg2 - xg2 // SWA_PRELOAD_NUM * SWA_PRELOAD_NUM
                is_first_base2 = j2 == 0
                fresh_v2 = is_first_base2
                wait_p_ready(sync)
                if tla.const_expr(wide):
                    n_load_t = _clamp_row_count(vis - i * KV_BLOCK, KV_BLOCK)
                    for seg in (0, 1, 2, 3):
                        iterate_bmm2_seg(
                            sync, bufs, seg, slot_k2, m, dtype_in, slot_p=slot_p2, seg_slots=True,
                        )
                        iterate_bmm2_fixpipe_seg(sync, bufs, seg, m, o_free_a, o_free_b, o_ready_a, o_ready_b)
                        if i < num_tiles:
                            # Segment `seg` drained this dim panel; refill it now.
                            _swa_load_tile_dim(
                                sync, bufs, kv, ori_bt, seq, kv_row0 + i * KV_BLOCK,
                                start_idx + i * KV_BLOCK, n_load_t, slot_k2, dtype_in, dim=seg,
                                last=seg == 3, ori_pa_block_size=ori_pa_block_size,
                                ori_pa_stride=ori_pa_stride, ori_pa_max_blocks=ori_pa_max_blocks,
                                ori_pa_pages=ori_pa_pages,
                            )
                else:
                    for seg in (0, 1, 2, 3):
                        iterate_bmm2_seg(sync, bufs, seg, slot_k2, m, dtype_in, slot_p=slot_p2)
                if rolling_records:
                    with tla.cube():
                        _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                if tla.const_expr(wide):
                    for seg in (0, 1, 2, 3):
                        process_vec2_seg_wide(
                            sync, bufs, seg, m, rows, dtype_in, out, task2, slot_sum=slot_p2,
                            free0=o_free_a, free1=o_free_b, ready0=o_ready_a, ready1=o_ready_b,
                        )
                else:
                    iterate_bmm2_fixpipe(sync, bufs, m)
                    if not rolling:
                        for seg in (0, 1, 2, 3):
                            process_vec2_seg(
                                sync, bufs, seg, m, rows, dtype_in, fresh_v2, slot_dm=slot_p2,
                            )
                if not tla.const_expr(wide):
                    release_k(sync, slot_k2)
                if j2 + c1 == nt2:
                    if not tla.const_expr(wide):
                        bmm2_data_copy_out(
                            sync, bufs, out, task2, m, rows, dtype_in, slot_sum=slot_p2,
                            fresh_from_cube=rolling,
                        )
                    if enable_lse == 1:
                        lse_copy_out(
                            sync, bufs, lse, task2, m, rows, slot=slot_p2,
                            row_base=task2 // g_split * head_num + (task2 - task2 // g_split * g_split) * half_g,
                        )
        if num_tiles > 0:
            pp_task = p_task
            pp_nt = p_nt
            pp_vis = p_vis
            p_task = task
            p_nt = num_tiles
            p_vis = vis
            p_goff = g_off
        g_k = g_k + num_tiles














_SINGLE_QUERY_KV_SOURCE = r"""
#include "kernel_operator.h"
static constexpr uint32_t GM_ORI_BYTES_C = 528;
static constexpr uint32_t GM_CMP_BYTES_C = 288;
static constexpr uint32_t UB_ORI_BYTES_C = 544;
static constexpr uint32_t UB_CMP_BYTES_C = 320;

using namespace AscendC::MicroAPI;

static constexpr CastTrait expand = {RegLayout::ZERO, SatMode::UNKNOWN,
                                  MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr CastTrait narrow = {RegLayout::ZERO, SatMode::NO_SAT,
                                  MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
static constexpr CastTrait fp4_expand = {RegLayout::ZERO, SatMode::UNKNOWN,
                                  MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr CastTrait out_narrow = {RegLayout::ZERO, SatMode::SAT,
                                         MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// Convert 32 E4M3 group scales at +256 into BF16 at +288 inside each 512B UB row.
// Vectorized: hardware fp8->f32->bf16 handles normals, subnormals and NaN exactly.
// Only the first 32 lanes are valid scales; a 32-output mask writes 64B (+288..351).
__simd_vf__ void ConvertFp4ScalesBatch(__ubuf__ uint8_t* raw, int32_t rows, int32_t in_pitch) {
    auto f32Mask = CreateMask<float, MaskPattern::ALL>();
    uint32_t c32 = 32;
    MaskReg storeMask = UpdateMask<float>(c32);
    #pragma unroll 8
    for (int32_t row = 0; row < rows; ++row) {
        auto* base = raw + row * in_pitch;
        auto* src = base + 256;
        auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(base + 288);
        RegTensor<fp8_e4m3fn_t> f8;
        RegTensor<float> val;
        RegTensor<bfloat16_t> out;
        LoadAlign<fp8_e4m3fn_t, LoadDist::DIST_UNPACK4_B8>(
            f8, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(src));
        Cast<float, fp8_e4m3fn_t, expand>(val, f8, f32Mask);
        Cast<bfloat16_t, float, narrow>(out, val, f32Mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, out, storeMask);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void convert_fp4_scales_batch(
    uint64_t raw, int32_t rows, int32_t in_pitch) {
    ConvertFp4ScalesBatch(reinterpret_cast<__ubuf__ uint8_t*>(raw), rows, in_pitch);
}

// 528B ORI 记录：每行 16 个 uint8 UE8M0 scale 位于 +512..527，预转换成 16 个
// BF16（行距 16 bf16=32B）存入独立 UB scale_buf；随后 PackFp8KvOri 可复用原来的
// DIST_E2B_B16 + Interleave 两条指令广播 scale。
__simd_vf__ void ConvertOriScalesBatch(__ubuf__ uint8_t* raw, __ubuf__ bfloat16_t* scales,
                                       int32_t rows) {
    auto mask32 = CreateMask<uint32_t, MaskPattern::ALL>();
    uint32_t c16 = 16;
    MaskReg storeMask = UpdateMask<float>(c16);
    RegTensor<uint32_t> m8, sub;
    Duplicate(m8, 0x000000FFu);
    Duplicate(sub, 0x00000040u);
    auto* src = raw + 512;
    auto* dst = scales;
    #pragma unroll 4
    for (int32_t r = 0; r < rows; ++r) {
        RegTensor<fp8_e4m3fn_t> raw8;
        RegTensor<uint32_t> v;
        LoadAlign<fp8_e4m3fn_t, LoadDist::DIST_UNPACK4_B8>(
            raw8, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(src));
        And(v, reinterpret_cast<RegTensor<uint32_t>&>(raw8), m8, mask32);
        ShiftLefts(v, v, static_cast<int16_t>(7), mask32);
        MaskReg z;
        Compares<uint32_t, AscendC::CMPMODE::EQ>(z, v, static_cast<uint32_t>(0), mask32);
        Select(v, sub, v, z);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
            dst, reinterpret_cast<RegTensor<bfloat16_t>&>(v), storeMask);
        src += UB_ORI_BYTES_C;
        dst += 16;
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void convert_ori_scales_batch(
    uint64_t raw, uint64_t scales, int32_t rows) {
    ConvertOriScalesBatch(reinterpret_cast<__ubuf__ uint8_t*>(raw),
                          reinterpret_cast<__ubuf__ bfloat16_t*>(scales), rows);
}

// Vector 批量预计算 Pow2 逻辑行号：一次处理 64 个 int32 索引，负索引按 0
// 处理，查 UB 块表（physical_mode=1 直接取 page）后输出 page_size 对齐的
// 全局行号。scalar gather 只需读取行号乘记录字节数，免去逐对移位/查表/乘法。
template <bool Physical>
__simd_vf__ void PrecomputePow2Rows(__ubuf__ int32_t* idx, __ubuf__ int32_t* table,
                                    __ubuf__ int32_t* out, int32_t rows,
                                    int32_t shift, uint32_t mask) {
    uint32_t rem_i = static_cast<uint32_t>(rows);
    auto live = UpdateMask<int32_t>(rem_i);
    uint32_t rem_u = static_cast<uint32_t>(rows);
    auto liveu = UpdateMask<uint32_t>(rem_u);
    RegTensor<int32_t> raw, clamped, base;
    LoadAlign<int32_t>(raw, idx);
    Maxs(clamped, raw, static_cast<int32_t>(0), live);
    RegTensor<uint32_t>& u = reinterpret_cast<RegTensor<uint32_t>&>(clamped);
    RegTensor<uint32_t> pg, inner, m, pgsh, row;
    Duplicate(m, mask);
    ShiftRights(pg, u, static_cast<int16_t>(shift), liveu);
    And(inner, u, m, liveu);
    if constexpr (Physical) {
        base = reinterpret_cast<RegTensor<int32_t>&>(pg);
    } else {
        Gather(base, table, pg, live);
    }
    Maxs(base, base, static_cast<int32_t>(0), live);
    ShiftLefts(pgsh, reinterpret_cast<RegTensor<uint32_t>&>(base),
               static_cast<int16_t>(shift), liveu);
    Or(row, pgsh, inner, liveu);
    StoreAlign<int32_t>(out, reinterpret_cast<RegTensor<int32_t>&>(row), live);
}

extern "C" [aicore] __attribute__((always_inline)) void precompute_pow2_rows(
    uint64_t idx, uint64_t table, uint64_t out, int32_t rows, int32_t shift,
    uint32_t mask, int32_t physical_mode) {
    if (physical_mode) {
        PrecomputePow2Rows<true>(reinterpret_cast<__ubuf__ int32_t*>(idx),
                                 reinterpret_cast<__ubuf__ int32_t*>(table),
                                 reinterpret_cast<__ubuf__ int32_t*>(out), rows, shift, mask);
    } else {
        PrecomputePow2Rows<false>(reinterpret_cast<__ubuf__ int32_t*>(idx),
                                  reinterpret_cast<__ubuf__ int32_t*>(table),
                                  reinterpret_cast<__ubuf__ int32_t*>(out), rows, shift, mask);
    }
}

// FP4 记录（GM 288B）：[0,256) 为 512 个 packed fp4（逻辑列序，2/字节），
// [256,288) 为 32 个 uint8 E4M3 per-16 列 scale。ConvertFp4ScalesBatch 先把它们
// 转换成 [288,352) 的 32 个 bf16 scale，再直接 fp4→bf16（官方 antiquant 路径），
// 用 DIST_E2B_B16 把每个 scale 广播到 16 个 lane。UB 布局与 fp8 路径一致：
// 列块 * pitch + row * 16。
template <typename T, int Start, int End>
__simd_vf__ void PackFp4Kv(__ubuf__ T* out, __ubuf__ uint8_t* in,
                           uint16_t rows, uint16_t pitch, uint16_t padded_rows,
                           uint16_t in_pitch) {
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto out_all = CreateMask<T, MaskPattern::ALL>();
    auto byte_mask = CreateMask<uint8_t, MaskPattern::ALL>();
    auto* record = in;
    auto* out_row = out;
    #pragma unroll 4
    for (uint16_t r = 0; r < rows; ++r) {
        auto* scales = reinterpret_cast<__ubuf__ bfloat16_t*>(record + 288);
        #pragma unroll
        for (uint16_t col = Start; col < End; col += 128) {
            RegTensor<fp4x2_e2m1_t> f4;
            LoadAlign<fp4x2_e2m1_t, LoadDist::DIST_UNPACK4_B8>(
                f4, reinterpret_cast<__ubuf__ fp4x2_e2m1_t*>(record + col / 2));
            RegTensor<bfloat16_t> val;
            Cast<bfloat16_t, fp4x2_e2m1_t, fp4_expand>(val, f4, byte_mask);
            RegTensor<bfloat16_t> sc;
            LoadAlign<bfloat16_t, LoadDist::DIST_E2B_B16>(sc, scales + col / 16);
            Mul(val, val, sc, all);
            RegTensor<T> outv;
            if constexpr (std::is_same<T, bfloat16_t>::value) {
                outv = val;
            } else {
                Cast<T, bfloat16_t, out_narrow>(outv, val, out_all);
            }
            auto* dst = out_row + (col - Start) * pitch;
            StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst, outv, pitch, 1, out_all);
        }
        record += in_pitch;
        out_row += 16;
    }
    if (rows < padded_rows) {
        RegTensor<T> zero;
        Duplicate(zero, 0);
        for (uint16_t r2 = rows; r2 < padded_rows; ++r2) {
            for (uint16_t c = 0; c < End - Start; c += 128) {
                auto* dst = out + c * pitch + r2 * 16;
                StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    dst, zero, pitch, 1, out_all);
            }
        }
    }
}

extern "C" {
[aicore] __attribute__((always_inline)) void single_query_insert_nz(
    uint64_t dst, uint64_t src, int32_t n, int32_t dst_rows,
    int32_t src_rows, int32_t cols) {
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint16_t *>(dst),
                     reinterpret_cast<__ubuf__ uint16_t *>(src),
                     0, cols / 16, n, src_rows - n, dst_rows - n);
}

// ---- FP4 (288B) 记录变体 ----
// 块表预先搬入 UB，页号用移位代替除法，成对索引一次 64-bit 标量读。
// Pow2 在调用处分派一次：逐索引路径里去掉重复的页大小比较与分支。
extern "C++" {
template <bool Pow2, bool GmTable>
[aicore] __attribute__((always_inline)) uint64_t record_offset_fp4(
    uint64_t pages_ptr, int32_t logical, uint32_t shift, uint32_t mask,
    uint32_t page_size, int32_t physical_mode, uint64_t page_stride = 0) {
    auto* pages_ub = reinterpret_cast<__ubuf__ int32_t*>(pages_ptr);
    auto* pages_gm = reinterpret_cast<__gm__ int32_t*>(pages_ptr);
    uint32_t position = logical >= 0 ? static_cast<uint32_t>(logical) : 0U;
    uint32_t page, inner;
    if constexpr (Pow2) {
        page = position >> shift;
        inner = position & mask;
    } else {
        page = position / page_size;
        inner = position - page * page_size;
    }
    int32_t physical;
    if (physical_mode) {
        physical = static_cast<int32_t>(page);
    } else if constexpr (GmTable) {
        physical = pages_gm[page];
    } else {
        physical = pages_ub[page];
    }
    uint64_t base = physical >= 0 ? static_cast<uint64_t>(physical) : 0ULL;
    if (page_stride != 0) {
        return base * page_stride + static_cast<uint64_t>(inner) * GM_CMP_BYTES_C;
    }
    if constexpr (Pow2) {
        base = base << shift;
    } else {
        base = base * page_size;
    }
    return (base + inner) * GM_CMP_BYTES_C;
}
}

[aicore] __attribute__((always_inline)) void single_query_load_records32(
    uint64_t dst, uint64_t src, uint64_t table, int32_t start, int32_t rows,
    int32_t page_size, uint64_t page_stride) {
    auto* out = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* in = reinterpret_cast<__gm__ uint8_t *>(src);
    auto* bt = reinterpret_cast<__gm__ int32_t *>(table);
    // GM 记录 288B，UB 行距 512B（与 FP4_RAW_PITCH 及 convert/pack 的 in_pitch 一致）；
    // 单条 strided DMA 搬运 count 行。
    constexpr uint32_t gm_row_bytes = GM_CMP_BYTES_C;
    constexpr uint32_t ub_row_bytes = 512;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    for (int32_t done = 0; done < rows;) {
        int32_t logical_row = start + done;
        int32_t page = logical_row / page_size;
        int32_t row = logical_row - page * page_size;
        int32_t count = rows - done;
        if (count > page_size - row) {
            count = page_size - row;
        }
        int32_t physical_page = bt[page] >= 0 ? bt[page] : 0;
        uint64_t stride_b = page_stride ? page_stride : (uint64_t)page_size * gm_row_bytes;
        uint64_t byte_off = (uint64_t)physical_page * stride_b + (uint64_t)row * gm_row_bytes;
        copy_gm_to_ubuf_align_v2(out + done * ub_row_bytes,
                                 in + byte_off,
                                 0, count, gm_row_bytes, 0, 0, false, 4,
                                 gm_row_bytes, ub_row_bytes);
        done += count;
    }
}

extern "C++" {
template <bool Pow2, bool GmTable, bool Strided = false>
[aicore] __attribute__((always_inline)) void resolve_row_pair(
    __ubuf__ uint64_t* pairs, __ubuf__ int32_t* pages_ub, __gm__ int32_t* pages_gm,
    uint32_t shift, uint32_t mask, uint32_t page_size, int32_t physical_mode,
    int32_t pair, uint64_t& row_a, uint64_t& row_b, uint64_t page_stride = 0,
    uint32_t elem_bytes = 0) {
    uint32_t pga, pgb, ina, inb;
    const uint64_t keys = pairs[pair];
    const int32_t lo = static_cast<int32_t>(keys);
    const int32_t hi = static_cast<int32_t>(keys >> 32);
    const uint32_t pos_a = lo >= 0 ? static_cast<uint32_t>(lo) : 0U;
    const uint32_t pos_b = hi >= 0 ? static_cast<uint32_t>(hi) : 0U;
    if constexpr (Pow2) {
        pga = pos_a >> shift;
        pgb = pos_b >> shift;
        ina = pos_a & mask;
        inb = pos_b & mask;
    } else {
        pga = pos_a / page_size;
        pgb = pos_b / page_size;
        ina = pos_a - pga * page_size;
        inb = pos_b - pgb * page_size;
    }
    const int32_t pa = physical_mode ? static_cast<int32_t>(pga)
                                     : (GmTable ? pages_gm[pga] : pages_ub[pga]);
    const int32_t pb = physical_mode ? static_cast<int32_t>(pgb)
                                     : (GmTable ? pages_gm[pgb] : pages_ub[pgb]);
    const uint64_t base_a = pa >= 0 ? static_cast<uint64_t>(pa) : 0ULL;
    const uint64_t base_b = pb >= 0 ? static_cast<uint64_t>(pb) : 0ULL;
    if constexpr (Strided) {
        row_a = base_a * page_stride + static_cast<uint64_t>(ina) * elem_bytes;
        row_b = base_b * page_stride + static_cast<uint64_t>(inb) * elem_bytes;
    } else if constexpr (Pow2) {
        row_a = (base_a << shift) + ina;
        row_b = (base_b << shift) + inb;
    } else {
        row_a = base_a * page_size + ina;
        row_b = base_b * page_size + inb;
    }
}

template <bool Pow2, bool GmTable, bool Strided = false>
[aicore] __attribute__((always_inline)) void gather_fp4_records(
    uint64_t dst, uint64_t src, uint64_t indices, uint64_t table,
    int32_t rows, uint32_t shift, uint32_t mask, uint32_t page_size,
    int32_t dst_pitch, int32_t physical_mode, uint64_t precomp, int32_t use_precomp,
    uint64_t page_stride = 0) {
    auto* output = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* input = reinterpret_cast<__gm__ uint8_t *>(src);
    auto* index = reinterpret_cast<__ubuf__ int32_t *>(indices);
    auto* pages_ub = reinterpret_cast<__ubuf__ int32_t *>(table);
    auto* pages_gm = reinterpret_cast<__gm__ int32_t *>(table);
    constexpr uint32_t bytes = GM_CMP_BYTES_C;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    const int32_t paired = rows > 0 ? (rows & ~1) : 0;
    auto* pairs = reinterpret_cast<__ubuf__ uint64_t *>(index);
    auto* row_pairs = reinterpret_cast<__ubuf__ uint64_t *>(precomp);
    // 成对读取索引后，两行地址各自独立计算（不保留跨行页缓存依赖），
    // 使编译器可以把 UB 页表读取与 DMA 下发流水起来。
    // 每对按物理地址排序后合成一条 nBurst=2 描述符：srcStride 恒为正，
    // 目标行距 dst_pitch。稀疏 top-k 的列顺序不影响 softmax/PV 结果，
    // 故两行交换安全；这样把随机 gather 的描述符数减半。
    #pragma unroll 4
    for (int32_t i = 0; i < paired; i += 2) {
        uint64_t row_a, row_b;
        if constexpr (Strided) {
            resolve_row_pair<Pow2, GmTable, true>(pairs, pages_ub, pages_gm, shift, mask,
                                                  page_size, physical_mode, i / 2, row_a, row_b,
                                                  page_stride, bytes);
        } else if constexpr (Pow2) {
            if (use_precomp) {
                const uint64_t rows_key = row_pairs[i / 2];
                row_a = static_cast<uint32_t>(rows_key);
                row_b = static_cast<uint32_t>(rows_key >> 32);
            } else {
                resolve_row_pair<true, GmTable>(pairs, pages_ub, pages_gm, shift, mask,
                                                page_size, physical_mode, i / 2, row_a, row_b);
            }
        } else {
            resolve_row_pair<false, GmTable>(pairs, pages_ub, pages_gm, shift, mask,
                                             page_size, physical_mode, i / 2, row_a, row_b);
        }
        const uint64_t a = Strided ? row_a : row_a * bytes;
        const uint64_t b = Strided ? row_b : row_b * bytes;
        const uint64_t first = a < b ? a : b;
        const uint64_t second = a < b ? b : a;
        auto* to = output + i * dst_pitch;
        // 单条 nBurst=2 描述符搬两行（cannbot 同款成对 gather）。
        copy_gm_to_ubuf_align_v2(to, input + first, 0, 2, bytes, 0, 0, false, 4,
                                 second - first, dst_pitch);
    }
    if (paired < rows) {
        const uint64_t row = record_offset_fp4<Pow2, GmTable>(table, index[rows - 1], shift, mask,
                                                              page_size, physical_mode,
                                                              Strided ? page_stride : 0ULL);
        copy_gm_to_ubuf_align_v2(output + paired * dst_pitch, input + row, 0, 1, bytes, 0, 0,
                                 false, 4, bytes, bytes);
    }
}
}

[aicore] __attribute__((always_inline)) void gather_fp4_run_or_pairs(
    uint64_t dst, uint64_t src, uint64_t indices, uint64_t table_gm, uint64_t table,
    int32_t rows, int32_t page_size, uint32_t shift, uint32_t mask, int32_t tile_rows,
    int32_t dst_pitch, int32_t gm_table, int32_t physical_mode, uint64_t scratch,
    int32_t use_precomp, uint64_t page_stride) {
    const bool pow2 = shift > 0 && mask + 1 == static_cast<uint32_t>(page_size);
    const bool strided = page_stride != 0 && page_stride != static_cast<uint64_t>(page_size) * GM_CMP_BYTES_C;
    if (strided) {
        if (gm_table) {
            if (pow2) {
                gather_fp4_records<true, true, true>(dst, src, indices, table_gm, rows, shift, mask,
                                                     page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
            } else {
                gather_fp4_records<false, true, true>(dst, src, indices, table_gm, rows, shift, mask,
                                                      page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
            }
        } else if (pow2) {
            gather_fp4_records<true, false, true>(dst, src, indices, table, rows, shift, mask,
                                                  page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
        } else {
            gather_fp4_records<false, false, true>(dst, src, indices, table, rows, shift, mask,
                                                   page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
        }
        return;
    }
    if (gm_table) {
        if (pow2) {
            gather_fp4_records<true, true>(dst, src, indices, table_gm, rows, shift, mask,
                                           page_size, dst_pitch, physical_mode, scratch,
                                           use_precomp);
        } else {
            gather_fp4_records<false, true>(dst, src, indices, table_gm, rows, shift, mask,
                                            page_size, dst_pitch, physical_mode, scratch,
                                            use_precomp);
        }
        return;
    }
    if (pow2) {
        gather_fp4_records<true, false>(dst, src, indices, table, rows, shift, mask, page_size,
                                        dst_pitch, physical_mode, scratch, use_precomp);
    } else {
        gather_fp4_records<false, false>(dst, src, indices, table, rows, shift, mask, page_size,
                                         dst_pitch, physical_mode, scratch, use_precomp);
    }
}

// ---- 528B 记录稀疏 gather（OS 稀疏索引批量记录 kernel）----
// 与 gather_fp4_records 同形：索引与块表已在 UB，页号用移位（Pow2）或除法，
// 成对索引一次 64-bit 标量读并按物理地址排序后合成一条 nBurst=2 描述符。
extern "C++" {
template <bool Pow2, bool GmTable>
[aicore] __attribute__((always_inline)) uint64_t record_offset_ori(
    uint64_t pages_ptr, int32_t logical, uint32_t shift, uint32_t mask,
    uint32_t page_size, int32_t physical_mode, uint64_t page_stride = 0) {
    auto* pages_ub = reinterpret_cast<__ubuf__ int32_t*>(pages_ptr);
    auto* pages_gm = reinterpret_cast<__gm__ int32_t*>(pages_ptr);
    uint32_t position = logical >= 0 ? static_cast<uint32_t>(logical) : 0U;
    uint32_t page, inner;
    if constexpr (Pow2) {
        page = position >> shift;
        inner = position & mask;
    } else {
        page = position / page_size;
        inner = position - page * page_size;
    }
    int32_t physical = physical_mode ? static_cast<int32_t>(page)
                                    : (GmTable ? pages_gm[page] : pages_ub[page]);
    uint64_t base = physical >= 0 ? static_cast<uint64_t>(physical) : 0ULL;
    if (page_stride != 0) {
        return base * page_stride + static_cast<uint64_t>(inner) * GM_ORI_BYTES_C;
    }
    if constexpr (Pow2) {
        base = base << shift;
    } else {
        base = base * page_size;
    }
    return (base + inner) * GM_ORI_BYTES_C;
}

template <bool Pow2, bool GmTable, bool Strided = false>
[aicore] __attribute__((always_inline)) void gather_ori_records(
    uint64_t dst, uint64_t src, uint64_t indices, uint64_t table,
    int32_t rows, uint32_t shift, uint32_t mask, uint32_t page_size,
    int32_t dst_pitch, int32_t physical_mode, uint64_t precomp, int32_t use_precomp,
    uint64_t page_stride = 0) {
    auto* output = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* input = reinterpret_cast<__gm__ uint8_t *>(src);
    auto* index = reinterpret_cast<__ubuf__ int32_t *>(indices);
    auto* pages_ub = reinterpret_cast<__ubuf__ int32_t *>(table);
    auto* pages_gm = reinterpret_cast<__gm__ int32_t *>(table);
    constexpr uint32_t bytes = GM_ORI_BYTES_C;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    const int32_t paired = rows > 0 ? (rows & ~1) : 0;
    auto* pairs = reinterpret_cast<__ubuf__ uint64_t *>(index);
    auto* row_pairs = reinterpret_cast<__ubuf__ uint64_t *>(precomp);
    #pragma unroll 4
    for (int32_t i = 0; i < paired; i += 2) {
        uint64_t row_a, row_b;
        if constexpr (Strided) {
            resolve_row_pair<Pow2, GmTable, true>(pairs, pages_ub, pages_gm, shift, mask,
                                                  page_size, physical_mode, i / 2, row_a, row_b,
                                                  page_stride, bytes);
        } else if constexpr (Pow2) {
            if (use_precomp) {
                const uint64_t rows_key = row_pairs[i / 2];
                row_a = static_cast<uint32_t>(rows_key);
                row_b = static_cast<uint32_t>(rows_key >> 32);
            } else {
                resolve_row_pair<true, GmTable>(pairs, pages_ub, pages_gm, shift, mask,
                                                page_size, physical_mode, i / 2, row_a, row_b);
            }
        } else {
            resolve_row_pair<false, GmTable>(pairs, pages_ub, pages_gm, shift, mask,
                                             page_size, physical_mode, i / 2, row_a, row_b);
        }
        const uint64_t a = Strided ? row_a : row_a * bytes;
        const uint64_t b = Strided ? row_b : row_b * bytes;
        const uint64_t first = a < b ? a : b;
        const uint64_t second = a < b ? b : a;
        auto* to = output + i * dst_pitch;
        copy_gm_to_ubuf_align_v2(to, input + first, 0, 2, bytes, 0, 0, false, 0,
                                 second - first, dst_pitch);
    }
    if (paired < rows) {
        const uint64_t row = record_offset_ori<Pow2, GmTable>(table, index[rows - 1], shift, mask,
                                                              page_size, physical_mode,
                                                              Strided ? page_stride : 0ULL);
        copy_gm_to_ubuf_align_v2(output + paired * dst_pitch, input + row, 0, 1, bytes, 0, 0,
                                 false, 0, bytes, bytes);
    }
}
}

[aicore] __attribute__((always_inline)) void gather_ori_run_or_pairs(
    uint64_t dst, uint64_t src, uint64_t indices, uint64_t table_gm, uint64_t table,
    int32_t rows, int32_t page_size, uint32_t shift, uint32_t mask, int32_t tile_rows,
    int32_t dst_pitch, int32_t gm_table, int32_t physical_mode, uint64_t scratch,
    int32_t use_precomp, uint64_t page_stride) {
    const bool pow2 = shift > 0 && mask + 1 == static_cast<uint32_t>(page_size);
    const bool strided = page_stride != 0 && page_stride != static_cast<uint64_t>(page_size) * GM_ORI_BYTES_C;
    if (strided) {
        if (gm_table) {
            if (pow2) {
                gather_ori_records<true, true, true>(dst, src, indices, table_gm, rows, shift, mask,
                                                     page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
            } else {
                gather_ori_records<false, true, true>(dst, src, indices, table_gm, rows, shift, mask,
                                                      page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
            }
        } else if (pow2) {
            gather_ori_records<true, false, true>(dst, src, indices, table, rows, shift, mask,
                                                  page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
        } else {
            gather_ori_records<false, false, true>(dst, src, indices, table, rows, shift, mask,
                                                   page_size, dst_pitch, physical_mode, scratch, 0, page_stride);
        }
        return;
    }
    if (gm_table) {
        if (pow2) {
            gather_ori_records<true, true>(dst, src, indices, table_gm, rows, shift, mask,
                                           page_size, dst_pitch, physical_mode, scratch,
                                           use_precomp);
        } else {
            gather_ori_records<false, true>(dst, src, indices, table_gm, rows, shift, mask,
                                            page_size, dst_pitch, physical_mode, scratch,
                                            use_precomp);
        }
        return;
    }
    if (pow2) {
        gather_ori_records<true, false>(dst, src, indices, table, rows, shift, mask, page_size,
                                        dst_pitch, physical_mode, scratch, use_precomp);
    } else {
        gather_ori_records<false, false>(dst, src, indices, table, rows, shift, mask, page_size,
                                         dst_pitch, physical_mode, scratch, use_precomp);
    }
}

[aicore] __attribute__((always_inline)) void pack_fp4_k_prefix(uint64_t dst, uint64_t src, int32_t rows,
                                                              int32_t in_pitch) {
    PackFp4Kv<bfloat16_t, 0, 256>(reinterpret_cast<__ubuf__ bfloat16_t*>(dst),
                      reinterpret_cast<__ubuf__ uint8_t*>(src), rows, 65, 64, in_pitch);
}

[aicore] __attribute__((always_inline)) void pack_fp4_k_suffix(uint64_t dst, uint64_t src, int32_t rows,
                                                              int32_t in_pitch) {
    PackFp4Kv<bfloat16_t, 256, 512>(reinterpret_cast<__ubuf__ bfloat16_t*>(dst),
                        reinterpret_cast<__ubuf__ uint8_t*>(src), rows, 33, 32, in_pitch);
}

[aicore] __attribute__((always_inline)) void pack_fp4_k_prefix_f16(uint64_t dst, uint64_t src, int32_t rows,
                                                                  int32_t in_pitch) {
    PackFp4Kv<half, 0, 256>(reinterpret_cast<__ubuf__ half*>(dst),
                            reinterpret_cast<__ubuf__ uint8_t*>(src), rows, 65, 64, in_pitch);
}

[aicore] __attribute__((always_inline)) void pack_fp4_k_suffix_f16(uint64_t dst, uint64_t src, int32_t rows,
                                                                  int32_t in_pitch) {
    PackFp4Kv<half, 256, 512>(reinterpret_cast<__ubuf__ half*>(dst),
                              reinterpret_cast<__ubuf__ uint8_t*>(src), rows, 33, 32, in_pitch);
}
}

// ---- 528B 记录（nope+rope FP8 + group32 scale）----
// [0,448) nope FP8 + [448,512) rope FP8 + 16 个 BF16 group32 scale（偏移 512）。
// 输出 NZ 布局见列块 * pitch + row * 16；输入按 528B 逐行取数、组 scale 每 32 列一个。
static constexpr CastTrait expand_ori = {RegLayout::ZERO, SatMode::UNKNOWN,
                                        MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr CastTrait expand_ori_odd = {RegLayout::TWO, SatMode::UNKNOWN,
                                            MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

// 128 个连续 FP8 值 -> 128 个 BF16（未乘 scale）。
// FP8 精确扩展到 FP32 后低 16 位为零：偶/奇 lane 各取 high16 拼成一个 BF16 对，
// 避免逐 chunk 的 scale 广播、两次 BF16->FP32 cast 和一次窄化舍入。
__simd_callee__ inline void DecodeBlockOri(
    RegTensor<bfloat16_t>& out, __ubuf__ uint8_t* record, int32_t col,
    MaskReg mask8, MaskReg mask32) {
    RegTensor<fp8_e4m3fn_t> fp8;
    LoadAlign<fp8_e4m3fn_t, LoadDist::DIST_UNPACK_B8>(
        fp8, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(record + col));
    RegTensor<float> even, odd;
    Cast<float, fp8_e4m3fn_t, expand_ori>(even, fp8, mask8);
    Cast<float, fp8_e4m3fn_t, expand_ori_odd>(odd, fp8, mask8);
    RegTensor<uint32_t> hi, packed;
    ShiftRights(hi, reinterpret_cast<RegTensor<uint32_t>&>(even),
                static_cast<int16_t>(16), mask32);
    Or(packed, hi, reinterpret_cast<RegTensor<uint32_t>&>(odd), mask32);
    out = reinterpret_cast<RegTensor<bfloat16_t>&>(packed);
}

// 528B UE8M0 scales are pre-converted to a small BF16 UB array (16 per row) by
// ConvertOriScalesBatch; here only the original 2-instruction E2B + Interleave
// broadcast is needed (base = first scale index of the 256-column segment).
__simd_callee__ inline void LoadScalePairOri(
    RegTensor<bfloat16_t>& s0, RegTensor<bfloat16_t>& s1,
    __ubuf__ bfloat16_t* sbase, int32_t base) {
    RegTensor<bfloat16_t> sva;
    LoadAlign<bfloat16_t, LoadDist::DIST_E2B_B16>(sva, sbase + base);
    Interleave(s0, s1, sva, sva);
}

template <typename T>
__simd_callee__ inline void PackOriTile(
    __ubuf__ T* out_row, __ubuf__ uint8_t* record, int16_t col, int16_t start,
    uint16_t pitch, RegTensor<bfloat16_t>& scale,
    MaskReg mask8, MaskReg mask32, MaskReg all) {
    RegTensor<bfloat16_t> value;
    DecodeBlockOri(value, record, col, mask8, mask32);
    Mul(value, value, scale, all);
    RegTensor<T> out;
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        out = value;
    } else {
        Cast<T, bfloat16_t, out_narrow>(out, value, all);
    }
    auto* dst = out_row + (col - start) * pitch;
    StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
        dst, out, pitch, 1, all);
}

template <typename T, int Start, int End>
__simd_vf__ void PackFp8KvOri(__ubuf__ T* out, __ubuf__ uint8_t* in,
                              __ubuf__ bfloat16_t* scale_buf,
                              uint16_t rows, uint16_t pitch, uint16_t padded_rows) {
    auto all = CreateMask<T, MaskPattern::ALL>();
    auto mask8 = CreateMask<uint8_t, MaskPattern::ALL>();
    auto mask32 = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<T> zero;
    Duplicate(zero, 0);
    auto* record = in;
    auto* scales = scale_buf;
    auto* out_row = out;
    #pragma unroll 4
    for (uint16_t r = 0; r < rows; ++r) {
        RegTensor<bfloat16_t> s0, s1;
        LoadScalePairOri(s0, s1, scales, Start / 32);
        PackOriTile<T>(out_row, record, Start, Start, pitch, s0, mask8, mask32, all);
        if constexpr (End - Start > 128) {
            PackOriTile<T>(out_row, record, Start + 128, Start, pitch, s1, mask8, mask32, all);
        }
        if constexpr (End - Start > 256) {
            RegTensor<bfloat16_t> s2, s3;
            LoadScalePairOri(s2, s3, scales, (Start + 256) / 32);
            PackOriTile<T>(out_row, record, Start + 256, Start, pitch, s2, mask8, mask32, all);
            if constexpr (End - Start > 384) {
                PackOriTile<T>(out_row, record, Start + 384, Start, pitch, s3, mask8, mask32, all);
            }
        }
        record += 544;
        scales += 16;
        out_row += 16;
    }
    for (uint16_t r2 = rows; r2 < padded_rows; ++r2) {
        for (int16_t c = 0; c < End - Start; c += 128) {
            auto* dst = out + c * pitch + r2 * 16;
            StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst, zero, pitch, 1, all);
        }
    }
}

extern "C" {
[aicore] __attribute__((always_inline)) void pack_ori_decode_k_prefix(
    uint64_t dst, uint64_t src, uint64_t scales, int32_t rows) {
    PackFp8KvOri<bfloat16_t, 0, 256>(reinterpret_cast<__ubuf__ bfloat16_t*>(dst),
                         reinterpret_cast<__ubuf__ uint8_t*>(src),
                         reinterpret_cast<__ubuf__ bfloat16_t*>(scales), rows, 65, 64);
}

[aicore] __attribute__((always_inline)) void pack_ori_decode_k_suffix(
    uint64_t dst, uint64_t src, uint64_t scales, int32_t rows) {
    PackFp8KvOri<bfloat16_t, 256, 512>(reinterpret_cast<__ubuf__ bfloat16_t*>(dst),
                           reinterpret_cast<__ubuf__ uint8_t*>(src),
                           reinterpret_cast<__ubuf__ bfloat16_t*>(scales), rows, 33, 32);
}

[aicore] __attribute__((always_inline)) void pack_ori_decode_k_prefix_f16(
    uint64_t dst, uint64_t src, uint64_t scales, int32_t rows) {
    PackFp8KvOri<half, 0, 256>(reinterpret_cast<__ubuf__ half*>(dst),
                               reinterpret_cast<__ubuf__ uint8_t*>(src),
                               reinterpret_cast<__ubuf__ bfloat16_t*>(scales), rows, 65, 64);
}

[aicore] __attribute__((always_inline)) void pack_ori_decode_k_suffix_f16(
    uint64_t dst, uint64_t src, uint64_t scales, int32_t rows) {
    PackFp8KvOri<half, 256, 512>(reinterpret_cast<__ubuf__ half*>(dst),
                                 reinterpret_cast<__ubuf__ uint8_t*>(src),
                                 reinterpret_cast<__ubuf__ bfloat16_t*>(scales), rows, 33, 32);
}

[aicore] __attribute__((always_inline)) void single_query_load_ori_records(
    uint64_t dst, uint64_t src, uint64_t table, int32_t start, int32_t rows,
    int32_t page_size, uint64_t page_stride) {
    auto* out = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* in = reinterpret_cast<__gm__ uint8_t *>(src);
    auto* bt = reinterpret_cast<__gm__ int32_t *>(table);
    // GM 记录 528B，UB 行距 528B（32B 对齐）；逐行 DMA 避免连续搬运跨行错位。
    constexpr uint32_t gm_row_bytes = GM_ORI_BYTES_C;
    constexpr uint32_t ub_row_bytes = UB_ORI_BYTES_C;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    for (int32_t done = 0; done < rows;) {
        int32_t logical_row = start + done;
        int32_t page = logical_row / page_size;
        int32_t row = logical_row - page * page_size;
        int32_t count = rows - done;
        if (count > page_size - row) {
            count = page_size - row;
        }
        int32_t physical_page = bt[page] >= 0 ? bt[page] : 0;
        uint64_t stride_b = page_stride ? page_stride : (uint64_t)page_size * gm_row_bytes;
        uint64_t byte_off = (uint64_t)physical_page * stride_b + (uint64_t)row * gm_row_bytes;
        // 相邻 query 的 128 窗口只平移一行，ORI 在 L2 内高度复用：走普通缓存。
        // 一条 strided DMA 完成 count 行（GM 528B -> UB 544B 行距）。
        copy_gm_to_ubuf_align_v2(out + done * ub_row_bytes,
                                 in + byte_off,
                                 0, count, gm_row_bytes, 0, 0, false, 0,
                                 gm_row_bytes, ub_row_bytes);
        done += count;
    }
}

[aicore] __attribute__((always_inline)) void decode_ori_to_nz(
    uint64_t dst, uint64_t src, uint64_t scales, int32_t rows, int32_t pitch) {
    PackFp8KvOri<bfloat16_t, 0, 512>(reinterpret_cast<__ubuf__ bfloat16_t *>(dst),
                         reinterpret_cast<__ubuf__ uint8_t *>(src),
                         reinterpret_cast<__ubuf__ bfloat16_t *>(scales), rows, pitch, pitch - 1);
}

[aicore] __attribute__((always_inline)) void decode_fp4_to_nz(
    uint64_t dst, uint64_t src, int32_t rows, int32_t pitch) {
    PackFp4Kv<bfloat16_t, 0, 512>(reinterpret_cast<__ubuf__ bfloat16_t *>(dst),
                      reinterpret_cast<__ubuf__ uint8_t *>(src), rows, pitch, pitch - 1,
                      512);
}

[aicore] __attribute__((always_inline)) void decode_ori_to_nz_f16(
    uint64_t dst, uint64_t src, uint64_t scales, int32_t rows, int32_t pitch) {
    PackFp8KvOri<half, 0, 512>(reinterpret_cast<__ubuf__ half *>(dst),
                         reinterpret_cast<__ubuf__ uint8_t *>(src),
                         reinterpret_cast<__ubuf__ bfloat16_t *>(scales), rows, pitch, pitch - 1);
}

[aicore] __attribute__((always_inline)) void decode_fp4_to_nz_f16(
    uint64_t dst, uint64_t src, int32_t rows, int32_t pitch) {
    PackFp4Kv<half, 0, 512>(reinterpret_cast<__ubuf__ half *>(dst),
                      reinterpret_cast<__ubuf__ uint8_t *>(src), rows, pitch, pitch - 1,
                      512);
}
}
"""


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="convert_ori_scales_batch")
def _convert_ori_scales_batch(
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scales: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], rows: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="precompute_pow2_rows")
def _precompute_pow2_rows(
    idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    table: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    out: tla.Pointer[tla.Int32, tla.AddressSpace.ub], rows: tla.Int32, shift: tla.Int32,
    mask: tla.Int32, physical_mode: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_ori_decode_k_prefix")
def _pack_ori_decode_k_prefix(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    record: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scales: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], count: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_ori_decode_k_suffix")
def _pack_ori_decode_k_suffix(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    record: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scales: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], count: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_ori_decode_k_prefix_f16")
def _pack_ori_decode_k_prefix_f16(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    record: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scales: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], count: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_ori_decode_k_suffix_f16")
def _pack_ori_decode_k_suffix_f16(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    record: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scales: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], count: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="single_query_insert_nz")
def _single_query_insert_nz(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], rows: tla.Int32, dst_pitch: tla.Int32,
    src_pitch: tla.Int32, cols: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="single_query_load_records32")
def _single_query_load_records32(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    page_table: tla.Pointer[tla.Int32, tla.AddressSpace.gm], start: tla.Int32, rows: tla.Int32,
    page_size: tla.Int32, page_stride: tla.Int64,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="single_query_load_ori_records")
def _single_query_load_ori_records(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    page_table: tla.Pointer[tla.Int32, tla.AddressSpace.gm], start: tla.Int32, rows: tla.Int32,
    page_size: tla.Int32, page_stride: tla.Int64,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="gather_fp4_run_or_pairs")
def _gather_fp4_run_or_pairs(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    pool: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    table_gm: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    table: tla.Pointer[tla.Int32, tla.AddressSpace.ub], rows: tla.Int32, page_size: tla.Int32,
    page_shift: tla.Int32, page_mask: tla.Int32, tile_rows: tla.Int32, dst_pitch: tla.Int32,
    gm_table: tla.Int32, physical_mode: tla.Int32,
    scratch: tla.Pointer[tla.Int32, tla.AddressSpace.ub], use_precomp: tla.Int32,
    page_stride: tla.Int64,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="gather_ori_run_or_pairs")
def _gather_ori_run_or_pairs(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    pool: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    table_gm: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    table: tla.Pointer[tla.Int32, tla.AddressSpace.ub], rows: tla.Int32, page_size: tla.Int32,
    page_shift: tla.Int32, page_mask: tla.Int32, tile_rows: tla.Int32, dst_pitch: tla.Int32,
    gm_table: tla.Int32, physical_mode: tla.Int32,
    scratch: tla.Pointer[tla.Int32, tla.AddressSpace.ub], use_precomp: tla.Int32,
    page_stride: tla.Int64,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="convert_fp4_scales_batch")
def _convert_fp4_scales_batch(
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], rows: tla.Int32, in_pitch: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_fp4_k_prefix")
def _pack_fp4_k_prefix(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], rows: tla.Int32, in_pitch: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_fp4_k_suffix")
def _pack_fp4_k_suffix(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], rows: tla.Int32, in_pitch: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_fp4_k_prefix_f16")
def _pack_fp4_k_prefix_f16(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], rows: tla.Int32, in_pitch: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_fp4_k_suffix_f16")
def _pack_fp4_k_suffix_f16(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], rows: tla.Int32, in_pitch: tla.Int32,
) -> None: ...


_DECODE_CHUNK_ROWS = 16
_DECODE_CHUNK_PITCH = _DECODE_CHUNK_ROWS + 1
_DECODE_RAW_ROWS = (2 * _DECODE_CHUNK_ROWS * REC_BYTES + 2 * HEAD_DIM - 1) // (2 * HEAD_DIM)


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="decode_ori_to_nz")
def _decode_ori_to_nz(
    output: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scales: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], rows: tla.Int32, pitch: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="decode_fp4_to_nz")
def _decode_fp4_to_nz(
    output: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], rows: tla.Int32, pitch: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="decode_ori_to_nz_f16")
def _decode_ori_to_nz_f16(
    output: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scales: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], rows: tla.Int32, pitch: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="decode_fp4_to_nz_f16")
def _decode_fp4_to_nz_f16(
    output: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], rows: tla.Int32, pitch: tla.Int32,
) -> None: ...


@tla.jit
def _insert_decode_chunk(
    l1, input_ptr, packed_ptr, scales_ptr, pow2_idx, kv, indices, table, page_size, start, valid,
    offset, row, store_rows, sparse, record_lock, packed_lock, slot_free, first_chunk,
    dst_pitch: tla.Constexpr[int] = KV_BLOCK, use_run_dma: tla.Constexpr[bool] = False,
    chunk_rows: tla.Constexpr[int] = _DECODE_CHUNK_ROWS,
    record_bytes: tla.Constexpr[int] = REC_BYTES, fp4: tla.Constexpr[bool] = False, phy_bt=None,
    bt_in_gm: tla.Constexpr[bool] = False, topk_value_mode: tla.Constexpr[int] = 1,
    dtype=tla.BFloat16, page_stride: tla.Constexpr[int] = 0,
):
    count = valid - row
    count = count if count < store_rows else store_rows
    count = count if count > 0 else 0
    record = tla.recast_ptr(input_ptr, dtype=tla.UInt8)
    source = tla.recast_ptr(kv.ptr, dtype=tla.UInt8)
    packed = tla.recast_ptr(packed_ptr, dtype=tla.UInt16)
    record_lock.lock(pipe=tla.pipes.MTE2)
    if tla.const_expr(fp4):
        # 288B FP4 记录按稀疏索引 gather 到 UB，块表已在 ub 内。
        _gather_fp4_run_or_pairs(record, source, indices + offset, table, phy_bt,
                                 count, page_size, 0, page_size - 1, count, FP4_RAW_PITCH,
                                 bt_in_gm, int(topk_value_mode == 2), pow2_idx, 0,
                                 tla.Int64(page_stride))
    else:
        _single_query_load_ori_records(record, source, table, start + row, count, page_size, tla.Int64(page_stride))
    record_lock.unlock(pipe=tla.pipes.MTE2)
    record_lock.lock(pipe=tla.pipes.VECTOR)
    packed_lock.lock(pipe=tla.pipes.VECTOR)
    if dtype == tla.Float16:
        if tla.const_expr(fp4):
            _convert_fp4_scales_batch(record, count, FP4_RAW_PITCH)
            _decode_fp4_to_nz_f16(packed, record, count, chunk_rows + 1)
        else:
            _convert_ori_scales_batch(record, scales_ptr, count)
            _decode_ori_to_nz_f16(packed, record, scales_ptr, count, chunk_rows + 1)
    else:
        if tla.const_expr(fp4):
            _convert_fp4_scales_batch(record, count, FP4_RAW_PITCH)
            _decode_fp4_to_nz(packed, record, count, chunk_rows + 1)
        else:
            _convert_ori_scales_batch(record, scales_ptr, count)
            _decode_ori_to_nz(packed, record, scales_ptr, count, chunk_rows + 1)
    record_lock.unlock(pipe=tla.pipes.VECTOR)
    packed_lock.unlock(pipe=tla.pipes.VECTOR)
    packed_lock.lock(pipe=tla.pipes.MTE3)
    if first_chunk:
        _wait_both_aiv(slot_free, tla.pipes.MTE3)
    _single_query_insert_nz(
        tla.recast_ptr(l1 + row * 16, dtype=tla.UInt16), packed, store_rows, dst_pitch,
        chunk_rows + 1, HEAD_DIM,
    )
    packed_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def gather_decode_kv_to_l1(
    sync, bufs, kv, idx, idx0, bt, seq, bt_width, page_size, start, valid, slot, sparse,
    use_run_dma: tla.Constexpr[bool] = False, chunk_rows: tla.Constexpr[int] = _DECODE_CHUNK_ROWS,
    record_bytes: tla.Constexpr[int] = REC_BYTES, fp4: tla.Constexpr[bool] = False,
    prefix_ready=None, topk_value_mode: tla.Constexpr[int] = 1, dtype=tla.BFloat16,
    page_stride: tla.Constexpr[int] = 0,
):
    with tla.vector():
        half = (valid + 15) // 16 * 8
        first = tla.arch.sub_block_idx() * half
        l1 = _k_slot_ptr(bufs, slot)
        table = bt.ptr + seq * bt_width
        if sparse:
            local_valid = valid - first
            local_valid = local_valid if local_valid < half else half
            if local_valid > 0:
                copy_rows = (local_valid + 7) // 8 * 8
                layout = _vector_layout(copy_rows, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_idx, layout),
                    tla.make_tensor(idx.ptr + idx0 + first, layout),
                )
                if tla.const_expr(fp4) and not bufs.bt_in_gm:
                    bt_view = _vector_layout(bt_width, 1)
                    tla.copy(
                        tla.make_tensor(bufs.ub_phy_bt, bt_view),
                        tla.make_tensor(bt.ptr + seq * bt_width, bt_view),
                    )
                _signal_pipe(sync.idx_m2s0)
        for chunk in tla.range((half + chunk_rows - 1) // chunk_rows):
            offset = chunk * chunk_rows
            store_rows = half - offset
            store_rows = store_rows if store_rows < chunk_rows else chunk_rows
            if chunk % 2 == 0:
                _insert_decode_chunk(
                    l1, bufs.ub_kv0, bufs.ub_kv1, bufs.ub_ori_scale,
                    tla.recast_ptr(bufs.ub_ori_scale, dtype=tla.Int32), kv, bufs.ub_phy_idx,
                    table, page_size, start, valid, offset, first + offset, store_rows, sparse,
                    sync.m_dq_rec0, sync.m_dq_out0, sync.kv_l1_free, chunk == 0,
                    use_run_dma=use_run_dma, chunk_rows=chunk_rows, record_bytes=record_bytes,
                    fp4=fp4, phy_bt=bufs.ub_phy_bt, bt_in_gm=bufs.bt_in_gm,
                    topk_value_mode=topk_value_mode, dtype=dtype, page_stride=page_stride,
                )
            elif chunk_rows == 32:
                _insert_decode_chunk(
                    l1, bufs.ub_o16, bufs.ub_kv1, bufs.ub_ori_scale,
                    tla.recast_ptr(bufs.ub_ori_scale, dtype=tla.Int32), kv, bufs.ub_phy_idx,
                    table, page_size, start, valid, offset, first + offset, store_rows, sparse,
                    sync.m_o16, sync.m_dq_out0, sync.kv_l1_free, False, use_run_dma=use_run_dma,
                    chunk_rows=chunk_rows, record_bytes=record_bytes, fp4=fp4,
                    phy_bt=bufs.ub_phy_bt, bt_in_gm=bufs.bt_in_gm,
                    topk_value_mode=topk_value_mode, dtype=dtype, page_stride=page_stride,
                )
            else:
                _insert_decode_chunk(
                    l1, bufs.ub_kv0 + _DECODE_CHUNK_ROWS * (record_bytes // 2), bufs.ub_o16,
                    bufs.ub_ori_scale, tla.recast_ptr(bufs.ub_ori_scale, dtype=tla.Int32), kv,
                    bufs.ub_phy_idx, table, page_size, start, valid, offset, first + offset,
                    store_rows, sparse, sync.m_dq_rec1, sync.m_o16, sync.kv_l1_free, False,
                    use_run_dma=use_run_dma, chunk_rows=chunk_rows, record_bytes=record_bytes,
                    fp4=fp4, phy_bt=bufs.ub_phy_bt, bt_in_gm=bufs.bt_in_gm,
                    topk_value_mode=topk_value_mode, dtype=dtype, page_stride=page_stride,
                )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)
        # chunk64 的 QK 循环在 c==4 处会再等一次 kv_stage_ready；replay 路径
        # 同时给出 prefix 事件，避免同一条 kv_stage_ready 被消费两次。
        if prefix_ready is not None:
            _set_both_aiv(prefix_ready, tla.pipes.MTE3)

















NPU_ARCH = "--npu-arch 3510"
UB_RELEASE_FLAGS = " --cce-disable-asc-reserved-ubuf --cce-disable-vf-stack-reserved-ubuf"
KV_STAGE_BYTES_EL = 3 * 128 * 512
_LAYOUT_CONST = {"BSND": 0, "TND": 1, "PA_BBND": 2}
_OUT_POOL = {}
_LSE_POOL = {}
_ZERO_LEN = {}
_OUT_POOL_SLOTS = 4
_POOL_KEYS = 32
_EXECUTOR_CACHE = {}
_EXECUTOR_CACHE_LIMIT = 16
_BINDING_CACHE = {}
_BINDING_CACHE_LIMIT = 512
_DUMMY_CACHE = {}
_DEV_PROP = {}


def _stream_id(device):
    if device.type == "npu":
        return torch_npu.npu.current_stream(device).npu_stream
    return None


def _pool_acquire(pool, key, slots, make):
    """Return the next buffer of a small round-robin pool, bounding pool keys."""
    state = pool.get(key)
    if state is None:
        if len(pool) >= _POOL_KEYS:
            pool.clear()
        state = {"bufs": [], "i": 0}
        pool[key] = state
    while len(state["bufs"]) < slots:
        state["bufs"].append(make())
    buf = state["bufs"][state["i"] % slots]
    state["i"] += 1
    return buf


def _pooled_output(q):
    key = (str(q.device), _stream_id(q.device), tuple(q.shape), q.dtype)
    return _pool_acquire(_OUT_POOL, key, _OUT_POOL_SLOTS, lambda: torch.empty_like(q))


def _pooled_lse(device, shape):
    key = (str(device), _stream_id(device), tuple(shape))
    return _pool_acquire(
        _LSE_POOL, key, _OUT_POOL_SLOTS,
        lambda: torch.empty(tuple(shape), dtype=torch.float32, device=device),
    )


def _zero_len(device):
    key = str(device)
    cached = _ZERO_LEN.get(key)
    if cached is None:
        cached = torch.empty((0,), dtype=torch.float32, device=device)
        _ZERO_LEN[key] = cached
    return cached


def _cube_cores(device):
    key = str(device)
    cores = _DEV_PROP.get(key)
    if cores is None:
        cores = int(torch_npu.npu.get_device_properties(device).cube_core_num)
        if cores < 1:
            raise RuntimeError("NPU device reports no available Cube cores")
        _DEV_PROP[key] = cores
    return cores


def _tla_tensor(value, layout_tag=None, element_type=None):
    key = (
        value.device, value.data_ptr(), tuple(value.shape), value.dtype,
        layout_tag or tla.arch.RowMajor, element_type,
    )
    hit = _BINDING_CACHE.get(key)
    if hit is not None:
        return hit[1]
    contiguous = value.contiguous()
    bound = from_dlpack(
        contiguous, layout_tag=layout_tag or tla.arch.RowMajor, element_type=element_type,
    )
    bound._torch_storage = contiguous
    if len(_BINDING_CACHE) >= _BINDING_CACHE_LIMIT:
        _BINDING_CACHE.clear()
    _BINDING_CACHE[key] = (value, bound)
    return bound


def _dummy(device, dtype):
    key = (str(device), str(dtype))
    cached = _DUMMY_CACHE.get(key)
    if cached is None:
        cached = torch.zeros(1, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = cached
    return cached


def _align128(n):
    return (int(n) + 127) // 128 * 128


def _check_tensor(name, value, dtype, ndim=None):
    if value is None:
        raise ValueError(f"{name} is required")
    if value.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D")


_CU_CACHE = {}
_BT_CACHE = {}
_LAUNCH_PLAN = {}
_PLAN_LIMIT = 64
_SCRATCH = {}


def _scratch(device, n, dtype, zero=True):
    key = (str(device), _stream_id(device), int(n), str(dtype), bool(zero))
    buf = _SCRATCH.get(key)
    if buf is None:
        if len(_SCRATCH) >= 32:
            _SCRATCH.clear()
        buf = (torch.zeros if zero else torch.empty)(int(n), dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf


def _metadata_cache_key(value):
    version = value._version if isinstance(value, torch.Tensor) and (not value.is_inference()) else None
    return (id(value), version)


def _cu_version_snapshot(plan):
    """记录 launch plan 里 seqused_* 缓冲的版本，用于 eager 复用陈旧检测。"""
    replay = plan[4] if len(plan) > 4 else None
    if not replay:
        return None
    return tuple(_metadata_cache_key(_used)[1] for _, _used in replay)


def _build_cu(cu, seqused, batch, per_batch, device):
    """构造派生的 cu_*：返回 (稳定设备缓冲, host 侧前缀和列表)。

    无论 eager 还是 graph capture，由 seqused_* 派生的 cu_* 都是"活"缓冲：
    每次 launch 前由 _record_cu_replay 原地重算。graph/eager 不再分叉，
    缓存命中也只是复用同一个稳定缓冲，不会把长度固化成常量。
    """
    key = (
        _metadata_cache_key(cu), _metadata_cache_key(seqused), batch, per_batch, str(device),
    )
    hit = _CU_CACHE.get(key)
    if hit is not None and hit[0] is cu and (hit[1] is seqused):
        return hit[2]
    result = _build_cu_impl(cu, seqused, batch, per_batch, device)
    if len(_CU_CACHE) >= 64:
        _CU_CACHE.clear()
    _CU_CACHE[key] = (cu, seqused, result)
    return result


def _record_cu_replay(cu_replay):
    """launch plan 的固有步骤：原地重算由 seqused_* 派生的 cu_* 缓冲。

    eager 与 graph capture 都执行，语义一致；capture 期这些 batch 级小算子
    会被录进 ACLGraph，因此 replay 时自动从原地递增后的 NPU seqused_* 重新
    cumsum，写入 executor 已按指针绑定的 cu_* 缓冲，无需重新编译/绑定。

    优化只削掉冗余算子，不改变上述不变量：
      * cu_* 由 _build_cu_impl 以 cat(zeros(1), cumsum(seqused)) 构造，[0]
        恒为 0；本函数是唯一写者且只写 [1:]，故每次 fill_(0) 是冗余算子。
      * torch.cumsum(..., out=cu[1:]) 直接写入 executor 绑定的同一块内存，
        省掉 cumsum 临时张量与 InplaceCopy 算子。
      * batch==1 时 cumsum 退化为恒等，用单个 copy_ 完成。
    每个派生 cu 由 3~4 个 kernel 降为 1（batch=1）/ 2（batch>1）个，图内
    始终保留一个从原地更新的 seqused 读取的设备算子，replay 语义不变。
    """
    for _dst, _used in cu_replay:
        _u = _used if _used.dtype == torch.int32 else _used.to(torch.int32)
        if _u.numel() == 1:
            # cumsum 长度为 1 即恒等；cu[0] 恒 0 由构造侧保证，无需 fill。
            _dst[1:].copy_(_u)
        else:
            torch.cumsum(_u, 0, out=_dst[1:])


def _host_to_device(t, device):
    """CPU -> NPU；图捕获期 CPU 张量无法被重放读取，直接给出明确错误。"""
    if t.device.type == "npu":
        return t
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError(
            "graph capture 要求 cu_seqlens_*/seqused_* 位于 NPU：否则重放时无法读到"
            "原地递增后的长度。请改用 NPU 张量并在 replay 前原地更新")
    return t.to(device)


def _build_cu_impl(cu, seqused, batch, per_batch, device, acc=None):
    i32 = torch.int32
    if cu is not None:
        _check_tensor("cu_seqlens", cu, i32, 1)
        t = _host_to_device(cu.to(i32), device).contiguous()
        return (t, acc if acc is not None else [int(v) for v in t.reshape(-1).tolist()])
    if seqused is not None:
        _check_tensor("seqused", seqused, i32, 1)
        if acc is None:
            vals = [int(v) for v in seqused.reshape(-1).tolist()]
            acc = [0]
            for v in vals:
                acc.append(acc[-1] + v)
        # eager 与 capture 统一：cu_* 一律由设备侧 cumsum 生成稳定缓冲，随后由
        # _record_cu_replay 在每次 launch 前原地重写。旧实现让 eager 走
        # torch.tensor(acc) 常量，graph 走 cat/cumsum，导致 plan 复用时 eager
        # 静默读到旧长度；且省掉的只是 3 个 batch 级小算子，却要付出 .tolist()
        # 的 D2H 同步和正确性风险，属于负收益优化。
        dev_used = _host_to_device(seqused.reshape(-1), device).to(i32)
        # t[0] 恒为 0 是本缓冲的不变量：_record_cu_replay 是唯一写者且只写
        # t[1:]，因此 launch 前无需再 fill_(0)。t 保持 contiguous 1D，使
        # cumsum(..., out=t[1:]) 能直接写入 executor 绑定的同一块内存。
        t = torch.cat((torch.zeros(1, dtype=i32, device=device),
                       torch.cumsum(dev_used, 0))).contiguous()
        return (t.to(i32), acc)
    if per_batch is not None:
        n, step = (int(per_batch[0]), int(per_batch[1]))
        acc = [i * step for i in range(n + 1)] if acc is None else acc
        return (torch.tensor(acc, dtype=i32, device=device), acc)
    if batch is None:
        raise ValueError("cannot derive cu_seqlens: pass cu_seqlens_* or seqused_*")
    acc = [0] * (int(batch) + 1) if acc is None else acc
    return (torch.tensor(acc, dtype=i32, device=device), acc)


def _is_paged_kv_contiguous(kv, layout_kv):
    if kv is None:
        return True
    if layout_kv != "PA_BBND":
        return kv.is_contiguous()
    if kv.ndim != 4:
        return False
    s = kv.shape
    st = kv.stride()
    return (
        (s[3] <= 1 or st[3] == 1)
        and (s[2] <= 1 or st[2] == s[3])
        and (s[1] <= 1 or st[1] == s[2] * s[3])
        and (s[0] <= 1 or st[0] >= s[1] * s[2] * s[3])
    )


def _block_table(bt, kv, device):
    key = (
        _metadata_cache_key(bt), id(kv), None if kv is None else tuple(kv.shape),
        None if kv is None else tuple(kv.stride()), str(device),
    )
    hit = _BT_CACHE.get(key)
    if hit is not None and hit[0] is bt and (hit[1] is kv):
        return hit[2]
    result = _block_table_impl(bt, kv, device)
    if len(_BT_CACHE) >= 64:
        _BT_CACHE.clear()
    _BT_CACHE[key] = (bt, kv, result)
    return result


def _block_table_impl(bt, kv, device):
    i32 = torch.int32
    if bt is None:
        return (torch.zeros(1, dtype=i32, device=device), 0, 0, 0, 1)
    _check_tensor("block_table", bt, i32, 2)
    b = bt.to(i32).contiguous()
    block_size = int(kv.shape[1])
    pa_stride = int(kv.stride(0))
    max_blocks = int(b.shape[1])
    pages = 1 + (KV_BLOCK - 1 + max(block_size, 1) - 1) // max(block_size, 1)
    return (b.reshape(-1), block_size, pa_stride, max_blocks, pages)


def _vectorize_flag(route, layout_kv, ori_kv, cmp_kv, ori_bt, cmp_bt, ori_w, cmp_w):
    if route != "csa":
        return 0
    if layout_kv == "PA_BBND":
        ori_bs = int(ori_kv.shape[1])
        ori_ok = int(ori_bs & ori_bs - 1 == 0)
        cmp_bs = int(cmp_kv.shape[1])
        cmp_ok = int(cmp_bs & cmp_bs - 1 == 0)
        blocksize_flag = int(ori_ok and cmp_ok)
        max_blocks = 0
        if ori_bt is not None:
            max_blocks = max(max_blocks, int(ori_bt.shape[1]))
        if cmp_bt is not None:
            max_blocks = max(max_blocks, int(cmp_bt.shape[1]))
        pa = max_blocks * 4
    else:
        blocksize_flag = 1
        pa = 0
    vec_ub = max(pa + _align128(cmp_w) * 12, pa + _align128(ori_w) * 12)
    if blocksize_flag == 0 or vec_ub > 184 * 1024:
        return 0
    return 1


def _fa_s2_max_num(
    route, cu_q, cu_kv, cu_cmp, ori_topk, cmp_topk, ori_w, cmp_w, ori_mask_mode, win_l, win_r,
    cmp_mask_mode, cmp_ratio, resid, block_num, g_split,
):
    nseq = len(cu_q) - 1
    kv_block = KV_BLOCK

    def _ceil_div(a, b):
        return (a + b - 1) // b if a > 0 else 0

    tiles = []
    for tok in range(len(cu_q) - 1):
        seq = 0
        rowq = tok
        for bb in range(1, nseq):
            if tok >= cu_q[bb]:
                seq = bb
                rowq = tok - cu_q[bb]
        q_len = cu_q[seq + 1] - cu_q[seq]
        kv_len = cu_kv[seq + 1] - cu_kv[seq]
        causal = kv_len - q_len
        next_tok = kv_len
        pre_tok = q_len
        if ori_mask_mode == 3:
            next_tok = causal
        elif ori_mask_mode == 4:
            pre_tok = q_len if win_l == -1 else win_l - causal
            next_tok = kv_len if win_r == -1 else causal + win_r
            if pre_tok > q_len:
                pre_tok = q_len
        end = max(0, min(rowq + next_tok + 1, kv_len))
        start = max(0, min(rowq - pre_tok, kv_len))
        range_len = max(0, end - start)
        n = 0
        cmp_lines = 0
        if route == "csa":
            cmp_len = cu_cmp[seq + 1] - cu_cmp[seq]
            next_cmp = cmp_len * cmp_ratio
            if cmp_mask_mode != 0:
                next_cmp = cmp_len * cmp_ratio + resid[seq] - q_len
            cmp_lines = min(max(0, (rowq + 1 + next_cmp) // cmp_ratio), cmp_len)
            if cmp_topk is not None:
                cmp_lines = min(cmp_lines, max(0, min(cmp_topk[tok], cmp_w)))
        if route == "csa":
            n += _ceil_div(range_len, kv_block)
            n += _ceil_div(cmp_lines, kv_block)
        else:
            n += _ceil_div(min(range_len, kv_len), kv_block)
        tiles.append(n)
    per_core = [0] * max(block_num, 1)
    for t in range(len(tiles) * g_split):
        per_core[t % max(block_num, 1)] += tiles[t // g_split]
    return max(per_core) if per_core else 0


def _describe_kv(name, kv, table, cu, used, layout):
    dimensions = 3 if layout == "TND" else 4
    if kv.ndim != dimensions:
        raise ValueError(f"{layout} {name} requires a {dimensions}-D tensor")
    if layout == "PA_BBND":
        if used is None:
            raise ValueError(f"paged {name} requires seqused")
        _check_tensor(f"{name} block table", table, torch.int32, 2)
        return 0
    if layout == "TND":
        if cu is None and used is None:
            raise ValueError(f"TND {name} requires cu_seqlens or seqused")
        return 0
    return int(kv.shape[1])


def _packed_index(used, stride, batch, device):
    if used is None:
        return None
    lengths = [int(length) for length in used.reshape(-1).tolist()]
    if len(lengths) != batch or all(length == stride for length in lengths):
        return None
    parts = [
        torch.arange(seq * stride, seq * stride + length, device=device)
        for seq, length in enumerate(lengths)
        if length > 0
    ]
    return torch.cat(parts).to(torch.long) if parts else None


def _select_rows(tensor, indices):
    return tensor if indices is None else tensor.index_select(0, indices)


def _flatten_sparse(indices, lengths, total_rows, width, selection):
    ids = _select_rows(indices.reshape(total_rows, width), selection)
    sizes = _select_rows(lengths.reshape(-1), selection)
    return ids.reshape(-1).to(torch.int32).contiguous(), sizes.to(torch.int32).contiguous()




def _bind_record_destination(value, width, indices, paged=False):
    if paged and indices is None and _is_paged_kv_contiguous(value, "PA_BBND") and not value.is_contiguous():
        return value.select(0, 0).reshape(-1, width)
    matrix = value.reshape(-1, width)
    return _select_rows(matrix, indices).contiguous()


def resolve_ori_window(ori_mask_mode, ori_win_left, ori_win_right):
    """对齐 FlashMLA：仅 mode=4 使用窗口边界，其余模式一律忽略。

    mode=0 全量可见、mode=3 causal，都不消费 ori_win_left/right。调用方常
    无条件透传 metadata 的窗口值；若不在这里归一化，无关的窗口值会污染
    plan 缓存键并可能触发 host 窄页误裁剪。返回 (mode, win_left, win_right)。
    """
    om = int(ori_mask_mode)
    if om not in (0, 3, 4):
        raise ValueError("ori_mask_mode must be 0, 3 or 4")
    if om != 4:
        return om, -1, -1
    wl, wr = int(ori_win_left), int(ori_win_right)
    if wl < 0 or wr < 0:
        raise ValueError("ori_mask_mode=4 requires non-negative window bounds")
    return om, wl, wr


def attention_run(
    q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, ori_block_table, cmp_block_table,
    cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
    cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, softmax_scale, cmp_ratio,
    ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, layout_q, layout_kv,
    return_softmax_lse, *, compile_only=False, return_plan=False, fused_dequant=0,
    rolling_records=False, topk_value_mode=1,
):
    stream = None if compile_only else _stream_id(q.device)
    sig = (
        stream, id(q), id(ori_kv), id(cmp_kv), id(ori_sparse_indices), id(cmp_sparse_indices),
        _metadata_cache_key(ori_block_table), _metadata_cache_key(cmp_block_table),
        _metadata_cache_key(cu_seqlens_q), _metadata_cache_key(cu_seqlens_ori_kv),
        _metadata_cache_key(cu_seqlens_cmp_kv), _metadata_cache_key(seqused_q),
        _metadata_cache_key(seqused_ori_kv), _metadata_cache_key(seqused_cmp_kv),
        id(cmp_residual_kv), id(ori_topk_length), id(cmp_topk_length), id(sinks),
        None if softmax_scale is None else float(softmax_scale), int(cmp_ratio), int(ori_mask_mode),
        int(cmp_mask_mode), int(ori_win_left), int(ori_win_right), str(layout_q), str(layout_kv),
        bool(return_softmax_lse), bool(compile_only), int(fused_dequant), bool(rolling_records),
        int(topk_value_mode),
    )
    plan = _LAUNCH_PLAN.get(sig)
    if plan is not None:
        # cu_* 重算已是 _launch（plan[0]）的固有步骤，eager / capture / replay
        # 语义一致；不再按 is_current_stream_capturing() 选择性执行，也不静默
        # 复用旧长度。sig 含 seqused_* 的 _version，常规原地更新会生成新 sig。
        plan[0]()
        plan[1]()
        return (plan[2], plan[3], plan) if return_plan else (plan[2], plan[3])
    dtype = q.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("q must be float16 or bfloat16")
    if not q.is_contiguous():
        raise ValueError("q must be contiguous")
    if int(q.shape[-1]) != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}")
    heads = int(q.shape[-2])
    if heads < 1:
        raise ValueError("q must have at least one head")
    if layout_q not in ("TND", "BSND"):
        raise ValueError("layout_q must be TND or BSND")
    if layout_kv not in ("TND", "BSND", "PA_BBND"):
        raise ValueError("layout_kv must be TND, BSND or PA_BBND")
    if layout_kv != "PA_BBND" and layout_q != layout_kv:
        raise ValueError("non-paged Q and KV layouts must match")
    ori_records = int(fused_dequant) & 2 == 2
    cmp_records = int(fused_dequant) & 1 == 1
    ori_gm_bytes = int(ori_kv.shape[-1]) if ori_records else GM_ORI_BYTES
    ori_record_bytes = ORI_REC_BYTES
    if ori_records or cmp_records:
        for _name, _kv, _flag in (
            ("ori_kv", ori_kv, ori_records), ("cmp_kv", cmp_kv, cmp_records),
        ):
            if _kv is None or not _flag:
                continue
            if _kv.dtype not in (torch.uint8, torch.int8):
                raise ValueError(f"{_name} records must be uint8/int8")
            if not _is_paged_kv_contiguous(_kv, layout_kv):
                raise ValueError(f"{_name} records must be contiguous")
            _widths = (
                (GM_ORI_BYTES, GM_CMP_BYTES)
                if _name == "cmp_kv"
                else (GM_ORI_BYTES,)
            )
            if int(_kv.shape[-1]) not in _widths:
                raise ValueError(f"{_name} records must have {_widths} bytes per row")
    if not ori_records:
        _check_tensor("ori_kv", ori_kv, dtype)
    if int(ori_kv.shape[-2]) != 1:
        raise ValueError("only a single KV head (num_kv_heads == 1) is supported")
    ori_mask_mode = int(ori_mask_mode)
    cmp_mask_mode = int(cmp_mask_mode)
    cmp_ratio = int(cmp_ratio)
    if cmp_mask_mode not in (0, 3):
        raise ValueError("cmp_mask_mode must be 0 or 3")
    # FlashMLA 对齐：mode=0/3 忽略窗口边界，仅 mode=4 使用；见 resolve_ori_window。
    ori_mask_mode, ori_win_left, ori_win_right = resolve_ori_window(
        ori_mask_mode, ori_win_left, ori_win_right)
    if cmp_ratio not in (1, 2):
        raise ValueError("cmp_ratio must be 1 or 2")
    if cmp_kv is None and cmp_mask_mode != 0:
        raise ValueError("cmp_mask_mode must be 0 without compressed KV")
    if cmp_kv is None and cmp_sparse_indices is not None:
        raise ValueError("compressed sparse indices require compressed KV")
    scale_value = float(softmax_scale)
    want_lse = bool(return_softmax_lse)
    has_cmp = cmp_kv is not None
    has_ori_idx = ori_sparse_indices is not None
    has_cmp_idx = cmp_sparse_indices is not None
    paged = layout_kv == "PA_BBND"
    if layout_q == "TND":
        if q.ndim != 3:
            raise ValueError("TND query layout requires q [T1, N1, 512]")
        if cu_seqlens_q is None and seqused_q is None:
            raise ValueError("TND query layout requires int32 cu_seqlens_q")
        batch = int(cu_seqlens_q.numel()) - 1 if cu_seqlens_q is not None else int(seqused_q.numel())
        total_rows = int(q.shape[0])
        s1_len = 0
    else:
        if q.ndim != 4:
            raise ValueError("BSND query layout requires q [B, S1, N1, 512]")
        batch = int(q.shape[0])
        s1_len = int(q.shape[1])
        total_rows = batch * s1_len
    swa_fused = False
    if ori_records and cmp_kv is None and cmp_sparse_indices is None:
        # SWA 专用 fused kernel 复用已验证的 CSA record 流水线；压缩侧全零且不参与计算。
        (
            cmp_kv, cmp_block_table, cmp_sparse_indices, cmp_topk_length, seqused_cmp_kv,
        ) = _swa_cmp_zeros(total_rows, batch, q.device)
        cmp_mask_mode = 0
        swa_fused = True
        has_cmp = True
        has_cmp_idx = True
    kv_bs = _describe_kv(
        "ori_kv", ori_kv, ori_block_table, cu_seqlens_ori_kv, seqused_ori_kv, layout_kv,
    )
    if paged and ori_block_table.shape[0] != batch:
        raise ValueError("ori_block_table batch mismatch")
    cmp_bs = 0
    if has_cmp:
        if not cmp_records:
            _check_tensor("cmp_kv", cmp_kv, dtype)
        cmp_bs = _describe_kv(
            "cmp_kv", cmp_kv, cmp_block_table, cu_seqlens_cmp_kv, seqused_cmp_kv, layout_kv,
        )
    for name, value in (
        ("ori_sparse_indices", ori_sparse_indices), ("cmp_sparse_indices", cmp_sparse_indices),
        ("ori_topk_length", ori_topk_length), ("cmp_topk_length", cmp_topk_length),
        ("seqused_q", seqused_q), ("seqused_ori_kv", seqused_ori_kv),
        ("seqused_cmp_kv", seqused_cmp_kv), ("cmp_residual_kv", cmp_residual_kv),
    ):
        if value is not None:
            _check_tensor(name, value, torch.int32)
    if sinks is not None:
        if sinks.dtype != torch.float32 or not sinks.is_contiguous():
            raise ValueError("sinks must be contiguous float32")
        if int(sinks.numel()) != heads:
            raise ValueError("sinks must have N1 elements")
    ori_w = int(ori_sparse_indices.shape[-1]) if has_ori_idx else 0
    cmp_w = int(cmp_sparse_indices.shape[-1]) if has_cmp_idx else 0
    if has_ori_idx:
        if int(ori_sparse_indices.numel()) != total_rows * ori_w:
            raise ValueError("ori_sparse_indices shape does not match the query rows")
    if has_cmp_idx:
        if int(cmp_sparse_indices.numel()) != total_rows * cmp_w:
            raise ValueError("cmp_sparse_indices shape does not match the query rows")
    if has_ori_idx or ori_topk_length is not None:
        raise ValueError("ori_sparse_indices/ori_topk_length are not supported (OS/OCS routes removed)")
    if has_cmp and not has_cmp_idx:
        raise ValueError("cmp_kv requires cmp_sparse_indices (HCA route removed)")
    if has_cmp_idx:
        route = "csa"
    else:
        route = "swa"
    if cmp_records and route != "csa":
        raise ValueError("fused compressed dequant only supports the CSA route")
    if ori_records and route not in ("csa", "swa"):
        raise ValueError("fused original dequant only supports the SWA and CSA routes")
    if route == "csa" and cmp_topk_length is None:
        raise ValueError("CSA route requires cmp_topk_length")
    device = q.device
    i32 = torch.int32
    f32 = torch.float32
    zero_len = _zero_len(device)
    if total_rows == 0:
        output = _pooled_output(q)
        lse = (
            _pooled_lse(device, (total_rows, heads))  # FlashMLA [s_q,h_q] 契约
            if want_lse
            else zero_len
        )
        return (output, lse)
    per_q = (batch, s1_len) if layout_q == "BSND" else None
    per_kv = (batch, kv_bs) if layout_kv == "BSND" else None
    cu_q_t, cu_q = _build_cu(cu_seqlens_q, seqused_q, batch, per_q, device)
    cu_kv_t, cu_kv = _build_cu(cu_seqlens_ori_kv, seqused_ori_kv, batch, per_kv, device)
    num_seqs = len(cu_q) - 1

    q_rows_idx = _packed_index(seqused_q, s1_len, batch, device) if layout_q == "BSND" else None
    kv_rows_idx = _packed_index(seqused_ori_kv, kv_bs, batch, device) if layout_kv == "BSND" else None
    cmp_rows_idx = _packed_index(seqused_cmp_kv, cmp_bs, batch, device) if has_cmp and layout_kv == "BSND" else None
    run_rows = int(q_rows_idx.numel()) if q_rows_idx is not None else total_rows
    if has_cmp:
        cmp_per_batch = (batch, cmp_bs) if layout_kv == "BSND" else None
        cu_cmp_t, cu_cmp = _build_cu(cu_seqlens_cmp_kv, seqused_cmp_kv, batch, cmp_per_batch, device)
    else:
        cu_cmp_t, cu_cmp = (None, [0, 0])
    bt_o_t, pa_o_bs, pa_o_stride, pa_o_max, pa_o_pages = _block_table(ori_block_table, ori_kv, device)
    if has_cmp:
        bt_c_t, pa_c_bs, pa_c_stride, pa_c_max, pa_c_pages = _block_table(cmp_block_table, cmp_kv, device)
    else:
        bt_c_t = _dummy(device, i32)
        pa_c_bs = pa_c_stride = pa_c_max = pa_c_pages = 0
    g_split = 2 if heads > 64 else 1
    # Wide-M SWA: every head of one query shares a single KV tile, so a full
    # 128-row Q panel is always valid (one attention task per query token).
    if (
        route == "swa"
        and heads == 128
        and g_split == 2
        and dtype == torch.bfloat16
        and ori_mask_mode == 4
        and int(ori_win_right) == 0
        and 0 <= int(ori_win_left) <= KV_BLOCK - 1
        and int(cu_q[-1]) > 1
        and all(int(cu_kv[i + 1]) > int(cu_kv[i]) for i in range(num_seqs))
    ):
        g_split = 1
    if g_split == 1 and heads % 4 == 0 and (int(cu_q[-1]) == 1) and route == "swa":
        # 单 token decode 把 Q 行拆给多个核，每组 m>=2，避免 4 路时 m=1 的 cube 退化。
        g_split = 4
    block_num = min(_cube_cores(device), WS_BLOCKS)
    _n_task = int(cu_q[-1]) * g_split if cu_q else 0
    # need_init 分支依赖跨核 SyncAll 栅栏（所有已发射核都要到场），因此不能把核数
    # 裁到任务数；只有“每条 query 都有可见 KV 行”时才安全地按任务数收核。
    _need_init_host = (
        any(cu_kv[i + 1] == cu_kv[i] for i in range(num_seqs))
        if ori_mask_mode == 0
        else any(cu_q[i + 1] - cu_q[i] > cu_kv[i + 1] - cu_kv[i] for i in range(num_seqs))
    )
    if 0 < _n_task < block_num and not _need_init_host:
        block_num = _n_task
    direct_kv = (
        route == "csa"
        and fused_dequant == 3
        and (run_rows > 0)
        and (ori_records and cmp_records)
        and (pa_o_bs > 0)
        and (pa_c_bs > 0)
    )
    split_decode = (
        not compile_only
        and not swa_fused
        and direct_kv
        and paged
        and (layout_q == "TND")
        and (cmp_mask_mode == 0)
        and (ori_mask_mode == 4)
        and (ori_win_left == KV_BLOCK - 1)
        and (ori_win_right == 0)
        and (cu_q[0] == 0)
        and (cu_q[-1] == run_rows)
        and (block_num < run_rows <= block_num * 3 // 2)
        and (cmp_w >= 2 * KV_BLOCK)
        and (cmp_w % (2 * KV_BLOCK) == 0)
        and all((0 <= cu_q[i + 1] - cu_q[i] <= cu_kv[i + 1] - cu_kv[i] for i in range(num_seqs)))
    )
    split_records = split_decode and g_split == 1 and (cmp_w <= 1024)
    cmp_fp4_in = (
        has_cmp
        and layout_kv == "PA_BBND"
        and cmp_kv is not None
        and cmp_kv.dtype == torch.uint8
        and int(cmp_kv.shape[-1]) == GM_CMP_BYTES
    )
    full_ori = ori_mask_mode in (0, 3)
    dense_ori = ori_mask_mode == 0
    # mask4 的滑动窗口跨度（含当前 token）；mask0/3 走 full_ori 分块，此处用整块。
    win_span = KV_BLOCK
    if ori_mask_mode == 4 and 0 <= int(ori_win_left) < KV_BLOCK:
        win_span = int(ori_win_left) + 1
    # The reference operator's cmp_mask_mode=3 is numerically identical to the
    # sparse top-k compressed path (mask_mode=0), so keep the compressed side
    # sparse and only expand the original-KV window to full causal.
    dense_cmp = False
    bounded_q_span = cu_q[1]
    if not all(value == i * bounded_q_span for i, value in enumerate(cu_q)):
        bounded_q_span = 0
    batched_records = (
        not swa_fused
        and direct_kv
        and not compile_only
        and g_split == 1
        and (cmp_mask_mode == 0
             or (ori_mask_mode == 3 and cmp_mask_mode == 3)
             or (ori_mask_mode == 4 and cmp_mask_mode == 3))
        and (cmp_fp4_in or _FUSED_MAX_Q_ROWS < run_rows)
        and 1 <= bounded_q_span <= _FUSED_MAX_Q_SPAN
        and run_rows == num_seqs * bounded_q_span
        # 批量 kernel 每 query 只装一个 ORI tile（≤KV_BLOCK 窗口）；更大的窗口
        # 交给通用 kernel 的分块逻辑，避免被截成 128。
        and (ori_mask_mode != 4 or int(ori_win_left) < KV_BLOCK)
        and cmp_w <= 1024
    )
    output = torch.empty_like(q) if split_decode else _pooled_output(q)
    pad_heads_e = 0
    pad_out_e = None
    pad_lse_e = None
    if want_lse:
        # FlashMLA decode/prefill 的 lse 契约是 [s_q, h_q]（fp32）。TND 与 BSND
        # 都归一到 [total_rows, heads]，与 q 的 token 展平顺序一致；旧形态
        # (1,T,H) / (B,1,S,H) 仅多一个长度为 1 的 batch 维，去掉后调用方无需
        # squeeze 即可直接对齐 FlashMLA 返回值。
        lse_shape = (total_rows, heads)
        lse = torch.empty(lse_shape, dtype=f32, device=device) if split_decode else _pooled_lse(device, lse_shape)
        lse_flat = (
            torch.empty(run_rows * heads, dtype=f32, device=device) if q_rows_idx is not None else lse.reshape(-1)
        )
    else:
        lse = zero_len
        lse_flat = torch.empty(run_rows * heads, dtype=f32, device=device)
    q_rows_flat = _select_rows(q.reshape(total_rows, heads * HEAD_DIM), q_rows_idx)
    q2 = q_rows_flat.reshape(-1, HEAD_DIM).contiguous()
    kv_width = ori_gm_bytes if ori_records else HEAD_DIM
    kv2 = _bind_record_destination(ori_kv, kv_width, kv_rows_idx, paged=paged)
    if q_rows_idx is not None:
        out_pack = torch.empty(run_rows, heads * HEAD_DIM, dtype=output.dtype, device=device)
        out2 = out_pack.reshape(-1, HEAD_DIM)
    else:
        out_pack = None
        out2 = output.reshape(total_rows * heads, HEAD_DIM)
    cmp2 = None
    cmp_fp4 = False
    if has_cmp:
        if cmp_records:
            cmp_width = int(cmp_kv.shape[-1])
            swa_only = any(v[2] is cmp_kv for v in _SWA_CMP_ZERO.values())
            cmp_fp4 = (cmp_width == GM_CMP_BYTES) and (not (swa_only and batched_records and ori_mask_mode == 4 and bounded_q_span <= 16))
        else:
            cmp_width = HEAD_DIM
        cmp2 = _bind_record_destination(cmp_kv, cmp_width, cmp_rows_idx, paged=paged)
    sinks_use = sinks if sinks is not None else torch.zeros(heads, dtype=f32, device=device)
    has_sinks = 0 if sinks is None else 1
    resid = (
        cmp_residual_kv.reshape(-1).to(i32).contiguous()
        if cmp_residual_kv is not None and cmp_ratio > 1 and (cmp_mask_mode != 0)
        else _scratch(device, num_seqs, i32, zero=True)
    )
    kv_layout = _LAYOUT_CONST[layout_kv]
    is_vec = _vectorize_flag(
        route, layout_kv, ori_kv, cmp_kv if has_cmp else ori_kv, ori_block_table,
        cmp_block_table if has_cmp else None, ori_w, cmp_w,
    )
    tiling = _scratch(device, 4, i32, zero=True)
    if not (split_records or batched_records):
        tiling.zero_()
    if route == "csa" and g_split == 2:
        # tiling 是固化在 launch plan 里的设备缓冲；ACLGraph replay 时 seq_len
        # 会随 seqused_* 原地递增而增长，必须按 cache 容量上界计算。
        # 原实现把本分支限定在 is_current_stream_capturing()，但 capture 期间
        # runner 直接调用 Prepared.run() -> plan[0]()，不会进入 kernels.run()，
        # 因此该修复不可达；改为在 prepare 阶段无条件固化。
        if True:
            # 图捕获：seq_len 会在重放间增长，tiling 必须按容量上界固化。
            cap_ori = (int(ori_kv.shape[0]) * int(ori_kv.shape[1])
                       if layout_kv == "PA_BBND"
                       else (int(ori_kv.shape[0]) if layout_kv == "TND" else int(ori_kv.shape[1])))
            cap_cmp = 0
            if has_cmp and cmp_kv is not None:
                cap_cmp = (int(cmp_kv.shape[0]) * int(cmp_kv.shape[1])
                           if layout_kv == "PA_BBND"
                           else (int(cmp_kv.shape[0]) if layout_kv == "TND"
                                 else int(cmp_kv.shape[1])))
            q_cap = [0, int(cu_q[-1])]
            cmp_topk_cap = ([int(cmp_sparse_indices.shape[-1])]
                            if cmp_sparse_indices is not None else None)
            resid_cap = 0
            tiling[1] = _fa_s2_max_num(
                route, q_cap, [0, cap_ori + 2 * KV_BLOCK], [0, cap_cmp + 2 * KV_BLOCK],
                None, cmp_topk_cap,
                ori_w, cmp_w, ori_mask_mode, int(ori_win_left), int(ori_win_right),
                cmp_mask_mode, cmp_ratio, [resid_cap], block_num, g_split,
            )
        else:
            ori_topk = (_cached_int_list(ori_topk_length)
                        if ori_topk_length is not None else None)
            cmp_topk = (_cached_int_list(cmp_topk_length)
                        if cmp_topk_length is not None else None)
            resid_list = _cached_int_list(resid)
            tiling[1] = _fa_s2_max_num(
                route, cu_q, cu_kv, cu_cmp, ori_topk, cmp_topk, ori_w, cmp_w, ori_mask_mode,
                int(ori_win_left), int(ori_win_right), cmp_mask_mode, cmp_ratio, resid_list,
                block_num, g_split,
            )
    scale_t = tla.Float32(scale_value)
    ws = _dummy(device, dtype)
    fold_preparation = None
    # Cube operands and the score fixpipe SPLIT_M halves only line up on whole
    # 16-row fractals. For per-task head tiles that are not 16-aligned, run the
    # sparse kernel on a padded head tile and compact the real heads back.
    q_use = q2
    sinks_use2 = sinks_use
    out_use = out2
    lse_use = lse_flat
    heads_e = heads
    if (
        g_split == 2
        and ((heads + 1) // 2) % 16 != 0
        and out_pack is None
        and not rolling_records
        and route == "csa"
    ):
        half_g = (heads + 1) // 2
        m_pad = (half_g + 15) // 16 * 16
        heads_e = m_pad * g_split
        n_tok = int(q2.shape[0]) // heads
        q_pad = torch.zeros((n_tok * heads_e, HEAD_DIM), dtype=q2.dtype, device=device)
        q_pad.view(n_tok, heads_e, HEAD_DIM)[:, :heads] = q2.view(n_tok, heads, HEAD_DIM)
        q_use = q_pad
        s_pad = torch.zeros(heads_e, dtype=f32, device=device)
        s_pad[:heads] = sinks_use
        sinks_use2 = s_pad
        out_use = torch.empty((run_rows * heads_e, HEAD_DIM), dtype=output.dtype, device=device)
        lse_use = torch.empty(run_rows * heads_e, dtype=f32, device=device)
        pad_heads_e = heads_e
        pad_out_e = out_use
        pad_lse_e = lse_use

    if route == "swa":
        swa_records = route == "swa" and ori_records and (not rolling_records)
        t_kv = _tla_tensor(kv2, element_type=tla.UInt8) if swa_records else _tla_tensor(kv2)
        m_rows = heads // g_split - heads // g_split // 2
        rows8 = (m_rows + 7) // 8 * 8
        bc_stride = m_rows * HEAD_DIM + rows8 * 2
        bc_ws = _scratch(device, block_num * 2 * bc_stride, f32)
        tensor_args = (
            _tla_tensor(q2), t_kv, _tla_tensor(bt_o_t), _tla_tensor(sinks_use), _tla_tensor(cu_q_t),
            _tla_tensor(cu_kv_t), _tla_tensor(out2), _tla_tensor(lse_flat), _tla_tensor(tiling),
            _tla_tensor(bc_ws),
        )
        tensor_shapes = [
            tuple(t.shape)
            for t in (
                q2, kv2, bt_o_t, sinks_use, cu_q_t, cu_kv_t, out2, lse_flat, tiling, bc_ws,
            )
        ]
        balance_task_ranges = rolling_records and 0 < _n_task % block_num <= block_num // 4
        const_args = (
            heads,
            HEAD_DIM,
            num_seqs,
            ori_mask_mode,
            int(ori_win_left),
            int(ori_win_right),
            pa_o_bs,
            pa_o_stride,
            pa_o_max,
            pa_o_pages,
            g_split,
            has_sinks,
            1 if want_lse else 0,
            swa_records
            or (
                paged
                and num_seqs == 1
                and (heads == 64)
                and (run_rows >= KV_BLOCK)
                and (ori_mask_mode == 4)
                and (ori_win_left == KV_BLOCK - 1)
                and (ori_win_right == 0)
                and (pa_o_bs >= KV_BLOCK)
                and (pa_o_bs % KV_BLOCK == 0)
                and (cu_kv[-1] >= KV_BLOCK)
            ),
            swa_records,
            balance_task_ranges and (not swa_records),
            False,
        )
        kernel_fn = sparse_flash_mla_swa_kernel
    elif route == "csa":
        idx, topk = _flatten_sparse(cmp_sparse_indices, cmp_topk_length, total_rows, cmp_w, q_rows_idx)
        phy_w = _align128(cmp_w) if is_vec == 1 else 1
        fold_runs = (
            not compile_only
            and (not fused_dequant)
            and paged
            and (layout_q == "TND")
            and (num_seqs == 1)
            and (heads == Q_ROWS)
            and (run_rows >= KV_BLOCK)
            and (dtype == torch.bfloat16)
            and (cmp_mask_mode == 0)
            and (ori_mask_mode == 4)
            and (ori_win_left == KV_BLOCK - 1)
            and (ori_win_right == 0)
            and (pa_o_bs >= KV_BLOCK)
            and (pa_o_bs % KV_BLOCK == 0)
            and (pa_c_bs > 0)
            and (pa_c_bs & pa_c_bs - 1 == 0)
            and (pa_c_max <= 256)
            and (cu_q == [0, run_rows])
            and (cu_kv[0] == cu_cmp[0] == 0)
            and (cu_kv[-1] >= max(KV_BLOCK, run_rows - block_num))
            and (0 < cmp_w <= 1024)
            and (cmp_w % KV_BLOCK == 0)
        )
        mark_span = (cu_cmp[-1] + 63) // 64 * 64
        paired_fold = fold_runs and 128 <= mark_span <= 2048
        overlap_folded_pv = paired_fold
        compact_probabilities = overlap_folded_pv and run_rows > 64 * block_num
        paired_prefix = block_num if paired_fold and cu_kv[-1] < run_rows else 0
        single_probability_bank = paired_fold and run_rows > 64 * block_num
        warm_query_groups = (
            single_probability_bank
            and cmp_w <= 512
            and (cu_kv[-1] - run_rows >= 32)
            and (118 * block_num < run_rows <= 128 * block_num)
        )
        keep_folded_q_suffix = warm_query_groups or (single_probability_bank and run_rows > 120 * block_num)
        prefetch_folded_v = warm_query_groups and run_rows <= 122 * block_num
        # Use the linear pipeline when each core owns exactly 128 query rows.
        aligned_linear_pairs = (
            run_rows == 128 * block_num and cmp_w == 4 * KV_BLOCK and pa_o_bs == KV_BLOCK
        )
        linear_pairs = (
            keep_folded_q_suffix
            and not paired_prefix
            and (aligned_linear_pairs or 136 * block_num < run_rows <= 256 * block_num)
        )
        contiguous_pairs = (
            single_probability_bank
            and (not paired_prefix)
            and (
                112 * block_num < run_rows <= 120 * block_num
                or (warm_query_groups and (not prefetch_folded_v))
                or (keep_folded_q_suffix and (not warm_query_groups) and (run_rows <= 136 * block_num))
                or linear_pairs
            )
        )
        tail_queries = run_rows % (2 * block_num)
        arithmetic_tail_setup = (
            contiguous_pairs
            and cmp_w <= 512
            and (120 * block_num < run_rows <= 132 * block_num)
            and (0 < tail_queries <= 5)
        )
        leading_tail_queries = arithmetic_tail_setup or (
            contiguous_pairs and warm_query_groups and (cu_kv[-1] - run_rows >= 96) and (0 < tail_queries <= 8)
        )
        split_tail_queries = leading_tail_queries or (
            contiguous_pairs and 132 * block_num < run_rows <= 256 * block_num and (16 <= tail_queries <= block_num)
        )
        trailing_tail_queries = (
            linear_pairs
            and cmp_w <= 512
            and (run_rows > 140 * block_num)
            and (cu_kv[-1] - run_rows < KV_BLOCK)
            and (0 < tail_queries <= 8)
        )
        if split_tail_queries or trailing_tail_queries:
            paired_prefix = tail_queries
            linear_pairs = True
        center_pair_tail = (
            contiguous_pairs and (not linear_pairs) and (tail_queries == 2) and (132 * block_num < run_rows)
        )
        if batched_records:
            ws = _dummy(device, f32)
        elif not split_decode:
            stage_slots = KV_SLOTS + int(linear_pairs and run_rows % KV_BLOCK == 0)
            ws = _scratch(device, WS_BLOCKS * stage_slots * KV_STAGE_STRIDE, dtype)
        if fold_runs:
            folded_idx = torch.empty_like(idx)
            folded_topk = torch.empty(run_rows * 8, dtype=i32, device=device) if paired_fold else torch.empty_like(topk)
            cmp_phy = torch.empty_like(idx, dtype=f32)
            chunk_rows = (9 if cmp_w <= 512 else 4) if paired_fold else (8 if cmp_w <= 512 else 4)
            fold_preparation = _FoldInputs(
                _tla_tensor(idx),
                _tla_tensor(topk),
                _FoldConfig(
                    run_rows, cu_kv[-1], cu_cmp[-1], cmp_w, mark_span, chunk_rows, paired_prefix,
                    overlap_folded_pv, center_pair_tail, trailing_tail_queries, paired_fold,
                ),
            )
            idx, topk = (folded_idx, folded_topk)
        elif split_decode:
            splits = run_rows - block_num
            ws = torch.empty(splits * Q_ROWS * HEAD_DIM, dtype=torch.float32, device=device)
            stats_size = splits * 2 * Q_ROWS + (block_num * 16 if split_records else 0)
            cmp_phy = torch.empty(stats_size, dtype=torch.float32, device=device)
        elif batched_records:
            swa_split_kv = 1
            rem_split = 1
            if (
                not compile_only
                and full_ori
                and cmp_w == KV_BLOCK
                and 1 <= run_rows <= _cube_cores(device) // 2
                and all(cu_kv[i + 1] - cu_kv[i] >= 2 * KV_BLOCK for i in range(num_seqs))
                and all(cu_cmp[i + 1] == cu_cmp[i] for i in range(num_seqs))
            ):
                max_cores = min(_cube_cores(device), WS_BLOCKS)
                min_tiles = min((cu_kv[i + 1] - cu_kv[i]) // KV_BLOCK for i in range(num_seqs))
                swa_split_kv = min(max_cores // run_rows, min_tiles, 8)
                if swa_split_kv > 1:
                    block_num = run_rows * swa_split_kv
                    splits_kv = run_rows * (swa_split_kv - 1)
                    ws = torch.empty(splits_kv * Q_ROWS * HEAD_DIM, dtype=torch.float32, device=device)
                    cmp_phy = torch.empty(
                        splits_kv * 2 * Q_ROWS + block_num * 16, dtype=torch.float32, device=device
                    )
                else:
                    cmp_phy = torch.empty(block_num * 16, dtype=torch.float32, device=device)
            else:
                if (
                    False
                    and not compile_only
                    and cmp_fp4
                    and bounded_q_span > 0
                    and run_rows > block_num
                    and (run_rows % block_num) > 0
                    and block_num >= 2 * (run_rows % block_num)
                ):
                    rem_q = run_rows % block_num
                    rem_split = block_num // rem_q
                    splits_kv = rem_q * (rem_split - 1)
                    ws = torch.empty(splits_kv * Q_ROWS * HEAD_DIM, dtype=torch.float32, device=device)
                    cmp_phy = torch.empty(
                        splits_kv * 2 * Q_ROWS + block_num * 16, dtype=torch.float32, device=device
                    )
                else:
                    cmp_phy = torch.empty(block_num * 16, dtype=torch.float32, device=device)
        else:
            cmp_phy = torch.zeros(run_rows * phy_w, dtype=torch.int64, device=device)
        ori_etype = None
        if ori_records:
            ori_etype = tla.Int8 if kv2.dtype == torch.int8 else tla.Float8E4M3FN
        cmp_etype = None
        if cmp_records:
            cmp_etype = tla.Int8 if cmp2.dtype == torch.int8 else tla.Float8E4M3FN
        tensor_args = (
            _tla_tensor(q_use), _tla_tensor(kv2, element_type=ori_etype),
            _tla_tensor(cmp2, element_type=cmp_etype), _tla_tensor(bt_o_t), _tla_tensor(bt_c_t),
            _tla_tensor(idx), _tla_tensor(topk), _tla_tensor(cu_q_t), _tla_tensor(cu_kv_t),
            _tla_tensor(cu_cmp_t), _tla_tensor(resid), _tla_tensor(sinks_use2),
            _tla_tensor(out_use), _tla_tensor(lse_use), _tla_tensor(tiling), _tla_tensor(ws),
            _tla_tensor(cmp_phy),
        )
        tensor_shapes = [
            tuple(t.shape)
            for t in (
                q_use, kv2, cmp2, bt_o_t, bt_c_t, idx, topk, cu_q_t, cu_kv_t, cu_cmp_t, resid,
                sinks_use2, out_use, lse_use, tiling, ws, cmp_phy,
            )
        ]
        q_span = cu_q[1]
        if not all(value == i * q_span for i, value in enumerate(cu_q)):
            q_span = 0
        const_args = (
            heads_e,
            HEAD_DIM,
            num_seqs,
            cmp_w,
            ori_mask_mode,
            int(ori_win_left),
            int(ori_win_right),
            cmp_mask_mode,
            cmp_ratio,
            pa_o_bs,
            pa_o_stride,
            pa_o_max,
            pa_o_pages,
            pa_c_bs,
            pa_c_stride,
            pa_c_max,
            g_split,
            has_sinks,
            1 if want_lse else 0,
            int(topk_value_mode),
            kv_layout,
            is_vec,
            phy_w,
            int(fused_dequant),
            paged
            and heads % (2 * g_split) == 0
            and (ori_mask_mode == 4)
            and any((cu_q[i + 1] - cu_q[i] > cu_kv[i + 1] - cu_kv[i] for i in range(num_seqs))),
            direct_kv,
            fold_runs,
            pa_c_bs.bit_length() - 1 if fold_runs else 0,
            split_decode,
            paired_fold,
            paired_prefix,
            overlap_folded_pv,
            compact_probabilities,
            single_probability_bank,
            contiguous_pairs,
            single_probability_bank,
            prefetch_folded_v,
            run_rows if linear_pairs else 0,
            cu_kv[-1] if linear_pairs else 0,
            cu_cmp[-1] if linear_pairs else 0,
            split_tail_queries,
            center_pair_tail,
            leading_tail_queries,
            arithmetic_tail_setup,
            trailing_tail_queries,
            q_span,
            cmp_fp4_in,
            ori_record_bytes,
        )

        kernel_fn = sparse_flash_mla_csa_kernel
        if split_records or batched_records:
            uniform_ori = False
            uniform_cmp = False
            tensor_args = tensor_args[:10] + tensor_args[11:14] + tensor_args[15:]
            tensor_shapes = tensor_shapes[:10] + tensor_shapes[11:14] + tensor_shapes[15:]
            const_args = (
                num_seqs, cmp_w, pa_o_bs, pa_o_max, pa_c_bs, pa_c_max, has_sinks, want_lse, q_span,
                uniform_ori, uniform_cmp, batched_records, cmp_fp4, full_ori, dense_cmp, dense_ori,
                cmp_ratio, ori_record_bytes, win_span, int(topk_value_mode),
                swa_split_kv if batched_records else 1,
                int(ori_win_right) if ori_mask_mode == 4 and batched_records else 0,
                rem_split if batched_records else 1,
                pa_o_stride,
                pa_c_stride,
            )
            kernel_fn = sparse_flash_mla_csa_batched_kernel
    else:
        raise ValueError("only SWA and CSA routes are supported")
    if swa_fused:
        kernel_fn = sparse_flash_mla_swa_fused_kernel
    key = (
        id(kernel_fn), str(device), str(dtype), kv2.dtype, None if cmp2 is None else cmp2.dtype,
        tuple(tensor_shapes), tuple((int(v) for v in const_args)),
    )
    record_kernel = kernel_fn in (
        sparse_flash_mla_swa_kernel, sparse_flash_mla_swa_fused_kernel,
        sparse_flash_mla_csa_kernel,
    )
    extra = ()
    if record_kernel:
        preparation = None
        if fold_preparation is not None:
            preparation = _KvPreparation(fold_preparation)
        extra = (preparation,)
        key += (
            None if fold_preparation is None else fold_preparation.config,
        )
    executor = _EXECUTOR_CACHE.get(key)
    if executor is None:
        compile_args = tensor_args + (scale_t,) + const_args + extra
        try:
            executor = tla.compile(kernel_fn, *compile_args, options=NPU_ARCH)
        except Exception as exc:
            if "253952" not in str(exc):
                raise
            executor = tla.compile(kernel_fn, *compile_args, options=NPU_ARCH + UB_RELEASE_FLAGS)
        if len(_EXECUTOR_CACHE) >= _EXECUTOR_CACHE_LIMIT:
            _EXECUTOR_CACHE.clear()
        _EXECUTOR_CACHE[key] = executor
    if compile_only:
        return (output, lse)

    # cu_*_t 由 seqused_* 在 prepare 阶段派生；executor 已按指针绑定这些 tensor，
    # replay 时不能替换对象，只能在每次 launch 前用设备算子原地重算。该重算放进
    # _launch 本身，因此 eager 复用与 graph capture/replay 走完全相同的代码路径：
    # capture 期这些设备算子被录进 ACLGraph，eager 期直接执行。
    cu_replay = []
    for _name, _dst, _src, _explicit in (
        ("q", cu_q_t, seqused_q, cu_seqlens_q),
        ("ori_kv", cu_kv_t, seqused_ori_kv, cu_seqlens_ori_kv),
        ("cmp_kv", cu_cmp_t, seqused_cmp_kv, cu_seqlens_cmp_kv),
    ):
        if _explicit is not None or _src is None or _dst is None:
            continue
        if _src.device.type == "npu":
            cu_replay.append((_dst, _src.reshape(-1)))
        elif torch.npu.is_current_stream_capturing():
            # 没有设备侧 seqused 就无法在图内重算，静默复用旧长度不可接受。
            raise RuntimeError(
                f"graph capture 要求 seqused_{_name} 位于 NPU：由它派生的 "
                "cu_seqlens 必须能在 replay 时由设备算子重算")
        else:
            # eager 复用同样不会静默：明确告警调用方该 plan 无法随长度更新。
            warnings.warn(
                f"seqused_{_name} 位于 {_src.device.type}，派生 cu_seqlens 无法在 "
                "eager 复用时随原地更新重算；请把 seqused_* 放在 NPU 上",
                RuntimeWarning, stacklevel=2)

    def _launch():
        if cu_replay:
            _record_cu_replay(cu_replay)
        executor(*tensor_args, scale_t, *extra, block_num=block_num)

    def _post():
        if pad_out_e is not None:
            output.copy_(pad_out_e.view(run_rows, pad_heads_e, HEAD_DIM)[:, :heads])
            if want_lse:
                lse.copy_(pad_lse_e.view(run_rows, pad_heads_e)[:, :heads])
            return
        if out_pack is None:
            return
        # run_rows == total_rows 时 q_rows_idx 是整体置换，index_copy_ 会写满所有行，
        # 预清零是多余的一次整块 GM 写（BSND 常见形态），直接省掉。
        full = run_rows == total_rows
        if not full:
            output.zero_()
        output.reshape(total_rows, heads * HEAD_DIM).index_copy_(0, q_rows_idx, out_pack)
        if want_lse:
            if not full:
                lse.zero_()
            lse.reshape(total_rows, heads).index_copy_(0, q_rows_idx, lse_flat.reshape(run_rows, heads))

    if len(_LAUNCH_PLAN) >= _PLAN_LIMIT:
        _LAUNCH_PLAN.clear()
    plan = (_launch, _post, output, lse, cu_replay)
    _LAUNCH_PLAN[sig] = plan
    _launch()
    _post()
    return (output, lse, plan) if return_plan else (output, lse)


SUPPORTED_QUANT_MODE = 1
METADATA_FA_SIZE = 1024
_BIND_LIMIT = 64
_META_VIEW = {}
_META_ZERO = {}
# 小 head 数（<4）补到 16 时复用的 q 补位缓冲与下标（补位 lane 恒为 0）。
_SMALL_HEAD_SCRATCH = {}
_SMALL_HEAD_INDEX = {}
_PAGE_CACHE = {}
_FUSED_DEQUANT = True
_FUSED_ORI = True
_FUSED_MAX_Q_ROWS = 128
# 批量内联反量化路径支持的 query 行数/每序列行数上限。放大后 prefill 与更长 q
# 也直接走融合 kernel，不再物化 bf16 稠密 KV。q_span 恒 ≤ 总行数，故直接与总行数
# 上限对齐，只保留总行数这一个边界。
_BATCHED_CSA_MAX_Q_ROWS = 16384
_FUSED_MAX_Q_SPAN = _BATCHED_CSA_MAX_Q_ROWS
_FUSED_MAX_WIN = 512
# 纯 SWA 大 T 复用 CSA 批量 kernel 时合成的全零压缩侧缓存（每设备一份）。
_SWA_CMP_ZERO = {}
# Keep temporary bf16 q buffers alive until async NPU launches have consumed them.
def _records_to_paged(records, layout_kv, cu, used, batch, table):
    """把 TND/BSND 的连续 KV 记录转成 fused kernel 需要的分页视图。"""
    if layout_kv == "PA_BBND":
        return records, table, None
    rec_bytes = int(records.shape[-1])
    flat = records.reshape(-1, 1, rec_bytes)
    if layout_kv == "BSND":
        seq_len = int(records.shape[1])
        offsets = [b * seq_len for b in range(batch)]
        lengths = [seq_len] * batch
    else:
        if cu is not None:
            offsets = _cached_int_list(cu)
            lengths = [right - left for left, right in zip(offsets, offsets[1:])]
        else:
            used_list = _cached_int_list(used)
            offsets, acc = [], 0
            for value in used_list:
                offsets.append(acc)
                acc += int(value)
            lengths = [int(v) for v in used_list]
    spans = []
    for offset, length in zip(offsets, lengths):
        pages = (int(length) + KV_BLOCK - 1) // KV_BLOCK
        spans.append((int(offset), int(length), pages))
    total_pages = sum(pages for _, _, pages in spans)
    padded = torch.zeros(
        (total_pages, KV_BLOCK, 1, rec_bytes), dtype=records.dtype, device=records.device
    )
    table_rows = []
    page_cursor = 0
    for offset, length, pages in spans:
        if length:
            padded.view(-1, 1, rec_bytes)[
                page_cursor * KV_BLOCK : page_cursor * KV_BLOCK + length
            ].copy_(flat[offset : offset + length])
        table_rows.append([page_cursor + page for page in range(pages)])
        page_cursor += pages
    block_table = torch.tensor(table_rows, dtype=torch.int32, device=records.device)
    lengths = torch.tensor([length for _, length, _ in spans], dtype=torch.int32, device=records.device)
    return padded, block_table, lengths


def _ori_records_fused_ok(
    ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, layout_kv, ori_mask_mode,
    ori_win_left, ori_win_right, topk_value_mode,
):
    """SWA 自有关联路径：528B 原始记录直接进 L1 内联反量化。"""
    if cmp_kv is not None or cmp_sparse_indices is not None or ori_sparse_indices is not None:
        return False
    if ori_kv is None or layout_kv not in ("TND", "BSND", "PA_BBND"):
        return False
    if ori_kv.dtype not in (torch.uint8, torch.int8) or int(ori_kv.shape[-1]) != GM_ORI_BYTES:
        return False
    om = int(ori_mask_mode)
    if om not in (0, 3, 4) or int(topk_value_mode) not in (1, 2):
        return False
    if om == 4 and (
        int(ori_win_left) < 0 or int(ori_win_right) < 0 or int(ori_win_left) > _FUSED_MAX_WIN
    ):
        return False
    return True


def _fused_dequant_ok(
    q, ori_kv, cmp_kv, layout_kv, ori_sparse_indices, cmp_sparse_indices, ori_mask_mode,
    ori_win_left, topk_value_mode, *, ori_win_right=-1, batched_decode=False,
):
    if not _FUSED_DEQUANT or ori_kv is None:
        return 0
    if ori_kv.dtype not in (torch.uint8, torch.int8) or int(ori_kv.shape[-1]) != GM_ORI_BYTES:
        return 0
    if int(topk_value_mode) not in (1, 2) or int(ori_mask_mode) not in (0, 3, 4):
        return 0
    if cmp_kv is None:
        # SWA 复用 CSA 的 fused record 流水线时合成 0 长度压缩侧，需两路记录解码。
        return 3 if _ori_records_fused_ok(
            ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, layout_kv, ori_mask_mode,
            ori_win_left, ori_win_right, topk_value_mode,
        ) else 0
    if cmp_sparse_indices is None or ori_sparse_indices is not None:
        return 0
    if layout_kv not in ("TND", "BSND", "PA_BBND"):
        return 0
    if cmp_kv.dtype not in (torch.uint8, torch.int8) or int(cmp_kv.shape[-1]) != GM_CMP_BYTES:
        return 0
    if int(ori_mask_mode) == 4 and (
        int(ori_win_left) < 0 or int(ori_win_right) < 0 or int(ori_win_left) > _FUSED_MAX_WIN
    ):
        return 0
    return 3 if _FUSED_ORI else 1


def _batched_csa_ok(
    q, ori_kv, cmp_kv, cmp_idx, layout_q, layout_kv, ori_mask, cmp_mask, win_left, win_right, cu_q,
    q_used, cu_ori, ori_used,
):
    if (
        layout_q not in ("TND", "BSND")
        or layout_kv != "PA_BBND"
        or q.ndim not in (3, 4)
        or tuple(q.shape[-2:]) != (Q_ROWS, HEAD_DIM)
        or q.dtype != torch.bfloat16
        or not (
            (
                cmp_kv is not None
                and int(cmp_kv.shape[-1]) == GM_CMP_BYTES
                and 0 < int(q.numel()) // (Q_ROWS * HEAD_DIM) <= _BATCHED_CSA_MAX_Q_ROWS
            )
            or _FUSED_MAX_Q_ROWS < int(q.numel()) // (Q_ROWS * HEAD_DIM) <= _BATCHED_CSA_MAX_Q_ROWS
        )
        or not (
            ori_mask in (0, 3, 4)
            and (
                (ori_mask, cmp_mask, win_left, win_right) == (4, 0, KV_BLOCK - 1, 0)
                or (ori_mask == 4 and cmp_mask == 0 and win_right >= 0
                    and 0 <= win_left < KV_BLOCK)
                # 真实 CSA：原始侧滑窗 + 压缩侧 causal(3)。稀疏 topk 已决定参与列，
                # 批量记录 kernel 不使用 cmp_mask，故与 mask=0 口径等价。
                or (ori_mask == 4 and cmp_mask == 3 and win_right >= 0
                    and 0 <= win_left < KV_BLOCK)
                or (ori_mask == 3 and cmp_mask in (0, 3))
                or (ori_mask == 0 and cmp_mask == 0)
            )
        )
        or ori_kv is None
        or cmp_kv is None
        or cmp_idx is None
        or ori_used is None
        or cmp_idx.ndim < 1
        or cmp_idx.shape[-1] % KV_BLOCK != 0
        or ori_kv.ndim != 4
        or cmp_kv.ndim != 4
        or not _is_paged_kv_contiguous(ori_kv, "PA_BBND")
        or not _is_paged_kv_contiguous(cmp_kv, "PA_BBND")
    ):
        return False
    if layout_q == "TND":
        if q.ndim != 3 or cu_q is None:
            return False
        batch = int(cu_q.numel()) - 1
        if batch < 1 or int(q.shape[0]) % batch:
            return False
        q_span = int(q.shape[0]) // batch
        rows_total = int(q.shape[0])
    else:
        # BSND：q [B,S,N,D]，run() 会按 seqused_q 把有效行 pack 成连续行。
        if q.ndim != 4 or q_used is None:
            return False
        batch = int(q.shape[0])
        used = _cached_int_list(q_used)
        if batch < 1 or len(used) != batch or len(set(used)) != 1:
            return False
        q_span = used[0]
        if q_span < 1 or q_span > int(q.shape[1]):
            return False
        rows_total = batch * q_span
    if rows_total <= 0 or rows_total > _BATCHED_CSA_MAX_Q_ROWS:
        return False
    if q_span < 1 or q_span > _FUSED_MAX_Q_SPAN:
        return False
    _, query_offsets = _build_cu(cu_q, q_used, batch, None, q.device)
    if not all(offset == q_span * i for i, offset in enumerate(query_offsets)):
        return False
    _, kv_offsets = _build_cu(cu_ori, ori_used, batch, None, q.device)
    return all(right - left >= KV_BLOCK + 3 for left, right in zip(kv_offsets, kv_offsets[1:]))


def _flat_window_pages(src_kv, seqused, act_q, win_left, win_right, cu=None):
    """Pages of a packed TND buffer that a causal window can touch, in row space."""
    rows = int(src_kv.shape[0])
    key = (
        "flat_window", _metadata_cache_key(seqused), _metadata_cache_key(cu), rows, act_q, win_left,
        win_right,
    )
    hit = _PAGE_CACHE.get(key)
    if hit is not None and hit[0] is seqused and hit[1] is cu:
        return hit[2]
    if cu is not None:
        starts = [int(v) for v in cu.reshape(-1).tolist()]
        if len(starts) < 2 or starts[0] != 0 or starts[-1] != rows:
            return None
        acts = [b - a for a, b in zip(starts, starts[1:])]
        if any(a < 0 for a in acts):
            return None
        offsets = starts[:-1]
    else:
        acts = [int(v) for v in seqused.reshape(-1).tolist()]
        if sum(acts) != rows:
            return None
        offsets = []
        base = 0
        for a in acts:
            offsets.append(base)
            base += a
    pages = []
    seen = set()
    for a, base in zip(acts, offsets):
        if a > 0:
            lo = a - act_q - win_left - 1
            if lo < 0:
                lo = 0
            hi = a if win_right == -1 else min(a, a + win_right)
            if hi > lo:
                p0 = (base + lo) // KV_BLOCK
                p1 = (base + hi - 1) // KV_BLOCK
                for page in range(p0, p1 + 1):
                    if page not in seen:
                        seen.add(page)
                        pages.append(page)
    if not pages:
        return None
    if len(_PAGE_CACHE) >= 64:
        _PAGE_CACHE.clear()
    _PAGE_CACHE[key] = (seqused, cu, pages)
    return pages


def _used_pages(
    src_kv, layout_kv, seqused, block_table, ratio=1, residual=None, side="ori", mask_mode=0,
    win_left=-1, win_right=-1, act_q=0, has_sparse=False, flat_pages=False, flat_cu=None,
):
    if layout_kv != "PA_BBND":
        if (
            flat_pages
            and layout_kv == "TND"
            and seqused is not None
            and block_table is None
            and side == "ori"
            and not has_sparse
            and int(mask_mode) == 4
            and int(win_left) >= 0
            and int(act_q) > 0
            and src_kv is not None
            and int(src_kv.shape[0]) > 0
            and int(src_kv.shape[0]) % KV_BLOCK == 0
        ):
            return _flat_window_pages(
                src_kv, seqused, int(act_q), int(win_left), int(win_right), flat_cu,
            )
        return None
    if seqused is None or block_table is None:
        return None
    key = (
        _metadata_cache_key(block_table), _metadata_cache_key(seqused),
        _metadata_cache_key(residual), tuple(block_table.shape), int(ratio), side, int(mask_mode),
        int(win_left), int(win_right), int(act_q), bool(has_sparse),
    )
    hit = _PAGE_CACHE.get(key)
    if hit is not None and hit[0] is block_table and (hit[1] is seqused) and (hit[2] is residual):
        return hit[3]
    bs = int(src_kv.shape[1])
    acts = [int(v) for v in seqused.reshape(-1).tolist()]
    if residual is not None:
        acts = [a + (int(r) + ratio - 1) // ratio for a, r in zip(acts, residual.reshape(-1).tolist())]
    narrow = side == "ori" and (not has_sparse) and (int(mask_mode) == 4) and (int(win_left) >= 0) and (int(act_q) > 0)
    pages = []
    seen = set()
    bt_w = int(block_table.shape[1])
    for b, a in enumerate(acts):
        lo, hi = (0, a)
        if narrow:
            lo = max(0, a - int(act_q) - int(win_left) - 1)
            if int(win_right) != -1:
                hi = min(a, a + int(win_right))
        if hi <= lo:
            continue
        p0 = lo // bs
        p1 = min((hi - 1) // bs, bt_w - 1)
        if p1 < p0:
            continue
        for phys in block_table[b, p0 : p1 + 1].cpu().tolist():
            if phys >= 0 and phys not in seen:
                seen.add(phys)
                pages.append(int(phys))
    if len(_PAGE_CACHE) >= 64:
        _PAGE_CACHE.clear()
    _PAGE_CACHE[key] = (block_table, seqused, residual, pages)
    return pages


_REMAP_CACHE = {}


def _compact_pages(source, pages):
    """窗口只用到少量页时，紧凑输出比整段 KV 更省显存。"""
    if not pages or source is None or source.ndim != 4:
        return False
    total = int(source.shape[0])
    return total > 0 and len(pages) < total


def _remap_block_table(bt, pages, device):
    """把原物理页号映射为紧凑页下标；未使用的页写 -1。"""
    key = (id(bt), tuple(pages), str(device))
    hit = _REMAP_CACHE.get(key)
    if hit is not None and hit[0] is bt:
        return hit[1]
    cpu = bt.detach().to("cpu", torch.int32).reshape(-1)
    span = max(int(cpu.max().item()) if cpu.numel() else -1, max(pages)) + 1
    lut = torch.full((max(span, 1),), -1, dtype=torch.int32)
    lut[torch.tensor(pages, dtype=torch.int64)] = torch.arange(len(pages), dtype=torch.int32)
    inside = (cpu >= 0) & (cpu < lut.numel())
    mapped = torch.full_like(cpu, -1)
    mapped[inside] = lut[cpu[inside].to(torch.int64)]
    mapped = mapped.reshape(bt.shape).to(device)
    if len(_REMAP_CACHE) >= _BIND_LIMIT:
        _REMAP_CACHE.clear()
    _REMAP_CACHE[key] = (bt, mapped)
    return mapped


_TOPK_FULL = {}


def _topk_length(indices, given, dtype=torch.int32):
    if given is not None:
        return given
    if indices is None:
        return None
    shape = tuple(indices.shape[:-1])
    key = (str(indices.device), shape, indices.shape[-1])
    cached = _TOPK_FULL.get(key)
    if cached is None:
        cached = torch.full(shape, indices.shape[-1], dtype=dtype, device=indices.device)
        if len(_TOPK_FULL) >= 32:
            _TOPK_FULL.clear()
        _TOPK_FULL[key] = cached
    return cached


def run(
    q, quant_mode, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None,
    ori_block_table=None, cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
    cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None, metadata=None,
    rope_head_dim=None, softmax_scale=None, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
    ori_win_left=-1, ori_win_right=-1, layout_q="BSND", layout_kv="BSND", topk_value_mode=1,
    return_softmax_lse=False, return_plan=False,
):
    """Run mixed-quantized MLA on the current NPU stream."""
    # 528B 直供（swa kernel 窗口内联反量化）路径已移除：纯 SWA 记录由
    # run_records 稠密物化或 _swa_via_csa_args 的 CSA 批量路径承接。
    rolling_records = False
    if int(quant_mode) != SUPPORTED_QUANT_MODE:
        raise NotImplementedError("mixed_quant_sparse_flash_mla implements quant_mode=1")
    if ori_sparse_indices is not None or ori_topk_length is not None:
        raise ValueError("ori_sparse_indices/ori_topk_length are not supported (OS/OCS routes removed)")
    if cmp_kv is not None and cmp_sparse_indices is None:
        raise ValueError("cmp_kv requires cmp_sparse_indices (HCA route removed)")
    if rope_head_dim is not None and int(rope_head_dim) != ROPE_DIM:
        raise NotImplementedError("only rope_head_dim=64 is implemented")
    topk_value_mode = int(topk_value_mode)
    if topk_value_mode not in (1, 2):
        raise ValueError("topk_value_mode must be 1 or 2")
    if topk_value_mode == 2:
        # 物理行号直读：索引直接寻址 KV 池的物理 slot，稀疏读取不再查块表。
        # 仅支持 TND + PA_BBND 且带稀疏索引；其余组合仍由记录入口拒绝。
        _normalize_topk_mode(
            topk_value_mode, layout_q, layout_kv,
            ori_sparse_indices is not None or cmp_sparse_indices is not None)
    # 全空 KV（原始侧与压缩侧可见长度都为 0，且没有稀疏索引）：按算子语义直接返回
    # O=0、LSE=sink。该形态下 attention kernel 一个 tile 都不会执行，走 need_init 的
    # 跨核栅栏（SyncAll）会在极小核数/空任务时挂死，因此在 host 侧短路。
    _heads_e = int(q.shape[1]) if layout_q == "TND" else int(q.shape[2])
    # 稀疏索引路径不可能触发“全空 KV”短路，跳过长度归约（省掉设备 ReduceSum 与 host 同步）。
    _ori_len = None
    _cmp_len = None
    if ori_sparse_indices is None and cmp_sparse_indices is None:
        # 只用它判断“是否全空”，取 max 即可；用 D2H 取值避免每次调用多一个
        # ReduceSum(+Cast) 设备 kernel（小 batch decode 时约占 4µs）。
        _ori_len = (
            _cached_int_max(seqused_ori_kv)
            if seqused_ori_kv is not None
            else None
        )
        if _ori_len is None and cu_seqlens_ori_kv is not None:
            _ori_len = _cached_int_list(cu_seqlens_ori_kv)[-1]
        _cmp_len = 0
        if cmp_kv is not None:
            _cmp_len = (
                _cached_int_max(seqused_cmp_kv)
                if seqused_cmp_kv is not None
                else None
            )
            if _cmp_len is None and cu_seqlens_cmp_kv is not None:
                _cmp_len = _cached_int_list(cu_seqlens_cmp_kv)[-1]
            if _cmp_len is None:
                _cmp_len = 1
    if _ori_len == 0 and _cmp_len == 0:
        _empty_out = q.new_zeros(q.shape)
        if return_softmax_lse:
            # 与 attention_run 的 [total_rows, heads] 契约保持一致。
            _rows = int(q.shape[0]) if layout_q == "TND" else int(q.shape[0]) * int(q.shape[1])
            _empty_lse = torch.empty((_rows, _heads_e), dtype=torch.float32, device=q.device)
            _sink_val = (
                sinks
                if sinks is not None
                else torch.full((_heads_e,), float("-inf"), dtype=torch.float32, device=q.device)
            )
            _empty_lse.view(-1, _heads_e).copy_(_sink_val)
        else:
            _empty_lse = _zero_len(q.device)
        if return_plan:
            return (_empty_out, _empty_lse,
                    (lambda: None, lambda: None, _empty_out, _empty_lse, ()))
        return (_empty_out, _empty_lse)
    # heads<4（例如 n1=1）时 m=head_num//g_split<4，PV/score 的 M 无法落进 cube 的
    # 16 行分形与 SPLIT_M 半区（实测 heads=1 触发 CUBE 指令非法）。这里在 host 侧
    # 把 head 维补到 16：q 补零、sinks 补 -inf，算完只回写真实 head。
    _haxis = 1 if layout_q == "TND" else 2
    _heads = int(q.shape[_haxis])
    if _heads < 4:
        _q_shape = list(q.shape)
        _q_shape[_haxis] = 16
        # 补 head 的 q 缓冲与下标按 (shape,dtype,device) 复用：补位 lane 始终为 0，
        # 每次只覆盖真实 head，省掉每次调用的 ZerosLike/Arange 辅助 kernel。
        _pad_key = (tuple(_q_shape), q.dtype, str(q.device))
        _q_pad = _SMALL_HEAD_SCRATCH.get(_pad_key)
        if _q_pad is None:
            _q_pad = q.new_zeros(_q_shape)
            if len(_SMALL_HEAD_SCRATCH) >= 8:
                _SMALL_HEAD_SCRATCH.clear()
            _SMALL_HEAD_SCRATCH[_pad_key] = _q_pad
        _idx_pad = _SMALL_HEAD_INDEX.get(str(q.device))
        if _idx_pad is None or _idx_pad.numel() < _heads:
            _idx_pad = torch.arange(16, device=q.device)
            _SMALL_HEAD_INDEX[str(q.device)] = _idx_pad
        _q_pad.index_copy_(_haxis, _idx_pad[: _heads], q)
        if sinks is None:
            _s_pad = torch.full((16,), float("-inf"), dtype=torch.float32, device=q.device)
        else:
            _s_pad = torch.cat((
                sinks,
                torch.full((16 - _heads,), float("-inf"), dtype=sinks.dtype, device=sinks.device),
            ))
        _kw = dict(
            ori_kv=ori_kv, cmp_kv=cmp_kv, ori_sparse_indices=ori_sparse_indices,
            cmp_sparse_indices=cmp_sparse_indices, ori_block_table=ori_block_table,
            cmp_block_table=cmp_block_table, cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv, cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            seqused_q=seqused_q, seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=seqused_cmp_kv,
            cmp_residual_kv=cmp_residual_kv, ori_topk_length=ori_topk_length,
            cmp_topk_length=cmp_topk_length, metadata=metadata, rope_head_dim=rope_head_dim,
            softmax_scale=softmax_scale, cmp_ratio=cmp_ratio, ori_mask_mode=ori_mask_mode,
            cmp_mask_mode=cmp_mask_mode, ori_win_left=ori_win_left, ori_win_right=ori_win_right,
            layout_q=layout_q, layout_kv=layout_kv, topk_value_mode=topk_value_mode,
        )

        def _small_heads_call():
            return run(_q_pad, quant_mode, sinks=_s_pad, return_softmax_lse=return_softmax_lse,
                       return_plan=False, **_kw)

        _out_e, _lse_e = _small_heads_call()
        _out = q.new_empty(q.shape)
        _out.copy_(_out_e.narrow(_haxis, 0, _heads))
        _lse = _lse_e.narrow(-1, 0, _heads).contiguous() if return_softmax_lse else _lse_e
        if return_plan:
            def _launch():
                nonlocal _out_e, _lse_e
                _out_e, _lse_e = _small_heads_call()

            def _post():
                _out.copy_(_out_e.narrow(_haxis, 0, _heads))

            return (_out, _lse, (_launch, _post, _out, _lse))
        return (_out, _lse)
    # 纯 SWA 的 528B 记录直接由 sparse_flash_mla_swa_kernel 内联反量化。
    fused = _fused_dequant_ok(
        q,
        ori_kv,
        cmp_kv,
        layout_kv,
        ori_sparse_indices,
        cmp_sparse_indices,
        ori_mask_mode,
        ori_win_left,
        topk_value_mode,
        ori_win_right=ori_win_right,
        batched_decode=_batched_csa_ok(
            q, ori_kv, cmp_kv, cmp_sparse_indices, layout_q, layout_kv, ori_mask_mode,
            cmp_mask_mode, ori_win_left, ori_win_right, cu_seqlens_q, seqused_q, cu_seqlens_ori_kv,
            seqused_ori_kv,
        ),
    )
    if rolling_records:
        fused = 2 if cmp_kv is None else 3
    fused_ori = fused & 2 == 2
    fused_cmp = fused & 1 == 1
    ori_k, cmp_k = ori_kv, cmp_kv
    # 原始 uint8 打包记录只能走 fused record 路径（run_records 负责调度）。
    if (
        (ori_kv is not None and ori_kv.dtype == torch.uint8 and not fused_ori)
        or (cmp_kv is not None and cmp_kv.dtype == torch.uint8 and not fused_cmp)
    ):
        raise ValueError(
            "raw uint8 records require the fused record path (run_records)"
        )
    ori_bt_use, cmp_bt_use = ori_block_table, cmp_block_table
    kv_layout_call = layout_kv
    seqused_ori_call, seqused_cmp_call = seqused_ori_kv, seqused_cmp_kv
    if fused and layout_kv != "PA_BBND":
        batch_call = (
            int(cu_seqlens_q.numel()) - 1 if cu_seqlens_q is not None else int(q.shape[0])
        )
        ori_k, ori_bt_use, ori_lengths = _records_to_paged(
            ori_k, layout_kv, cu_seqlens_ori_kv, seqused_ori_kv, batch_call, ori_block_table,
        )
        if seqused_ori_call is None:
            seqused_ori_call = ori_lengths
        if cmp_k is not None:
            cmp_k, cmp_bt_use, cmp_lengths = _records_to_paged(
                cmp_k, layout_kv, cu_seqlens_cmp_kv, seqused_cmp_kv, batch_call, cmp_block_table,
            )
            if seqused_cmp_call is None:
                seqused_cmp_call = cmp_lengths
        kv_layout_call = "PA_BBND"
    # fused record 解码器按 q.dtype 输出（bf16/fp16 原生），无需边界 cast。
    # metadata(plan) 已移除：CATLASS 自带 launch plan，从不读取 CANNBotDSL plan。
    # 内部 run/run_records 仍接受 metadata 形参以兼容历史调用，但完全忽略。
    scale = 512 ** (-0.5) if softmax_scale is None else float(softmax_scale)
    return attention_run(
        q, ori_k, cmp_k, ori_sparse_indices, cmp_sparse_indices, ori_bt_use, cmp_bt_use,
        cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_call,
        seqused_cmp_call, cmp_residual_kv, _topk_length(ori_sparse_indices, ori_topk_length),
        _topk_length(cmp_sparse_indices, cmp_topk_length), sinks, scale, int(cmp_ratio),
        int(ori_mask_mode), int(cmp_mask_mode), int(ori_win_left), int(ori_win_right), layout_q,
        kv_layout_call, bool(return_softmax_lse), return_plan=bool(return_plan), fused_dequant=fused,
        rolling_records=rolling_records, topk_value_mode=topk_value_mode,
    )


class PreparedMixedQuantSparseFlashMla:
    """Fixed inputs and launch plan for eager reuse or graph capture.

    由 seqused_* 派生的 cu_seqlens_* 在每次 launch 前从当前 seqused 设备侧重算，
    eager 复用与 graph capture/replay 语义一致。显式传入的 cu_seqlens_* 不在重算
    范围内，调用方需自行原地更新该缓冲；eager 复用检测到 seqused 版本变化时会告警。
    """

    def __init__(self, inputs, options, output, lse, plan):
        self.inputs = inputs
        self.options = options
        self.output = output
        self.lse = lse
        self._plan = plan
        self.stream_id = _stream_id(output.device)
        self._cu_versions = _cu_version_snapshot(plan)

    def on_current_stream(self):
        return self.stream_id == _stream_id(self.output.device)

    def run(self):
        """Launch the captured kernel and its output post-processing."""
        plan = self._plan
        snap = self._cu_versions
        if snap is not None and not torch.npu.is_current_stream_capturing():
            now = _cu_version_snapshot(plan)
            if now != snap:
                self._cu_versions = now
                warnings.warn(
                    "eager reuse: seqused_* 已原地变化；派生 cu_seqlens_* 由 "
                    "launch plan 在本次 launch 前重算。显式 cu_seqlens_* 需调用方"
                    "自行原地更新，否则 host 侧 tiling 仍是旧值",
                    RuntimeWarning, stacklevel=2)
        # cu_* 重算在 plan[0] 内，eager / capture / replay 不再分叉。
        plan[0]()
        plan[1]()
        return self.output


def prepare_run(*args, **kwargs):
    """Compile and bind one fixed argument set before graph capture."""
    if torch_npu.npu.is_current_stream_capturing():
        raise RuntimeError("prepare mixed-quant sparse MLA outside graph capture")
    kwargs = dict(kwargs)
    if kwargs.pop("return_plan", False):
        raise ValueError("prepare_run owns the launch plan")
    output, lse, plan = run(*args, **kwargs, return_plan=True)
    return PreparedMixedQuantSparseFlashMla(args, kwargs, output, lse, plan)


# ---------------------------------------------------------------------------
# 528B/288B 记录格式入口
#
# 场景：SWA / CSA；Q 布局 BSND/TND，KV 布局 BSND/TND/PA_BBND；bf16/fp16；
# N1 1..128；sinks/LSE 可选；cmp 可缺省（SWA）。
# 记录格式：ori 528B/行（nope[448] + rope[64] FP8 E4M3FN + 8 个 uint16 packed
# UE8M0，对应 16 个 group32 scale）；cmp 288B/行（256B FP4 E2M1 + 32 个 uint8
# E4M3 group16 scale，偶数位在低 nibble）。
#
# 结构：host 侧校验/SWA+CSA 二模态选择；设备侧 UB 内反量化到 bf16 稠密 KV（PA_BBND 只
# 物化窗口页或 top-k 引用行）；其余形态复用本文件的稠密 bf16 计算路径；CSA 批量
# decode 走 528/288 记录直供 L1 的融合调度；prepare_run_records 把反量化与主计算
# 绑成可重放 launch 序列，支持 ACLGraph capture。
# ---------------------------------------------------------------------------

D = 512

GM_ORI_BYTES = 528     # ori record width on GM (host tensor last dim)
GM_CMP_BYTES = 288     # cmp record width on GM
ORI_REC_BYTES = 544    # UB row stride (32B-aligned)
ORI_SCALE_GROUPS = 16          # group32 over 512 dims
ORI_GROUP = 32
CMP_REC_BYTES = 320    # UB row stride
CMP_DATA_BYTES = 256           # 512 nibbles
CMP_SCALE_GROUPS = 32          # group16 over 512 dims
CMP_GROUP = 16
ORI_SCALE_BYTES = 16           # 8x uint16 packed UE8M0
CMP_SCALE_BYTES = 32           # 32x uint8 E4M3

# FP4 E2M1 的 16 个编码值（bit3 为符号位，低 3 位为指数/尾数）。
_FP4_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP4_LUT = {}


def _fp4_lut(device):
    key = str(device)
    lut = _FP4_LUT.get(key)
    if lut is None:
        lut = torch.tensor(_FP4_TABLE, dtype=torch.float32, device=device)
        _FP4_LUT[key] = lut
    return lut


def validate_records(ori_kv, cmp_kv, layout_kv=None):
    """校验 528B ori / 288B cmp 记录（uint8、连续、倒数第二维为 1）。

    PA_BBND/BSND 为 4-D [pages|batch, page|seq, 1, W]；TND 为 3-D [rows, 1, W]。
    """
    if ori_kv is None:
        raise ValueError("ori_kv is required")
    if layout_kv == "TND":
        ndims = (3,)
        shape_hint = "[rows, 1, %d]"
    elif layout_kv in ("PA_BBND", "BSND"):
        ndims = (4,)
        shape_hint = "[pages, page>=1, 1, %d]"
    else:
        ndims = (3, 4)
        shape_hint = "[.., 1, %d]"
    if (
        ori_kv.dtype != torch.uint8
        or ori_kv.ndim not in ndims
        or int(ori_kv.shape[-2]) != 1
        or int(ori_kv.shape[-1]) != GM_ORI_BYTES
        or int(ori_kv.shape[1]) < 1
    ):
        raise ValueError(
            "ori_kv must be uint8 " + (shape_hint % GM_ORI_BYTES) + " records")
    if not _is_paged_kv_contiguous(ori_kv, layout_kv):
        raise ValueError("ori_kv must be contiguous")
    if cmp_kv is not None:
        if (
            cmp_kv.dtype != torch.uint8
            or cmp_kv.ndim not in ndims
            or int(cmp_kv.shape[-2]) != 1
            or int(cmp_kv.shape[-1]) != GM_CMP_BYTES
            or int(cmp_kv.shape[1]) < 1
        ):
            raise ValueError(
                "cmp_kv must be uint8 " + (shape_hint % GM_CMP_BYTES) + " records")
        if not _is_paged_kv_contiguous(cmp_kv, layout_kv):
            raise ValueError("cmp_kv must be contiguous")


def _normalize_topk_mode(topk_value_mode, layout_q, layout_kv, has_indices):
    """校验 topk_value_mode 与布局/索引组合，返回整型模式。

    mode=1：稀疏索引是逻辑位置，经块表翻译成物理页；
    mode=2：稀疏索引是物理 KV 行号，device 侧 constexpr 分支用
    ``phys = idx // page_size`` 直接寻址，仅 TND + PA_BBND 且带索引可用。
    """
    mode = int(topk_value_mode)
    if mode not in (1, 2):
        raise ValueError("topk_value_mode must be 1 or 2")
    if mode == 2:
        if layout_q != "TND" or layout_kv != "PA_BBND":
            raise NotImplementedError(
                "topk_value_mode=2 requires layout_q=TND and layout_kv=PA_BBND")
        if not has_indices:
            raise ValueError("topk_value_mode=2 requires sparse indices")
    return mode


def _validate_record_entry(
    q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
    ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
    cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata,
    layout_q, layout_kv, topk_value_mode,
):
    """记录入口（run_records / prepare_run_records）的统一约束校验。

    返回归一化后的 topk_value_mode。所有布局/形状/组合约束都在分配与反量化前检查，
    避免无效输入落入静默错算路径。
    """
    if ori_sparse_indices is not None or ori_topk_length is not None:
        raise ValueError("ori_sparse_indices/ori_topk_length are not supported (OS/OCS routes removed)")
    if cmp_kv is not None and cmp_sparse_indices is None:
        raise ValueError("cmp_kv requires cmp_sparse_indices (HCA route removed)")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("q must be float16 or bfloat16")
    if not q.is_contiguous():
        raise ValueError("q must be contiguous")
    if int(q.shape[-1]) != D:
        raise ValueError("head_dim must be 512")
    if layout_q not in ("TND", "BSND") or layout_kv not in ("TND", "BSND", "PA_BBND"):
        raise ValueError("layout_q must be TND/BSND and layout_kv TND/BSND/PA_BBND")
    if layout_kv != "PA_BBND" and layout_q != layout_kv:
        raise ValueError("non-paged Q and KV layouts must match")
    if q.ndim != (3 if layout_q == "TND" else 4):
        raise ValueError("q shape does not match layout_q")
    validate_records(ori_kv, cmp_kv, layout_kv)
    if layout_q == "TND":
        if cu_seqlens_q is None and seqused_q is None:
            raise ValueError("TND queries require cu_seqlens_q or seqused_q")
        batch = (
            int(cu_seqlens_q.numel()) - 1
            if cu_seqlens_q is not None else int(seqused_q.numel())
        )
        total_rows = int(q.shape[0])
    else:
        batch = int(q.shape[0])
        total_rows = batch * int(q.shape[1])
    heads = int(q.shape[-2])
    if cmp_sparse_indices is not None and cmp_kv is None:
        raise ValueError("compressed sparse indices require compressed KV")
    idx = cmp_sparse_indices
    if idx is not None:
        if idx.dtype != torch.int32 or idx.ndim < 2 or not idx.is_contiguous():
            raise ValueError("cmp_sparse_indices must be contiguous int32 with a topk axis")
        width = int(idx.shape[-1])
        if width < 1 or int(idx.numel()) != total_rows * width:
            raise ValueError("cmp_sparse_indices must contain one topk row per query token")
    if layout_kv == "PA_BBND":
        if seqused_ori_kv is None:
            raise ValueError("paged KV requires seqused_ori_kv")
        _check_tensor("ori_block_table", ori_block_table, torch.int32, 2)
        if int(ori_block_table.shape[0]) != batch:
            raise ValueError("ori_block_table batch mismatch")
        if cmp_kv is not None:
            if seqused_cmp_kv is None:
                raise ValueError("paged KV requires seqused_cmp_kv")
            _check_tensor("cmp_block_table", cmp_block_table, torch.int32, 2)
            if int(cmp_block_table.shape[0]) != batch:
                raise ValueError("cmp_block_table batch mismatch")
    elif layout_kv == "TND":
        if cu_seqlens_ori_kv is None and seqused_ori_kv is None:
            raise ValueError("TND original KV requires cu_seqlens_ori_kv or seqused_ori_kv")
        if cmp_kv is not None and cu_seqlens_cmp_kv is None and seqused_cmp_kv is None:
            raise ValueError(
                "TND compressed KV requires cu_seqlens_cmp_kv or seqused_cmp_kv")
    else:
        if int(ori_kv.shape[0]) != batch:
            raise ValueError("BSND original KV batch mismatch")
        if cmp_kv is not None and int(cmp_kv.shape[0]) != batch:
            raise ValueError("BSND compressed KV batch mismatch")
    for name, tensor, length in (
        ("cu_seqlens_q", cu_seqlens_q, batch + 1),
        ("cu_seqlens_ori_kv", cu_seqlens_ori_kv, batch + 1),
        ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv, batch + 1),
        ("seqused_q", seqused_q, batch),
        ("seqused_ori_kv", seqused_ori_kv, batch),
        ("seqused_cmp_kv", seqused_cmp_kv, batch),
        ("cmp_residual_kv", cmp_residual_kv, batch),
    ):
        if tensor is None:
            continue
        _check_tensor(name, tensor, torch.int32, 1)
        if int(tensor.numel()) != length:
            raise ValueError(f"{name} requires {length} elements")
    tensor = cmp_topk_length
    if tensor is not None:
        if tensor.dtype != torch.int32 or not tensor.is_contiguous():
            raise ValueError("cmp_topk_length must be contiguous int32")
        if int(tensor.numel()) != total_rows:
            raise ValueError("cmp_topk_length requires one length per query token")
    if sinks is not None:
        if (
            sinks.dtype != torch.float32 or not sinks.is_contiguous()
            or int(sinks.numel()) != heads
        ):
            raise ValueError("sinks must be contiguous float32 [N1]")
    return _normalize_topk_mode(
        topk_value_mode, layout_q, layout_kv, cmp_sparse_indices is not None)


def select_mode(ori_idx, cmp_idx, has_cmp):
    """Only the SWA and CSA routes are exposed."""
    if ori_idx is not None:
        raise ValueError("ori_sparse_indices are not supported (OS/OCS routes removed)")
    if cmp_idx is not None:
        if not has_cmp:
            raise ValueError("cmp_sparse_indices require cmp KV")
        return "csa"
    if has_cmp:
        raise ValueError("cmp_kv requires cmp_sparse_indices (HCA route removed)")
    return "swa"


def normalize_mask(ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right):
    """mask0=全量，mask3=causal，mask4=右对齐窗口。"""
    cm = int(cmp_mask_mode)
    if cm not in (0, 3):
        raise ValueError("cmp_mask_mode must be 0/3")
    om, wl, wr = resolve_ori_window(ori_mask_mode, ori_win_left, ori_win_right)
    return om, cm, wl, wr


def plan(q, ori_kv, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None,
         ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1,
         layout_q="TND", layout_kv="PA_BBND"):
    """host 侧计划：校验格式并给出 (mode, mask, win)；不分配、不下发。"""
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("q must be bf16/fp16")
    if int(q.shape[-1]) != D:
        raise ValueError("head_dim must be 512")
    if layout_q not in ("TND", "BSND") or layout_kv not in ("TND", "BSND", "PA_BBND"):
        raise ValueError("unsupported layout")
    validate_records(ori_kv, cmp_kv, layout_kv)
    mode = select_mode(ori_sparse_indices, cmp_sparse_indices, cmp_kv is not None)
    om, cm, wl, wr = normalize_mask(
        ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right)
    return dict(mode=mode, ori_mask=om, cmp_mask=cm, win=(wl, wr))


# ---------------------------------------------------------------------------
# 设备侧反量化（GM -> UB -> bf16 GM）
# ---------------------------------------------------------------------------
_DEQUANT_SOURCE = r"""
#include "kernel_operator.h"

using namespace AscendC::MicroAPI;
static constexpr uint32_t UB_ORI_BYTES_C = 544;
static constexpr uint32_t UB_CMP_BYTES_C = 320;

static constexpr CastTrait expand_ori = {RegLayout::ZERO, SatMode::UNKNOWN,
                                        MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr CastTrait narrow_ori = {RegLayout::ZERO, SatMode::NO_SAT,
                                        MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
static constexpr CastTrait fp4_expand_cmp = {RegLayout::ZERO, SatMode::UNKNOWN,
                                            MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

// 528B：nope[448] + rope[64] 共 512 个 FP8，按 group32 乘 16 个 BF16 scale。
// 每轮处理 64 个连续值（两个 group），组内 32 值共用同一 scale。
// TOut 取 bfloat16_t（默认）或 half（q 为 fp16 时直接输出 fp16，省掉回退 cast）。
template <typename TOut>
__simd_callee__ inline RegTensor<TOut> DecodeChunkOri(
    __ubuf__ uint8_t* record, int32_t chunk, MaskReg f32Mask, MaskReg halfMask) {
    RegTensor<fp8_e4m3fn_t> fp8;
    RegTensor<float> value;
    LoadAlign<fp8_e4m3fn_t, LoadDist::DIST_UNPACK4_B8>(
        fp8, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(record + chunk * 64));
    Cast<float, fp8_e4m3fn_t, expand_ori>(value, fp8, f32Mask);
    // 528B: 8x uint16 packed UE8M0, E in BF16 exponent field = E<<7.
    auto* sbase = reinterpret_cast<__ubuf__ uint16_t*>(record + 512) + chunk;
    RegTensor<uint16_t> pw, lo, hi, m8;
    Duplicate(m8, static_cast<uint16_t>(0x00FF));
    auto mask16 = CreateMask<uint16_t, MaskPattern::ALL>();
    LoadAlign<uint16_t, LoadDist::DIST_BRC_B16>(pw, sbase);
    And(lo, pw, m8, mask16);
    ShiftRights(hi, pw, static_cast<int16_t>(8), mask16);
    ShiftLefts(lo, lo, static_cast<int16_t>(7), mask16);
    ShiftLefts(hi, hi, static_cast<int16_t>(7), mask16);
    // E==0 means 2^-127, which is the BF16 subnormal 0x0040 (not zero).
    MaskReg zlo, zhi;
    Compares<uint16_t, AscendC::CMPMODE::EQ>(zlo, lo, static_cast<uint16_t>(0), mask16);
    Compares<uint16_t, AscendC::CMPMODE::EQ>(zhi, hi, static_cast<uint16_t>(0), mask16);
    RegTensor<uint16_t> sub;
    Duplicate(sub, static_cast<uint16_t>(0x0040));
    Select(lo, sub, lo, zlo);
    Select(hi, sub, hi, zhi);
    RegTensor<bfloat16_t> s16a = reinterpret_cast<RegTensor<bfloat16_t>&>(lo);
    RegTensor<bfloat16_t> s16b = reinterpret_cast<RegTensor<bfloat16_t>&>(hi);
    RegTensor<float> sa, sb;
    Cast<float, bfloat16_t, expand_ori>(sa, s16a, f32Mask);
    Cast<float, bfloat16_t, expand_ori>(sb, s16b, f32Mask);
    RegTensor<float> scale;
    Select(scale, sa, sb, halfMask);
    Mul(value, value, scale, f32Mask);
    RegTensor<TOut> packed;
    Cast<TOut, float, narrow_ori>(packed, value, f32Mask);
    return packed;
}

template <typename TOut>
__simd_vf__ void DequantOriRowsNd(__ubuf__ uint8_t* raw, __ubuf__ TOut* out,
                                  int32_t rows) {
    auto all = CreateMask<TOut, MaskPattern::ALL>();
    auto half = CreateMask<bfloat16_t, MaskPattern::H>();
    auto f32Mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t row = 0; row < rows; ++row) {
        auto* record = raw + row * UB_ORI_BYTES_C;
        auto* dst = out + row * 512;
        #pragma unroll
        for (uint16_t chunk = 0; chunk < 8; ++chunk) {
            auto values = DecodeChunkOri<TOut>(record, chunk, f32Mask, half);
            StoreAlign<TOut, StoreDist::DIST_PACK_B32>(dst + chunk * 64, values, all);
        }
    }
}

// 288B：256B packed FP4（512 个值，偶数位在低 nibble）+ 32 个 uint8 E4M3 group16 scale。
// Convert 32 E4M3 group-scale bytes per row into BF16 scales in a separate UB
// buffer via the hardware fp8->f32->bf16 cast (covers subnormals and NaN exactly).
// A 32-output mask writes only the 32 valid BF16 scales (64B/row).
__simd_vf__ void ConvertCmpScalesBatch(__ubuf__ uint8_t* raw,
                                       __ubuf__ uint16_t* scale_buf, int32_t rows) {
    auto f32Mask = CreateMask<float, MaskPattern::ALL>();
    uint32_t c32 = 32;
    MaskReg storeMask = UpdateMask<float>(c32);
    #pragma unroll 4
    for (int32_t row = 0; row < rows; ++row) {
        auto* src = raw + row * UB_CMP_BYTES_C + 256;
        auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(scale_buf + row * 32);
        RegTensor<fp8_e4m3fn_t> f8;
        RegTensor<float> f32;
        RegTensor<bfloat16_t> bf;
        LoadAlign<fp8_e4m3fn_t, LoadDist::DIST_UNPACK4_B8>(
            f8, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(src));
        Cast<float, fp8_e4m3fn_t, expand_ori>(f32, f8, f32Mask);
        Cast<bfloat16_t, float, narrow_ori>(bf, f32, f32Mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, bf, storeMask);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

__simd_vf__ void DequantCmpRowsNd(__ubuf__ uint8_t* raw, __ubuf__ bfloat16_t* out,
                                  __ubuf__ uint16_t* scale_buf, int32_t rows) {
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto byteMask = CreateMask<uint8_t, MaskPattern::ALL>();
    for (uint16_t row = 0; row < rows; ++row) {
        auto* record = raw + row * UB_CMP_BYTES_C;
        auto* scales = reinterpret_cast<__ubuf__ bfloat16_t*>(scale_buf + row * 32);
        auto* dst = out + row * 512;
        #pragma unroll
        for (uint16_t col = 0; col < 512; col += 128) {
            RegTensor<fp4x2_e2m1_t> f4;
            LoadAlign<fp4x2_e2m1_t, LoadDist::DIST_UNPACK4_B8>(
                f4, reinterpret_cast<__ubuf__ fp4x2_e2m1_t*>(record + col / 2));
            RegTensor<bfloat16_t> val;
            Cast<bfloat16_t, fp4x2_e2m1_t, fp4_expand_cmp>(val, f4, byteMask);
            RegTensor<bfloat16_t> sc;
            LoadAlign<bfloat16_t, LoadDist::DIST_E2B_B16>(sc, scales + col / 16);
            Mul(val, val, sc, all);
            StoreAlign<bfloat16_t>(dst + col, val, all);
        }
    }
}

extern "C" {
[aicore] __attribute__((always_inline)) void convert_cmp_scales_batch(
    uint64_t records, uint64_t scale_buf, int32_t rows) {
    ConvertCmpScalesBatch(reinterpret_cast<__ubuf__ uint8_t*>(records),
                          reinterpret_cast<__ubuf__ uint16_t*>(scale_buf), rows);
}

[aicore] __attribute__((always_inline)) void dequant_ori_rows_nd(
    uint64_t records, uint64_t result, int32_t rows) {
    DequantOriRowsNd<bfloat16_t>(reinterpret_cast<__ubuf__ uint8_t*>(records),
                                 reinterpret_cast<__ubuf__ bfloat16_t*>(result), rows);
}

[aicore] __attribute__((always_inline)) void dequant_ori_rows_nd_f16(
    uint64_t records, uint64_t result, int32_t rows) {
    DequantOriRowsNd<half>(reinterpret_cast<__ubuf__ uint8_t*>(records),
                           reinterpret_cast<__ubuf__ half*>(result), rows);
}

[aicore] __attribute__((always_inline)) void dequant_cmp_rows_nd(
    uint64_t records, uint64_t result, uint64_t scale_buf, int32_t rows) {
    DequantCmpRowsNd(reinterpret_cast<__ubuf__ uint8_t*>(records),
                     reinterpret_cast<__ubuf__ bfloat16_t*>(result),
                     reinterpret_cast<__ubuf__ uint16_t*>(scale_buf), rows);
}
}
"""


@tla.extern(source=_DEQUANT_SOURCE, name="dequant_ori_rows_nd")
def _dequant_ori_rows_nd(
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub], rows: tla.Int32,
) -> None: ...


@tla.extern(source=_DEQUANT_SOURCE, name="dequant_ori_rows_nd_f16")
def _dequant_ori_rows_nd_f16(
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    out: tla.Pointer[tla.Float16, tla.AddressSpace.ub], rows: tla.Int32,
) -> None: ...


@tla.extern(source=_DEQUANT_SOURCE, name="convert_cmp_scales_batch")
def _convert_cmp_scales_batch(
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    scale_buf: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], rows: tla.Int32,
) -> None: ...


@tla.extern(source=_DEQUANT_SOURCE, name="dequant_cmp_rows_nd")
def _dequant_cmp_rows_nd(
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    scale_buf: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], rows: tla.Int32,
) -> None: ...


@tla.jit
def _row_major(ptr, rows, cols):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(rows, cols), tla.make_stride(cols, 1))
    )


@tla.kernel
def dequant_records_kernel(
    records: tla.Tensor, out: tla.Tensor, total: tla.Constexpr[int], tiles: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int], fp4: tla.Constexpr[bool], f16: tla.Constexpr[bool],
) -> None:
    """把 [total, 528/288] 记录反量化为 [total, 512] bf16/fp16。"""
    # GM record width (528/288); UB row stride is 32B-aligned (528/288).
    gm_bytes = GM_CMP_BYTES if tla.const_expr(fp4) else GM_ORI_BYTES
    ub_bytes = CMP_REC_BYTES if tla.const_expr(fp4) else ORI_REC_BYTES
    out_dtype = tla.Float16 if tla.const_expr(f16) else tla.BFloat16
    ub_rec = tla.allocate(tile_rows * ub_bytes, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_out = tla.allocate(tile_rows * D, out_dtype, tla.AddressSpace.ub, 256)
    ub_scale = tla.allocate(tile_rows * 32, tla.UInt16, tla.AddressSpace.ub, 256)
    gm_rec = _row_major(records.ptr, total, gm_bytes)
    gm_out = _row_major(out.ptr, total, D)
    ub_in = _row_major(ub_rec, tile_rows, ub_bytes)
    ub_o = _row_major(ub_out, tile_rows, D)
    m_in = tla.mutex("dq_rec_in", id=9)
    m_out = tla.mutex("dq_rec_out", id=11)
    with tla.vector():
        first = tla.arch.block_idx()
        stride = tla.arch.block_num()
        for t in tla.range(first, tiles, stride):
            base = t * tile_rows
            live = total - base
            if live > tile_rows:
                live = tile_rows
            m_in.lock(pipe=tla.pipes.MTE2)
            if live == tile_rows:
                # ub_in 行距是 ub_bytes(544/320)，gm tile 宽 gm_bytes(528/288)；
                # 整块拷贝必须取 ub_in 的 gm_bytes 宽子 tile，否则形状不一致。
                tla.copy(
                    tla.get_tile(ub_in, tla.make_coord(0, 0),
                                 tla.make_shape(tile_rows, gm_bytes)),
                    tla.get_tile(gm_rec, tla.make_coord(base, 0),
                                 tla.make_shape(tile_rows, gm_bytes)),
                )
            else:
                for ri in tla.range(live):
                    tla.copy(
                        tla.get_tile(ub_in, tla.make_coord(ri, 0),
                                     tla.make_shape(1, gm_bytes)),
                        tla.get_tile(gm_rec, tla.make_coord(base + ri, 0),
                                     tla.make_shape(1, gm_bytes)),
                    )
            m_in.unlock(pipe=tla.pipes.MTE2)
            m_in.lock(pipe=tla.pipes.VECTOR)
            m_out.lock(pipe=tla.pipes.VECTOR)
            if fp4:
                _convert_cmp_scales_batch(tla.recast_ptr(ub_rec, dtype=tla.UInt8),
                                          tla.recast_ptr(ub_scale, dtype=tla.UInt16), live)
                _dequant_cmp_rows_nd(tla.recast_ptr(ub_rec, dtype=tla.UInt8), ub_out,
                                     tla.recast_ptr(ub_scale, dtype=tla.UInt16), live)
            elif f16:
                _dequant_ori_rows_nd_f16(
                    tla.recast_ptr(ub_rec, dtype=tla.UInt8), ub_out, live)
            else:
                _dequant_ori_rows_nd(tla.recast_ptr(ub_rec, dtype=tla.UInt8), ub_out, live)
            m_out.unlock(pipe=tla.pipes.VECTOR)
            m_in.unlock(pipe=tla.pipes.VECTOR)
            m_out.lock(pipe=tla.pipes.MTE3)
            if live == tile_rows:
                tla.copy(
                    tla.get_tile(gm_out, tla.make_coord(base, 0),
                                 tla.make_shape(tile_rows, D)),
                    ub_o,
                )
            else:
                for ro in tla.range(live):
                    tla.copy(
                        tla.get_tile(gm_out, tla.make_coord(base + ro, 0),
                                     tla.make_shape(1, D)),
                        tla.get_tile(ub_o, tla.make_coord(ro, 0), tla.make_shape(1, D)),
                    )
            m_out.unlock(pipe=tla.pipes.MTE3)
        tla.pipe_barrier(tla.pipes.ALL)


_DEQUANT_TILE_ROWS = 8
_DEQUANT_EXEC = {}
_DEVICE_PROP = {}


def _device_prop(device):
    key = str(device)
    prop = _DEVICE_PROP.get(key)
    if prop is None:
        import torch_npu

        prop = torch_npu.npu.get_device_properties(device)
        _DEVICE_PROP[key] = prop
    return prop


def _dequant_launch(kv, fp4, dtype=torch.bfloat16):
    """构造反量化 (稠密输出, launch)：输出缓冲常驻，launch 可重复下发。

    dtype=torch.float16 时 ori 路径直接反量化到 fp16，省一次 bf16->fp16 cast；
    cmp(FP4) 仍输出 bf16（16->32 重排限制），由调用方转换。
    """
    use_f16 = (not fp4) and dtype == torch.float16
    out_dtype = torch.float16 if use_f16 else torch.bfloat16
    rec_bytes = GM_CMP_BYTES if fp4 else GM_ORI_BYTES
    shape = tuple(kv.shape[:-1])
    total = int(kv.numel()) // rec_bytes
    if total == 0:
        empty = torch.empty((*shape, D), dtype=out_dtype, device=kv.device)
        return empty, (lambda: None)
    flat = kv.reshape(total, rec_bytes).contiguous()
    out = torch.empty((total, D), dtype=out_dtype, device=kv.device)
    tile_rows = _DEQUANT_TILE_ROWS
    tiles = (total + tile_rows - 1) // tile_rows
    key = (str(kv.device), total, tile_rows, bool(fp4), bool(use_f16))
    executor = _DEQUANT_EXEC.get(key)
    bufin = from_dlpack(flat, layout_tag=tla.arch.RowMajor, element_type=tla.UInt8)
    bufout = from_dlpack(out, layout_tag=tla.arch.RowMajor)
    if executor is None:
        executor = tla.compile(
            dequant_records_kernel, bufin, bufout, total, tiles, tile_rows, bool(fp4),
            bool(use_f16), options="--npu-arch 3510",
        )
        if len(_DEQUANT_EXEC) >= 32:
            _DEQUANT_EXEC.clear()
        _DEQUANT_EXEC[key] = executor
    cores = int(getattr(_device_prop(kv.device), "vector_core_num", 0)) or 1
    blocks = max(1, min(cores, tiles))

    def launch():
        executor(bufin, bufout, block_num=blocks)

    launch.storage = (flat, out)
    return out.view(*shape, D), launch


def _query_batch_ids(q, layout_q, cu_seqlens_q, seqused_q):
    """每个 query 行所属的 batch 下标（int64）。"""
    device = q.device
    if layout_q == "BSND":
        batch, s1 = int(q.shape[0]), int(q.shape[1])
        return torch.arange(batch, dtype=torch.int64, device=device).repeat_interleave(s1)
    if torch.npu.is_current_stream_capturing():
        # 图捕获：repeat_interleave(tensor repeats) 会触发 host 标量同步；
        # 改用全设备算子的 searchsorted（cu 也在图内由 seqused 生成）。
        if cu_seqlens_q is not None:
            cu = cu_seqlens_q.reshape(-1).to(torch.int64)
        else:
            used = seqused_q.reshape(-1).to(torch.int64)
            cu = torch.cat((torch.zeros(1, dtype=torch.int64, device=device),
                            torch.cumsum(used, 0)))
        tok = torch.arange(int(q.shape[0]), dtype=torch.int64, device=device)
        return torch.searchsorted(cu, tok, right=True) - 1
    if cu_seqlens_q is not None:
        cu = cu_seqlens_q.reshape(-1).to(torch.int64)
        lengths = cu[1:] - cu[:-1]
        return torch.repeat_interleave(
            torch.arange(lengths.numel(), dtype=torch.int64, device=device), lengths)
    used = seqused_q.reshape(-1).to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(used.numel(), dtype=torch.int64, device=device), used)


def _kv_offsets(cu_seqlens_kv, seqused_kv, layout_kv, device):
    """TND 下逻辑索引的序列基址；其它布局不需要。"""
    if layout_kv != "TND":
        return None
    if cu_seqlens_kv is not None:
        return cu_seqlens_kv.reshape(-1).to(torch.int64)
    used = seqused_kv.reshape(-1).to(torch.int64)
    base = torch.zeros(used.numel() + 1, dtype=torch.int64, device=device)
    base[1:] = torch.cumsum(used, 0)
    return base


def _logical_from_physical(indices, batch_ids, block_table, page, n_pages):
    """物理 KV 行号 -> 逻辑位置（PA_BBND）。无效/未映射项写 -1。

    兼容/参考工具：topk_value_mode=2 的主路径已改为设备侧物理直读，不再调用
    本函数（也不再需要 prepare 期的 remap 小算子）。这里保留给需要把物理
    slot 表达成逻辑索引的调用方与测试参考使用。

    全程只用设备算子（scatter_/index_select/where），无 host 同步和 bool 索引。
    """
    if block_table is None or int(page) <= 0 or int(n_pages) <= 0:
        return indices
    page = int(page)
    n = int(n_pages)
    dev = indices.device
    shape = tuple(indices.shape)
    width = int(shape[-1]) if len(shape) else 1
    rows = int(indices.numel()) // width if width > 0 else 0
    idx = indices.reshape(rows, width).to(torch.int64)
    bt = block_table.to(torch.int64)
    nb, bt_w = int(bt.shape[0]), int(bt.shape[1])
    # 逆表多留一列（下标 n）作为无效槽，避免未映射项覆盖物理页 0。
    inv = torch.full((nb, n + 1), -1, dtype=torch.int64, device=dev)
    bpos = torch.arange(nb, dtype=torch.int64, device=dev).unsqueeze(1).expand(nb, bt_w)
    lpos = torch.arange(bt_w, dtype=torch.int64, device=dev).unsqueeze(0).expand(nb, bt_w)
    inside = (bt >= 0) & (bt < n) & (bpos < nb)
    dst = torch.where(inside, bt, torch.full_like(bt, n))
    src = torch.where(inside, lpos, torch.full_like(lpos, -1))
    inv.scatter_(1, dst, src)
    inv = inv[:, :n]
    valid = idx >= 0
    base = idx.clamp(min=0)
    ppage = torch.div(base, page, rounding_mode="floor")
    off = torch.remainder(base, page)
    batch = batch_ids[:rows].unsqueeze(1).expand_as(idx)
    bsafe = batch.clamp(min=0, max=max(nb - 1, 0))
    psafe = ppage.clamp(min=0, max=n - 1)
    lin = (bsafe * n + psafe).reshape(-1)
    lp = inv.reshape(-1).index_select(0, lin).reshape_as(idx)
    keep = valid & (ppage < n) & (lp >= 0)
    out = torch.where(keep, lp * page + off, torch.full_like(idx, -1))
    return out.reshape(shape).to(torch.int32)


def _indexed_rows(indices, batch_ids, kv, block_table, layout_kv, page, cu_kv):
    """逻辑稀疏索引 -> 记录行号（无效项剔除）。"""
    if torch.npu.is_current_stream_capturing():
        # 图捕获：索引值每步原地变化，不能固化行集合；改为全量反量化，
        # kernel 侧按设备索引自行 gather。
        return None
    rows = int(indices.shape[0])
    idx = indices.reshape(rows, -1).to(torch.int64)
    bad = torch.full_like(idx, -1)
    batch = batch_ids[:rows].unsqueeze(1).expand_as(idx)
    valid = idx >= 0
    if layout_kv == "PA_BBND":
        logical = idx.clamp(min=0)
        pages = torch.div(logical, page, rounding_mode="floor")
        hit = block_table.to(torch.int64)[batch.clamp(min=0), pages]
        phys = hit * page + torch.remainder(logical, page)
        phys = torch.where(valid & (hit >= 0), phys, bad)
    elif layout_kv == "TND":
        phys = torch.where(valid, cu_kv[batch.clamp(min=0)] + idx, bad)
    else:
        stride = int(kv.shape[1])
        phys = torch.where(valid, batch * stride + idx, bad)
    phys = phys.reshape(-1)
    return phys[phys >= 0].to(torch.int32)


def _sparse_used_pages(indices, batch_ids, layout_kv, kv, block_table, page):
    """稀疏逻辑索引实际命中的物理页（PA_BBND）；其它布局返回 None。

    只做页级去重，让反量化按页紧凑进行；逻辑索引本身无需改写，因为稠密 kernel
    仍通过（重映射后的）block table 把逻辑页翻译成紧凑页。用页位图代替 sort，
    避免大索引上的 unique 排序开销。
    """
    if layout_kv != "PA_BBND" or block_table is None or int(page) <= 0:
        return None
    if torch.npu.is_current_stream_capturing():
        # 图捕获：topk 索引每一步都会原地更新，页集合不能固化；走按索引 gather。
        return None
    rows = int(indices.shape[0])
    # 只有稀疏索引的行维与 query 行一一对应时（TND）才能安全地按行取 batch。
    # BSND 下 indices.shape[0] 是 batch 而非 batch*seqlen，交给 _indexed_rows 处理。
    if rows != int(batch_ids.numel()):
        return None
    idx = indices.reshape(rows, -1).to(torch.int64)
    valid = idx >= 0
    logical = torch.where(valid, idx, torch.zeros_like(idx))
    lp = torch.div(logical, int(page), rounding_mode="floor")
    bt_w = int(block_table.shape[1])
    in_range = valid & (lp < bt_w)
    lp_safe = torch.where(in_range, lp, torch.zeros_like(lp))
    batch = batch_ids[:rows].unsqueeze(1).expand_as(idx)
    phys = block_table.to(torch.int64)[batch.clamp(min=0), lp_safe]
    n_pages = int(kv.shape[0])
    keep = in_range & (phys >= 0) & (phys < n_pages)
    phys = phys[keep]
    if phys.numel() == 0:
        return []
    mask = torch.zeros(n_pages, dtype=torch.bool, device=kv.device)
    mask[phys] = True
    pages = torch.nonzero(mask, as_tuple=False).flatten().to(torch.int32).cpu().tolist()
    return [int(p) for p in pages]


def _decode_indexed(kv, rows, fp4, dtype=torch.bfloat16):
    """只 decode rows（记录行号）：整表 gather + 顺序反量化 + 一次性 scatter 回逻辑行。"""
    rec_bytes = GM_CMP_BYTES if fp4 else GM_ORI_BYTES
    shape = tuple(kv.shape[:-1])
    total = int(kv.numel()) // rec_bytes
    # cmp(FP4) 只输出 bf16，由调用方按需转换。
    out_dtype = torch.bfloat16 if fp4 or dtype != torch.float16 else torch.float16
    if rows is None:
        dense, launch = _dequant_launch(kv.reshape(total, rec_bytes), fp4, dtype)
        launch()
        return dense.view(*shape, D).to(out_dtype)
    out = torch.empty((total, D), dtype=out_dtype, device=kv.device)
    if rows.numel() == 0:
        return out.view(*shape, D)
    flat = kv.reshape(total, rec_bytes)
    index = rows.to(torch.int64)
    compact = torch.index_select(flat, 0, index)
    dense, launch = _dequant_launch(compact, fp4, dtype)
    launch()
    out.index_copy_(0, index, dense)
    return out.view(*shape, D)


def _dequant_device(kv, fp4, dtype=torch.bfloat16):
    """记录 -> 稠密 KV（同形状，仅末维变成 512）；dtype 可为 bf16/fp16。"""
    out, launch = _dequant_launch(kv, fp4, dtype)
    launch()
    return out


# ---------------------------------------------------------------------------
# 反量化（对外）：NPU 走设备 kernel，其它 device 走等价的 torch 解码
# ---------------------------------------------------------------------------
def _ue8m0_to_float(packed):
    """8x uint16 packed UE8M0 -> 16 float scales (E bits -> 2^(E-127))."""
    e = torch.empty((packed.shape[0], ORI_SCALE_GROUPS), dtype=torch.uint8,
                    device=packed.device)
    e[:, 0::2] = (packed & 0x00FF).to(torch.uint8)
    e[:, 1::2] = (packed >> 8).to(torch.uint8)
    return torch.exp2(e.to(torch.float32) - 127.0)


def decode_ori_records_torch(ori_kv, dtype=torch.bfloat16):
    """[.., 528] uint8 记录 -> [.., 512] bf16/fp16（torch 参考解码）。"""
    shape = ori_kv.shape[:-1]
    flat = ori_kv.reshape(-1, GM_ORI_BYTES)
    data = flat[:, :512].contiguous().view(torch.float8_e4m3fn)
    packed = flat[:, 512:512 + ORI_SCALE_BYTES].contiguous().view(torch.int16)
    scales = _ue8m0_to_float(packed)
    values = data.to(torch.float32).view(-1, ORI_SCALE_GROUPS, ORI_GROUP)
    values = values * scales.unsqueeze(-1)
    return values.reshape(-1, D).to(dtype).view(*shape, D)


def decode_cmp_records_torch(cmp_kv):
    """[.., 288] uint8 记录 -> [.., 512] bf16（torch 参考解码）。"""
    shape = cmp_kv.shape[:-1]
    flat = cmp_kv.reshape(-1, GM_CMP_BYTES)
    packed = flat[:, :CMP_DATA_BYTES].to(torch.int16)
    lut = _fp4_lut(flat.device)
    values = torch.empty((flat.shape[0], D), dtype=torch.float32, device=flat.device)
    values[:, 0::2] = lut[(packed & 0x0F).to(torch.long)]
    values[:, 1::2] = lut[((packed >> 4) & 0x0F).to(torch.long)]
    scales = (flat[:, CMP_DATA_BYTES:CMP_DATA_BYTES + CMP_SCALE_BYTES]
              .contiguous().view(torch.float8_e4m3fn).to(torch.float32))
    values = values.view(-1, CMP_SCALE_GROUPS, CMP_GROUP)
    values = values * scales.unsqueeze(-1)
    return values.reshape(-1, D).to(torch.bfloat16).view(*shape, D)


def decode_ori_records(ori_kv, dtype=torch.bfloat16):
    """[.., 528] uint8 记录 -> [.., 512] bf16/fp16。"""
    if ori_kv.dtype != torch.uint8 or int(ori_kv.shape[-1]) != GM_ORI_BYTES:
        raise ValueError("ori_kv must be uint8 [.., 1, %d] records" % GM_ORI_BYTES)
    if ori_kv.device.type != "npu":
        return decode_ori_records_torch(ori_kv, dtype)
    return _dequant_device(ori_kv, fp4=False, dtype=dtype)


def decode_cmp_records(cmp_kv):
    """[.., 288] uint8 记录 -> [.., 512] bf16。"""
    if cmp_kv.dtype != torch.uint8 or int(cmp_kv.shape[-1]) != GM_CMP_BYTES:
        raise ValueError("cmp_kv must be uint8 [.., 1, %d] records" % GM_CMP_BYTES)
    if cmp_kv.device.type != "npu":
        return decode_cmp_records_torch(cmp_kv)
    return _dequant_device(cmp_kv, fp4=True)


# ---------------------------------------------------------------------------
# 主入口：反量化后走已验证的稠密 bf16 路径
# ---------------------------------------------------------------------------
_INT_LIST_CACHE = {}


def _cached_int_list(t):
    """张量 -> Python int 列表（D2H）。按 (id, _version) 缓存，避免重复同步。"""
    key = _metadata_cache_key(t)
    hit = _INT_LIST_CACHE.get(key)
    if hit is not None and hit[0] is t:
        return hit[1]
    values = [int(v) for v in t.reshape(-1).tolist()]
    if len(_INT_LIST_CACHE) >= 64:
        _INT_LIST_CACHE.clear()
    _INT_LIST_CACHE[key] = (t, values)
    return values


def _cached_int_max(t):
    values = _cached_int_list(t)
    return max(values) if values else 0


def _act_q_max(q, layout_q, cu_seqlens_q, seqused_q):
    """每序列最大 q 行数（走缓存，避免重复 D2H 同步）。"""
    if seqused_q is not None:
        return _cached_int_max(seqused_q)
    if cu_seqlens_q is not None:
        cu = _cached_int_list(cu_seqlens_q)
        return max((cu[i + 1] - cu[i] for i in range(len(cu) - 1)), default=0)
    return int(q.shape[1]) if q.ndim == 4 else 0


def _compact_source(kv, pages):
    """按需取的物理页做 GM gather；无需紧凑时原样返回。"""
    if not pages or not _compact_pages(kv, pages):
        return kv, None
    if torch.npu.is_current_stream_capturing():
        # 图捕获：页表是 host 侧快照，重放时 seq_len 增长会漏掉新页。改为全量
        # 反量化（设备算子会随图重放），块表保持原样。
        return kv, None
    index = torch.tensor(pages, dtype=torch.int64, device=kv.device)
    return kv.index_select(0, index), index


def _gather_plan(kv, pages):
    """预分配紧凑缓冲并返回可重放的 gather（graph capture 安全）。"""
    if not pages or not _compact_pages(kv, pages):
        return kv, None, None
    index = torch.tensor(pages, dtype=torch.int64, device=kv.device)
    buffer = torch.empty(
        (len(pages), *kv.shape[1:]), dtype=kv.dtype, device=kv.device)

    def gather():
        torch.index_select(kv, 0, index, out=buffer)

    gather.storage = (buffer, index)
    return buffer, index, gather


def _compact_records(kv, pages, fp4, dtype=torch.bfloat16):
    """只为真正用到的物理页反量化；返回 (稠密 KV, 是否紧凑)。"""
    source, index = _compact_source(kv, pages)
    dense = decode_cmp_records(source) if fp4 else decode_ori_records(source, dtype)
    return dense, index is not None




def _swa_cmp_zeros(rows, batch, device):
    """纯 SWA 复用 CSA 批量 kernel 时所需的全零压缩侧（按设备缓存、容量只增不减）。"""
    hit = _SWA_CMP_ZERO.get(str(device))
    need_idx = rows * KV_BLOCK
    need_bt = batch
    if (
        hit is None
        or hit[0] < need_idx
        or hit[1] < need_bt + 1
        or hit[5].numel() < rows
    ):
        cap_idx = max(need_idx, 2048 * KV_BLOCK)
        cap_bt = max(need_bt + 1, 256)
        hit = (
            cap_idx, cap_bt,
            torch.zeros((1, KV_BLOCK, 1, GM_CMP_BYTES), dtype=torch.uint8, device=device),
            torch.zeros((cap_bt,), dtype=torch.int32, device=device),
            torch.zeros((cap_idx,), dtype=torch.int32, device=device),
            torch.zeros((cap_idx // KV_BLOCK,), dtype=torch.int32, device=device),
        )
        if len(_SWA_CMP_ZERO) >= 4:
            _SWA_CMP_ZERO.clear()
        _SWA_CMP_ZERO[str(device)] = hit
    _, _, cmp_kv, bt_flat, idx_flat, topk_flat = hit
    return (
        cmp_kv, bt_flat[:batch].view(batch, 1), idx_flat[: need_idx].view(rows, KV_BLOCK),
        topk_flat[:rows].view(rows, 1), bt_flat[:batch], bt_flat[: batch + 1],
    )


def _batch_qspan_info(q, layout_q, cu_seqlens_q, seqused_q):
    """返回 (batch, q_span, rows)；仅当“每序列 q 行数一致”的批量形态成立时返回，否则 None。

    TND：rows=Σq，batch=len(cu_q)-1，q_span=rows/batch，且 cu_q 必须严格等差。
    BSND：q [B,S,N,D]，batch=B，q_span 取 seqused_q（须全相等），rows=batch*q_span。
    """
    if layout_q == "TND":
        if q.ndim != 3 or cu_seqlens_q is None:
            return None
        batch = int(cu_seqlens_q.numel()) - 1
        rows = int(q.shape[0])
        if batch < 1 or rows < 1 or rows % batch:
            return None
        q_span = rows // batch
        cu_list = _cached_int_list(cu_seqlens_q)
        if any(v != i * q_span for i, v in enumerate(cu_list)):
            return None
        return (batch, q_span, rows)
    if layout_q == "BSND":
        if q.ndim != 4 or seqused_q is None:
            return None
        batch = int(q.shape[0])
        used = _cached_int_list(seqused_q)
        if batch < 1 or len(used) != batch or len(set(used)) != 1:
            return None
        q_span = used[0]
        if q_span < 1 or q_span > int(q.shape[1]):
            return None
        return (batch, q_span, batch * q_span)
    return None


def _swa_via_csa_args(
    q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, layout_q, layout_kv, ori_mask_mode,
    cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode, cu_seqlens_q, seqused_q,
    cu_seqlens_ori_kv, seqused_ori_kv,
):
    """纯 SWA（无 cmp）大 T 时，合成 0 长度压缩侧改走 CSA 批量记录 kernel。

    批量 kernel 的 ori 窗口记录流水吞吐更高；压缩侧 topk 长度恒为 0，不参与计算，
    因此结果与 swa kernel 的窗口路径一致。mask0/3（full_ori）实测比稠密路径慢，
    仍保留在稠密反量化路径，不在此放行。
    """
    if cmp_kv is not None or cmp_sparse_indices is not None:
        return None
    if ori_kv is None or ori_kv.dtype != torch.uint8 or not _is_paged_kv_contiguous(ori_kv, "PA_BBND"):
        return None
    if layout_q not in ("TND", "BSND") or layout_kv != "PA_BBND":
        return None
    if ori_sparse_indices is not None:
        return None
    if int(ori_mask_mode) not in (0, 3, 4) or int(cmp_mask_mode) != 0:
        return None
    if int(ori_mask_mode) == 4 and (int(ori_win_right) < 0 or not 0 <= int(ori_win_left) < KV_BLOCK):
        return None
    heads = int(q.shape[1]) if layout_q == "TND" else int(q.shape[2])
    if q.dtype != torch.bfloat16 or heads != 64:
        return None
    if ori_kv.ndim != 4 or int(ori_kv.shape[-1]) != GM_ORI_BYTES or int(ori_kv.shape[-2]) != 1:
        return None
    info = _batch_qspan_info(q, layout_q, cu_seqlens_q, seqused_q)
    if info is None:
        return None
    batch, q_span, rows = info
    if int(ori_mask_mode) == 4 and rows < 32:
        return None
    if int(ori_mask_mode) in (0, 3) and rows < 1:
        return None
    cmp_kv_z, cmp_bt_z, cmp_idx_z, cmp_topk_z, cmp_used_z, cmp_cu_z = _swa_cmp_zeros(rows, batch, q.device)
    if not _batched_csa_ok(
        q, ori_kv, cmp_kv_z, cmp_idx_z, layout_q, layout_kv, int(ori_mask_mode), int(cmp_mask_mode),
        int(ori_win_left), int(ori_win_right), cu_seqlens_q, seqused_q, cu_seqlens_ori_kv,
        seqused_ori_kv,
    ):
        return None
    if not _fused_dequant_ok(
        q, ori_kv, cmp_kv_z, layout_kv, None, cmp_idx_z, int(ori_mask_mode), int(ori_win_left),
        int(topk_value_mode), ori_win_right=int(ori_win_right), batched_decode=True,
    ):
        return None
    return (cmp_kv_z, cmp_bt_z, cmp_idx_z, cmp_topk_z, cmp_used_z, cmp_cu_z)




def _fused_records_ok(
    q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, layout_q, layout_kv, ori_mask_mode,
    cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode, cu_seqlens_q, seqused_q,
    cu_seqlens_ori_kv, seqused_ori_kv,
):
    """528B 记录能否直接喂给 kernels.run 的融合路径（不物化 bf16）。

    融合路径在 CSA（压缩稀疏）+ PA_BBND + 每序列 1.._FUSED_MAX_Q_SPAN 行
    （decode / MTP draft / 短 prefill 块）的形态下支持 528B/288B 记录；
    其他形态仍走本文件的稠密反量化路径，避免错误复用专用 kernel。
    """
    if cmp_kv is None:
        return bool(_ori_records_fused_ok(
            ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, layout_kv, ori_mask_mode,
            ori_win_left, ori_win_right, topk_value_mode,
        ))
    if cmp_sparse_indices is None or ori_sparse_indices is not None:
        return False
    if layout_kv not in ("TND", "BSND", "PA_BBND"):
        return False
    if int(ori_kv.shape[-1]) != GM_ORI_BYTES or int(cmp_kv.shape[-1]) != GM_CMP_BYTES:
        return False
    return bool(_fused_dequant_ok(
        q, ori_kv, cmp_kv, layout_kv, ori_sparse_indices, cmp_sparse_indices, ori_mask_mode,
        ori_win_left, topk_value_mode, ori_win_right=ori_win_right,
    ))


def _record_kwargs(kwargs):
    """融合路径透传所需的 KV/索引/布局参数。"""
    keys = (
        "ori_sparse_indices", "cmp_sparse_indices", "ori_block_table", "cmp_block_table",
        "cu_seqlens_q", "cu_seqlens_ori_kv", "cu_seqlens_cmp_kv", "seqused_q", "seqused_ori_kv",
        "seqused_cmp_kv", "cmp_residual_kv", "ori_topk_length", "cmp_topk_length", "sinks",
        "metadata", "rope_head_dim", "softmax_scale", "cmp_ratio", "ori_mask_mode", "cmp_mask_mode",
        "ori_win_left", "ori_win_right", "layout_q", "layout_kv", "topk_value_mode",
        "return_softmax_lse",
    )
    return {k: kwargs[k] for k in keys if k in kwargs}


def run_records(
    q, quant_mode, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None,
    ori_block_table=None, cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
    cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None, metadata=None,
    rope_head_dim=None, softmax_scale=None, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
    ori_win_left=-1, ori_win_right=-1, layout_q="BSND", layout_kv="BSND", topk_value_mode=1,
    return_softmax_lse=False, return_plan=False,
):
    """528B/288B 记录的 mixed-quant sparse MLA（cmp 可缺省）。"""
    if int(quant_mode) != SUPPORTED_QUANT_MODE:
        raise NotImplementedError("mixed_quant_sparse_flash_mla implements quant_mode=1")
    if ori_kv is None:
        raise ValueError("ori_kv is required")
    topk_value_mode = _validate_record_entry(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata,
        layout_q, layout_kv, topk_value_mode)
    # topk_value_mode=2：索引即物理 KV 行号，稀疏读取由设备侧 constexpr 分支
    # 直接寻址（phys = idx // page_size），无需查块表、无需反查与重映射。
    # 窗口/密集 KV 仍按原块表寻址，两者互不干扰。
    physical_indices = topk_value_mode == 2
    # 融合路径：528B/288B 记录直供 attention kernel 的 L1（组内反量化），
    # 省掉整段 bf16 物化。CSA + PA_BBND 下，每序列 1.._FUSED_MAX_Q_SPAN 行
    # （decode / MTP draft / 短 prefill 块）都可用；
    # 其余形态（非 PA_BBND、无压缩侧、超长 q 等）仍走下面的稠密反量化路径。
    swa_csa = _swa_via_csa_args(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, layout_q, layout_kv,
        ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode, cu_seqlens_q,
        seqused_q, cu_seqlens_ori_kv, seqused_ori_kv,
    )
    if swa_csa is not None:
        _cmp_kv, _cmp_bt, _cmp_idx, _cmp_topk, _cmp_used, _cmp_cu = swa_csa
        return run(
            q, quant_mode, ori_kv=ori_kv, cmp_kv=_cmp_kv, ori_sparse_indices=ori_sparse_indices,
            cmp_sparse_indices=_cmp_idx, ori_block_table=ori_block_table,
            cmp_block_table=_cmp_bt, cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv, cu_seqlens_cmp_kv=_cmp_cu,
            seqused_q=seqused_q, seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=_cmp_used,
            cmp_residual_kv=None, ori_topk_length=ori_topk_length,
            cmp_topk_length=_cmp_topk, sinks=sinks, metadata=metadata,
            rope_head_dim=rope_head_dim, softmax_scale=softmax_scale, cmp_ratio=1,
            ori_mask_mode=ori_mask_mode, cmp_mask_mode=0, ori_win_left=ori_win_left,
            ori_win_right=ori_win_right, layout_q=layout_q, layout_kv=layout_kv,
            topk_value_mode=topk_value_mode, return_softmax_lse=return_softmax_lse,
            return_plan=return_plan,
        )
    if _fused_records_ok(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, layout_q, layout_kv,
        ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode, cu_seqlens_q,
        seqused_q, cu_seqlens_ori_kv, seqused_ori_kv,
    ):
        try:
            return run(
                q, quant_mode, ori_kv=ori_kv, cmp_kv=cmp_kv, ori_sparse_indices=ori_sparse_indices,
                cmp_sparse_indices=cmp_sparse_indices, ori_block_table=ori_block_table,
                cmp_block_table=cmp_block_table, cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_ori_kv=cu_seqlens_ori_kv, cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
                seqused_q=seqused_q, seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=seqused_cmp_kv,
                cmp_residual_kv=cmp_residual_kv, ori_topk_length=ori_topk_length,
                cmp_topk_length=cmp_topk_length, sinks=sinks, metadata=metadata,
                rope_head_dim=rope_head_dim, softmax_scale=softmax_scale, cmp_ratio=cmp_ratio,
                ori_mask_mode=ori_mask_mode, cmp_mask_mode=cmp_mask_mode, ori_win_left=ori_win_left,
                ori_win_right=ori_win_right, layout_q=layout_q, layout_kv=layout_kv,
                topk_value_mode=topk_value_mode, return_softmax_lse=return_softmax_lse,
                return_plan=return_plan,
            )
        except ValueError as exc:
            # 形态未命中批量 decode（bounded/bulk）调度时内核会拒绝 FP4 记录，
            # 此时退回稠密路径，保证任意场景都能算。
            if "bulk prefetch schedule" not in str(exc):
                raise
    # act_q 只用于 mask4 窗口的窄页选择；mask0/3 与稀疏索引路径无需 host 同步。
    act_q = 0
    if (
        ori_sparse_indices is None
        and int(ori_mask_mode) == 4
        and int(ori_win_left) >= 0
    ):
        act_q = _act_q_max(q, layout_q, cu_seqlens_q, seqused_q)
    batch_ids = None
    ori_bt_use = ori_block_table
    # mode=2 物理行号直读要求 KV 第一维是完整物理页池，窗口侧也不能紧凑。
    ori_pages = None if physical_indices else _used_pages(
        ori_kv, layout_kv, seqused_ori_kv, ori_block_table, side="ori",
        mask_mode=int(ori_mask_mode), win_left=int(ori_win_left), win_right=int(ori_win_right),
        act_q=act_q, has_sparse=False, flat_pages=True,
        flat_cu=(cu_seqlens_ori_kv if layout_kv == "TND" else None),
    )
    ori_dense, ori_compact = _compact_records(
        ori_kv, ori_pages, fp4=False, dtype=q.dtype)
    if ori_compact and ori_block_table is not None:
        ori_bt_use = _remap_block_table(ori_block_table, ori_pages, q.device)
    cmp_dense = None
    cmp_compact = False
    cmp_bt_use = cmp_block_table
    if cmp_kv is not None:
        if batch_ids is None:
            batch_ids = _query_batch_ids(q, layout_q, cu_seqlens_q, seqused_q)
        if physical_indices:
            cmp_dense = _decode_indexed(cmp_kv, None, fp4=True)
        else:
            cmp_pages = _sparse_used_pages(
                cmp_sparse_indices, batch_ids, layout_kv, cmp_kv,
                cmp_block_table, int(cmp_kv.shape[1]))
            if cmp_pages is not None:
                cmp_dense, cmp_compact = _compact_records(cmp_kv, cmp_pages, fp4=True)
                if cmp_compact and cmp_block_table is not None:
                    cmp_bt_use = _remap_block_table(
                        cmp_block_table, cmp_pages, q.device)
            else:
                cu_cmp = _kv_offsets(cu_seqlens_cmp_kv, seqused_cmp_kv, layout_kv, q.device)
                cmp_rows = _indexed_rows(
                    cmp_sparse_indices, batch_ids, cmp_kv, cmp_block_table, layout_kv,
                    int(cmp_kv.shape[1]), cu_cmp)
                cmp_dense = _decode_indexed(cmp_kv, cmp_rows, fp4=True)
    # ori 直接输出 q.dtype（fp16 省掉 cast）；cmp(FP4) 仍为 bf16，只在 fp16 时转换。
    if q.dtype != torch.bfloat16:
        if cmp_dense is not None and cmp_dense.dtype != q.dtype:
            cmp_dense = cmp_dense.to(q.dtype)
    return run(
        q, quant_mode, ori_kv=ori_dense, cmp_kv=cmp_dense, ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices, ori_block_table=ori_bt_use,
        cmp_block_table=cmp_bt_use, cu_seqlens_q=cu_seqlens_q, cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv, seqused_q=seqused_q, seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv, cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=ori_topk_length, cmp_topk_length=cmp_topk_length, sinks=sinks,
        metadata=metadata, rope_head_dim=rope_head_dim, softmax_scale=softmax_scale,
        cmp_ratio=cmp_ratio, ori_mask_mode=ori_mask_mode, cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left, ori_win_right=ori_win_right, layout_q=layout_q,
        layout_kv=layout_kv, topk_value_mode=topk_value_mode, return_softmax_lse=return_softmax_lse,
        return_plan=return_plan,
    )


class _PreparedMixedQuantSparseFlashMlaRecords:
    """固定输入的 528B 路径 launch 计划（eager 复用或 graph capture）。

    紧凑页计划在 eager 下最快，但页集合与块表重映射是在 prepare 期按当时的
    seqused/block_table 算好的 Python 快照，图重放出现新页时会漏页。为此
    prepare 期额外构造一份全量页计划：capture 期把它的算子序列录进图，
    replay 随图重放即可读到任意新页。无论走哪份计划，派生 cu_seqlens_* 都在
    launch 前由设备算子原地重算（batch=1 时每个 cu 1 个 copy，否则 1 个
    cumsum），eager 复用与 graph capture/replay 语义一致，不再有"eager 零开销
    但长度陈旧"的分支。

    eager 复用检测到 seqused_* 原地变化时也不再静默：紧凑页计划是 prepare 期
    快照，会漏掉新页，此时改用全量页计划并给出告警。
    """

    def __init__(self, launches, inner, full=None):
        self._launches = launches
        self._inner = inner
        self._full = full
        self.output = inner.output
        self.lse = inner.lse
        self._cu_versions = _cu_version_snapshot(inner._plan)

    def on_current_stream(self):
        return self._inner.on_current_stream()

    def _stale(self):
        return (self._cu_versions is not None
                and _cu_version_snapshot(self._inner._plan) != self._cu_versions)

    def run(self):
        if self._full is not None and (
                torch.npu.is_current_stream_capturing() or self._stale()):
            # capture 期把全量页计划的算子录进图；eager 复用发现长度已变化时
            # 同样走全量页计划，避免 prepare 期页快照静默漏页。
            if not torch.npu.is_current_stream_capturing():
                warnings.warn(
                    "eager reuse: seqused_* 已原地变化，紧凑页计划是 prepare 期"
                    "快照；本次改用全量页计划以免漏页",
                    RuntimeWarning, stacklevel=2)
            full_out = self._full.run()
            # 全量页计划有自己的输出缓冲；拷回公开输出张量，使 runner 在
            # eager / capture / replay 下返回同一对象。
            self.output.copy_(full_out)
            return self.output
        for launch in self._launches:
            launch()
        return self._inner.run()


def prepare_run_records(q, quant_mode, ori_kv=None, cmp_kv=None, **kwargs):
    """编译并绑定 528B 路径的反量化 + 主计算，供 graph capture 复用。"""
    if kwargs.pop("return_plan", False):
        raise ValueError("prepare_run owns the launch plan")
    if ori_kv is None:
        raise ValueError("ori_kv is required")
    layout_q = kwargs.get("layout_q", "BSND")
    layout_kv = kwargs.get("layout_kv", "BSND")
    ori_idx = kwargs.get("ori_sparse_indices")
    cmp_idx = kwargs.get("cmp_sparse_indices")
    topk_mode = _validate_record_entry(
        q, ori_kv, cmp_kv, ori_idx, cmp_idx,
        kwargs.get("ori_block_table"), kwargs.get("cmp_block_table"),
        kwargs.get("cu_seqlens_q"), kwargs.get("cu_seqlens_ori_kv"),
        kwargs.get("cu_seqlens_cmp_kv"), kwargs.get("seqused_q"),
        kwargs.get("seqused_ori_kv"), kwargs.get("seqused_cmp_kv"),
        kwargs.get("cmp_residual_kv"), kwargs.get("ori_topk_length"),
        kwargs.get("cmp_topk_length"),
        kwargs.get("sinks"), kwargs.get("metadata"),
        layout_q, layout_kv, kwargs.get("topk_value_mode", 1))
    # topk_value_mode=2：索引本身是物理行号，设备侧 constexpr 分支直接寻址。
    # 不再需要"物理->逻辑"反查、固定索引缓冲与 replay 期的 remap 小算子；
    # 稠密物化计划仍保持全量页（见 _build 的 no_ori_pages），避免页紧凑改变
    # KV 第一维语义。
    mask = int(kwargs.get("ori_mask_mode", 0))
    swa_csa = _swa_via_csa_args(
        q, ori_kv, cmp_kv, ori_idx, cmp_idx, layout_q, layout_kv, mask,
        int(kwargs.get("cmp_mask_mode", 0)), int(kwargs.get("ori_win_left", -1)),
        int(kwargs.get("ori_win_right", -1)), topk_mode,
        kwargs.get("cu_seqlens_q"), kwargs.get("seqused_q"),
        kwargs.get("cu_seqlens_ori_kv"), kwargs.get("seqused_ori_kv"),
    )
    if swa_csa is not None:
        _cmp_kv, _cmp_bt, _cmp_idx, _cmp_topk, _cmp_used, _cmp_cu = swa_csa
        swa_kw = _record_kwargs(kwargs)
        swa_kw["cmp_sparse_indices"] = _cmp_idx
        swa_kw["cmp_block_table"] = _cmp_bt
        swa_kw["cu_seqlens_cmp_kv"] = _cmp_cu
        swa_kw["seqused_cmp_kv"] = _cmp_used
        swa_kw["cmp_residual_kv"] = None
        swa_kw["cmp_topk_length"] = _cmp_topk
        swa_kw["cmp_ratio"] = 1
        swa_kw["cmp_mask_mode"] = 0
        swa_kw["topk_value_mode"] = topk_mode
        try:
            inner = prepare_run(
                q, quant_mode, ori_kv=ori_kv, cmp_kv=_cmp_kv, **swa_kw,
            )
            return _PreparedMixedQuantSparseFlashMlaRecords([], inner)
        except ValueError as exc:
            if "bulk prefetch schedule" not in str(exc):
                raise
    if _fused_records_ok(
        q, ori_kv, cmp_kv, kwargs.get("ori_sparse_indices"), kwargs.get("cmp_sparse_indices"),
        layout_q, layout_kv, mask, int(kwargs.get("cmp_mask_mode", 0)),
        int(kwargs.get("ori_win_left", -1)), int(kwargs.get("ori_win_right", -1)),
        int(kwargs.get("topk_value_mode", 1)), kwargs.get("cu_seqlens_q"), kwargs.get("seqused_q"),
        kwargs.get("cu_seqlens_ori_kv"), kwargs.get("seqused_ori_kv"),
    ):
        try:
            inner = prepare_run(
                q, quant_mode, ori_kv=ori_kv, cmp_kv=cmp_kv, **_record_kwargs(kwargs))
        except ValueError as exc:
            if "bulk prefetch schedule" not in str(exc):
                raise
        else:
            return inner
    def _build(full_pages):
        """构造一次稠密物化计划。

        full_pages=False：只反量化当前用到的页（eager 快速路径，紧凑 + 块表重映射）。
        full_pages=True ：整表反量化且保持原块表（graph capture 路径）。新页/新块表
                          都落在已物化的全量 KV 里，无需在 replay 时重算页集合。
        返回 (launches, inner, compact)。
        """
        kw = dict(kwargs)
        act_q = 0
        if mask == 4 and int(kw.get("ori_win_left", -1)) >= 0:
            act_q = _act_q_max(
                q, layout_q, kw.get("cu_seqlens_q"), kw.get("seqused_q"))
        # 模式 2 的稀疏索引是物理行号且会随重放原地变化：ori/cmp 两侧都不能
        # 做页紧凑/块表重映射，否则 KV 第一维变成"用到的页"、块表被改写，
        # 物理 slot 语义与窗口寻址同时失真。一律整表反量化。
        no_ori_pages = full_pages or topk_mode == 2
        ori_pages = None if no_ori_pages else _used_pages(
            ori_kv, layout_kv, kw.get("seqused_ori_kv"), kw.get("ori_block_table"), side="ori",
            mask_mode=mask, win_left=int(kw.get("ori_win_left", -1)),
            win_right=int(kw.get("ori_win_right", -1)), act_q=act_q,
            has_sparse=False, flat_pages=True,
            flat_cu=(kw.get("cu_seqlens_ori_kv") if layout_kv == "TND" else None),
        )
        ori_source, ori_index, ori_gather = _gather_plan(ori_kv, ori_pages)
        ori_dense, ori_launch = _dequant_launch(ori_source, fp4=False, dtype=q.dtype)
        launches = [ori_launch] if ori_gather is None else [ori_gather, ori_launch]
        if ori_index is not None and kw.get("ori_block_table") is not None:
            kw["ori_block_table"] = _remap_block_table(
                kw["ori_block_table"], ori_pages, q.device)
        compact = ori_index is not None
        cmp_dense = None
        if cmp_kv is not None:
            cmp_pages = None if (full_pages or topk_mode == 2) else _used_pages(
                cmp_kv, layout_kv, kw.get("seqused_cmp_kv"), kw.get("cmp_block_table"),
                int(kw.get("cmp_ratio", 1)), kw.get("cmp_residual_kv"), side="cmp",
            )
            cmp_source, cmp_index, cmp_gather = _gather_plan(cmp_kv, cmp_pages)
            cmp_dense, cmp_launch = _dequant_launch(cmp_source, fp4=True)
            if cmp_gather is not None:
                launches.append(cmp_gather)
            launches.append(cmp_launch)
            if cmp_index is not None and kw.get("cmp_block_table") is not None:
                kw["cmp_block_table"] = _remap_block_table(
                    kw["cmp_block_table"], cmp_pages, q.device)
            compact = compact or (cmp_index is not None)
        for launch in launches:
            launch()
        # ori 已直接输出 q.dtype；cmp(FP4) 仍为 bf16，fp16 q 时追加 bf16->fp16 拷贝步骤。
        if q.dtype != torch.bfloat16:
            if cmp_dense is not None and cmp_dense.dtype != q.dtype:
                cmp_fp = cmp_dense.to(q.dtype)
                _src = cmp_dense
                launches.append(lambda _s=_src, _d=cmp_fp: _d.copy_(_s))
                cmp_dense = cmp_fp
        inner = prepare_run(
            q, quant_mode, ori_kv=ori_dense, cmp_kv=cmp_dense, **kw)
        return launches, inner, compact

    launches, inner, compact = _build(False)
    if compact:
        # 紧凑计划的页集合/块表重映射是 prepare 期快照，replay 会漏掉新页。
        # 全量页计划在 prepare 期（capture 外）构造完毕，capture 期只把它录进图。
        full_launches, full_inner, _ = _build(True)
        full = _PreparedMixedQuantSparseFlashMlaRecords(full_launches, full_inner)
        return _PreparedMixedQuantSparseFlashMlaRecords(launches, inner, full)
    return _PreparedMixedQuantSparseFlashMlaRecords(launches, inner)
