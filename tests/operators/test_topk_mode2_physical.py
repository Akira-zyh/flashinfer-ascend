"""topk_value_mode=2（物理行号直读）回归。

改造前 run_records / prepare_run_records 把物理行号按 block table 反查成逻辑
位置、再把模式置 1；十余个设备小算子 + prepare 期 remap_launch 在图重放每步
都要执行，且 mode=2 被所有融合/批量路径拒绝。

改造后：稀疏索引即物理 KV 行号，device 侧 constexpr 分支用
``phys = idx // page_size`` 直接寻址；块表仍服务窗口/密集 KV。判据：
- 与 mode=1 逻辑索引（按块表反查后的等价索引）输出完全一致；
- 非恒等块表、ori/cmp 不同 page、-1 无效项均不影响等价性；
- eager / capture / replay 语义一致，capture 内无 JIT 编译，且不再执行反查链；
- 融合记录直供（批量 CSA）与 run 裸调稠密路径都支持 mode=2；
- mode=1 全量回归不受影响（另见 test_catlass_mqsfm.py 等）。
"""
import os

import pytest
import torch

from flashinfer.runtime import get_global_registry
from tests.operators.test_catlass_mqsfm import KERNEL_ID


def _records(n_pages, page, rec_bytes, device, fp4=False):
    """构造每页 payload 不同的 544B/320B 记录，使物理 slot 对输出敏感。"""
    kv = torch.zeros((n_pages, page, 1, rec_bytes), dtype=torch.uint8, device=device)
    r = kv.reshape(-1, rec_bytes)
    if fp4:
        vals = torch.tensor((0x00, 0x11, 0x22, 0x33), dtype=torch.uint8, device=device)
        r[:, :256] = vals[torch.arange(r.shape[0], device=device) % 4][:, None]
        r[:, 256:] = torch.tensor((0x80, 0x3F), dtype=torch.uint8, device=device).repeat(32)
    else:
        vals = torch.tensor([0x30, 0x38, 0x3C, 0x40], dtype=torch.uint8, device=device)
        pg = torch.arange(r.shape[0], device=device) // page
        r[:, :512] = vals[(pg + torch.arange(r.shape[0], device=device) % 4) % 4][:, None]
        r[:, 512:] = torch.tensor((0x80, 0x3F), dtype=torch.uint8, device=device).repeat(16)
    return kv


def _shuffled_table(n, device):
    """非恒等块表：逻辑块 -> 打乱后的物理页（含全部页，保证可逆）。"""
    perm = torch.randperm(n, device=device)
    return perm.to(torch.int32).reshape(1, n), perm.to(torch.int64)


def _case(device, T=4, ori_pages=8, page=16, cmp_pages=4, cmp_page=16,
          topk=64, invalid=8, cmp_ratio=2, ori_mask_mode=4, cmp_mask_mode=3):
    torch.manual_seed(0)
    bf = torch.bfloat16
    q = (torch.randn((T, 64, 512), dtype=torch.float32, device=device) * 0.05).to(bf)
    ori = _records(ori_pages, page, 544, device)
    cmp = _records(cmp_pages, cmp_page, 320, device, fp4=True)
    ori_bt, ori_perm = _shuffled_table(ori_pages, device)
    cmp_bt, cmp_perm = _shuffled_table(cmp_pages, device)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    used_q = torch.tensor([T], dtype=torch.int32, device=device)
    used_ori = torch.tensor([ori_pages * page], dtype=torch.int32, device=device)
    used_cmp = torch.tensor([cmp_pages * cmp_page], dtype=torch.int32, device=device)
    sinks = torch.zeros((64,), dtype=torch.float32, device=device)
    cmp_len = cmp_pages * cmp_page
    phys = torch.randint(0, cmp_len, (T, topk), dtype=torch.int32, device=device)
    phys[:, -invalid:] = -1
    topk_len = torch.full((T,), topk - invalid, dtype=torch.int32, device=device)
    options = dict(
        quant_mode=1, cmp_ratio=cmp_ratio, ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", softmax_scale=None, rope_head_dim=64,
    )
    rec_options = dict(options)
    rec_options.pop("quant_mode")  # _out 以位置参数传 quant_mode
    common = dict(
        cu_seqlens_q=cu_q, seqused_q=used_q, seqused_ori_kv=used_ori,
        seqused_cmp_kv=used_cmp, sinks=sinks, cmp_topk_length=topk_len,
        ori_block_table=ori_bt, cmp_block_table=cmp_bt, **rec_options,
    )
    args = (
        q, ori, cmp, None, phys, ori_bt, cmp_bt,
        cu_q, None, None, used_q, used_ori, used_cmp,
        None, topk_len, None, sinks, None,
    )
    return dict(q=q, ori=ori, cmp=cmp, phys=phys, logical=None, topk_len=topk_len,
                cmp_len=cmp_len, options=options, common=common, args=args,
                cmp_bt=cmp_bt, cmp_page=cmp_page, cmp_pages=cmp_pages,
                ori_perm=ori_perm, cmp_perm=cmp_perm)


def _logical(K, c):
    """物理行号 -> 逻辑位置（仅用于构造 mode=1 参考，不参与被测路径）。"""
    batch = torch.zeros((c["q"].shape[0],), dtype=torch.int32, device=c["q"].device)
    return K._logical_from_physical(
        c["phys"], batch, c["cmp_bt"], c["cmp_page"], c["cmp_pages"])


def _out(K, c, mode, indices=None, entry="records"):
    """走记录入口或 run 裸调；统一返回输出张量。"""
    idx = c["phys"] if indices is None else indices
    if entry == "records":
        ret = K.run_records(
            c["q"], 1, ori_kv=c["ori"], cmp_kv=c["cmp"], cmp_sparse_indices=idx,
            topk_value_mode=mode, **c["common"])
    else:
        dense_ori = K.decode_ori_records_torch(c["ori"])
        dense_cmp = K.decode_cmp_records(c["cmp"])
        opt = dict(c["options"])
        opt.pop("quant_mode")
        ret = K.run(
            c["q"], 1, ori_kv=dense_ori, cmp_kv=dense_cmp,
            cmp_sparse_indices=idx, ori_block_table=c["args"][5],
            cmp_block_table=c["cmp_bt"], cu_seqlens_q=c["args"][7],
            seqused_q=c["args"][10], seqused_ori_kv=c["args"][11],
            seqused_cmp_kv=c["args"][12], cmp_topk_length=c["topk_len"],
            sinks=c["args"][16], topk_value_mode=mode, **opt)
    torch.npu.synchronize()
    return ret[0] if isinstance(ret, tuple) else ret


def _clear(K):
    for name in ("_EXECUTOR_CACHE", "_LAUNCH_PLAN", "_CU_CACHE", "_INT_LIST_CACHE",
                 "_PAGE_CACHE", "_REMAP_CACHE"):
        getattr(K, name).clear()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("page,cmp_page,cmp_ratio,T,mask", [
    (16, 16, 2, 4, (4, 3)),
    (16, 32, 2, 4, (4, 3)),   # ori/cmp 不同 page
    (32, 16, 1, 4, (4, 3)),
    (16, 16, 2, 1, (4, 3)),   # T=1
    (16, 16, 2, 4, (3, 3)),   # ori_mask_mode=3
])
def test_mode2_matches_mode1_logical(page, cmp_page, cmp_ratio, T, mask, monkeypatch):
    """物理直读与逻辑索引（反查后）结果必须完全一致，且对索引敏感。"""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    c = _case(device, T=T, page=page, cmp_page=cmp_page, cmp_ratio=cmp_ratio,
              ori_mask_mode=mask[0], cmp_mask_mode=mask[1])
    logical = _logical(K, c)
    out2 = _out(K, c, 2)
    out1 = _out(K, c, 1, logical)
    diff = (out2.float() - out1.float()).abs().max().item()
    assert diff < 1e-6, f"mode=2 与 mode=1 逻辑参考不一致: {diff}"
    assert bool(torch.isfinite(out2).all().item())
    assert out2.dtype == c["q"].dtype and out2.shape == c["q"].shape
    # 物理索引变化必须反映到输出（防止固化 plan 空跑）
    changed = c["phys"].clone()
    changed[:, :1] = (changed[:, :1] + 7) % c["cmp_len"]
    out3 = _out(K, c, 2, changed)
    assert not torch.equal(out3, out2), "物理索引变化未反映到输出"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mode2_no_remap_and_constexpr_isolation(monkeypatch):
    """mode=2 不执行反查链，且 mode=1/2 各编译一份 executor。"""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    _clear(K)
    c = _case(device)
    logical = _logical(K, c)

    calls = [0]
    orig = K._logical_from_physical

    def spy(*a, **kw):
        calls[0] += 1
        return orig(*a, **kw)

    K._logical_from_physical = spy
    try:
        _out(K, c, 2)
    finally:
        K._logical_from_physical = orig
    assert calls[0] == 0, "mode=2 仍执行了物理->逻辑反查"

    n2 = len(K._EXECUTOR_CACHE)
    assert n2 > 0, "mode=2 未编译 kernel"
    # const_args 含 mode，mode=1 必须单独编译一份，不能复用 mode=2 的 executor
    _out(K, c, 1, logical)
    assert len(K._EXECUTOR_CACHE) > n2, "mode=1 复用了 mode=2 的编译结果（缓存未按 mode 隔离）"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mode2_graph_replay_dynamic_physical_indices(monkeypatch):
    """图重放：原地更新物理索引后输出随之变化，capture 内无编译/无反查。"""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    c = _case(device)
    runner = get_global_registry().get(KERNEL_ID).runner
    opt = dict(c["options"])
    opt["topk_value_mode"] = 2
    args = c["args"]

    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        _clear(K)
        prepared = runner.prepare(*args, **opt)
        # 物理模式不应再挂 remap_launch（旧实现的十余个反查小算子）
        launches = getattr(prepared, "_launches", None)
        assert launches is None or all(
            "remap" not in getattr(f, "__name__", "") for f in launches
        ), "prepare 仍挂载物理->逻辑 remap"

        compiled, remaps = [], [0]
        orig_compile, orig_remap = K.tla.compile, K._logical_from_physical

        def compile_spy(fn, *a, **kw):
            compiled.append(getattr(fn, "__name__", str(fn)))
            return orig_compile(fn, *a, **kw)

        def remap_spy(*a, **kw):
            remaps[0] += 1
            return orig_remap(*a, **kw)

        K.tla.compile = compile_spy
        K._logical_from_physical = remap_spy
        try:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
                captured = runner(*args, **opt)
            stream.synchronize()
        finally:
            K.tla.compile = orig_compile
            K._logical_from_physical = orig_remap
        assert not compiled, "capture 内触发了 JIT 编译"
        assert remaps[0] == 0, "capture/replay 仍执行了物理->逻辑反查"
        assert captured is prepared.output, "capture 输出张量身份发生变化"
        cap = captured.clone()

        # 原地更新同一物理索引对象（runner._matching 仍命中旧 plan）。
        # 参考取同一 prepare plan 的 eager 执行，避免跨路径全局 scratch 干扰
        # （run_records 与 prepare 两条路径在 mode=1 下也有 bf16 级固有差异）。
        new_phys = (c["phys"].clone() + 11) % c["cmp_len"]
        new_phys[:, -8:] = -1
        c["phys"].copy_(new_phys)
        eager = runner(*args, **opt)
        stream.synchronize()
        ref = eager.clone()
        graph.replay()
        stream.synchronize()
        replay = captured.clone()

    sensitive = (ref.float() - cap.float()).abs().max().item()
    assert sensitive > 0, "数据对新物理索引不敏感，判据无效"
    diff = (replay.float() - ref.float()).abs().max().item()
    assert diff < 1e-6, f"物理索引图重放结果陈旧: max_diff={diff}"
    assert bool(torch.isfinite(replay).all().item())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mode2_batched_csa_and_dense_run(monkeypatch):
    """批量 CSA 记录直供路径与 run 裸调稠密路径都支持物理直读。"""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    _clear(K)
    # T=256 / page=128 / cmp_ratio=2 / heads=64 / sinks：目标 CSA 形态
    c = _case(device, T=256, ori_pages=16, page=128, cmp_pages=8, cmp_page=128,
              topk=512, invalid=0)
    logical = _logical(K, c)
    out2 = _out(K, c, 2)
    assert bool(torch.isfinite(out2).all().item())
    assert any(
        key[0] == id(K.sparse_flash_mla_csa_batched_kernel)
        for key in K._EXECUTOR_CACHE
    ), "mode=2 未进入批量 CSA 记录直供 kernel"
    out1 = _out(K, c, 1, logical)
    assert (out2.float() - out1.float()).abs().max().item() < 1e-6

    # run 裸调（dense KV）不再抛 NotImplementedError
    c2 = _case(device, T=4, page=16, cmp_page=16, topk=64, invalid=8)
    logical2 = _logical(K, c2)
    d2 = _out(K, c2, 2, entry="run")
    d1 = _out(K, c2, 1, logical2, entry="run")
    assert (d2.float() - d1.float()).abs().max().item() < 1e-6


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mode2_ori_sparse_indices_os_route(monkeypatch):
    """ori 侧稀疏索引（OS 路由，544B 记录直供）也必须支持物理直读。"""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    c = _case(device, T=4, ori_pages=8, page=16, topk=64, invalid=8)
    ori_len = c["args"][1].shape[0] * c["args"][1].shape[1]
    phys = torch.randint(0, ori_len, (4, 64), dtype=torch.int32, device=device)
    phys[:, -8:] = -1
    batch = torch.zeros((4,), dtype=torch.int32, device=device)
    logical = K._logical_from_physical(
        phys, batch, c["args"][5], 16, c["args"][1].shape[0])
    topk_len = torch.full((4,), 56, dtype=torch.int32, device=device)
    kw = dict(
        cu_seqlens_q=c["args"][7], seqused_q=c["args"][10],
        seqused_ori_kv=c["args"][11], sinks=c["args"][16],
        ori_block_table=c["args"][5], ori_topk_length=topk_len,
        cmp_ratio=1, ori_mask_mode=4, cmp_mask_mode=0,
        ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
        softmax_scale=None, rope_head_dim=64,
    )

    def call(mode, idx):
        ret = K.run_records(c["q"], 1, ori_kv=c["ori"], ori_sparse_indices=idx,
                            topk_value_mode=mode, **kw)
        torch.npu.synchronize()
        return ret[0] if isinstance(ret, tuple) else ret

    out2 = call(2, phys)
    out1 = call(1, logical)
    assert bool(torch.isfinite(out2).all().item())
    assert (out2.float() - out1.float()).abs().max().item() < 1e-6
    changed = phys.clone()
    changed[:, :1] = (changed[:, :1] + 7) % ori_len
    assert not torch.equal(call(2, changed), out2), "ori 物理索引变化未反映到输出"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mode2_constraints_and_invalid_indices(monkeypatch):
    """非法组合必须显式报错；-1 / 越界项不得触发异常或 NaN。"""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    c = _case(device)

    with pytest.raises((ValueError, NotImplementedError)):
        bad = dict(c["common"])
        bad.update(layout_q="BSND", layout_kv="BSND")
        K.run_records(c["q"], 1, ori_kv=c["ori"], cmp_kv=c["cmp"],
                      cmp_sparse_indices=c["phys"], topk_value_mode=2, **bad)
    with pytest.raises(ValueError, match="requires sparse indices"):
        K.run_records(c["q"], 1, ori_kv=c["ori"], cmp_kv=c["cmp"],
                      topk_value_mode=2, **c["common"])
    with pytest.raises(ValueError, match="must be 1 or 2"):
        K.run_records(c["q"], 1, ori_kv=c["ori"], cmp_kv=c["cmp"],
                      cmp_sparse_indices=c["phys"], topk_value_mode=3, **c["common"])

    # 主线契约：[topk_length, K) 为无效区，可填 -1 或任意值，kernel 不读取。
    # 有效区内 -1 由 device 侧跳过；越界值只放在无效区，不得触发异常/NaN。
    idx = c["phys"].clone()
    idx[:, 0] = -1
    idx[:, -1] = c["cmp_len"] * 4 + 3
    out = _out(K, c, 2, idx)
    assert bool(torch.isfinite(out).all().item()), "无效/越界物理索引导致 NaN/Inf"
