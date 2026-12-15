"""快速复验：eager 复用 launch plan 时派生 cu 不得是固化的旧常量。

同事复验反馈的四个点在这里给出最小可复现判据：
1. graph/eager 语义一致：_build_cu 对 seqused_* 派生恒返回设备侧活缓冲；
2. 不静默复用陈旧 plan：launch 前重算是固有步骤，原地递增立即生效；
3. 文档与实现一致：不再声称 eager 复用"零额外算子且长度正确"；
4. 省下的开销很小：不再为省 3 个 batch 级小算子而走 torch.tensor(acc) 常量。

端到端判据见 test_seqused_replay_fix.py / test_dynamic_pages_replay.py，
本文件另给出不建图、纯 eager 复用的复现例。
"""
import os

import pytest
import torch


@pytest.mark.requires_soc("Ascend950")
def test_eager_cu_buffer_is_live_and_recomputed():
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )

    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    K._CU_CACHE.clear()

    used = torch.tensor([128, 64], dtype=torch.int32, device=device)
    t, acc = K._build_cu(None, used, 2, None, device)
    assert t.device.type == "npu", "派生 cu 必须是设备侧缓冲"
    assert acc == [0, 128, 192], "host 侧前缀和用于 tiling，保持可用"

    # 与 launch plan 收集 cu_replay 的方式一致
    cu_replay = [(t, used.reshape(-1))]
    K._record_cu_replay(cu_replay)
    torch.npu.synchronize()
    assert t.tolist() == [0, 128, 192]

    # 原地递增同一 seqused 对象：eager 复用 plan 不应读到旧长度
    used.add_(1)
    K._record_cu_replay(cu_replay)
    torch.npu.synchronize()
    assert t.tolist() == [0, 129, 194], "cu 被固化成常量，eager 复用读到旧长度"

    # 陈旧检测钩子在 plan 上可用
    plan = (None, None, None, None, cu_replay)
    assert K._cu_version_snapshot(plan) is not None


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_eager_reuse_after_inplace_length_change(monkeypatch):
    """不建图：复用 prepared 时原地递增 seqused，不得静默用旧长度/旧页集合。

    判据：物理页 1/2 的 KV payload 与页 0 不同；128 -> 257 后输出必须变化，
    且与独立稠密 eager 参考完全一致。旧实现里 eager 复用既不重算 cu、
    也不更新紧凑页计划，会得到 128 的旧结果且没有任何提示。
    """
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.runtime import get_global_registry
    from tests.operators.test_catlass_mqsfm import KERNEL_ID
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )

    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    torch.manual_seed(0)
    bf = torch.bfloat16
    n_pages, page_size = 4, 128

    q = (torch.randn((4, 64, 512), dtype=torch.float32, device=device) * 0.05).to(bf)
    ori_kv = torch.zeros((n_pages, page_size, 1, 544), dtype=torch.uint8, device=device)
    records = ori_kv.reshape(-1, 544)
    vals = torch.tensor([0x30, 0x38, 0x3C, 0x40], dtype=torch.uint8, device=device)
    page = torch.arange(records.shape[0], device=device) // page_size
    records[:, :512] = vals[page % 4][:, None]
    records[:, 512:] = torch.tensor(
        (0x80, 0x3F), dtype=torch.uint8, device=device).repeat(16)
    ori_table = torch.arange(n_pages, dtype=torch.int32, device=device).reshape(1, n_pages)
    cu_q = torch.tensor([0, 4], dtype=torch.int32, device=device)
    used_q = torch.tensor([4], dtype=torch.int32, device=device)
    used_ori = torch.tensor([128], dtype=torch.int32, device=device)
    sinks = torch.zeros((64,), dtype=torch.float32, device=device)
    args = (
        q, ori_kv, None, None, None, ori_table, None,
        cu_q, None, None, used_q, used_ori, None,
        None, None, None, sinks, None,
    )
    options = dict(
        quant_mode=1, cmp_ratio=1, ori_mask_mode=4, cmp_mask_mode=0,
        ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
        softmax_scale=None, rope_head_dim=64, topk_value_mode=1,
    )
    dense_options = dict(options)
    dense_options.pop("quant_mode")

    def clear_caches():
        K._EXECUTOR_CACHE.clear()
        K._LAUNCH_PLAN.clear()
        K._CU_CACHE.clear()
        K._INT_LIST_CACHE.clear()
        K._PAGE_CACHE.clear()
        K._REMAP_CACHE.clear()

    def eager_ref():
        """独立稠密路径，不复用 prepared 的 plan / 页快照。"""
        K._LAUNCH_PLAN.clear()
        K._CU_CACHE.clear()
        K._INT_LIST_CACHE.clear()
        dense = K.decode_ori_records_torch(ori_kv)
        out, _ = K.run(
            q, 1, ori_kv=dense, ori_block_table=ori_table,
            cu_seqlens_q=cu_q, seqused_q=used_q, seqused_ori_kv=used_ori,
            sinks=sinks, **dense_options,
        )
        torch.npu.synchronize()
        return out.clone()

    runner = get_global_registry().get(KERNEL_ID).runner
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        clear_caches()
        prepared = runner.prepare(*args, **options)
        out128 = prepared.run().clone()
        stream.synchronize()

        calls = [0]
        orig_replay = K._record_cu_replay

        def spy(cu_replay):
            calls[0] += 1
            return orig_replay(cu_replay)

        used_ori.add_(129)
        K._record_cu_replay = spy
        try:
            with pytest.warns(RuntimeWarning, match="eager reuse"):
                out257 = prepared.run().clone()
            stream.synchronize()
        finally:
            K._record_cu_replay = orig_replay
        assert calls[0] > 0, "eager 复用未执行 launch 内的 cu 重算"

        # 参考计算放最后，避免独立稠密路径的共享 scratch 污染 prepared 的 plan
        ref257 = eager_ref()
        diff = (out257.float() - ref257.float()).abs().max().item()
        assert (out257.float() - out128.float()).abs().max().item() > 0, (
            "eager 复用递增长度后输出未变化，仍是旧长度/旧页集合")
        assert diff < 1e-6, f"eager 复用递增长度后结果陈旧: max_diff={diff}"
