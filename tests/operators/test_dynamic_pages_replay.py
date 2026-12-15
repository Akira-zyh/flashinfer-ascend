"""Regression: 动态页集合 + seqused_* 原地递增后的 graph replay 不得漏页。

prepare_run_records 的紧凑页计划把页集合 / 块表重映射在 prepare 期固化成
Python 快照；若直接用于 ACLGraph，重放出现新页时 gather 不会更新、重映射
块表把新页写成 -1，得到捕获时的旧结果。修复后 prepare 期额外构造一份全量页
计划（整表反量化 + 原块表），capture 期把它录进图，eager 仍走紧凑快路径。

判据：初始 seqused_ori_kv=128 只用到物理页 0；replay 前原地递增到 257，
物理页 1/2 的 KV payload 与页 0 不同，故输出对页集合强敏感。
"""
import os

import pytest
import torch

from flashinfer.runtime import get_global_registry
from tests.operators.test_catlass_mqsfm import KERNEL_ID


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_dynamic_page_set_replay_reads_new_pages(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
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
    # 合法 E4M3 编码：0x30=0.5, 0x38=1.0, 0x3C=1.5, 0x40=2.0，按物理页变化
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
        """独立稠密路径，不受 prepare 期页快照影响。"""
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
        full = getattr(prepared, "_full", None)
        assert full is not None, "紧凑页计划未配套全量页计划"
        # eager 快路径仍做页紧凑；全量页计划只做整表反量化（无 gather）
        assert len(prepared._launches) > len(full._launches)

        # eager 复用路径必须执行 cu 重算（graph/eager 语义统一）
        # 观测 launch plan 的固有步骤本身，而不是某个具体算子：cu 重算在
        # batch==1 时走 copy_（cumsum 退化为恒等），batch>1 时走 cumsum。
        # 语义要求是"每次 launch 都从原地更新的 seqused 重算"，故 spy 这一步。
        calls = [0]
        orig_replay = K._record_cu_replay

        def replay_spy(cu_replay):
            calls[0] += 1
            return orig_replay(cu_replay)

        K._record_cu_replay = replay_spy
        try:
            prepared.run()
            stream.synchronize()
        finally:
            K._record_cu_replay = orig_replay
        assert calls[0] > 0, "eager 复用未执行 cu 重算，仍会读到旧长度"

        # 纯 eager 递增长度的端到端判据见 test_eager_reuse_cu_rebuild.py，
        # 放在本函数前段会通过共享 scratch 污染 capture 参考，故独立成例。

        compiled = []
        orig_compile = K.tla.compile

        def compile_spy(fn, *a, **kw):
            compiled.append(getattr(fn, "__name__", str(fn)))
            return orig_compile(fn, *a, **kw)

        K.tla.compile = compile_spy
        try:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
                captured = runner(*args, **options)
            stream.synchronize()
        finally:
            K.tla.compile = orig_compile
        assert not compiled, "capture 内触发了 JIT 编译"
        assert captured is prepared.output, "capture 输出张量身份发生变化"

        cap128 = captured.clone()
        ref128 = eager_ref()
        # 原地递增同一 tensor 对象（runner._matching 仍为真）
        used_ori.add_(129)
        ref257 = eager_ref()
        graph.replay()
        stream.synchronize()
        replay = captured.clone()

        assert (ref128.float() - cap128.float()).abs().max().item() < 1e-6
        sensitive = (ref257.float() - ref128.float()).abs().max().item()
        assert sensitive > 0, "数据对页集合不敏感，判据无效"
        leaked = (replay.float() - cap128.float()).abs().max().item()
        assert leaked > 0, "replay 未读到新页（仍是捕获时的结果）"
        diff = (replay.float() - ref257.float()).abs().max().item()
        assert diff < 1e-6, f"动态页集合图重放漏页: max_diff={diff}"
