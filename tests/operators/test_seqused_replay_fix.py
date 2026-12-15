"""Regression: seqused_* 原地递增后的 graph replay 与 eager 复用都要读到新长度。

约束（修复后）：
- cu 重算是 launch plan（plan[0]）的固有步骤，eager / capture / replay 语义一致；
  旧实现只在 capture 期插入重算，eager 复用静默读到 prepare 时固化的旧长度。
- runner（Prepared.run）与 attention_run 命中 plan 两条路径共用同一份 launch；
- 无法从 NPU seqused_* 重算时明确报错/告警，不静默复用陈旧 plan；
- capture 内不得触发 tla.compile。
"""
import os

import pytest
import torch

from flashinfer.runtime import get_global_registry
from tests.operators.test_catlass_mqsfm import KERNEL_ID, _device_arguments_records


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_seqused_inplace_increment_replay_rebuilds_cu(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )

    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    runner = get_global_registry().get(KERNEL_ID).runner
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        args, options = _device_arguments_records(device)
        prepared = runner.prepare(*args, **options)
        inner = getattr(prepared, "_inner", prepared)
        plan = inner._plan
        assert len(plan) == 5 and plan[4], "cu_replay 未挂到 launch plan"

        # eager 复用路径必须执行 cu 重算（与 graph 语义一致，不再零开销走旧常量）
        calls = [0]
        orig_cumsum = torch.cumsum

        def spy(*a, **kw):
            calls[0] += 1
            return orig_cumsum(*a, **kw)

        torch.cumsum = spy
        try:
            prepared.run()
            stream.synchronize()
        finally:
            torch.cumsum = orig_cumsum
        assert calls[0] > 0, "eager 复用未执行 cu 重算，仍会静默读到旧长度"

        dst, used = plan[4][0]
        cu_before = dst.tolist()

        # 无图 eager 复用：原地递增同一 seqused 对象后，launch 必须读到新长度，
        # 且不得静默（版本变化要告警）。
        args[11].add_(1)
        with pytest.warns(RuntimeWarning):
            prepared.run()
        stream.synchronize()
        plan[0]()  # 紧凑计划的 launch，内含 _record_cu_replay
        stream.synchronize()
        expect_eager = [0]
        for value in used.tolist():
            expect_eager.append(expect_eager[-1] + value)
        assert dst.tolist() == expect_eager, "eager 复用读到陈旧 cu"
        assert dst.tolist() != cu_before
        args[11].add_(-1)
        plan[0]()
        stream.synchronize()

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
        assert captured is prepared.output

        # 原地递增 seqused_ori_kv：tensor 对象不变（runner._matching 仍为真）
        args[11].add_(1)
        graph.replay()
        stream.synchronize()

        expect = [0]
        for value in used.tolist():
            expect.append(expect[-1] + value)
        assert dst.tolist() != cu_before, "replay 未重算 cu（仍是捕获时的长度）"
        assert dst.tolist() == expect, "replay 的 cu 与 seqused 不一致"
