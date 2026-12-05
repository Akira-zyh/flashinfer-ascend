"""Route mixed-quant sparse MLA and check the reviewed CATLASS contract."""

import pytest

from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    dispatch,
    get_global_registry,
)
from flashinfer.npu import graph_requirements
from tests.production_inventory import SMOKE_SIGNATURES


OP = "ascendc.mixed_quant_sparse_flash_mla_catlass"
KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla_catlass/Ascend950"


def test_catlass_explicit_selection_keeps_hardware_gate(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    monkeypatch.delenv("FLASHINFER_NPU_DISPATCH_ORDER", raising=False)
    monkeypatch.setenv("FLASHINFER_NPU_TUNING_DB", "")
    signature = SMOKE_SIGNATURES[KERNEL_ID]
    hardware = HardwareSignature("Ascend950", 32)
    selected = dispatch(signature, hardware, backend="catlass_dsl")
    assert selected.kernel_id == KERNEL_ID
    assert selected.backend == Backend.CATLASS_DSL and selected.stack_id == "catlass_dsl"
    descriptor = get_global_registry().get(KERNEL_ID)
    assert descriptor.compile_mode == CompileMode.JIT
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert graph_requirements(KERNEL_ID) == (GraphCapability.CAPTURE_SAFE, ())

    for soc in ("Ascend910B", "Ascend910C"):
        with pytest.raises(DispatchError, match="catlass_dsl"):
            dispatch(signature, HardwareSignature(soc, 32), backend="catlass_dsl")
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(DispatchError, match="FLASHINFER_NPU_JIT_DISABLE"):
        dispatch(signature, hardware, backend="catlass_dsl")


def _arguments(heads=64, record_bytes=320, ratio=2):
    import torch

    meta = dict(device="meta")
    return dict(
        q=torch.empty((32, heads, 512), dtype=torch.bfloat16, **meta),
        ori_kv=torch.empty((1, 128, 1, 608), dtype=torch.uint8, **meta),
        cmp_kv=torch.empty((1, 128, 1, record_bytes), dtype=torch.uint8, **meta),
        ori_sparse_indices=None,
        cmp_sparse_indices=torch.empty((32, 512), dtype=torch.int32, **meta),
        ori_block_table=torch.empty((1, 64), dtype=torch.int32, **meta),
        cmp_block_table=torch.empty((1, 32), dtype=torch.int32, **meta),
        cu_seqlens_q=torch.empty((2,), dtype=torch.int32, **meta),
        cu_seqlens_ori_kv=None,
        cu_seqlens_cmp_kv=None,
        seqused_q=torch.empty((1,), dtype=torch.int32, **meta),
        seqused_ori_kv=None,
        seqused_cmp_kv=torch.empty((1,), dtype=torch.int32, **meta),
        cmp_residual_kv=None,
        ori_topk_length=None,
        cmp_topk_length=None,
        sinks=torch.empty((heads,), dtype=torch.float32, **meta),
        metadata=None,
        cmp_ratio=ratio,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
    )


def test_metadata_contract_accepts_reviewed_scenario():
    from flashinfer.operators.attention.mixed_quant_sparse_flash_mla_catlass.operator import (
        metadata_reason,
    )

    assert metadata_reason(**_arguments()) == "supported"


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(heads=32), "q [T, 64, 512]"),
        (dict(record_bytes=608), "320-byte records"),
        (dict(ratio=4), "cmp_ratio"),
    ],
)
def test_metadata_contract_rejects_unsupported_metadata(change, reason):
    from flashinfer.operators.attention.mixed_quant_sparse_flash_mla_catlass.operator import (
        metadata_reason,
    )

    assert reason in metadata_reason(**_arguments(**change))


def _device_arguments(device):
    import torch

    batch = 8
    q = torch.zeros((32, 64, 512), dtype=torch.bfloat16, device=device)
    ori_kv = torch.zeros((16, 128, 1, 608), dtype=torch.uint8, device=device)
    records = ori_kv.reshape(-1, 608)
    records[:, :512] = 0x38
    records[:, 576:] = torch.tensor(
        (0x80, 0x3F), dtype=torch.uint8, device=device
    ).repeat(16)
    cmp_kv = torch.zeros((8, 128, 1, 320), dtype=torch.uint8, device=device)
    cmp_indices = torch.zeros((32, 512), dtype=torch.int32, device=device)
    ori_table = torch.arange(16, dtype=torch.int32, device=device).reshape(
        8, 2
    ).repeat(1, 32)
    cmp_table = torch.arange(8, dtype=torch.int32, device=device)[:, None].repeat(
        1, 32
    )
    cu_seqlens_q = torch.arange(0, 33, 4, dtype=torch.int32, device=device)
    seqused_q = torch.full((batch,), 4, dtype=torch.int32, device=device)
    seqused_ori_kv = torch.full((batch,), 131, dtype=torch.int32, device=device)
    seqused_cmp_kv = torch.full((batch,), 128, dtype=torch.int32, device=device)
    sinks = torch.zeros((64,), dtype=torch.float32, device=device)
    args = (
        q, ori_kv, cmp_kv, None, cmp_indices, ori_table, cmp_table,
        cu_seqlens_q, None, None, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        None, None, None, sinks, None,
    )
    options = dict(
        quant_mode=1,
        cmp_ratio=2,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=None,
        rope_head_dim=64,
        topk_value_mode=1,
    )
    return args, options


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_graph_capture_replay_matches_eager(monkeypatch):
    import os

    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device(
        "npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    )
    torch.npu.set_device(device)
    runner = get_global_registry().get(KERNEL_ID).runner
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        args, options = _device_arguments(device)
        prepared = runner.prepare(*args, **options)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(
            graph, stream=stream, auto_dispatch_capture=False
        ):
            captured = runner(*args, **options)
        stream.synchronize()
        assert captured is prepared.output
        baseline = captured.clone()

        args[0].fill_(1)
        graph.replay()
        stream.synchronize()
        assert not torch.equal(captured, baseline)

        replay = captured.clone()
        graph.replay()
        stream.synchronize()
        assert torch.equal(captured, replay)
