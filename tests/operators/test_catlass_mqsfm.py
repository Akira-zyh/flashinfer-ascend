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


def _arguments(heads=64, ori_bytes=544, cmp_bytes=320, ratio=4, sinks=True):
    import torch

    meta = dict(device="meta")
    return dict(
        q=torch.empty((32, heads, 512), dtype=torch.bfloat16, **meta),
        ori_kv=torch.empty((1, 128, 1, ori_bytes), dtype=torch.uint8, **meta),
        cmp_kv=(
            None if cmp_bytes is None
            else torch.empty((1, 128, 1, cmp_bytes), dtype=torch.uint8, **meta)
        ),
        ori_sparse_indices=None,
        cmp_sparse_indices=(
            None if cmp_bytes is None
            else torch.empty((32, 512), dtype=torch.int32, **meta)
        ),
        ori_block_table=torch.empty((1, 64), dtype=torch.int32, **meta),
        cmp_block_table=(
            None if cmp_bytes is None
            else torch.empty((1, 32), dtype=torch.int32, **meta)
        ),
        cu_seqlens_q=torch.empty((2,), dtype=torch.int32, **meta),
        cu_seqlens_ori_kv=None,
        cu_seqlens_cmp_kv=None,
        seqused_q=torch.empty((1,), dtype=torch.int32, **meta),
        seqused_ori_kv=torch.empty((1,), dtype=torch.int32, **meta),
        seqused_cmp_kv=(
            None if cmp_bytes is None
            else torch.empty((1,), dtype=torch.int32, **meta)
        ),
        cmp_residual_kv=None,
        ori_topk_length=None,
        cmp_topk_length=None,
        sinks=(
            torch.empty((heads,), dtype=torch.float32, **meta) if sinks else None
        ),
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


def test_metadata_contract_accepts_causal_cmp_with_window():
    """真实 CSA 组合：滑窗原始侧(4) + causal 压缩侧(3) 必须被公共入口放行。"""
    from flashinfer.operators.attention.mixed_quant_sparse_flash_mla_catlass.operator import (
        metadata_reason,
    )

    assert metadata_reason(**_arguments(), cmp_mask_mode=3) == "supported"


@pytest.mark.parametrize("heads", [1, 4, 64, 128])
def test_metadata_contract_accepts_head_range(heads):
    from flashinfer.operators.attention.mixed_quant_sparse_flash_mla_catlass.operator import (
        metadata_reason,
    )

    assert metadata_reason(**_arguments(heads=heads)) == "supported"


def test_metadata_contract_accepts_optional_cmp():
    from flashinfer.operators.attention.mixed_quant_sparse_flash_mla_catlass.operator import (
        metadata_reason,
    )

    args = _arguments(cmp_bytes=None, sinks=False)
    assert metadata_reason(**args) == "supported"
    args["cmp_sparse_indices"] = args["ori_kv"].new_empty(0)
    assert "compressed sparse indices require compressed KV" in metadata_reason(**args)


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(heads=129), "1..128 query heads"),
        (dict(ori_bytes=641), "544-byte"),
        (dict(ratio=0), "cmp_ratio must be positive"),
        (dict(sinks=False, cmp_bytes=None), "supported"),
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
    ori_kv = torch.zeros((16, 128, 1, 544), dtype=torch.uint8, device=device)
    records = ori_kv.reshape(-1, 544)
    records[:, :512] = 0x38
    records[:, 512:] = torch.tensor(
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


def _device_arguments_records(device):
    """544B ori + 无 cmp 的 SWA mask4 decode（4 行/序列）。"""
    import torch

    batch = 8
    q = torch.zeros((32, 64, 512), dtype=torch.bfloat16, device=device)
    ori_kv = torch.zeros((16, 128, 1, 544), dtype=torch.uint8, device=device)
    records = ori_kv.reshape(-1, 544)
    records[:, :512] = 0x38
    records[:, 512:] = torch.tensor(
        (0x80, 0x3F), dtype=torch.uint8, device=device
    ).repeat(16)
    ori_table = torch.arange(16, dtype=torch.int32, device=device).reshape(
        8, 2
    ).repeat(1, 32)
    cu_seqlens_q = torch.arange(0, 33, 4, dtype=torch.int32, device=device)
    seqused_q = torch.full((batch,), 4, dtype=torch.int32, device=device)
    seqused_ori_kv = torch.full((batch,), 131, dtype=torch.int32, device=device)
    sinks = torch.zeros((64,), dtype=torch.float32, device=device)
    args = (
        q, ori_kv, None, None, None, ori_table, None,
        cu_seqlens_q, None, None, seqused_q, seqused_ori_kv, None,
        None, None, None, sinks, None,
    )
    options = dict(
        quant_mode=1,
        cmp_ratio=1,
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
def test_records_match_dense_decode(monkeypatch):
    """544B 记录经设备反量化后应与 torch 解码 + 稠密主计算逐位一致。"""
    import os

    import torch

    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as dense,
    )

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device(
        "npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    )
    torch.npu.set_device(device)
    runner = get_global_registry().get(KERNEL_ID).runner
    args, options = _device_arguments_records(device)
    out = runner(*args, **options)

    dense_kv = dense.decode_ori_records_torch(args[1])
    opts = dict(options)
    opts.pop("quant_mode")
    expect, _ = dense.run(
        args[0], 1, ori_kv=dense_kv, ori_block_table=args[5],
        cu_seqlens_q=args[7], seqused_q=args[10], seqused_ori_kv=args[11],
        sinks=args[16], **opts,
    )
    torch.npu.synchronize()
    assert torch.equal(out, expect)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_records_graph_capture_replay(monkeypatch):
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
        args, options = _device_arguments_records(device)
        prepared = runner.prepare(*args, **options)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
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


def _device_arguments_csa_records(device):
    """544B ori + 320B cmp 的 CSA decode（TND、每序列 4 行），命中融合路径。"""
    import torch

    batch = 2
    q = torch.randn((8, 64, 512), dtype=torch.bfloat16, device=device) * 0.1
    ori_kv = torch.zeros((4, 128, 1, 544), dtype=torch.uint8, device=device)
    records = ori_kv.reshape(-1, 544)
    records[:, :512] = 0x38
    records[: records.shape[0] // 2, :512] = 0x30  # 前两页与后两页不同，便于验证换表
    records[:, 512:] = torch.tensor(
        (0x80, 0x3F), dtype=torch.uint8, device=device
    ).repeat(16)
    cmp_kv = torch.zeros((2, 128, 1, 320), dtype=torch.uint8, device=device)
    compressed = cmp_kv.reshape(-1, 320)
    compressed[:, :256] = 0x11
    compressed[:, 256:] = torch.tensor(
        (0x80, 0x3F), dtype=torch.uint8, device=device
    ).repeat(32)
    cmp_indices = torch.zeros((8, 512), dtype=torch.int32, device=device)
    ori_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    cmp_table = torch.tensor([[0], [1]], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    seqused_q = torch.full((batch,), 4, dtype=torch.int32, device=device)
    seqused_ori_kv = torch.full((batch,), 256, dtype=torch.int32, device=device)
    seqused_cmp_kv = torch.full((batch,), 128, dtype=torch.int32, device=device)
    sinks = torch.zeros((64,), dtype=torch.float32, device=device)
    args = (
        q, ori_kv, cmp_kv, None, cmp_indices, ori_table, cmp_table,
        cu_seqlens_q, None, None, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        None, None, None, sinks, None,
    )
    options = dict(
        quant_mode=1,
        cmp_ratio=4,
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


def _call_csa_records(module, args, options, run_fn=None):
    opts = dict(options)
    quant_mode = opts.pop("quant_mode")
    entry = module.run_records if run_fn is None else run_fn
    return entry(
        args[0], quant_mode, ori_kv=args[1], cmp_kv=args[2],
        cmp_sparse_indices=args[4], ori_block_table=args[5],
        cmp_block_table=args[6], cu_seqlens_q=args[7], seqused_q=args[10],
        seqused_ori_kv=args[11], seqused_cmp_kv=args[12], sinks=args[16],
        **opts,
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_csa_fused_matches_dense(monkeypatch):
    """CSA decode 的 544/320 记录直供路径应与 bf16 稠密路径数值一致。"""
    import os

    import torch

    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as dense,
    )

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device(
        "npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    )
    torch.npu.set_device(device)
    args, options = _device_arguments_csa_records(device)
    seen = {}
    original = dense.run

    def probe(*call_args, **call_kwargs):
        seen["ori"] = call_kwargs.get("ori_kv")
        return original(*call_args, **call_kwargs)

    monkeypatch.setattr(dense, "run", probe)
    out, _ = _call_csa_records(dense, args, options)
    assert seen["ori"] is args[1], "544 CSA decode should feed records directly"

    dense_ori = dense.decode_ori_records_torch(args[1])
    dense_cmp = dense.decode_cmp_records_torch(args[2])
    dense_args = list(args)
    dense_args[1], dense_args[2] = dense_ori, dense_cmp
    expect, _ = _call_csa_records(dense, tuple(dense_args), options, run_fn=dense.run)
    torch.npu.synchronize()
    assert torch.allclose(out, expect, atol=5e-3, rtol=5e-3)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_csa_fused_graph_replay(monkeypatch):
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
        args, options = _device_arguments_csa_records(device)
        prepared = runner.prepare(*args, **options)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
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


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_csa_fused_dynamic_block_table(monkeypatch):
    """graph replay 应跟随原地更新后的块表（动态页表）。"""
    import os

    import torch

    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels,
    )

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device(
        "npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    )
    torch.npu.set_device(device)
    runner = get_global_registry().get(KERNEL_ID).runner
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        args, options = _device_arguments_csa_records(device)
        prepared = runner.prepare(*args, **options)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
            captured = runner(*args, **options)
        stream.synchronize()
        assert captured is prepared.output
        baseline = captured.clone()

        args[5].copy_(args[5].flip(0))
        graph.replay()
        stream.synchronize()
        replayed = captured.clone()

    expect, _ = _call_csa_records(kernels, args, options)
    torch.npu.synchronize()
    assert not torch.equal(replayed, baseline)
    assert torch.equal(replayed, expect)
