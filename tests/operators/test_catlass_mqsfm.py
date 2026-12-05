"""Route mixed-quant sparse MLA and check the reviewed CATLASS contract."""

import pytest

from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    HardwareSignature,
    dispatch,
    get_global_registry,
)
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
