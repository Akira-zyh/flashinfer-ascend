"""Route and execute the Ascend950 CATLASS DSL attention epilogue."""

import os
from dataclasses import replace

import pytest

from flashinfer.operators.attention.attn_epilogue import cases
from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    dispatch,
    get_global_registry,
)
from tests.inventory.catlass_dsl_attn_epilogue import KERNELS


KERNEL = KERNELS[0]


def test_attn_epilogue_catalog(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    assert descriptor.backend == Backend.CATLASS_DSL
    assert descriptor.compile_mode == CompileMode.JIT
    assert descriptor.graph_capability == GraphCapability.NOT_CAPTURABLE
    assert (
        descriptor.source.locator
        == "catlass_dsl/attention/attn_epilogue/kernels.py"
    )
    assert (
        dispatch(
            KERNEL.smoke_signature,
            HardwareSignature("Ascend950", 32),
            kernel_id=KERNEL.kernel_id,
        ).kernel_id
        == KERNEL.kernel_id
    )
    with pytest.raises(DispatchError, match="Ascend950"):
        dispatch(
            KERNEL.smoke_signature,
            HardwareSignature("Ascend910B", 24),
            kernel_id=KERNEL.kernel_id,
        )
    with pytest.raises(DispatchError):
        dispatch(
            replace(KERNEL.smoke_signature, physical_layouts=("NZ",) * 8),
            HardwareSignature("Ascend950", 32),
            kernel_id=KERNEL.kernel_id,
        )
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(RuntimeError, match="FLASHINFER_NPU_JIT_DISABLE"):
        descriptor.runner(*((None,) * 8))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_attn_epilogue_on_nondefault_stream(monkeypatch):
    import torch
    import torch_npu

    from flashinfer.operators.runtime import public_function

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device(
        "npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    )
    torch.npu.set_device(device)
    args, options, expected = cases.sample(
        torch, torch_npu, **cases.CASE_PARAMETERS[0]
    )
    stream = torch.npu.Stream(device=device)

    with torch.npu.stream(stream):
        actual = public_function("attention.attn_epilogue")(*args, **options)
    stream.synchronize()

    assert actual.shape == (1, 5120)
    assert actual.dtype == torch.bfloat16
    atol, rtol = cases.TOLERANCES[0]
    torch.testing.assert_close(
        actual.float().cpu(), expected.float(), atol=atol, rtol=rtol
    )
