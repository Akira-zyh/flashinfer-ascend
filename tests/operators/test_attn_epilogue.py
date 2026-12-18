"""Route and execute the Ascend950 MXFP8 attention epilogue."""

import os
from dataclasses import replace

import pytest

from flashinfer.runtime import (
    Backend, CompileMode, DispatchError, GraphCapability, HardwareSignature,
    InputSignature, dispatch, get_global_registry,
)
from flashinfer.npu import graph_requirements
from tests.inventory.attn_epilogue import KERNELS as ATTN_EPILOGUE_KERNELS


KERNEL = ATTN_EPILOGUE_KERNELS[0]


def test_attn_epilogue_catalog(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    assert descriptor.backend == Backend.CATLASS_DSL
    assert descriptor.compile_mode == CompileMode.JIT
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert graph_requirements(KERNEL.kernel_id) == (GraphCapability.CAPTURE_SAFE, ())
    assert (
        descriptor.source.locator
        == "catlass_dsl/attention/attn_epilogue/attn_epilogue.py"
    )
    assert dispatch(
        KERNEL.smoke_signature, HardwareSignature("Ascend950", 28), kernel_id=KERNEL.kernel_id
    ).kernel_id == KERNEL.kernel_id
    with pytest.raises(DispatchError, match="Ascend950"):
        dispatch(
            KERNEL.smoke_signature, HardwareSignature("Ascend910B", 24),
            kernel_id=KERNEL.kernel_id,
        )
    with pytest.raises(DispatchError):
        dispatch(
            replace(KERNEL.smoke_signature, physical_layouts=("NZ",) * 7),
            HardwareSignature("Ascend950", 28), kernel_id=KERNEL.kernel_id,
        )
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(RuntimeError, match="FLASHINFER_NPU_JIT_DISABLE"):
        descriptor.runner(*((None,) * 7))


def test_attn_epilogue_runner_has_no_prepare_step(monkeypatch):
    """Graph capture calls run() directly: the runner exposes no prepare plan."""
    import contextlib

    from flashinfer.catlass_dsl.attention.attn_epilogue import runner as runner_module

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    calls = []

    def fake_run(*args):
        calls.append(args)
        return "out"

    class _Input:
        device = type("_Device", (), {"type": "npu"})()

    monkeypatch.setattr(runner_module, "_load_run", lambda: fake_run)
    monkeypatch.setattr(
        runner_module, "_device_scope", lambda _x: contextlib.nullcontext()
    )
    runner = get_global_registry().get(KERNEL.kernel_id).runner
    assert not hasattr(runner, "prepare")
    args = tuple(_Input() for _ in range(7))
    assert runner(*args) == "out"
    assert calls == [args]


def _make_inputs(device, t, ng):
    import torch

    # Zeroed activations keep every MX group exact: the payloads, the E8M0
    # scales and the requantized K-dimension result all stay at zero.
    x = torch.zeros((t, ng * 8, 512), dtype=torch.bfloat16, device=device)
    woa = torch.zeros((ng * 1024, 4096), dtype=torch.float8_e4m3fn, device=device)
    wob = torch.zeros((5120, ng * 1024), dtype=torch.float8_e4m3fn, device=device)
    descale_woa = torch.full(
        (ng * 1024, 128), 127, dtype=torch.uint8, device=device,
    ).view(torch.float8_e8m0fnu)
    descale_wob = torch.full(
        (5120, ng * 32), 127, dtype=torch.uint8, device=device,
    ).view(torch.float8_e8m0fnu)
    rope_sin = torch.zeros((t, 64), dtype=torch.float32, device=device)
    rope_cos = torch.ones((t, 64), dtype=torch.float32, device=device)
    return (x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_t96_attention_epilogue_on_nondefault_stream(monkeypatch):
    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    stream = torch.npu.Stream(device=device)

    with torch.npu.stream(stream):
        out = descriptor.runner(*_make_inputs(device, 96, 8))
        first = out[0, 0] + 1
    stream.synchronize()

    assert out.shape == (96, 5120)
    assert out.dtype == torch.bfloat16
    assert first.item() == 1
    assert torch.equal(out.cpu(), torch.zeros((96, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_t256_attention_epilogue_uses_full_cube_grid(monkeypatch):
    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)

    out = descriptor.runner(*_make_inputs(device, 256, 8))
    torch.npu.synchronize()

    assert out.shape == (256, 5120)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), torch.zeros((256, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("t, ng", [(8, 1), (16, 2)])
def test_generic_pipeline_on_device(monkeypatch, t, ng):
    """Shapes outside the single-tile fused path use the four kernel pipeline."""
    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)

    out = descriptor.runner(*_make_inputs(device, t, ng))
    torch.npu.synchronize()

    assert out.shape == (t, 5120)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), torch.zeros((t, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_graph_capture_replay_matches_eager(monkeypatch):
    import torch

    from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import run

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device(
        "npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    )
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    args = _make_inputs(device, 96, 8)
    args[1].view(torch.uint8).fill_(0x20)
    args[2].view(torch.uint8).fill_(0x20)

    # Only a warm-up call populates the artifact cache; no prepare step.
    warm = descriptor.runner(*args)
    torch.npu.synchronize()
    assert warm.shape == (96, 5120)
    graph = torch.npu.NPUGraph()
    capture_stream = torch.npu.Stream(device=device)
    with torch.npu.graph(
        graph, stream=capture_stream, auto_dispatch_capture=False
    ):
        captured = descriptor.runner(*args)
    # Without a prepare plan the output buffer is allocated inside capture and
    # is only filled when the graph replays.
    graph.replay()
    torch.npu.synchronize()
    assert torch.count_nonzero(captured).item() == 0

    ramp = torch.linspace(
        -0.5, 0.5, steps=args[0].numel(), dtype=torch.float32
    ).to(torch.bfloat16).reshape_as(args[0])
    args[0].copy_(ramp)
    torch.npu.synchronize()
    expected = run(*args)
    torch.npu.synchronize()
    assert torch.count_nonzero(expected).item() > 0

    captured.zero_()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(captured, expected)
