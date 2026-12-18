"""Verify CATLASS Python attention prologue routing and device results."""

from dataclasses import replace

import pytest

from flashinfer.runtime import (
    Backend, CompileMode, DispatchError, GraphCapability, HardwareSignature,
    dispatch, get_global_registry,
)
from flashinfer.npu import graph_requirements
from tests.inventory.attn_prologue import KERNELS as ATTN_PROLOGUE_KERNELS


def test_attn_prologue_catalog(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    kernel = ATTN_PROLOGUE_KERNELS[0]
    descriptor = get_global_registry().get(kernel.kernel_id)
    assert descriptor.backend == Backend.CATLASS_DSL
    assert descriptor.compile_mode == CompileMode.JIT
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert graph_requirements(kernel.kernel_id) == (GraphCapability.CAPTURE_SAFE, ())
    assert descriptor.graph_replay.validated_kernel_id == kernel.kernel_id
    assert descriptor.source.locator == "catlass_dsl/attention/attn_prologue/attn_prologue.py"
    assert dispatch(
        kernel.smoke_signature, HardwareSignature("Ascend950", 28), kernel_id=kernel.kernel_id
    ).kernel_id == kernel.kernel_id
    signature = kernel.smoke_signature
    large_shapes = tuple(
        (1025, *shape[1:]) if position in (0, 1, 10, 11, 12) else shape
        for position, shape in enumerate(signature.shapes)
    )
    assert dispatch(
        replace(signature, shapes=large_shapes), HardwareSignature("Ascend950", 32), kernel_id=kernel.kernel_id,
    ).kernel_id == kernel.kernel_id
    assert dispatch(
        replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 1, 528))),
        HardwareSignature("Ascend950", 28), kernel_id=kernel.kernel_id,
    ).kernel_id == kernel.kernel_id
    for updated, message in (
        (replace(signature, physical_layouts=("ND", "NZ") + ("ND",) * 12), "requires ND inputs"),
        (replace(signature, shapes=((0, 5120), *signature.shapes[1:])), "requires T > 0"),
        (replace(signature, shapes=(signature.shapes[0], (96, 160), *signature.shapes[2:])),
         "fixed MXFP8 model shapes"),
        (replace(signature, shapes=(*signature.shapes[:-1], (0, 128, 1, 528))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 0, 1, 528))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 2, 528))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 1, 512))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 1, 544))), "requires KV cache shape"),
    ):
        with pytest.raises(DispatchError, match=message):
            dispatch(updated, HardwareSignature("Ascend950", 28), kernel_id=kernel.kernel_id)
    with pytest.raises(DispatchError, match="Ascend950"):
        dispatch(
            kernel.smoke_signature, HardwareSignature("Ascend910B", 24),
            kernel_id=kernel.kernel_id,
        )
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(RuntimeError, match="FLASHINFER_NPU_JIT_DISABLE"):
        descriptor.runner(*((None,) * 14))


def _make_attn_prologue_inputs(device, tokens):
    import torch

    h, r, n, d, dr = 5120, 1280, 64, 512, 64
    x = torch.full((tokens, h), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    descale_x = torch.full((tokens, h // 64, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    # E4M3FN 0x20 represents 1/8. E8M0 127 represents a scale of one.
    weights = tuple(
        torch.full(shape, 0x20, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        for shape in ((r, h), (n * d, r), (d, h))
    )
    scales = tuple(
        torch.full((rows, k // 64, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        for rows, k in ((r, h), (n * d, r), (d, h))
    )
    gamma_qr = torch.ones(r, dtype=torch.bfloat16, device=device)
    # Distinct exact powers of two make the order of the 16 KV scale bytes observable.
    gamma_kv = torch.exp2(torch.arange(-8, 8, dtype=torch.float32)).repeat_interleave(32)
    gamma_kv = gamma_kv.to(device=device, dtype=torch.bfloat16)
    sin = torch.ones((tokens, 1, 1, dr), dtype=torch.float32, device=device)
    cos = torch.zeros_like(sin)
    slots = torch.arange(0, 2 * tokens, 2, dtype=torch.int64, device=device)
    cache = torch.full((1, 2 * tokens, 1, d + d // 32), 0xA4, dtype=torch.uint8, device=device)
    return (x, descale_x, *weights, *scales, gamma_qr, gamma_kv, sin, cos, slots, cache.view(torch.float8_e4m3fn))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens,cores,dt_kernel", (
    (1, None, "_attn_prologue_dt_single"),
    (32, None, "_attn_prologue_dt_single"),
    (64, None, "_attn_prologue_dt_single"),
    (96, None, "_attn_prologue_dt_single"),
    (96, (26, 56), None),
    (96, (28, 56), "_attn_prologue_dt_single"),
    (97, None, "_attn_prologue_dt_single"),
    (97, (28, 56), "_attn_prologue_dt_single"),
    (128, None, "_attn_prologue_dt_single"),
    (128, (28, 56), "_attn_prologue_dt_single"),
    (129, None, "_attn_prologue_dt_grouped"),
    (129, (28, 56), "_attn_prologue_dt_grouped"),
    (144, (28, 56), "_attn_prologue_dt_grouped"),
    (145, (28, 56), "_attn_prologue_dt_grouped"),
    (159, None, "_attn_prologue_dt_grouped"),
    (160, None, "_attn_prologue_dt_grouped"),
    (255, None, "_attn_prologue_dt_grouped"),
    (256, None, "_attn_prologue_dt_grouped"),
    (256, (28, 56), "_attn_prologue_dt_grouped"),
    (257, None, "_attn_prologue_dt_phased"),
    (257, (28, 56), "_attn_prologue_dt_phased"),
    (351, None, "_attn_prologue_dt_phased"),
    (352, None, "_attn_prologue_dt_phased"),
    (384, None, "_attn_prologue_dt_phased"),
    (385, None, "_attn_prologue_dt_phased"),
    (385, (28, 56), "_attn_prologue_dt_phased"),
    (511, None, "_attn_prologue_dt_phased"),
    (512, None, "_attn_prologue_dt_phased"),
    (512, (28, 56), "_attn_prologue_dt_phased"),
    (513, None, "_attn_prologue_dt_phased"),
    (768, None, "_attn_prologue_dt_phased"),
    (1023, None, "_attn_prologue_dt_phased"),
    (1024, None, "_attn_prologue_dt_phased"),
    (1024, (28, 56), "_attn_prologue_dt_phased"),
    (1025, None, "_attn_prologue_dt_phased"),
    (1025, (28, 56), "_attn_prologue_dt_phased"),
    (1536, None, "_attn_prologue_dt_phased"),
))
def test_attention_prologue_on_nondefault_stream(monkeypatch, npu_device, tokens, cores, dt_kernel):
    import torch

    from flashinfer.catlass_dsl.attention.attn_prologue import attn_prologue as operator

    cube, vector = operator._core_counts(npu_device)
    if cores is not None:
        cube, vector = min(cube, cores[0]), min(vector, cores[1])
        monkeypatch.setattr(operator, "_core_counts", lambda _device: (cube, vector))
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    descriptor = get_global_registry().get(ATTN_PROLOGUE_KERNELS[0].kernel_id)
    launched = []
    orig_submit_raw = operator._submit_raw

    def record_launch(compiled, payload, tensors, *, block_num):
        launched.append((compiled.entrypoint, block_num))
        return orig_submit_raw(compiled, payload, tensors, block_num=block_num)

    monkeypatch.setattr(operator, "_submit_raw", record_launch)
    stream = torch.npu.Stream(device=npu_device)
    with torch.npu.stream(stream):
        inputs = _make_attn_prologue_inputs(npu_device, tokens)
        first = descriptor.runner(*inputs)
        expected_kernel = "_attn_prologue_small" if tokens <= 128 else "_attn_prologue_paired"
        if torch.npu.get_device_properties(npu_device).name.startswith("Ascend950DT"):
            if ((cube, vector) == (32, 64) or (cube == 28 and vector >= 56)) and dt_kernel is not None:
                expected_kernel = dt_kernel
        assert launched[-1] == (expected_kernel, cube)
        q_rows = (tokens + 15) // 16 * 16
        assert first[0].untyped_storage().nbytes() == q_rows * 64 * 512 * first[0].element_size()
        weights = operator._PACKED_WEIGHTS[npu_device.index]
        first_q_plus_one = first[0][0, 0, 0] + 1
        cache = inputs[-1].view(torch.uint8).view(-1, 528)[:2 * tokens]
        first_cache = cache.clone()
        cache.fill_(0xA4)
        q, qr, qr_scale = operator.attn_prologue(*inputs)
        assert operator._PACKED_WEIGHTS[npu_device.index] is weights
        assert first[0].data_ptr() != q.data_ptr()
    stream.synchronize()

    # Unit gamma and positive uniform projections make QR exactly one.
    # The QB dot is 1280 / 8. RoPE flips the even tail lanes.
    expected_q = torch.full((tokens, 64, 512), 160, dtype=torch.bfloat16)
    expected_q[..., -64::2] = -160
    assert first_q_plus_one.item() == 161
    for earlier, repeated in zip(first, (q, qr, qr_scale), strict=True):
        assert torch.equal(earlier, repeated)
    torch.testing.assert_close(q.cpu(), expected_q, rtol=0, atol=0)
    torch.testing.assert_close(qr.cpu(), torch.ones((tokens, 1280), dtype=torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(
        qr_scale.cpu(), torch.full((tokens, 20, 2), 119, dtype=torch.int8), rtol=0, atol=0,
    )

    kv = torch.full((512,), 256, dtype=torch.float32)
    kv[-64::2] = -256
    payload = kv.to(torch.float8_e4m3fn).view(torch.uint8)
    scale = torch.arange(111, 127, dtype=torch.uint8)
    expected_cache = torch.full((2 * tokens, 528), 0xA4, dtype=torch.uint8)
    expected_cache[::2] = torch.cat((payload, scale))
    assert torch.equal(first_cache, cache)
    torch.testing.assert_close(cache.cpu(), expected_cache, rtol=0, atol=0)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens,cube_limit", ((32, None), (257, None), (257, 28)))
def test_kv_cache_capacity_is_bound_at_launch(monkeypatch, npu_device, tokens, cube_limit):
    import torch

    from flashinfer.catlass_dsl.attention.attn_prologue import attn_prologue as operator

    if cube_limit is not None:
        cube, vector = operator._core_counts(npu_device)
        caps = min(cube, cube_limit), min(vector, 2 * cube_limit)
        monkeypatch.setattr(operator, "_core_counts", lambda _device: caps)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    runner = get_global_registry().get(ATTN_PROLOGUE_KERNELS[0].kernel_id).runner
    compiled_artifacts = []
    orig_submit_raw = operator._submit_raw

    def record_artifact(compiled, payload, tensors, *, block_num):
        compiled_artifacts.append(compiled)
        return orig_submit_raw(compiled, payload, tensors, block_num=block_num)

    monkeypatch.setattr(operator, "_submit_raw", record_artifact)
    stream = torch.npu.Stream(device=npu_device)
    with torch.npu.stream(stream):
        inputs = _make_attn_prologue_inputs(npu_device, tokens)[:-2]
        slots = torch.full((tokens,), -1, dtype=torch.int64, device=npu_device)
        slots[:8] = torch.tensor([0, 1, 5, 6, 15, 16, 16, 1 << 40], dtype=torch.int64, device=npu_device)
        backing = torch.full((17, 528), 0xA4, dtype=torch.uint8, device=npu_device)
        large = backing[:16].view(2, 8, 1, 528).view(torch.float8_e4m3fn)
        small = backing[:6].view(2, 3, 1, 528).view(torch.float8_e4m3fn)

        large_outputs = runner(*inputs, slots, large)
        expected = backing.clone()
        assert torch.equal(expected[0, 512:].cpu(), torch.arange(111, 127, dtype=torch.uint8))
        assert torch.equal(expected[[0, 1, 5, 6, 15]], expected[0].expand(5, -1))
        assert (expected[[2, 3, 4, *range(7, 15), 16]] == 0xA4).all().item()

        backing.fill_(0xA4)
        small_outputs = runner(*inputs, slots, small)
        assert compiled_artifacts[-1] is compiled_artifacts[-2]
        assert all(torch.equal(a, b) for a, b in zip(small_outputs, large_outputs, strict=True))
        assert torch.equal(backing[:6], expected[:6])
        assert (backing[6:] == 0xA4).all().item()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
            runner(*inputs, slots, small)
        backing.fill_(0xA4)
        graph.replay()
        stream.synchronize()
        assert torch.equal(backing[:6], expected[:6])
        assert (backing[6:] == 0xA4).all().item()
        graph.reset()

        duplicate = slots.clone()
        duplicate[1] = 0
        with pytest.raises(ValueError, match="unique among valid slots"):
            runner(*inputs, duplicate, small)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("auto_dispatch_capture", (False, True))
@pytest.mark.parametrize("tokens,cube_limit", (
    (96, None), (256, None), (512, None), (768, None), (1024, None),
    (128, 28), (257, 28), (512, 28), (897, 28), (1024, 28),
))
def test_graph_capture_replay_matches_eager(monkeypatch, npu_device, tokens, cube_limit, auto_dispatch_capture):
    import torch

    from flashinfer.catlass_dsl.attention.attn_prologue import attn_prologue as operator

    if cube_limit is not None:
        cube, vector = operator._core_counts(npu_device)
        caps = min(cube, cube_limit), min(vector, 2 * cube_limit)
        monkeypatch.setattr(operator, "_core_counts", lambda _device: caps)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    runner = get_global_registry().get(ATTN_PROLOGUE_KERNELS[0].kernel_id).runner
    stream = torch.npu.Stream(device=npu_device)
    with torch.npu.stream(stream):
        inputs = _make_attn_prologue_inputs(npu_device, tokens)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=auto_dispatch_capture):
            captured = runner(*inputs)

        cache = inputs[-1].view(torch.uint8).view(-1, 528)[:2 * tokens]
        inputs[0].view(torch.uint8).fill_(0x20)
        cache.fill_(0xA4)
        expected = runner(*inputs)
        assert all(a.data_ptr() != b.data_ptr() for a, b in zip(captured, expected, strict=True))
        expected_cache = cache.clone()
        cache.fill_(0xA4)
        graph.replay()
        stream.synchronize()

    assert all(torch.equal(a, b) for a, b in zip(captured, expected, strict=True))
    assert torch.equal(cache, expected_cache)
    graph.reset()
