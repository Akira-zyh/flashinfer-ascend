"""Independent CPU golden and deterministic cases for the attention epilogue."""

from .operator import (
    HEAD_DIM,
    HEADS_PER_GROUP,
    MX,
    N1,
    N2,
    ROPE_DIM,
)


E4M3_MAX = 448.0
E8M0_BIAS = 127
MX_EMAX = 8


def _e8m0_value(torch, byte):
    """Decode E8M0 bytes to FP32 powers of two without an NPU quantizer."""
    bits = byte.contiguous().to(torch.int32).clamp(min=0, max=254) << 23
    return bits.contiguous().view(torch.float32)


def mx_quant(torch, x):
    """Quantize FP32 ``[rows, K]`` with one E8M0 scale per 32 K lanes."""
    rows, width = x.shape
    blocks = x.reshape(rows, width // MX, MX)
    absmax = blocks.abs().amax(dim=-1)
    exponent = (absmax.cpu().contiguous().view(torch.int32) >> 23) & 0xFF
    scale_byte = (
        exponent - MX_EMAX
    ).clamp(min=0, max=254).to(torch.uint8)
    scale = _e8m0_value(torch, scale_byte)
    quantized = (blocks / scale.unsqueeze(-1)).clamp(
        -E4M3_MAX, E4M3_MAX
    ).to(torch.float8_e4m3fn)
    return quantized.reshape(rows, width), scale_byte


def mx_dequant(torch, quantized, scale_byte):
    """Dequantize E4M3 payloads using one E8M0 scale per 32 K lanes."""
    scale = _e8m0_value(torch, scale_byte).repeat_interleave(MX, dim=1)
    return quantized.float() * scale


def _as_fp8(torch, tensor):
    if tensor.dtype == torch.float8_e4m3fn:
        return tensor.contiguous()
    return tensor.contiguous().view(torch.uint8).view(torch.float8_e4m3fn)


def _scale_bytes(torch, tensor):
    return tensor.contiguous().view(torch.uint8)


def inverse_rope(torch, x, rope_sin, rope_cos):
    """Rotate the last 64 lanes of every head back and round to BF16."""
    rotated = x.float()
    even = rotated[..., HEAD_DIM - ROPE_DIM::2].clone()
    odd = rotated[..., HEAD_DIM - ROPE_DIM + 1::2].clone()
    cosine = rope_cos.float()[:, None, ::2]
    sine = rope_sin.float()[:, None, ::2]
    rotated[..., HEAD_DIM - ROPE_DIM::2] = even * cosine + odd * sine
    rotated[..., HEAD_DIM - ROPE_DIM + 1::2] = odd * cosine - even * sine
    return rotated.to(torch.bfloat16)


def golden(
    torch,
    x,
    woa,
    wob,
    descale_woa,
    descale_wob,
    rope_sin,
    rope_cos,
):
    """CPU reference for inverse RoPE and both MXFP8 projections."""
    t, heads, head_dim = x.shape
    groups = heads // HEADS_PER_GROUP
    k1 = head_dim * HEADS_PER_GROUP
    k2 = groups * N1
    woa_f8 = _as_fp8(torch, woa).reshape(k2, k1)
    wob_f8 = _as_fp8(torch, wob)

    activation = inverse_rope(torch, x, rope_sin, rope_cos)
    activation = activation.reshape(t * groups, k1).float()
    aq, asc = mx_quant(torch, activation)
    activation = mx_dequant(torch, aq, asc).reshape(t, groups, k1)

    wa_scale = _scale_bytes(torch, descale_woa).reshape(k2, k1 // MX)
    wa = mx_dequant(torch, woa_f8, wa_scale).reshape(groups, N1, k1)
    wb_scale = _scale_bytes(torch, descale_wob).reshape(N2, k2 // MX)
    wb = mx_dequant(torch, wob_f8, wb_scale)

    intermediate = torch.empty(
        (t, groups, N1), dtype=torch.float32, device=x.device
    )
    for group in range(groups):
        intermediate[:, group] = torch.matmul(
            activation[:, group], wa[group].transpose(0, 1)
        )
    intermediate = intermediate.reshape(t, k2).to(torch.bfloat16)
    yq, ysc = mx_quant(torch, intermediate.float())
    dequantized = mx_dequant(torch, yq, ysc)
    return torch.matmul(dequantized, wb.transpose(0, 1)).to(torch.bfloat16)


def make_cpu_inputs(torch, *, tokens, groups, grouped_woa, seed=0, name=None):
    """Build deterministic prequantized weights and nonzero-position RoPE."""
    rng = torch.Generator().manual_seed(20261205 + int(seed))
    k1 = HEAD_DIM * HEADS_PER_GROUP
    k2 = groups * N1

    x = (torch.randn((tokens, groups * HEADS_PER_GROUP, HEAD_DIM),
                     generator=rng) * 0.3).to(torch.bfloat16)
    weight_a = (torch.randn((k2, k1), generator=rng) * 0.3).to(torch.bfloat16)
    weight_b = (torch.randn((N2, k2), generator=rng) * 0.2).to(torch.bfloat16)
    woa, descale_woa = mx_quant(torch, weight_a.float())
    wob, descale_wob = mx_quant(torch, weight_b.float())
    woa = woa.reshape(groups, N1, k1) if grouped_woa else woa

    positions = torch.arange(tokens).float() + 3
    frequencies = 10000.0 ** (-torch.arange(0, ROPE_DIM, 2).float() / ROPE_DIM)
    angles = torch.outer(positions, frequencies)
    rope_sin = angles.sin().repeat_interleave(2, dim=-1)
    rope_cos = angles.cos().repeat_interleave(2, dim=-1)
    return {
        "x": x,
        "woa": woa,
        "wob": wob,
        "descale_woa": descale_woa,
        "descale_wob": descale_wob,
        "rope_sin": rope_sin,
        "rope_cos": rope_cos,
    }


def sample(torch, torch_npu, **configuration):
    """Return device arguments, options, and the independent CPU result."""
    tensors = make_cpu_inputs(torch, **configuration)
    expected = golden(
        torch,
        tensors["x"],
        tensors["woa"],
        tensors["wob"],
        tensors["descale_woa"],
        tensors["descale_wob"],
        tensors["rope_sin"],
        tensors["rope_cos"],
    )

    def to_npu(tensor, dtype=None):
        tensor = tensor.contiguous().npu()
        tensor = torch_npu.npu_format_cast(tensor, 2)
        return tensor if dtype is None else tensor.view(dtype)

    e8m0 = torch.float8_e8m0fnu
    args = (
        to_npu(tensors["x"]),
        to_npu(tensors["woa"]),
        to_npu(tensors["wob"]),
        to_npu(tensors["descale_woa"], e8m0),
        to_npu(tensors["descale_wob"], e8m0),
        to_npu(tensors["rope_sin"]),
        to_npu(tensors["rope_cos"]),
    )
    return args, {}, expected


CASE_PARAMETERS = (
    {
        "name": "ng1_grouped_t1",
        "tokens": 1,
        "groups": 1,
        "grouped_woa": True,
        "seed": 1,
    },
    {
        "name": "ng2_flat_t16",
        "tokens": 16,
        "groups": 2,
        "grouped_woa": False,
        "seed": 2,
    },
    {
        "name": "ng8_flat_t17_tail",
        "tokens": 17,
        "groups": 8,
        "grouped_woa": False,
        "seed": 3,
    },
    {
        "name": "ng8_grouped_t96_anchor",
        "tokens": 96,
        "groups": 8,
        "grouped_woa": True,
        "seed": 4,
    },
    {
        "name": "ng1_flat_t257_multitile",
        "tokens": 257,
        "groups": 1,
        "grouped_woa": False,
        "seed": 5,
    },
)

# The CPU oracle uses a different FP32 accumulation order from the NPU.
# BF16 output on these magnitudes can differ by a few ulps.
TOLERANCES = ((4.0, 0.03),)
