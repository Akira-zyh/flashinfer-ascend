"""Logical contract for the prequantized grouped attention epilogue."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec


OP = "attention.attn_epilogue"
HEAD_DIM = 512
HEADS_PER_GROUP = 8
ROPE_DIM = 64
N1 = 1024
N2 = 5120
MX = 32
SUPPORTED_GROUPS = (1, 2, 8)
MAX_ROWS = 65536

INPUT_NAMES = (
    "x",
    "woa",
    "wob",
    "descale_woa",
    "descale_wob",
    "rope_sin",
    "rope_cos",
)
OUTPUT_NAMES = ("out",)


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _groups(x, woa):
    """Return NG from the attention output and the selected W1 weight layout."""
    x_shape = _shape(x)
    if len(x_shape) != 3:
        raise ValueError("x requires shape [T, NG * 8, 512]")
    t, heads, head_dim = x_shape
    if head_dim != HEAD_DIM or heads % HEADS_PER_GROUP:
        raise ValueError("x requires 8 heads per group with 512 lanes per head")
    groups = heads // HEADS_PER_GROUP
    if groups not in SUPPORTED_GROUPS:
        raise ValueError("NG must be one of 1, 2, or 8")
    woa_shape = _shape(woa)
    grouped = (groups, N1, HEAD_DIM * HEADS_PER_GROUP)
    flattened = (groups * N1, HEAD_DIM * HEADS_PER_GROUP)
    if woa_shape not in (grouped, flattened):
        raise ValueError(
            "woa requires [NG, 1024, 4096] or [NG * 1024, 4096]"
        )
    return t, groups


def infer(arguments, layouts):
    """Validate metadata and describe the fresh BF16 output."""
    x = arguments["x"]
    woa = arguments["woa"]
    wob = arguments["wob"]
    descale_woa = arguments["descale_woa"]
    descale_wob = arguments["descale_wob"]
    rope_sin = arguments["rope_sin"]
    rope_cos = arguments["rope_cos"]
    t, groups = _groups(x, woa)
    if not 0 <= t <= MAX_ROWS:
        raise ValueError("T must be in [0, 65536]")

    k2 = groups * N1
    k1 = HEAD_DIM * HEADS_PER_GROUP
    if _shape(wob) != (N2, k2):
        raise ValueError("wob requires [5120, NG * 1024]")
    if descale_woa.numel() != k2 * (k1 // MX):
        raise ValueError("descale_woa requires one E8M0 value per 32 WoA K lanes")
    if descale_wob.numel() != N2 * (k2 // MX):
        raise ValueError("descale_wob requires one E8M0 value per 32 WoB K lanes")
    if _shape(rope_sin) != (t, ROPE_DIM) or _shape(rope_cos) != (t, ROPE_DIM):
        raise ValueError("rope_sin and rope_cos require shape [T, 64]")

    for tensor, name, dtype in (
        (x, "x", "bfloat16"),
        (woa, "woa", "float8_e4m3fn"),
        (wob, "wob", "float8_e4m3fn"),
        (descale_woa, "descale_woa", "float8_e8m0fnu"),
        (descale_wob, "descale_wob", "float8_e8m0fnu"),
        (rope_sin, "rope_sin", "float32"),
        (rope_cos, "rope_cos", "float32"),
    ):
        if _dtype(tensor) != dtype:
            raise ValueError("%s requires %s" % (name, dtype))
        if not tensor.is_contiguous():
            raise ValueError("%s must be contiguous" % name)
        if tensor.device != x.device:
            raise ValueError("%s must share x's device" % name)
    if layouts is not None:
        for name in INPUT_NAMES:
            if name in layouts and layouts[name] != "ND":
                raise ValueError("%s requires ND physical layout" % name)

    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (OutputSpec((t, N2), "bfloat16", x.device),),
        {},
        InferenceSpec(compute_dtype="float32", accumulator_dtype="float32"),
    )


OPERATOR = OperatorDefinition(
    name="attn_epilogue",
    domain="attention",
    op=OP,
    schema=(
        "(Tensor x, Tensor woa, Tensor wob, Tensor descale_woa, "
        "Tensor descale_wob, Tensor rope_sin, Tensor rope_cos) -> Tensor"
    ),
    output_names=OUTPUT_NAMES,
    infer=infer,
    tensor_shapes=(
        ("T", "H", "D"),
        (),
        (),
        (),
        (),
        ("T", "ROPE"),
        ("T", "ROPE"),
        ("T", "N2"),
    ),
    description=(
        "Prequantized grouped attention epilogue. Applies inverse tail RoPE "
        "to x[T, NG*8, 512], dynamically quantizes the BF16 activation to "
        "E4M3FN with one E8M0 scale per 32 values, multiplies it by the "
        "MXFP8 WoA[N1*NG, 4096] weight, rounds the first projection to BF16, "
        "requantizes it, and multiplies by WoB[5120, N1*NG]. WoA accepts the "
        "grouped [NG, 1024, 4096] or flattened [NG*1024, 4096] layout. "
        "NG is one of 1, 2, or 8. The result is a fresh BF16 [T, 5120] ND "
        "tensor."
    ),
)
