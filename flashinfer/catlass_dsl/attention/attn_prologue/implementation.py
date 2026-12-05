"""Ascend950 MXFP8 attention prologue using the CATLASS Python JIT compiler."""

from flashinfer.operators.attention.attn_prologue.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import CatlassPythonAttnPrologueRunner


_KERNEL_ID = "catlass_dsl/attention/attn_prologue/Ascend950"
_GRAPH_REPLAY = GraphReplaySpec(
    validated_kernel_id=_KERNEL_ID,
    validation_tests=(
        "tests/operators/test_attn_prologue.py::test_graph_capture_replay_matches_eager",
    ),
    validated_environment=(
        "Ascend950DT; torch 2.10.0+cpu; torch_npu 2.10.0.post7; "
        "CANN 9.3.0; CATLASS Python 2.3.0"
    ),
    strategy="none",
    tensor_metadata=(
        ("x", (96, 5120), ("float8_e4m3fn",)),
        ("descale_x", (96, 80, 2), ("float8_e8m0fnu",)),
        ("wqa", (1280, 5120), ("float8_e4m3fn",)),
        ("wqb", (32768, 1280), ("float8_e4m3fn",)),
        ("wkv", (512, 5120), ("float8_e4m3fn",)),
        ("descale_wqa", (1280, 80, 2), ("float8_e8m0fnu",)),
        ("descale_wqb", (32768, 20, 2), ("float8_e8m0fnu",)),
        ("descale_wkv", (512, 80, 2), ("float8_e8m0fnu",)),
        ("norm_weight_qr", (1280,), ("bfloat16",)),
        ("norm_weight_kv", (512,), ("bfloat16",)),
        ("rope_sin", (96, 1, 1, 64), ("float32",)),
        ("rope_cos", (96, 1, 1, 64), ("float32",)),
        ("cache_index", (96,), ("int64",)),
        ("kv_cache", (187587, 128, 1, 544), ("float8_e4m3fn",)),
    ),
)


_INPUT_DTYPES = (
    "float8_e4m3fn", "float8_e8m0fnu", *("float8_e4m3fn",) * 3, *("float8_e8m0fnu",) * 3,
    "bfloat16", "bfloat16", "float32", "float32", "int64", "float8_e4m3fn",
)


def _admit_model(signature):
    if signature.physical_layouts != ("ND",) * len(_INPUT_DTYPES):
        return ("attention prologue requires ND inputs",)
    if signature.dtypes != _INPUT_DTYPES:
        return ("attention prologue requires the fixed MXFP8 model dtypes",)
    tokens = signature.shapes[0][0] if signature.shapes and signature.shapes[0] else 0
    if tokens < 1:
        return ("attention prologue requires T > 0",)
    if signature.shapes != (
        (tokens, 5120), (tokens, 80, 2), (1280, 5120), (32768, 1280), (512, 5120),
        (1280, 80, 2), (32768, 20, 2), (512, 80, 2), (1280,), (512,),
        (tokens, 1, 1, 64), (tokens, 1, 1, 64), (tokens,), (187587, 128, 1, 544),
    ):
        return ("attention prologue requires the fixed MXFP8 model shapes",)
    return ()


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dtypes=tuple(dict.fromkeys(_INPUT_DTYPES)),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=_GRAPH_REPLAY,
    admission=_admit_model,
    source=PythonKernel(file="attn_prologue.py", language="catlass_dsl"),
    runner_factory=CatlassPythonAttnPrologueRunner,
)
