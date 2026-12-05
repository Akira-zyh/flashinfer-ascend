"""Ascend950 MXFP8 attention prologue using the CATLASS Python JIT compiler."""

from flashinfer.operators.attention.attn_prologue.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import GraphCapability

from .runner import CatlassPythonAttnPrologueRunner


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
    kernel_id="catlass_dsl/attention/attn_prologue/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dtypes=tuple(dict.fromkeys(_INPUT_DTYPES)),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    graph_capability=GraphCapability.NOT_CAPTURABLE,
    admission=_admit_model,
    source=PythonKernel(file="attn_prologue.py", language="catlass_dsl"),
    runner_factory=CatlassPythonAttnPrologueRunner,
)
