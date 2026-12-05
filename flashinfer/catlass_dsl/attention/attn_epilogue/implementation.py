"""Ascend950 MXFP8 attention epilogue using the CATLASS DSL JIT compiler."""

from flashinfer.operators.attention.attn_epilogue.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import GraphCapability

from .runner import CatlassDslAttnEpilogueRunner


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/attention/attn_epilogue/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dtypes=("bfloat16", "float8_e4m3fn", "float8_e8m0fnu", "float32"),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    graph_capability=GraphCapability.NOT_CAPTURABLE,
    source=PythonKernel(file="attn_epilogue.py", language="catlass_dsl"),
    runner_factory=CatlassDslAttnEpilogueRunner,
)
