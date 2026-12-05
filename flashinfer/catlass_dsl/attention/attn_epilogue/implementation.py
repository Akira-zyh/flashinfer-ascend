"""Ascend950 grouped attention epilogue using the CATLASS DSL JIT compiler."""

from flashinfer.operators.attention.attn_epilogue.operator import (
    HEAD_DIM,
    HEADS_PER_GROUP,
    N2,
    OPERATOR,
    ROPE_DIM,
)
from flashinfer.operators.author_api import (
    CatlassDslImplementation,
    DimRange,
    PythonKernel,
    Support,
)
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints

from .runner import CatlassDslAttnEpilogueRunner


_KERNEL_ID = "catlass_dsl/attention/attn_epilogue/Ascend950"

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dimensions={
            "T": DimRange(1, 65536),
            "H": DimRange(HEADS_PER_GROUP, 8 * HEADS_PER_GROUP, HEADS_PER_GROUP),
            "D": DimRange(HEAD_DIM, HEAD_DIM),
            "ROPE": DimRange(ROPE_DIM, ROPE_DIM),
            "N2": DimRange(N2, N2),
        },
        dtypes=("bfloat16", "float8_e4m3fn", "float8_e8m0fnu", "float32"),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        cases=(
            CapabilityCase(
                name="inverse_rope_mxfp8_projections",
                compute_dtypes=("float32",),
                accumulator_dtypes=("float32",),
            ),
        ),
        contiguous=True,
    ),
    constraints=KernelConstraints(
        dtype_signatures=(
            (
                "bfloat16",
                "float8_e4m3fn",
                "float8_e4m3fn",
                "float8_e8m0fnu",
                "float8_e8m0fnu",
                "float32",
                "float32",
                "bfloat16",
            ),
        )
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassDslAttnEpilogueRunner,
    graph_capability=GraphCapability.NOT_CAPTURABLE,
)
