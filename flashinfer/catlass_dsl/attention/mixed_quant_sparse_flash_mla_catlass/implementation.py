"""Ascend950 mixed-quantized sparse MLA using the CATLASS JIT compiler."""

from flashinfer.operators.attention.mixed_quant_sparse_flash_mla_catlass.operator import (
    OPERATOR,
)
from flashinfer.operators.author_api import (
    CatlassDslImplementation,
    DimRange,
    PythonKernel,
    Support,
)

from .runner import CatlassMixedQuantSparseFlashMlaRunner


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/attention/mixed_quant_sparse_flash_mla_catlass/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={
            "Tokens": DimRange(32, 1024, 32),
            "Heads": DimRange(64, 64),
            "D": DimRange(512, 512),
        },
        dtypes=("bfloat16", "uint8", "int32", "float32", "none"),
        soc_models=("Ascend950",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassMixedQuantSparseFlashMlaRunner,
)
