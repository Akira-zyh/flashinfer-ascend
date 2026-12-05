"""Reviewed catalog entry for Ascend950 MXFP8 attention prologue."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel


KERNELS = (
    ReviewedKernel(
        "catlass_dsl/attention/attn_prologue/Ascend950",
        CapabilitySpec(
            op="attention.attn_prologue",
            dtypes=("float8_e4m3fn", "float8_e8m0fnu", "bfloat16", "float32", "int64"),
            soc_models=("Ascend950",),
            physical_layouts=("ND",),
            specializations=(("tensor_contract", ("supported",)),),
        ),
        backend="catlass_dsl",
        source=("catlass_dsl", "Ascend950"),
        smoke_signature=InputSignature(
            "attention.attn_prologue",
            dtypes=(
                "float8_e4m3fn", "float8_e8m0fnu", "float8_e4m3fn", "float8_e4m3fn", "float8_e4m3fn",
                "float8_e8m0fnu", "float8_e8m0fnu", "float8_e8m0fnu", "bfloat16", "bfloat16",
                "float32", "float32", "int64", "float8_e4m3fn",
            ),
            shapes=(
                (96, 5120), (96, 80, 2), (1280, 5120), (32768, 1280), (512, 5120),
                (1280, 80, 2), (32768, 20, 2), (512, 80, 2),
                (1280,), (512,), (96, 1, 1, 64), (96, 1, 1, 64), (96,), (187587, 128, 1, 544),
            ),
            physical_layouts=("ND",) * 14,
            specializations=(("tensor_contract", "supported"),),
        ),
    ),
)
