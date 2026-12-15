"""Reviewed hardware and mixed-quant sparse MLA limits for the CATLASS backend."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel, shape_ranges


KERNELS = (
    ReviewedKernel(
        "catlass_dsl/attention/mixed_quant_sparse_flash_mla_catlass/Ascend950",
        CapabilitySpec(
            op="ascendc.mixed_quant_sparse_flash_mla_catlass",
            dtypes=("bfloat16", "float16", "uint8", "int32", "float32", "none"),
            soc_models=("Ascend950",),
            specializations=(("tensor_contract", ("supported",)),),
            shape_ranges=shape_ranges(
                (("Tokens", "Heads", "D"),),
                {"Tokens": (1, 16384), "Heads": (1, 128), "D": (512, 512)},
            ),
        ),
        backend="catlass_dsl",
        source=("catlass_dsl", "Ascend950"),
        smoke_signature=InputSignature(
            "ascendc.mixed_quant_sparse_flash_mla_catlass",
            dtypes=(
                "bfloat16", "uint8", "uint8", "int32", "int32", "int32", "int32",
                "int32", "int32", "int32", "int32", "int32", "int32", "float32",
            ),
            shapes=(
                (32, 64, 512), (1, 128, 1, 544), (1, 128, 1, 320), (32, 512),
                (1, 64), (1, 32), (2,), (1,), (1,), (1,), (1,), (32, 1),
                (32, 1), (64,),
            ),
            specializations=(("tensor_contract", "supported"),),
        ),
    ),
)
