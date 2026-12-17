"""Logical contract for the fixed-model MXFP8 attention prologue."""

from flashinfer.operators.definition import OperatorDefinition


KV_CACHE_ROW_BYTES = 528


def valid_kv_cache_shape(shape):
    return len(shape) == 4 and shape[0] > 0 and shape[1] > 0 and shape[2:] == (1, KV_CACHE_ROW_BYTES)


OPERATOR = OperatorDefinition(
    name="attn_prologue",
    domain="attention",
    op="attention.attn_prologue",
    description=(
        "Computes MXFP8 QA, KV, and QB projections from prequantized activations with RMSNorm "
        "and interleaved tail RoPE. Returns BF16 Q, BF16 QR, and packed E8M0 QR scales. "
        "Updates the paged KV cache in place with E4M3FN payload and E8M0 scales. "
        "Valid cache indices must be unique. Out-of-range indices skip the cache write."
    ),
)
