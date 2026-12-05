"""Public facade for the A3 DS4.1 MLA prolog fusion.

The fused chain returns ``q_output[T,q_head_num,512]`` and the required
``qr[T,1280] = q_norm(wq_a(x))``. The kernel always updates the addressed rows
of ``kv_cache`` in place: each token's BF16 RMSNorm+partial-RoPE row is
scattered to the ``(page, row)`` address in ``cache_index[T,2]``. Rows not
addressed by ``cache_index`` are untouched sentinels. There is no fresh KV
output and no diagnostic mode.

``q_head_num`` is the local Q head count in ``[1,64]`` (default ``64``); TP
sharding is the caller's responsibility and the operator never communicates
across cards. ``qr`` is not sharded. ``rms_norm_eps`` parameterizes both
RMSNorm branches (default ``1e-6``; DS4.1 callers may pass ``1e-20``).

``w_qb_dscale`` is the required per-output-channel dequantization scale for the
INT8 ``w_qb``. The Python signature keeps ``None`` as its default for source
compatibility, but ``None`` is rejected at the Torch implementation boundary;
there is no identity-scale fallback.

``q_out`` accepts either the ``q_output`` Tensor or the pair
``(q_output, qr)``; ``qr_out`` supplies ``qr`` separately. Supplying both forms
at once is rejected. This eager entry is not graph capturable.
"""

from __future__ import annotations

from typing import Optional, Union

from ..runtime import Backend


def _output_pair(q_out, qr_out):
    """Normalize the optional output buffers to ``(q_output, qr)``."""
    if isinstance(q_out, (tuple, list)):
        if len(q_out) != 2 or qr_out is not None:
            raise ValueError(
                "q_out must be a Tensor or the pair (q_output, qr) alone")
        q_out, qr_out = q_out
    return q_out, qr_out


def mla_prolog(
    x,
    w_qa,
    w_qb,
    w_kv,
    norm_weight_qa,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    q_out=None,
    qr_out=None,
    *,
    rms_norm_eps: float = 1e-6,
    q_head_num: int = 64,
    w_qb_dscale=None,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
):
    """Run the DS4.1 MLA prolog chain on Ascend910C.

    ``x`` is BF16 ``[T,5120]`` with T in [1,65536]; ``q_head_num`` is the local
    Q head count in [1,64] (default 64, for TP sharding); ``w_qa`` is BF16
    ``[1280,5120]`` and ``w_kv`` is BF16 ``[512,5120]``, both ND by default or
    FRACTAL_NZ storage, ``w_qb`` is INT8 FRACTAL_NZ ``[q_head_num*16,80,16,32]``
    and ``w_qb_dscale`` is ``[q_head_num*512]``; ``kv_cache`` is BF16
    ``[P,B,1,512]`` with caller-chosen ``P``/``B``.

    The kernel always updates the cache rows named by ``cache_index[T,2]`` in
    place and returns ``(q_output[T,q_head_num,512], qr[T,1280])``, both BF16.
    ``qr`` is not sharded by ``q_head_num``. ``norm_weight_qa``/``norm_weight_kv``
    are the BF16 RMSNorm affine weights of the Q-LoRA and KV branches.

    ``rms_norm_eps`` must be finite and strictly positive. ``w_qb_dscale`` is
    required; passing ``None`` raises ``ValueError``. Passing ``q_out`` (a
    Tensor, or the pair ``(q_output, qr)``) and/or ``qr_out`` writes the
    supplied tensors (other outputs are allocated) and returns the pair.
    The dispatcher rejects unsupported dtypes, shapes, physical layouts, SoC
    and missing AOT artifacts.
    """
    import math
    import torch
    from ..aclnn._ops import ensure_registered

    # Reject non-numeric or non-finite eps before the Torch bridge coerces it.
    if (type(rms_norm_eps) not in (int, float)
            or not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0):
        raise ValueError("rms_norm_eps must be finite and > 0")
    # Reject bool/float/out-of-range head counts before the Torch bridge
    # coerces the int attribute.
    if type(q_head_num) is not int or not 1 <= q_head_num <= 64:
        raise ValueError("q_head_num must be an integer in [1, 64]")
    q_out, qr_out = _output_pair(q_out, qr_out)
    ensure_registered()
    options = dict(
        backend=backend.value if isinstance(backend, Backend) else backend,
        kernel_id=kernel_id,
        rms_norm_eps=rms_norm_eps,
        q_head_num=q_head_num,
    )
    if q_out is None and qr_out is None:
        return torch.ops.flashinfer.mla_prolog(
            x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
            rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
            **options,
        )
    t = int(x.shape[0])
    if q_out is None:
        q_out = torch.empty(
            (t, q_head_num, 512), dtype=torch.bfloat16, device=x.device)
    if qr_out is None:
        qr_out = torch.empty(
            (t, 1280), dtype=torch.bfloat16, device=x.device)
    torch.ops.flashinfer.mla_prolog_out(
        x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
        rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
        q_out, qr_out, **options,
    )
    return q_out, qr_out


__all__ = ["mla_prolog"]
