"""Runner skeleton for the DS4.1 MLA prolog native contract.

The tensor order is the NativeBinding order: eleven inputs (``kv_cache`` is an
input that the kernel updates in place) followed by the two outputs
``q_output`` and ``qr``. ``w_qb_dscale`` is the final input because the public
facade exposes it as keyword-only. The shared package adapter owns device
checks, layout/contiguity checks, output overlap and the ACLNN call. This
runner preserves the cache aliasing semantics and forwards the
``rms_norm_eps`` and ``q_head_num`` ACLNN attributes.
"""

from dataclasses import dataclass

from flashinfer.jit.tensor_adapter import package_tensor_runner


@dataclass(frozen=True)
class MlaPrologRunner:
    native: object

    def __call__(self, x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
                 rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
                 q_output, qr, *, rms_norm_eps=1.0e-6, q_head_num=64):
        # kv_cache is deliberately passed as an input: the kernel scatters the
        # computed rows into the caller's storage. q_output and qr are fresh
        # outputs; their order matches NativeBinding and the ACLNN signature.
        return self.native(
            x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
            rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
            q_output, qr,
            rms_norm_eps=rms_norm_eps, q_head_num=q_head_num,
        )


def make_runner(module, spec, recipe):
    return MlaPrologRunner(package_tensor_runner(module, recipe, spec=spec))
