"""Submit the prepared attention prologue on the calling TorchNPU stream."""

from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError, version

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch


class _PreparedAttnLaunch(PreparedLaunch):
    def bind(self, arguments, tensors, *, block_num):
        return partial(
            self._launch, self._name, self._executor.function_handle, block_num, self._pack(arguments), tensors,
        )


@lru_cache(maxsize=128)
def _launcher(compiled):
    return _PreparedAttnLaunch(compiled)


def _submit(compiled, arguments, *, block_num):
    owners = tuple(argument._dlpack_source for argument in arguments)
    _launcher(compiled)(arguments, owners, block_num=block_num)


def _bind_launch(compiled, arguments, *, block_num):
    owners = tuple(argument._dlpack_source for argument in arguments)
    return _launcher(compiled).bind(arguments, owners, block_num=block_num)


@lru_cache(maxsize=1)
def _prepare_function():
    hint = "Attention prologue requires CATLASS Python 2.3.0."
    try:
        installed = version("ascend-catlass-dsl")
    except PackageNotFoundError:
        try:
            installed = version("ascend-catlass")
        except PackageNotFoundError as error:
            raise RuntimeError(hint) from error
    if installed != "2.3.0":
        raise RuntimeError(f"{hint} Found {installed}.")
    from .attn_prologue import prepare_attn_prologue

    return prepare_attn_prologue


class CatlassPythonAttnPrologueRunner:
    def __init__(self, _descriptor):
        pass

    def __call__(
        self, x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
        norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps=1e-6,
    ):
        if config.jit_disabled():
            raise RuntimeError("CATLASS Python requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        prepare_attn_prologue = _prepare_function()

        import torch

        if not isinstance(x, torch.Tensor) or x.device.type != "npu":
            raise ValueError("Attention prologue requires NPU inputs")
        with torch.npu.device(x.device):
            prepared = prepare_attn_prologue(
                x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
                norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
                norm_eps=norm_eps,
            )
            return prepared.run()
