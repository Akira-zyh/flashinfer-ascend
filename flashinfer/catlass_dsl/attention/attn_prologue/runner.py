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
        self._prepared = None
        self._inputs = None
        self._norm_eps = None

    @staticmethod
    def _same_inputs(expected, actual):
        return expected is not None and len(expected) == len(actual) and all(
            left is right for left, right in zip(expected, actual)
        )

    def prepare(
        self, x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
        norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *,
        norm_eps=1e-6,
    ):
        """Compile and bind one fixed input set before graph capture."""
        if config.jit_disabled():
            raise RuntimeError("CATLASS Python requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        prepare_attn_prologue = _prepare_function()

        import torch
        import torch_npu

        if not isinstance(x, torch.Tensor) or x.device.type != "npu":
            raise ValueError("Attention prologue requires NPU inputs")
        if torch_npu.npu.is_current_stream_capturing():
            raise RuntimeError("prepare attention prologue outside graph capture")
        inputs = (
            x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
            norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
        )
        with torch.npu.device(x.device):
            self._prepared = prepare_attn_prologue(*inputs, norm_eps=norm_eps)
        self._inputs = inputs
        self._norm_eps = norm_eps
        return self._prepared

    def __call__(
        self, x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
        norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps=1e-6,
    ):
        if config.jit_disabled():
            raise RuntimeError("CATLASS Python requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        prepare_attn_prologue = _prepare_function()

        import torch
        import torch_npu

        if not isinstance(x, torch.Tensor) or x.device.type != "npu":
            raise ValueError("Attention prologue requires NPU inputs")
        inputs = (
            x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
            norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
        )
        with torch.npu.device(x.device):
            matching = (
                self._same_inputs(self._inputs, inputs)
                and self._norm_eps == norm_eps
                and self._prepared is not None
            )
            if torch_npu.npu.is_current_stream_capturing():
                if not matching or torch.npu.current_stream(x.device) != self._prepared._stream:
                    raise RuntimeError(
                        "attention prologue must be prepared on the capture stream "
                        "before graph capture"
                    )
                return self._prepared.run()
            if matching and torch.npu.current_stream(x.device) == self._prepared._stream:
                return self._prepared.run()
            self._prepared = prepare_attn_prologue(*inputs, norm_eps=norm_eps)
            self._inputs = inputs
            self._norm_eps = norm_eps
            return self._prepared.run()
