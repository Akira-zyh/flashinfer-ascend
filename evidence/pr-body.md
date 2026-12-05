# Attention epilogue: CATLASS-DSL integration and performance tuning

## Summary

- Move the CATLASS attention epilogue to DSL 2.3.0 and class-based kernel organization.
- Cache tiling, compiled artifacts, and bounded private scratch buffers without retaining caller tensors.
- Keep outputs unaliased and bound artifact/workspace caches to prevent unbounded residency.
- Accept both grouped `(NG, 1024, 4096)` and flattened `(NG * 1024, 4096)` WoA layouts.
- Tune the fused inverse-RoPE, MX quantization, grouped GEMM1, quantization, and
  output-GEMM schedule from T=16 through T=1024.
- Retain a long-row W1 head panel and cache the complete W1 B-scale tile across
  row slabs.

## Verification

- `tests/operators/test_attn_epilogue.py` covers the fused and generic paths.
- A 64-point `T=16..1024`, `NG=8` profiler scan passed bit-exact with
  `max_abs=0.0`.
- Kernel-only means: T=32 `27.845 us`, T=64 `33.102 us`, T=128 `41.272 us`,
  T=256 `65.677 us`, T=512 `120.402 us`, T=1024 `238.798 us`.
- The paired 21-point long-row scan reduced latency by 0.271% on average;
  16/21 points were faster.
- Catlass-DSL is faster than the matched DeepInfer five-kernel chain at all 33
  compared points.
- Direct PR-file smoke used the CANN 9.3 environment on `npu:4`; T=32, T=256,
  and T=1024 all compiled, launched, and matched the native reference
  bit-exactly (`max_abs=0`).
- Runtime lifecycle probe: deterministic output, no output alias, zero allocated/reserved growth after repeated calls.
- Host dispatch mean: 0.352 ms; end-to-end mean: 0.392 ms.
- `python -m py_compile` and `git diff --check`: passed.

## Known limitation

- The long-row kernel remains MTE2- and MAC-bound. Wider W2 panels lose L1 ring
  depth, while narrower N tiles lose full-Core occupancy.
- Full-repository regression was not rerun for this performance-only update;
  targeted test results and performance evidence are recorded in the evidence
  directory.
- The selected runtime does not include `pytest`, so repository pytest tests
  were not rerun. Direct bit-exact kernel smoke and static checks were run.
