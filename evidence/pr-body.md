## Summary

Add the CATLASS-DSL attention epilogue for Ascend950DT and tune it across
`T=16..1024`. The kernel fuses inverse RoPE, MX quantization, grouped GEMM1,
the second quantization, and output GEMM, and now uses the same class-based
CATLASS DSL 2.3.0 organization as the delivered operator.

### Kernel and lifecycle

- Split the logical contract, independent CPU cases, kernels, runner, and
  capability declaration into the same packages used by other CATLASS DSL
  operators.
- Organize the kernel as an `AttentionEpilogue` class while retaining
  `@tla.kernel` as a class method.
- Cache tiling metadata and compiled artifacts with LRU/bounded caches keyed
  by device, core count, and tiles; lock first-time artifact compilation.
- Bound private scratch workspaces and do not retain caller tensors or their
  DLPack bindings.
- Always allocate a fresh output so adjacent calls cannot alias.
- Accept both grouped `woa=(NG, 1024, 4096)` and flattened
  `woa=(NG * 1024, 4096)` layouts.

### Scheduling

- Generalize the original T=256 schedule to the full token range.
- Use full 32-Cube row-pipeline scheduling through T=672.
- Use group-major activation layout and 8/16-row RoPE batches for long rows.
- Preload W1 panels before long-row activation readiness.
- Retain one W1 head panel and cache the complete W1 B-scale tile across
  row slabs.

## Performance

Measured on Ascend950DT with 32 Cube cores and `NG=8`. The final sweep covers
all 64 points from T=16 through T=1024 at an interval of 16 tokens. Each point
uses five warmup calls and 30 requested profiler samples; latency is the
kernel-only mean from `kernel_details.csv`.

| T | Kernel mean (us) |
|---:|---:|
| 32 | 27.845 |
| 64 | 33.102 |
| 96 | 37.493 |
| 128 | 41.272 |
| 256 | 65.677 |
| 512 | 120.402 |
| 1024 | 238.798 |

- The paired 21-point long-row scan reduced latency by 0.271% on average;
  16/21 points were faster.
- Large staircase transitions were audited and traced to L0C-capacity and
  row-slab changes rather than launch overhead. Tested alternative tile and
  pipeline boundaries all regressed and were rejected.

Detailed measurements are in
[`evidence/attn_epilogue_optimization_round6`](evidence/attn_epilogue_optimization_round6/README.md),
including the 64-point latency CSV, raw samples, paired long-row run, and
staircase audit.

## Verification

- The full 64-point `T=16..1024`, `NG=8` profiler scan is bit-exact against
  the CANN-native chain at every point (`max_abs=0.0`).
- Direct PR-file smoke on `npu:4` with CANN 9.3 compiled and launched T=32,
  T=256, and T=1024; all three matched the native reference bit-exactly.
- Runtime lifecycle probe: deterministic output, no output alias, and zero
  allocated/reserved growth after repeated calls.
- Host dispatch mean: 0.352 ms; end-to-end mean: 0.392 ms.
- `cases.py` provides an independent CPU reference covering NG=1/2/8,
  grouped and flattened WoA layouts, short and multi-tile token counts.
- `pytest tests/operators/test_attn_epilogue.py --soc=A5`: 2 passed,
  including public routing on a non-default stream.
- The common declared-backend numerical test passed all five CPU-golden cases;
  observed `max_abs` was at most 2.0 BF16 values.
- Direct public-API smoke also passed T=1, T=96, T=257, and the padded-row
  T=337 path, including `out=` identity and zero-write validation.
- `flashinfer.operators generate` / `check`: PASS.
- `python -m py_compile` and `git diff --check`: passed.

## Known limitation

- The long-row kernel remains MTE2- and MAC-bound. Wider W2 panels reduce L1
  ring depth, while narrower N tiles lose full-Core occupancy.
- Full-repository regression and the repository pytest suite were not rerun
  for this structural update; the targeted public-API and numerical cases
  above were run instead.
