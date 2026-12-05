# Attention epilogue optimization evidence

## Scope

- Ascend950DT, 32 Cube cores, `NG=8`
- 64-point grid: `T=16..1024` at every 16 tokens
- Metric: kernel-only `Duration(us)` mean from `kernel_details.csv`
- 5 warmup and 30 requested active profiler samples per point

The measured optimized kernel logic passed all 64 points bit-exactly against
the CANN-native chain with `max_abs=0.0`.

| T | Kernel mean (us) |
|---:|---:|
| 16 | 26.138 |
| 32 | 27.845 |
| 64 | 33.102 |
| 96 | 37.493 |
| 128 | 41.272 |
| 256 | 65.677 |
| 512 | 120.402 |
| 1024 | 238.798 |

## Adopted optimizations

- Generalize scheduling beyond the original T=256 shape.
- Use full 32-Cube row-pipeline scheduling through T=672.
- Use long-row group-major activation layout and 8/16-row RoPE batches.
- Preload W1 panels before long-row activation readiness.
- Retain one W1 head panel and cache the complete W1 B-scale tile across long
  row slabs.

The final 21-point paired long-row scan had a mean 0.271% reduction over the
previous kernel: 16/21 points were faster, median reduction was 0.173%, and
the observed range was -0.355% to +0.889%.

## DeepInfer comparison

Catlass-DSL is faster than DeepInfer's five-kernel production chain at all 33
matched points. The closest point is T=928 (1.1% faster), followed by T=992
(1.9%); T=1024 is 7.2% faster.

## Staircase audit

Large steps are caused by L0C-capacity and row-slab transitions, not launch
overhead. Candidates that kept N=256 at T=272, delayed row-pipeline entry,
forced M=256 at T=688, used M=128/N=512 long-row tiles, or moved 16-row RoPE
batches to T=784 all regressed and were rejected.

## Files

- `latency-64.csv`: final 64-point latency scan
- `summary-64.json`: final raw per-point samples
- `long-paired-21.json`: paired long-row adoption run
- `deepinfer-comparison-33.csv`: matched production-chain comparison
- `staircase-boundaries.csv`: largest adjacent-step transitions
