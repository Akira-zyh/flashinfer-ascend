# AttentionEpilogue

分组 attention 输出融合反 RoPE、MXFP8 动态量化、两级矩阵乘的 Ascend950
CATLASS DSL 算子。一次 launch 完成：

```text
x[T, NG*8, 512]
  -> inverse tail RoPE
  -> MXFP8 quantize activation
  -> grouped GEMM with WoA[NG*1024, 4096]
  -> BF16 round and MXFP8 requantize
  -> GEMM with WoB[5120, NG*1024]
  -> out[T, 5120]
```

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend950 系列 | √ |
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |

## 环境要求

- CATLASS Python DSL `2.3.0`（发行包 `ascend-catlass-dsl==2.3.0`）。
- 输入和输出均为 ND、contiguous；JIT 编译与执行使用调用方当前 NPU stream。

## 接口

```python
import flashinfer

out = flashinfer.attn_epilogue(
    x,
    woa,
    wob,
    descale_woa,
    descale_wob,
    rope_sin,
    rope_cos,
)
```

## 输入

| 参数 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `x` | `[T, NG*8, 512]` | BF16 | 分组 attention 输出 |
| `woa` | `[NG, 1024, 4096]` 或 `[NG*1024, 4096]` | E4M3FN | 第一级 MXFP8 权重 |
| `wob` | `[5120, NG*1024]` | E4M3FN | 第二级 MXFP8 权重 |
| `descale_woa` | `[NG*1024, 128]` | E8M0 | WoA 每 32 个 K lane 一个 scale |
| `descale_wob` | `[5120, NG*32]` | E8M0 | WoB 每 32 个 K lane 一个 scale |
| `rope_sin` | `[T, 64]` | FP32 | 反 RoPE sine，按 interleaved 布局 |
| `rope_cos` | `[T, 64]` | FP32 | 反 RoPE cosine，按 interleaved 布局 |

`NG` 仅支持 1、2、8。`T` 支持 1 到 65536。

## 输出

| 参数 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `out` | `[T, 5120]` | BF16 | 第二级投影结果 |

输出始终由框架新分配；传入 `out=` 时复用调用方提供的连续 BF16 ND tensor。

## 调度

- T=1 和短 token 场景使用窄 M tile，减少 padding 与无效计算。
- T=48 到 336 使用 32-Cube group-prefix 调度。
- T=336 到 672 使用行流水；更长的行使用 group-major activation 和
  8/16-row RoPE batch。
- W1 panel 可在长行 activation 就绪前预取；一个 W1 head panel 和完整
  W1 B-scale tile 可跨 row slab 保留。
- 编译 artifact、tiling 与私有 scratch 使用有界缓存；不缓存调用方
  tensor 或其 DLPack binding。
- 行流水把 M padding 到固定 tile 时，公开接口会先写内部 padded 输出，再
  只把有效的 `T` 行写回调用方 `out`；其余调度直接写入公开输出。
