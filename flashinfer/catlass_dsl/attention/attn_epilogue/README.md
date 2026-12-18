# AttentionEpilogue

分组 attention 输出融合反 RoPE、MXFP8 动态量化、两级矩阵乘的 Ascend950
CATLASS Python 算子。一次 launch 完成：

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
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |
| Ascend950 系列 | √ |

本算子依赖 CATLASS Python 2.3.0。在独立的算子运行环境中安装：

```bash
python -m pip install "ascend-catlass-dsl==2.3.0"
```

## 接口

```python
from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import run

out = run(
    x,
    woa,
    wob,
    descale_woa,
    descale_wob,
    rope_sin,
    rope_cos,
)
```

框架注册的算子 ID 为 `attention.attn_epilogue`，后端实现 ID 为
`catlass_dsl/attention/attn_epilogue/Ascend950`。实现使用 JIT，注册为
`CAPTURE_SAFE`。

## 形状与约束

- `NG` 仅支持 1、2、8；展平 token 数 `T` 为正整数，可运行范围受设备显存约束。
- 输入均为同设备上的连续 ND tensor。
- `woa` 同时接受分组 `[NG,1024,4096]` 和展平 `[NG*1024,4096]` 两种布局。
- 输入的 E8M0 scale 按每 32 个 K lane 一个值解释。

## 功能说明

```text
a = inverse_tail_rope(x)
aq, ascale = quantize_mxfp8(a, group_size=32)
y = cast_bf16(mx_matmul(aq, ascale, woa, descale_woa))
yq, yscale = quantize_mxfp8(y, group_size=32)
out = cast_bf16(mx_matmul(yq, yscale, wob, descale_wob))
```

反 RoPE 按相邻偶奇元素对旋转每个 head 的最后 64 个通道。两级矩阵乘均沿
完整归约维在 FP32 中累加。

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `x` | `[T, NG*8, 512]` | BF16 | 分组 attention 输出 |
| `woa` | `[NG, 1024, 4096]` 或 `[NG*1024, 4096]` | E4M3FN | 第一级 MXFP8 权重 |
| `wob` | `[5120, NG*1024]` | E4M3FN | 第二级 MXFP8 权重 |
| `descale_woa` | `[NG*1024, 128]` | E8M0 | WoA 每 32 个 K lane 一个 scale |
| `descale_wob` | `[5120, NG*32]` | E8M0 | WoB 每 32 个 K lane 一个 scale |
| `rope_sin` | `[T, 64]` | FP32 | 反 RoPE sine，按 interleaved 布局 |
| `rope_cos` | `[T, 64]` | FP32 | 反 RoPE cosine，按 interleaved 布局 |

### 输出

| 参数 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `out` | `[T, 5120]` | BF16 | 第二级投影结果 |

直接调用 kernel 时每次返回新分配的输出，不与输入共享存储。

## 图模式

图模式调用与 eager 相同，直接调用 `run`（或注册的 runner），不需要额外的
prepare 步骤。建议在录制前先做一次 eager 调用，让编译 artifact 进入缓存，
避免在 capture 期间触发编译：

```python
from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import run

run(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)  # 编译并预热

graph = torch.npu.NPUGraph()
with torch.npu.graph(graph, stream=capture_stream, auto_dispatch_capture=False):
    out = run(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)

graph.replay()
torch.npu.synchronize()
```

通过注册的 runner 也是同样的形式：

```python
with torch.npu.graph(graph):
    out = runner(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

每次调用都会在调用流上分配新的输出并下发 kernel；图重放只重新执行 capture
时录下的 device kernel，不执行 Python 侧 planning、tiling 或 DLPack 绑定。
重放复用同一输入地址和输出地址；调用方可在 capture 后原地更新这些固定
tensor 的内容再 replay。

图模式注册能力为 `CAPTURE_SAFE`，不需要 replay 参数更新。输入 tensor
地址、shape、dtype 和 stream 设备必须在 capture 与 replay 间保持不变。

## 执行与内存

- T=1 和短 token 场景使用窄 M tile，减少 padding 与无效计算。
- T=48 到 336 使用 32-Cube group-prefix 调度。
- T=336 到 672 使用行流水；更长的行使用 group-major activation 和
  8/16-row RoPE batch。
- W1 panel 可在长行 activation 就绪前预取；一个 W1 head panel 和完整
  W1 B-scale tile 可跨 row slab 保留。
- 编译 artifact、tiling 与私有 scratch 使用有界缓存；不缓存调用方
  tensor 或其 DLPack binding。
- 行流水可能把 M padding 到固定 tile；返回结果只包含有效的 `T` 行。
- 输出始终新分配，连续调用之间不会发生输出别名。
