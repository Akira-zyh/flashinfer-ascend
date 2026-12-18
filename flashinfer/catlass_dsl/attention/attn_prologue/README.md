# AttnPrologue

面向 DeepSeek V4.1 模型的 MXFP8 attention prologue。调用方提供已经量化的激活及其 E8M0 scale。算子从 QA、KV 投影开始，在单个 MIX kernel 中完成 RMSNorm、QR 动态量化、QB 投影、尾部 RoPE 和分页 KV cache 写回，并返回 Q、QR 和 QR 的量化 scale。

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
from flashinfer.catlass_dsl.attention.attn_prologue.attn_prologue import attn_prologue

q, qr, descale_qr = attn_prologue(
    x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
    norm_eps=1e-6,
)
```

框架注册的算子 ID 为 `attention.attn_prologue`，后端实现 ID 为 `catlass_dsl/attention/attn_prologue/Ascend950`。实现使用 JIT，注册为 `CAPTURE_SAFE`。

### 图模式

在非默认 capture stream 上直接调用 `attn_prologue(...)` 或注册入口 `descriptor.runner(...)` 进行捕获和重放，无需预先 prepare。以下用法在 950DT 的 TorchNPU 2.10.0.post7 环境中使用 `TASK_QUEUE_ENABLE=0` 和 `TASK_QUEUE_ENABLE=1` 验证（支持 `auto_dispatch_capture=False` 和 `auto_dispatch_capture=True`）。

```python
import torch
import torch_npu
from flashinfer.catlass_dsl.attention.attn_prologue.attn_prologue import attn_prologue

stream = torch.npu.Stream(device=x.device)
with torch.npu.stream(stream):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
        q, qr, descale_qr = attn_prologue(
            x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
            norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
        )
    graph.replay()
```

重放复用捕获时的输入地址、形状、类型、输出缓冲区与重排后的权重绑定；激活等输入内容可在重放前原地更新。捕获阶段会跳过依赖设备回读的 `cache_index` 唯一性检查。

## 形状与约束

- 展平 token 数 `T` 为正整数，可运行的形状受设备显存约束。模型宽度固定为 `H=5120, R=1280, N=64, D=512, Dr=64`。KV cache 的页数 `P` 和每页槽位数 `B` 均为正整数，由传入的缓存张量确定。
- 输入均为同设备上的连续 ND 张量，存储偏移为 0。权重重排由算子完成。
- 有效 `cache_index` 为 `[0,P×B)` 中互异的展平槽位号。负值和越界索引跳过该 token 的缓存写入。
- `kv_cache` 不得与只读输入共享存储。使用同一缓存槽位的跨流调用由调用方排序。

## 功能说明

`mx_matmul` 使用 E4M3FN payload 和 E8M0 scale 计算，每个输出 tile 沿完整归约维在 FP32 中累加。RoPE 按相邻偶奇元素对旋转最后 `Dr` 个通道。

```text
qa = cast_bf16(mx_matmul(x, descale_x, wqa.T, descale_wqa))
kv = cast_bf16(mx_matmul(x, descale_x, wkv.T, descale_wkv))

qr_f32 = rms_norm(qa, norm_weight_qr, norm_eps)
qr = cast_bf16(qr_f32)
qr_fp8, descale_qr = quantize_mxfp8(qr, group_size=32)

q_bf16 = cast_bf16(mx_matmul(qr_fp8, descale_qr, wqb.T, descale_wqb))
q = partial_rope(reshape(q_bf16, [T, N, D]), rope_sin, rope_cos)

kv_bf16 = cast_bf16(rms_norm(kv, norm_weight_kv, norm_eps))
kv_rotated = partial_rope(kv_bf16, rope_sin, rope_cos)
kv_rows = pack_e4m3fn_with_e8m0_scales(kv_rotated, group_size=32)
for token in range(T):
    slot = cache_index[token]
    if 0 <= slot < P * B:
        kv_cache[slot // B, slot % B, 0, :] = kv_rows[token]

return q, qr, descale_qr
```

每个 KV cache 槽位先存 `D` 字节 E4M3FN 数据，再按通道组顺序存 `D/32` 个单字节 E8M0 scale。第 `g` 个 scale 对应通道 `[32g, 32(g+1))`。`D=512` 时每个槽位占 528 字节。未命中的槽位保持原值。

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T,H]` | E4M3FN | ND | 上游量化的 token 激活 |
| `descale_x` | `[T,H/64,2]` | E8M0 | ND | 激活的 scale，每 32 通道对应一个 scale |
| `wqa` | `[R,H]` | E4M3FN | ND | QA 投影权重 |
| `wqb` | `[N×D,R]` | E4M3FN | ND | QB 投影权重 |
| `wkv` | `[D,H]` | E4M3FN | ND | KV 投影权重 |
| `descale_wqa` | `[R,H/64,2]` | E8M0 | ND | QA 权重 scale |
| `descale_wqb` | `[N×D,R/64,2]` | E8M0 | ND | QB 权重 scale |
| `descale_wkv` | `[D,H/64,2]` | E8M0 | ND | KV 权重 scale |
| `norm_weight_qr` | `[R]` | BF16 | ND | QR 分支的 RMSNorm 权重 |
| `norm_weight_kv` | `[D]` | BF16 | ND | KV 分支的 RMSNorm 权重 |
| `rope_sin` | `[T,1,1,Dr]` | FP32 | ND | 尾部 RoPE 的 sin 表 |
| `rope_cos` | `[T,1,1,Dr]` | FP32 | ND | 尾部 RoPE 的 cos 表 |
| `cache_index` | `[T]` | INT64 | ND | 扁平槽位号 |
| `kv_cache` | `[P,B,1,D+D/32]` | E4M3FN | ND | 以字节形式原地写入的分页 KV cache，尾部保存 E8M0 scale 的原始字节 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q` | `[T,N,D]` | BF16 | ND | 尾部完成 RoPE 的 Q |
| `qr` | `[T,R]` | BF16 | ND | QA 投影经 RMSNorm 后的公开输出 |
| `descale_qr` | `[T,R/64,2]` | INT8 | ND | 配对打包的 E8M0 scale 原始字节 |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `norm_eps` | Python 浮点标量 | `1e-6` | 模型固定为 `1e-6`，用于两路 RMSNorm |

## 执行与内存

- 每次直接调用算子都会返回独立的新输出缓冲区；在 `NPUGraph` 捕获内直接调用时，输出和工作区由图内存池管理，重放复用同一组输出。
- 每卡在设备全局内存缓存最近使用的一组已重排权重及其绑定。单条 950DT 路径约占 49 MiB。T=128 的 256 列 QB 排布与通用路径共用，其他 950DT 形状使用 128 列 QB 排布。28 核的长形状（`T>128`）使用 128 列的首投影权重排布，32 核的 `T>256` 按模式使用 112 列或 224 列的首投影权重排布，`T<=128` 使用 64 列的首投影权重排布，混用时按需缓存。任一源权重释放后移除缓存，权重版本变化时重新排布；跨流复用时按事件同步，避免在图捕获私有池内持久缓存。没有版本计数的 inference tensor 每次重新排布。
- Ascend 950DT 的专用分块覆盖 32 Cube / 64 Vector 以及 28 Cube / 56 个可用 Vector 下的全部正整数 `T`（`1–128`、`129–256` 与 `>=257` 分阶段调度）。其余核心配置使用通用路径，`T=81–96` 且使用 28 个 Cube 时可选用专用 QB 权重排布。
- 950DT 固定分块路径从 ND 激活直接搬入 Cube L1。首投影的激活、权重和 scale 双缓冲共占 495 KiB Cube L1，同一组核复用该空间。尾组按有效行读取激活。QB 的末块按 16 行对齐，投影工作区按 128 行取整。补零使用独立 UB 空间，避免覆盖上一组仍在写回的 RoPE 输出。RoPE 与 KV cache 仅处理有效行。L2 由硬件自动管理。
- Q 的底层存储按 16 行对齐，返回切片只包含有效行。通用路径的 QR 工作区也按 16 行对齐，尾部由同一个 MIX kernel 清零。
- QR 阶段为每个 Vector 子块分配连续 2 行或 4 行。首投影分段写出后，Vector 重叠计算两段平方和并保持原 RMSNorm 归约顺序。每组归一化值转换一次 FP8，按 32 通道分组紧凑写回。
- QB 投影在前 256 个 K 通道进入 L1 后即可启动。成对的 128 行输出 tile 复用同一组 QB 权重，L1 环形缓冲预取后续权重，L0C 双缓冲重叠 Cube 与 FIX。FIX 将含 RoPE 的 tile 写为 BF16，Vector 子块处理各自的有效行，只旋转最后 64 列。
- `T>256` 时使用分阶段动态调度，每 16 组（4096 token）插入一次跨核同步并采用乒乓标志位避免计数器溢出。每组 QA/KV 投影写回后即可放行该组 QR 准备，相邻分组反向遍历 QB 列块，尾组复用上一组留在每核 L1 的权重并按有效行数选择一个或两个行块。QB 共使用 495 KiB Cube L1，与首投影复用同一空间。
