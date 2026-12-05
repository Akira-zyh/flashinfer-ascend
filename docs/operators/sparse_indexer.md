# Sparse Indexer

## Index Region Score

### 产品支持情况

Ascend950。该接口使用 Ascend C/CATLASS 后端。

### 功能说明

`flashinfer.index_region_score` 对每个 Query token 和 group 计算可见 region 的分数，选出分数最高的 `top_k` 个 region，再按请求内的逻辑 region ID 升序输出。也可通过 `flashinfer.attention.index_region_score` 调用。

设 `t` 为 Query token，`g` 为 group，`h` 为 head，`r` 为请求内的逻辑 region。分数为

$$
\mathrm{score}_{g,t,r} =
\sum_{h=0}^{H-1}
\left(\mathrm{weights}_{t,g,h} \cdot \mathrm{head\_scale}\right)
\max\left(0,\sum_{d=0}^{D-1} Q_{t,g,h,d} K_{r,d}\right).
$$

连续模式沿 Key 的首轴定位 `r`。分页模式用该请求页表中第 `r // S` 项定位物理页，页内偏移为 `r % S`。全量模式下，可见 region 数为逻辑上限 `R_eff`。因果模式下，令 `q` 为 Query 在请求内从 0 开始的编号，`Q_len` 为请求的 Query 长度，可见前缀长度为

$$
\mathrm{visible} =
\min\left(R_{\mathrm{eff}}, \max\left(0,
\left\lfloor \frac{\mathrm{actual\_kv\_length} - Q_{\mathrm{len}} + q}{\mathrm{region\_size}} \right\rfloor
\right)\right).
$$

### 函数原型

```python
flashinfer.index_region_score(
    query,
    weights,
    key_summary,
    *,
    actual_kv_lengths=None,
    block_table=None,
    cu_seq_lens=None,
    mask_mode=0,
    head_scale=1.0,
    cache_mode=0,
    max_region_len=-1,
    region_size=8,
    top_k=512,
    sort_mode=0,
    return_score=True,
    out=None,
    backend=None,
    kernel_id=None,
) -> tuple[torch.Tensor, torch.Tensor]
```

### 参数说明

所有张量须位于同一 NPU。下表中 `T` 为合并后的 Query token 数，`G` 为 group 数，`H` 为每组 head 数，`D` 为 head 的特征维度，`N` 为请求数，`C` 为每个请求的页表容量。连续 Key 有 `R` 个 region，分页 Key 有 `P` 个物理页，每页有 `S` 个 region。

| 参数名 | 可选/必选 | 描述 | dtype | shape |
| --- | --- | --- | --- | --- |
| `query` | 必选 | Query 张量 | FP16、BF16、FP8 E4M3FN | `[T,G,H,D]` |
| `weights` | 必选 | 每个 Query head 的归约权重 | FP16、BF16、FP32 | `[T,G,H]` |
| `key_summary` | 必选 | 每个 region 的 Key summary | 与 `query` 相同 | 连续 `[R,1,D]`，分页 `[P,S,1,D]` |
| `actual_kv_lengths` | 因果必选 | 按请求排列的实际 KV **token** 数。全量模式省略 | INT32 | `[N]` |
| `block_table` | 分页必选 | 每请求的逻辑页到物理页映射，有效页编号在 `[0,P)` 内。连续模式省略 | INT32 | `[N,C]` |
| `cu_seq_lens` | 分页必选，连续因果可选 | 按请求排列的 Query token 前缀和，非递减，首项为 0，末项为 `T`。连续因果省略时按单请求处理 | INT32 | `[N+1]` |
| `mask_mode` | 可选 | `0` 为全量，`3` 为右下对齐因果。默认 `0` | `int` | — |
| `head_scale` | 可选 | head 权重的缩放值，须为 FP32 可表示的有限数。默认 `1.0` | `float` | — |
| `cache_mode` | 可选 | `0` 为连续，`1` 为分页。默认 `0` | `int` | — |
| `max_region_len` | 分页必选，连续可选 | 逻辑上限 `R_eff`。连续模式默认 `-1` 表示取 `R`，显式值为 `[0,R]`。分页模式须显式传 `[0,C*S]` 内的值 | `int` | — |
| `region_size` | 可选 | 每个 region 覆盖的 KV token 数，范围为 `[1,2**31-1]`。默认 `8` | `int` | — |
| `top_k` | 可选 | 每个 Query token 与 group 的选择数，范围为 `[1,4096]`。默认 `512` | `int` | — |
| `sort_mode` | 可选 | 固定为 `0`，按所选 region 的逻辑 ID 升序输出 | `int` | — |
| `return_score` | 可选 | 是否输出完整 Score 张量。默认 `True` | `bool` | — |
| `out` | 可选 | 预分配的 `(score_out, ids_out)`，类型和形状见下节 | 张量元组 | 见输出说明 |
| `backend` | 可选 | 默认由框架选择。可显式传 `"ascendc"` | `str` | — |
| `kernel_id` | 可选 | 可显式指定 `"ascendc/attention/index_region_score/catlass/Ascend950"` | `str` | — |

- `G` 为 1 或 4 的倍数，`H` 为 `[4,128]` 内的 4 的倍数。`D` 为 128 或 256，FP8 要求 `D=256`。
- 连续模式要求 `T <= 1,048,576`、`G <= 4096`。分页模式要求 `T <= 2**31-1`、`1 <= S <= 1024`。两种模式均要求 `R_eff <= 16,777,216`、`T*G <= 2**32-1`。
- 连续全量模式省略 `cu_seq_lens`。分页全量模式仍需通过 `cu_seq_lens` 划分请求，以确定每行使用哪一行页表。
- 分页 Key 支持页间有间隔的 ND 视图直接传入后端。页内 region 和特征元素连续，物理页步长至少为 `S*D` 个元素，页步长对应的字节数和视图数据地址均须按 32 字节对齐。

### 输出说明

返回 `(score, selected_region_ids)`。

| 输出 | dtype | shape | 描述 |
| --- | --- | --- | --- |
| `score` | FP32 | `return_score=True` 时为 `[G,T,R_eff]`，`False` 时为 `(0,)` | 只有可见范围内的 Score 有定义 |
| `selected_region_ids` | INT32 | `[G,T,top_k]` | 请求内的逻辑 region ID，按升序排列，不足 `top_k` 的尾部填 `-1` |

预分配 `out` 时，两个张量须符合上述类型。启用 Score 输出时，`score_out` 可为 `[G,T,R_out]`，其中 `R_out >= R_eff`。关闭 Score 输出时仍返回两个张量，`score_out` 的形状为 `(0,)`。

### 调用示例

**连续 Key 与完整 Score**

```python
import torch
import torch_npu
import flashinfer

device = torch.device("npu:0")
query = torch_npu.npu_format_cast(
    torch.randn((4, 1, 4, 256), dtype=torch.bfloat16, device=device), 2
)
weights = torch.ones((4, 1, 4), dtype=torch.float32, device=device)
key_summary = torch.randn((32, 1, 256), dtype=torch.bfloat16, device=device)
score, region_ids = flashinfer.index_region_score(
    query, weights, key_summary, top_k=8, backend="ascendc"
)
```

**分页 Key 与因果 IDs-only**

沿用上例的 Query 和权重，将 Key 划为两个物理页。

```python
paged_key = key_summary.reshape(2, 16, 1, 256)
block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
cu_seq_lens = torch.tensor([0, 4], dtype=torch.int32, device=device)
actual_kv_lengths = torch.tensor([256], dtype=torch.int32, device=device)

empty_score, paged_region_ids = flashinfer.index_region_score(
    query, weights, paged_key,
    actual_kv_lengths=actual_kv_lengths,
    block_table=block_table,
    cu_seq_lens=cu_seq_lens,
    mask_mode=3, cache_mode=1, max_region_len=32,
    top_k=8, return_score=False, backend="ascendc",
)
```

实现见 [IRS 公共定义](../../flashinfer/operators/attention/index_region_score/operator.py) 和 [Ascend950 后端声明](../../flashinfer/ascendc/attention/index_region_score/implementation.py)。
