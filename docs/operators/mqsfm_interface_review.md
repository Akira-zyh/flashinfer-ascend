# mqsfm 接口评审说明（mixed_quant_sparse_flash_mla）

> 用途：为在 flashinfer 仓新增 `mixed_quant_sparse_flash_mla` **torch 接口**提供评审材料。
> **评审口径**：本文评审的对象是注册到 `torch.ops.flashinfer.mixed_quant_sparse_flash_mla` 的 torch schema 本身——
> 其**全部参数**（15 个张量 + 11 个 keyword-only 属性，含 `backend`/`kernel_id`/`return_softmax_lse`）与返回 `(Tensor out, Tensor? lse)`；
> 对外**只支持 SWA + CSA**。`quant_mode`/`rope_head_dim`/`topk_value_mode`/`ori_sparse_indices`/`ori_topk_length`/`metadata` 已从接口去除，
> 由算子内部注入固定值（1 / 64 / 1 / None / None / None）；OS/OCS 与 ORI_SPARSE 路由不再对外可达。
> `lse` 是可选输出：schema 固定返回两个槽位，`return_softmax_lse=False`（默认）时 `lse=None`，仅 `True` 时为有效 `[s_q,h_q]` fp32 张量；
> 框架分发参数 `backend`/`kernel_id` 虽不参与算子语义校验，但属于 torch 接口正式参数，纳入评审范围。
> 本文描述的是当前 `catlass/mqsfm` 分支已实现并验证的接口，代码来源：
> - 公开封装 `flashinfer/attention/catlass_mqsfm.py`
> - 算子声明与 host 契约 `flashinfer/operators/attention/mixed_quant_sparse_flash_mla/operator.py`
> - 执行入口 `flashinfer/catlass_dsl/attention/mixed_quant_sparse_flash_mla/kernels.py`
> - runner `flashinfer/catlass_dsl/attention/mixed_quant_sparse_flash_mla/runner.py`

---

## 1. 定位与职责边界

本算子是 Ascend950 上的**混合量化稀疏 Flash MLA**（Core Attention）算子，负责 DeepSeek-V4.1 解码/预填链路中的 Core Attn 段。它与另外两个 CATLASS 算子组成完整替换链：

```
attn_prologue (Q Norm/Q RoPE + KV cache write, 528B)
    -> mixed_quant_sparse_flash_mla (本算子, Core Attn, 输出 bf16 + lse)
    -> attn_epilogue (inverse RoPE + 两路 MXFP8 Wo)
```

**与被替换算子组合的关系**：主线 FlashMLA `fused_norm_rope_attn_rope_cast_decode` 是单算子融合
Q Norm + Q RoPE + Core Attn + O RoPE + O Cast(FP8)。本算子只承担其中的 Core Attn：
- Q 的 Norm/RoPE 在 prologue 完成，本算子吃**已 RoPE 的 q**；
- O 的 inverse RoPE 与 FP8 量化在 epilogue 完成，本算子输出 **bf16** 而非 `out_fp8/out_sf`；
- lse 语义与 FlashMLA decode/prefill 对齐（`[s_q,h_q]` fp32，标准 log-sum-exp，含 sink 项）。

因此组合级数学等价，但不是逐 tensor 相同的接口（详见第 8 节）。

---

## 2. 接口原型

### 2.1 公开 Python API

```python
def mixed_quant_sparse_flash_mla(
    q,                       # Tensor, 必需
    ori_kv,                  # Tensor, 必需
    cmp_kv=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    cmp_topk_length=None,
    sinks=None,
    *,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    softmax_scale=None,
    return_softmax_lse=False,
    backend="auto",
    kernel_id=None,
)
# 默认 -> Tensor(out)
# return_softmax_lse=True -> tuple[Tensor(out), Tensor(lse)]
# 已去除(内部固定注入)：quant_mode=1, rope_head_dim=64, topk_value_mode=1,
#   ori_sparse_indices=None, ori_topk_length=None, metadata=None
```

### 2.2 Torch schema

```
flashinfer::mixed_quant_sparse_flash_mla(
    Tensor q, Tensor ori_kv, Tensor? cmp_kv=None,
    Tensor? cmp_sparse_indices=None,
    Tensor? ori_block_table=None, Tensor? cmp_block_table=None,
    Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None,
    Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None,
    Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None,
    Tensor? cmp_residual_kv=None,
    Tensor? cmp_topk_length=None, Tensor? sinks=None,
    *, int cmp_ratio=1, int ori_mask_mode=0,
    int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1,
    str layout_q="TND", str layout_kv="PA_BBND", float? softmax_scale=None,
    bool return_softmax_lse=False,
    str? backend="auto", str? kernel_id=None,
) -> (Tensor, Tensor?)
```

> 共 15 个张量参数（前 2 个必需）+ 11 个关键字属性（含 `return_softmax_lse`）。

### 2.3 torch 接口参数总览（评审口径）

以 `_SCHEMA` 为准，torch 接口共暴露 **26 个入参 + 2 个返回槽位**：

| 段 | 参数（按 schema 顺序） | 数量 |
|---|---|---|
| 张量位置参数（必需） | `q`, `ori_kv` | 2 |
| 张量位置参数（可选 `Tensor?`） | `cmp_kv`, `cmp_sparse_indices`, `ori_block_table`, `cmp_block_table`, `cu_seqlens_q`, `cu_seqlens_ori_kv`, `cu_seqlens_cmp_kv`, `seqused_q`, `seqused_ori_kv`, `seqused_cmp_kv`, `cmp_residual_kv`, `cmp_topk_length`, `sinks` | 13 |
| keyword-only 属性（`*` 之后，均有默认值） | `cmp_ratio`, `ori_mask_mode`, `cmp_mask_mode`, `ori_win_left`, `ori_win_right`, `layout_q`, `layout_kv`, `softmax_scale`, `return_softmax_lse`, `backend`, `kernel_id` | 11 |
| 返回槽位 | `(Tensor out, Tensor? lse)`；`lse` 仅 `return_softmax_lse=True` 时有效 | 2 |

> `backend`/`kernel_id` 为框架分发参数（选择 kernel 实现、graph capture 绑定），不参与 `_contract()` 校验，
> 但作为 torch schema 的正式参数列入本节与字段表（分组 ATTR(OPTIONAL)）。
> `quant_mode`/`rope_head_dim`/`topk_value_mode`/`ori_sparse_indices`/`ori_topk_length`/`metadata` 已从接口去除，内部注入固定值（1/64/1/None/None/None）；`return_softmax_lse` 控制可选 `lse` 输出。

---

## 3. 输入与输出

### 3.1 输入张量

| 参数 | 必需 | 形状 | dtype | 说明 |
|---|---|---|---|---|
| `q` | 是 | TND `[T,N1,512]` / BSND `[B,S1,N1,512]` | bf16/fp16 | 已做 Q Norm/Q RoPE 的 query；`N1`=1..128；最后一维恒 512 |
| `ori_kv` | 是 | PA_BBND `[pages,page,1,528]`；非分页 `[rows,1,528]` | uint8 | 原始滑动窗口 KV 记录：512B E4M3 数据 + 16B packed E8M0 scale |
| `cmp_kv` | 否 | PA_BBND `[pages,page,1,288]`；非分页 `[rows,1,288]` | uint8 | 压缩长上下文 KV 记录：256B E2M1(FP4) + 32B E4M3 scale |
| `cmp_sparse_indices` | 否 | `[T,topk]` int32 | int32 | 压缩侧 top-k 索引；`topk>=1` |
| `ori_block_table` | PA_BBND 时必需 | `[batch,pages]` | int32 | 原始侧逻辑页→物理页映射 |
| `cmp_block_table` | 有 cmp_kv 且 PA_BBND 时必需 | `[batch,pages]` | int32 | 压缩侧页表 |
| `cu_seqlens_q` | TND 时与 seqused_q 二选一 | `[batch+1]` | int32 | query 累计序列长度 |
| `cu_seqlens_ori_kv` | TND-KV 时二选一 | `[batch+1]` | int32 | 原始 KV 累计长度 |
| `cu_seqlens_cmp_kv` | TND-KV 且有 cmp 时二选一 | `[batch+1]` | int32 | 压缩 KV 累计长度 |
| `seqused_q` | TND 时与 cu_seqlens_q 二选一 | `[batch]` | int32 | query 有效长度 |
| `seqused_ori_kv` | PA_BBND 时必需 | `[batch]` | int32 | 原始 KV 有效长度 |
| `seqused_cmp_kv` | PA_BBND 且有 cmp 时必需 | `[batch]` | int32 | 压缩 KV 有效长度 |
| `cmp_residual_kv` | 否 | `[batch]` | int32 | 压缩侧尾部残差长度（causal cmp 时参与边界计算） |
| `cmp_topk_length` | 否 | `[total_rows]` | int32 | 每个 query 压缩侧实际有效 topk 数 |
| `sinks` | 否 | `[N1]` | fp32 | per-head attention sink 偏置；参与 softmax 与 lse |

关于长度语义：`total_rows = T`（TND）或 `B*S1`（BSND）；所有 `*topk_length` 与索引张量的行数必须等于 `total_rows`。

### 3.2 输出张量

| 输出 | 形状 | dtype | 说明 |
|---|---|---|---|
| `out` | 与 q 同形 `[T,N1,512]` / `[B,S1,N1,512]` | 与 q 同 dtype | Core Attn 输出（bf16/fp16）；**非 FP8**，FP8 cast 在 epilogue；始终返回 |
| `lse`（可选） | `[total_rows, N1]` = `[s_q,h_q]` | fp32 | 标准 log-sum-exp（含 sink 项）；**仅 `return_softmax_lse=True` 时返回有效值，默认返回 `None`** |

**可选输出语义**：torch schema 返回槽位固定为 `(Tensor out, Tensor? lse)`；`return_softmax_lse=False`（默认）时公开 Python API 只返回 `out`，为 `True` 时返回 `(out, lse)`。schema 层第二槽位为 `Tensor?`（None 占位），以兼容静态返回类型。

**输出对象语义（评审注意）**：底层 `attention_run` 用按形状轮转的 4 缓冲池（`_OUT_POOL_SLOTS=4`）
分配 out/lse；但经公开 runner 调用时，相同参数会命中 `_matching` 并复用同一个 `prepared`，
返回对象地址稳定（`captured is prepared.output`），graph capture 依赖此稳定性。
只有参数变化触发重新 prepare 时才会取池中另一个缓冲。调用方若跨不同参数集保留结果，仍建议 clone。

**边界值下的输出**：若一个 query 不 attend 任何 KV（全空），`out=0`、`lse=sink`
（此点与 FlashMLA 文档 `lse=+inf` 不同，见第 8 节未对齐项）。

---

## 4. 参数描述（属性）

| 属性 | 默认 | 取值域 | 说明 |
|---|---|---|---|
| `cmp_ratio` | 1 | 1 / 2 | 压缩比；host 契约与 kernel 入口均拦截非 1/2（主线仅用这两档） |
| `ori_mask_mode` | 0 | 0/3/4 | 原始侧 mask：0=全量可见，3=causal，4=右对齐滑窗；DSpark noncausal 用 4 + `ori_win_right>0` 表达尾窗+整块双向可见 |
| `cmp_mask_mode` | 0 | 0/3 | 压缩侧 mask：0=按 topk，3=causal；为 3 时要求 `ori_mask_mode∈{3,4}` |
| `ori_win_left` | -1 | mode=4 时 ≥0 | 滑窗左界；仅 mode=4 使用，其余模式被忽略并归一为 -1 |
| `ori_win_right` | -1 | mode=4 时 ≥0 | 滑窗右界；同上 |
| `layout_q` | "TND" | TND/BSND | query 布局 |
| `layout_kv` | "PA_BBND" | TND/BSND/PA_BBND | KV 布局；非分页时必须与 layout_q 相同 |
| `softmax_scale` | None | >0 或 None | SDPA 缩放；None 时取 `512**-0.5` |
| `return_softmax_lse` | False | True/False | 可选 lse 输出开关；False 只返回 out，True 返回 (out, lse) |
| `backend` | "auto" | auto/指定后端 | 后端选择 |
| `kernel_id` | None | - | 指定 kernel id（用于 prepare/graph capture 绑定） |

记录格式常量：`GM_ORI_BYTES=528`、`GM_CMP_BYTES=288`；UB 内原始记录行 stride 为 `ORI_REC_BYTES=544`（32B 对齐），GM 语义宽度仍为 528。

---

## 5. 接口约束（host API 校验）

公开入口在分配输出之前执行契约校验（失败抛出 `ValueError`，消息即下表内容），按类别：

### 5.1 q 与布局
- q 必须是 `[T,N1,512]` 或 `[B,S1,N1,512]`；`N1∈[1,128]`；dtype 为 bf16/fp16
- `layout_q∈{TND,BSND}`；`layout_kv∈{TND,BSND,PA_BBND}`
- 非分页时 `layout_q` 必须等于 `layout_kv`
- TND 需 `cu_seqlens_q` 或 `seqused_q`；BSND 需 q 为 4 维

### 5.2 KV 记录
- `ori_kv` 必需；528 字节记录；uint8；`shape[-2]==1`（单 KV head）
- `cmp_kv` 若提供：288 字节记录、uint8、单 KV head
- 无 `cmp_kv` 时不得传 `cmp_sparse_indices`，且 `cmp_mask_mode` 必须为 0
- 只支持单 KV head（`num_kv_heads==1`）

### 5.3 索引与长度
- `cmp_sparse_indices`：int32 `[T,topk]`，行数=`total_rows`，`topk>=1`（CSA 必需）
- `cmp_topk_length`：int32 `[total_rows]`（CSA 必需，变长有效 topk）
- 只支持 SWA + CSA；原始侧稀疏索引/长度（`ori_sparse_indices`/`ori_topk_length`）已从接口去除，host contract 显式拒绝，OS/OCS kernel 实现已移除
- 所有受支持形态均走融合 record 路径：SWA 进入 `sparse_flash_mla_swa_fused_kernel`（零长度压缩侧不参与计算），CSA 进入 `sparse_flash_mla_csa_batched_kernel` 或 `sparse_flash_mla_csa_kernel`；公开 API 不再路由到稠密反量化回退
- fp16 全链路原生：融合反量化（FP8/FP4→fp16）、online softmax（`exp(score-max)`，规避 bf16 固定 anchor 在 fp16 下的下溢）、PV 与输出写回均按 q.dtype 进行，无边界 cast、不损失尾数精度、不回退到稠密 KV 反量化；物理索引 mode=2 仍保留在内部路径
- 泛化精度矩阵 `tests/operators/test_mqsfm_generalized_precision.py` 交叉覆盖 SWA/CSA、bf16/fp16、TND/BSND query、PA_BBND/TND/BSND KV、多 batch 非均匀分段、heads 1/4/64/128、page 1~1024、mask 0/3/4、变长 topk、物理索引和显式 scale/sinks，并在每例拦截编译与稠密反量化入口，断言只命中 SWA/CSA 融合 kernel
- `cmp_kv` 必须搭配 `cmp_sparse_indices`；否则命中 HCA 路由，host contract 显式拒绝，HCA kernel 实现已移除
- `topk_value_mode=2` 物理行号直读保留在内部实现与测试路径中，但不对外暴露（公开 API 固定注入 mode=1）
- `sinks`：float32 `[N1]`，非 contiguous 报错

### 5.4 页表与长度缓冲
- PA_BBND：需 `ori_block_table`（int32 `[batch,pages]`）、`seqused_ori_kv`；有 cmp 时还需 `cmp_block_table`、`seqused_cmp_kv`
- `cu_seqlens_*` 长度=`batch+1`，`seqused_*`/`cmp_residual_kv` 长度=`batch`，均为 int32

### 5.5 属性组合
- `cmp_ratio∈{1,2}`（非 1/2 被 host 契约与 kernel 双重拦截）
- `ori_mask_mode∈{0,3,4}`，`cmp_mask_mode∈{0,3}`
- `cmp_mask_mode==3` 要求 `ori_mask_mode∈{3,4}`
- `ori_mask_mode==4` 要求 `ori_win_left/right>=0`
- `softmax_scale>0`（或 None）

### 5.6 mask/窗口语义修复（本次新增约束）
仅 `ori_mask_mode=4` 消费窗口边界。`resolve_ori_window()` 统一执行入口与 host plan 的语义：
mode=0（全量）/3（causal）时无论调用方传入何值，`ori_win_left/right` 都被归一为 `-1`，
避免无关窗口值污染 plan 缓存键与 host 窄页裁剪。

---

## 6. 低性能场景说明

| 场景 | 原因 | 规避/建议 |
|---|---|---|
| `topk_value_mode=2`（物理行号直读） | 已从接口去除，内部固定 mode=1；实现保留供内部验证 | 无（不再对外可达） |
| FP4 压缩记录（288B）特定调度 | 需命中 bulk prefetch / 批量 CSA decode 路径，否则内核拒绝 | 大 T 自动合成 0 长度压缩侧转批量 kernel；极端形态退回稠密反量化路径（正确但更慢） |
| 小 batch decode 长度归约 | 判断全空 KV 需长度归约，已用 D2H 取 max 省掉 ReduceSum kernel，但仍有约 4µs 主机同步 | 稀疏索引路径可跳过该归约 |
| `heads<4`（如 N1=1） | cube 的 M 无法落入 16 行分形，实测 heads=1 触发 CUBE 指令非法 | host 侧把 head 维补零到 16 计算，再回写真实 head；有额外 padding 开销 |
| 非 PA_BBND KV / 非 TND q | 走通用 kernel 分块逻辑，不复用批量 decode 流水 | 优先使用 TND q + PA_BBND KV（主线配置） |
| 长 q span / 超窗口 | 批量 kernel 每 query 只装一个 ≤KV_BLOCK 的 ORI tile，更大窗口转通用 kernel 分块 | 窗口 ≤KV_BLOCK(128) 时可走快速批量路径 |
| 显式 `cu_seqlens_*` 而非 seqused | replay 时无法由设备算子重算，需调用方自行原地更新 | 传 NPU 上的 `seqused_*`，让 cu 在 launch 前设备侧重算 |
| 图模式未 prepare | capture 时参数地址未绑定会报错 | capture 前用 `runner.prepare(...)` 绑定固定参数 |

---

## 7. 未支持类型 / 明确拒绝的场景

- **dtype**：q 仅 bf16/fp16；KV 记录仅 uint8（内部可 int8）；sinks 仅 fp32；索引/长度/页表仅 int32
- **head_dim**：仅 512
- **num_kv_heads**：仅 1
- **quant_mode / rope_head_dim / topk_value_mode / 原始侧稀疏索引与长度 / metadata**：已从接口去除，不再由调用方提供
- **mask 模式**：ori∈{0,3,4}，cmp∈{0,3}；其它值拒绝
- **`ori_mask_mode` 取值含义**：0=全量、3=causal、4=右对齐滑窗；不支持其它 mask 编码
- **布局组合**：非分页时 q/kv 布局必须一致
- **OS/OCS/HCA 路由**：不对外支持；host contract 显式拒绝，kernel 中相关实现已移除，仅保留 SWA + CSA

---

## 8. 边界值场景说明

| 边界 | 行为 |
|---|---|
| 全空 KV（ori/cmp 可见长度均 0 且无稀疏索引） | host 侧短路返回 `out=0`、`lse=sink`；避免空任务触发 SyncAll 跨核栅栏挂死 |
| `total_rows==0` | 从池分配 query 形状的 out/lse 直接返回 |
| `heads<4` | 补零到 16 计算，回写真实 head（兼容 N1=1..3） |
| `heads==1` | 同上，避免 cube 非法指令 |
| 稀疏索引路径 | 跳过全空 KV 的长度归约（不可能全空） |
| `ori_mask_mode=0` | 全量可见，`pre_tok=q_len,next_tok=kv_len`，窗口参数被忽略 |
| `ori_mask_mode=3` | causal，`next_tok=kv_len-q_len` |
| `ori_mask_mode=4` | 右对齐滑窗，`left/right` 裁剪，窗口越界按 clamp 处理 |
| `sinks=None` | 内部以 0 填充参与计算；lse 语义相应不含 sink 偏置 |
| `topk_length` 小于索引宽度 | 仅前 `topk_length` 个索引生效，其余忽略 |
| 页大小为 1 / 1024 | 均支持（`kv_pages` 可配），非分页与分页路径分别处理 |
| 输出缓冲 | 相同参数命中 runner matching，返回对象地址稳定；不同参数重新 prepare 时取 4 缓冲池另一槽，跨参数集保留结果需 clone |

**与 FlashMLA 的已知数值差异**：FlashMLA 文档称 no-KV 时 `lse=+inf`；本算子为 `lse=sink`。
若评审要求逐值对齐，需在全空 KV 短路分支改为 `+inf`（当前为保持已验证行为未改）。

---

## 9. Host API 异常处理

### 9.1 校验层级与失败时机
1. **契约校验（dispatch 前）**：`metadata_reason()` → `_contract()` 逐条返回错误消息，
   `_mqsfm_meta()` 遇非 "supported" 抛 `ValueError(reason)`；失败发生在**输出分配之前**，无显存副作用。
2. **内核入口校验**：`attention_run`/`run`/`run_records` 再次校验张量 contiguous、dtype、维度、route 所需 topk_length，
   抛 `ValueError` / `NotImplementedError`。
3. **调度失败**：不支持的记录格式/调度组合抛 `ValueError`（如 FP4 记录需要 bulk prefetch 调度）。

### 9.2 典型异常消息示例
- `mixed-quant sparse MLA requires q [T, N1, 512] or [B, S1, N1, 512]`
- `mixed-quant sparse MLA requires 1..128 query heads`
- `cmp_ratio must be 1 or 2`（本轮收紧）
- `cmp_mask_mode=3 requires ori_mask_mode=3 or 4`
- `ori_mask_mode=4 requires non-negative window bounds`
- 以下常量校验仍存在于内部 `_contract()`，但对应参数已从公开接口去除，调用方无法触发：`quant_mode=1`、`topk_value_mode=2`、`rope_head_dim=64`
- `FP4 compressed records need the bulk prefetch schedule`
- graph capture 未 prepare：`mixed-quant sparse MLA must be prepared with the captured arguments before graph capture`

### 9.3 图模式（ACLGraph）异常
- capture 期间调用未 prepare 的参数集 → `RuntimeError`
- 在 capture 期间调用 `prepare()` → `RuntimeError`
- 由 `seqused_*` 派生的 `cu_seqlens_*` 若源不在 NPU：capture 抛 `RuntimeError`；eager 复用抛 `RuntimeWarning`

### 9.4 长度原地更新的告警
eager 复用检测到 `seqused_*` 原地变化、`cu_*` 需在 launch 前重算时，会发出 `RuntimeWarning`
（告知派生 cu 已重算；显式传入的 cu 需调用方自行更新）。

### 9.5 常量与内部参数内化说明
本轮从公开接口去除了 6 个参数，均由算子内部注入固定值，kernel 计算路径不变：
- `quant_mode=1`、`rope_head_dim=64`、`topk_value_mode=1`（只支持逻辑索引查页表）；
- `ori_sparse_indices=None`、`ori_topk_length=None`（OS/OCS 路由不对外；DSpark noncausal 用 `ori_mask_mode=4 + ori_win_right>0` 表达，实机验证与显式索引路径逐值一致）；
- `metadata=None`（CANNBotDSL A5 plan 从不被引擎读取，CATLASS 自带 launch plan）。
adapter 侧保留 plan 查找仅作为 `wait_for_device_metadata(ATTENTION, ...)` 的 id 锚点，不向算子传递。

---

## 10. 评审检查清单（建议）

- [ ] 可选 lse 输出（schema `(Tensor, Tensor?)` + `return_softmax_lse` 开关）是否与 flashinfer 其它 MLA 算子风格一致
- [ ] `cmp_ratio` 收紧为 1/2（host 契约 + kernel 双重拦截）是否满足替换场景
- [ ] lse 全空 KV 语义（sink vs +inf）是否需与 FlashMLA 逐值对齐
- [ ] out 为 bf16 而非 FP8+scale 是否在组合级文档中被接受
- [ ] 15 张量参数 + 11 属性（只支持 SWA+CSA，已去除 6 个常量/内部参数）的接口规模是否合适
- [ ] 算子名去除 `_catlass` 后缀（`flashinfer::mixed_quant_sparse_flash_mla`）是否与其它算子命名一致
- [ ] 输出对象语义（runner matching 稳定 / 底层 4 缓冲池）是否需在公开文档显著标注
- [ ] graph capture 的 prepare 前置要求是否纳入接口文档
