# 算子接口字段表 — mixed_quant_sparse_flash_mla

> 用途：在 flashinfer 仓新增 `mixed_quant_sparse_flash_mla` **torch 接口**的评审字段清单。
> **评审口径**：注册到 `torch.ops.flashinfer.mixed_quant_sparse_flash_mla` 的 torch schema 本身，覆盖其全部 26 个入参与 2 个返回槽位。`backend`/`kernel_id` 虽为框架分发参数（不参与算子契约校验），但属于 torch 接口正式参数，纳入本表。只支持 SWA + CSA。`quant_mode`/`rope_head_dim`/`topk_value_mode`/`ori_sparse_indices`/`ori_topk_length`/`metadata` 已从接口去除，内部以固定值注入。
> 字段来源：`flashinfer/attention/catlass_mqsfm.py`、`flashinfer/operators/attention/mixed_quant_sparse_flash_mla/operator.py`（`_SCHEMA` / `_contract`）。
> 共 **15 个张量输入（前 2 个必需）+ 11 个 keyword-only 属性（含 return_softmax_lse）+ 2 个输出槽位（lse 可选）**。
> 记号：`total_rows = T`（TND）或 `B*S1`（BSND）；`N1` = query heads；`topk` = 稀疏候选数；`batch` 由 `cu_seqlens_q(batch+1)` 或 `seqused_q(batch)` 推导。
> 口径：字段分组 INPUT/INPUT(OPTIONAL)/ATTR(OPTIONAL)/OUTPUT（ATTR 均为带默认值的可选参数）；字段类型 tensor/FLOAT/INT/STRING；输出位于表尾；Format 统一 ND。

## 字段总表

| 算子名称 | 字段分组 | 字段名称 | 字段类型 | 字段类型范围 | 算子需要shape | 默认值 | Format | 备注 |
|---|---|---|---|---|---|---|---|---|
| mixed_quant_sparse_flash_mla | INPUT | q | tensor | bfloat16 / float16 | `[T,N1,512]`(TND) 或 `[B,S1,N1,512]`(BSND) | 无（必需） | ND | 已做 Q Norm/Q RoPE；N1∈[1,128]，末维恒 512 |
| mixed_quant_sparse_flash_mla | INPUT | ori_kv | tensor | uint8 | PA_BBND `[pages,page,1,528]`；非分页 `[rows,1,528]` | 无（必需） | ND | 528B=512B E4M3 数据+16B packed E8M0 scale；单 KV head；`shape[-2]==1` |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cmp_kv | tensor | uint8 | PA_BBND `[pages,page,1,288]`；非分页 `[rows,1,288]` | None | ND | 288B=256B E2M1(FP4)+32B E4M3 scale；省略则走 SWA，提供时必须同时提供 cmp_sparse_indices 走 CSA；HCA/OS/OCS host 拒绝 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cmp_sparse_indices | tensor | int32 | `[T,topk]` | None | ND | 压缩侧 top-k token 索引；无 cmp_kv 时不得传入 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | ori_block_table | tensor | int32 | `[batch,pages]` | None | ND | 原始侧逻辑页→物理页映射；PA_BBND 时必需 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cmp_block_table | tensor | int32 | `[batch,pages]` | None | ND | 压缩侧页表；有 cmp_kv 且 PA_BBND 时必需 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cu_seqlens_q | tensor | int32 | `[batch+1]` | None | ND | query 累计序列长度；TND 时与 seqused_q 二选一 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cu_seqlens_ori_kv | tensor | int32 | `[batch+1]` | None | ND | 原始 KV 累计长度；TND-KV 时与 seqused_ori_kv 二选一 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cu_seqlens_cmp_kv | tensor | int32 | `[batch+1]` | None | ND | 压缩 KV 累计长度；TND-KV 且有 cmp 时二选一 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | seqused_q | tensor | int32 | `[batch]` | None | ND | query 有效长度；TND 时与 cu_seqlens_q 二选一 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | seqused_ori_kv | tensor | int32 | `[batch]` | None | ND | 原始 KV 有效长度；PA_BBND 时必需 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | seqused_cmp_kv | tensor | int32 | `[batch]` | None | ND | 压缩 KV 有效长度；PA_BBND 且有 cmp 时必需 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cmp_residual_kv | tensor | int32 | `[batch]` | None | ND | 压缩侧尾部残差长度（causal cmp 时参与边界计算） |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | cmp_topk_length | tensor | int32 | `[total_rows]` | None | ND | 每个 query 压缩侧实际有效 topk 数 |
| mixed_quant_sparse_flash_mla | INPUT(OPTIONAL) | sinks | tensor | float32 | `[N1]` | None | ND | per-head attention sink 偏置；参与 softmax 与 lse；非 contiguous 报错 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | cmp_ratio | INT | 1 / 2 | N/A | 1 | ND | 压缩比：压缩 KV 长度相对原始长度的倍率；本轮已收紧，host 契约与 kernel 入口双重拦截非 1/2 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | ori_mask_mode | INT | 0 / 3 / 4 | N/A | 0 | ND | 原始侧 mask：0=全量可见，3=causal，4=右对齐滑窗 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | cmp_mask_mode | INT | 0 / 3 | N/A | 0 | ND | 压缩侧 mask：0=按 topk，3=causal；=3 时要求 ori_mask_mode∈{3,4} |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | ori_win_left | INT | mode=4 时 ≥0；否则忽略 | N/A | -1 | ND | 滑窗左界；仅 mode=4 消费，其余模式被归一为 -1 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | ori_win_right | INT | mode=4 时 ≥0；否则忽略 | N/A | -1 | ND | 滑窗右界；同上 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | layout_q | STRING | TND / BSND | N/A | "TND" | ND | query 布局；须与 q 维度匹配 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | layout_kv | STRING | TND / BSND / PA_BBND | N/A | "PA_BBND" | ND | KV 布局；非分页时须与 layout_q 相同 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | softmax_scale | FLOAT | >0 或 None | N/A | None | ND | SDPA 缩放；None 时取 512**-0.5 |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | return_softmax_lse | INT | True/False（`bool` 属性） | N/A | False | ND | 可选 lse 输出开关；False 只返回 out，True 返回 (out, lse) |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | backend | STRING | "auto" / 指定后端名 | N/A | "auto" | ND | 后端选择；torch schema 参数 `str? backend="auto"`，框架分发参数（不参与算子契约校验） |
| mixed_quant_sparse_flash_mla | ATTR(OPTIONAL) | kernel_id | STRING | 任意 kernel id 或 None | N/A | None | ND | 指定 kernel id；torch schema 参数 `str? kernel_id=None`，用于锁定 kernel 实现/graph capture 绑定（不参与算子契约校验） |
| mixed_quant_sparse_flash_mla | OUTPUT | out | tensor | bfloat16 / float16（同 q） | 与 q 同形 `[T,N1,512]` / `[B,S1,N1,512]` | —（返回） | ND | Core Attn 输出；非 FP8（FP8 cast 在 epilogue）；runner matching 命中时对象地址稳定 |
| mixed_quant_sparse_flash_mla | OUTPUT | lse（可选） | tensor | float32 | `[total_rows,N1]` = `[s_q,h_q]` | —（返回） | ND | 仅 `return_softmax_lse=True` 时返回有效值，默认返回 None；含 sink 项，全空 KV 时 lse=sink（FlashMLA 文档为 +inf） |

## 字段计数与分组汇总

| 分组 | 字段数 | 必需字段 |
|---|---|---|
| INPUT | 2 | q、ori_kv |
| INPUT(OPTIONAL) | 13 | PA_BBND 时 ori_block_table / seqused_ori_kv 必需；TND 时 cu/seqused_q 二选一；CSA 需 cmp_sparse_indices |
| ATTR(OPTIONAL) | 11 | 全部为带默认值的 keyword-only 参数（含 backend/kernel_id/return_softmax_lse；已去除 quant_mode/rope_head_dim/topk_value_mode） |
| OUTPUT | 2 | out 始终返回；lse 仅 return_softmax_lse=True 时有效（schema 第二槽位为 Tensor?） |

**字段类型计数**：tensor 17（15 张量输入 + out、lse）、INT 7（含 return_softmax_lse bool 属性）、FLOAT 1（softmax_scale）、STRING 3（layout_q、layout_kv、backend、kernel_id），合计 28 行（26 入参 + 2 输出槽位）。

## 关键约束速查（评审关注点）

| 约束项 | 规则 | 失败行为 |
|---|---|---|
| q 维度/dtype | `[T,N1,512]`/`[B,S1,N1,512]`，bf16/fp16，N1∈[1,128] | dispatch 前 ValueError |
| KV 记录 | ori 528B / cmp 288B，uint8，单 KV head | dispatch 前 ValueError |
| 无 cmp_kv | 不得传 cmp_sparse_indices，且 cmp_mask_mode 必须为 0 | dispatch 前 ValueError |
| 索引/长度 | int32，行数=total_rows，topk≥1 | dispatch 前 ValueError |
| PA_BBND 页表 | ori_block_table + seqused_ori_kv 必需，有 cmp 另需 cmp_block_table + seqused_cmp_kv | dispatch 前 ValueError |
| mask 组合 | ori∈{0,3,4}，cmp∈{0,3}；cmp=3 要求 ori∈{3,4}；ori=4 要求窗口≥0 | dispatch 前 ValueError |
| cmp_ratio∈{1,2} | 非 1/2 被 host 契约与 kernel 入口拦截 | dispatch 前 ValueError |
| 只支持 SWA + CSA | OS/OCS/HCA 路由 host contract 显式拒绝，kernel 实现已移除；SWA/CSA 全场景走融合 record kernel，不路由稠密反量化；topk_value_mode=2 物理索引仅内部保留 | cmp_kv 必须搭配 cmp_sparse_indices |
| 窗口归一 | mode=0/3 时 ori_win_left/right 强制归一为 -1（不进缓存键、不参与窄页裁剪） | 静默归一 |
| graph capture | capture 前须 runner.prepare 绑定固定参数地址 | capture 时 RuntimeError |
