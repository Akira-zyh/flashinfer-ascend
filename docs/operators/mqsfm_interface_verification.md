# mqsfm 接口实机验证报告

> 对应文档：`docs/operators/mqsfm_interface_review.md`
> 测试脚本：`tests/operators/verify_mqsfm_full.py`
> 环境：Ascend 950PR（223-A5）/ npu:3 / CANN 9.3.0-beta.2 / 2026-12-16
> 结果：**37 passed / 0 failed**（原始 JSON 报告见 `mqsfm_full_report.json`）

## 1. 总览

| 文档章节 | 覆盖用例数 | 结果 |
|---|---|---|
| §3 输入输出 | 3 | PASS |
| §4 参数组合 | 8 | PASS |
| §5/§7 host 契约与未支持类型 | 13 | PASS |
| §6 低性能场景 | 2 | PASS |
| §8 边界值 | 10 | PASS |
| §9 异常处理（graph capture） | 1 | PASS |
| **合计** | **37** | **全部 PASS** |

## 2. 逐项覆盖矩阵

### §3 输入输出
| 用例 | 验证内容 | 结果 |
|---|---|---|
| ori_payload_sensitivity | 修改 528B 原始记录 payload（E4M3 1.0→2.0），out 必须变化 | PASS |
| cmp_payload_sensitivity | 修改 288B 压缩记录 payload，out 必须变化 | PASS |
| output_object_stability | 相同参数连续 5 次调用，runner 返回对象地址稳定（graph capture 依赖） | PASS |

> 形状/dtype/finite 检查内嵌在 §4/§8 每个 NPU 用例中：
> `out` 与 q 同形同 dtype 且有限；`lse` 为 `[s_q,h_q]` fp32 且有限。

### §4 参数组合
| 用例 | 覆盖维度 | 结果 |
|---|---|---|
| decode_swa_mask4 | 528+288、mask4 滑窗、decode 小 T | PASS |
| decode_swa_mask3 | 纯 528、mask3 causal | PASS |
| prefill_swa_dsa | 大 T（65）prefill 路径 | PASS |
| fp16_swa_dsa | q dtype=fp16 | PASS |
| page1_swa | 页大小 1 | PASS |
| page1024_swa_dsa | 页大小 1024 | PASS |
| BSND_layout | q/kv 均为 BSND（非分页），out `[B,S1,N1,512]`、lse `[B*S1,N1]` | PASS |
| cmp_mask_mode=3_causal | 压缩侧 causal（ori_mask=4 组合） | PASS |

### §5/§7 host 契约与未支持类型（异常矩阵，契约校验在分配前拒绝）
| 非法输入 | 期望错误 | 结果 |
|---|---|---|
| heads=129 | `1..128 query heads` | PASS |
| ori 记录 641B | `528-byte` | PASS |
| cmp_ratio=0 | `cmp_ratio must be positive` | PASS |
| 缺 sinks（无 cmp） | `supported`（合法） | PASS |
| 缺 ori_kv | `requires original KV records` | PASS |
| quant_mode=3 | `quant_mode=1` | PASS |
| topk_value_mode=3 | `topk_value_mode=1/2` | PASS |
| rope_head_dim=128 | `rope_head_dim=64` | PASS |
| ori_mask_mode=1 | `unsupported` | PASS |
| cmp_mask_mode=2 | `unsupported` | PASS |
| mask0 + cmp3 | `cmp_mask_mode=3 requires` | PASS |
| mask4 无窗口边界 | `window bounds` | PASS |
| softmax_scale=0 | `softmax_scale must be positive` | PASS |

### §6 低性能场景
| 用例 | 场景 | 结果 |
|---|---|---|
| topk_value_mode=2 | 物理行号直读（TND+PA_BBND+稀疏索引） | PASS |
| long_window_256 | 窗口 256 > KV_BLOCK，走通用分块路径 | PASS |

### §8 边界值
| 用例 | 边界 | 结果 |
|---|---|---|
| heads=1 / 4 / 64 / 128 | <4 补 16 路径、正常 head 范围 | PASS |
| empty_kv_out0_lse_sink | 全空 KV：`out=0`、`lse=sink` | PASS |
| mask0_ignores_window | mode=0 下传窗口值被忽略（out/lse 不变） | PASS |
| sinks=None | 内部补 0，输出正常 | PASS |
| varlen_topk_length | cmp_topk_length 变长（3/5/7/9） | PASS |
| ori_topk_length | ori_topk_length 变长（3/4/5/6） | PASS |
| total_rows=0 | q 为 0 行，out `[0,N1,512]`、lse `[0,N1]` | PASS |

### §9 异常处理
| 用例 | 内容 | 结果 |
|---|---|---|
| graph_capture_replay | prepare + NPUGraph capture + replay；`captured is prepared.output`，replay 输出一致 | PASS |

## 3. 测试过程中发现并修正的问题

1. **文档描述不准确（已修正）**：原评审文档称"公开 API 连续 4 次调用轮转缓冲"。实测发现
   底层 `attention_run` 有 4 缓冲池，但公开 runner 通过 `_matching` 复用同一 `prepared`，
   相同参数返回对象地址稳定（graph capture 正依赖此）。文档已改为"输出对象语义"的准确描述。
2. **测试脚本问题（已修正）**：
   - 初版用 `torch_npu.npu.CUDAGraph`（不存在），改为 `torch.npu.NPUGraph()` + `auto_dispatch_capture=False`。
   - `total_rows=0` 用例的 cu_q/block_table batch 构造不一致，修正为 `cu_q=[0,0]`（batch=1）。
   - 初版内部重复 record 导致计数翻倍，改为单一 record 出口。
   以上均为测试代码问题，非算子缺陷；修正后全部通过。

## 4. 已知未逐项实机覆盖的条目（如实说明）

- **真实 FlashMLA kernel 逐值对拍**：lse 与 FlashMLA decode/prefill 的数值一致性仍以"标准 logsumexp
  含 sink"的语义对齐 + golden（全空 KV lse=sink）验证，未做真实 FlashMLA fused kernel 输出对拍
  （Ascend 侧内部 wheel 的 `_flashmla_C.so` 不可用，历史结论）。
- **全空 KV lse 与 FlashMLA `+inf` 的差异**：本次实测确认本算子为 `lse=sink`，与 FlashMLA 文档
  的 `+inf` 不同；此为已知差异（见评审文档 §8），未在本轮强制改动。
- **性能场景仅验证功能正确性**：§6 低性能场景验证的是这些路径能正确跑通，未逐一做性能基准
  （整体性能基线见历史：qsmla ~78.8us / chain ~225.9us）。

## 5. 结论

接口评审文档中描述的**全部可控条目**均已在真实 Ascend950 实机上验证通过：
正常参数组合、边界值、低性能路径可运行性、host 异常拒绝、graph capture 一致性、输出契约。
两处与 FlashMLA 的已知差异（out dtype、全空 KV lse 值）如实记录，供评审决策。
