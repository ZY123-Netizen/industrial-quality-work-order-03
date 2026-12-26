# backend（统一服务入口）

来源：03-0 §5.2 统一工程目录、03-1 任务5、03-2 任务5、03-3 任务5、03-4 任务2/3。

规划端点（待实现，均以统一 Schema 返回）：

| 模块 | 能力 | 对应 Schema |
| --- | --- | --- |
| 视觉 | PCB 检测、异常检测、铸件分类、尺寸测量 | `schemas/visual_result.schema.json` |
| 音频 | 音频上传与异常检测 | `schemas/audio_result.schema.json` |
| 融合 | 关联、规则/特征融合、冲突判定 | `schemas/association.schema.json`、`schemas/fusion_result.schema.json` |
| 诊断 | RAG 检索、VLM 理解、Agent 诊断、报告生成 | `schemas/diagnosis_result.schema.json` |

工程要求：

- 使用 FastAPI 封装统一入口；视觉与音频服务并行调用。
- 统一结果 Schema，保留来源ID（`visual_result_id`、`audio_result_id`、`model_version`、`rule_version`）。
- 实现超时处理、异常处理、日志记录和接口测试。
- 缺少必要数据时禁止输出完整质量结论。

当前状态：空目录占位，待实现。