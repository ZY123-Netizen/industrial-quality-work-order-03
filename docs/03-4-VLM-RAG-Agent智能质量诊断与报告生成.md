# 工单03-4：VLM + RAG + Agent 智能质量诊断与报告生成

承接 03-1、03-2、03-3。

## 任务清单
1. 工业质量知识库建设与 RAG 检索（MinerU/OCR、BGE Embedding、Milvus/Qdrant、BM25+Dense+RRF+Reranker，返回文档/章节/页码证据）
2. VLM 视觉质量理解（Qwen3-VL，接收原图/检测框/异常热力图，与 CV 结果一致性校验，证据不足明确输出无法确认）
3. 多模态质量诊断 Agent（LangGraph 状态化工作流，统一调用各检测与 RAG，输出原因/证据/处理建议）
4. 结构化质量诊断结果生成（schemas/diagnosis_result.schema.json）
5. 质量报告自动生成（10 项必备内容，支持 PDF/HTML 导出）
6. 低置信度拦截和人工复核（阈值门控、冲突转复核、关键尺寸确定性规则、保存复核记录）

## 置信度阈值（建议初始值，须验证集校准）
- >= 0.80：允许输出自动诊断建议，保留证据引用
- 0.60 ~ 0.80：标记待复核
- < 0.60：强制人工复核，不输出确定性诊断结论
（不得把 LLM 自报置信度当成统计意义上的模型概率）

## 目录
- algorithms/diagnosis/{rag,vlm,agent,evaluation,report}
- knowledge_base/{documents,chunks,metadata}
- prompts/ · workflows/ · configs/{model,prompts,workflow}
- tests/{golden,injection,integration}
- schemas/diagnosis_result.schema.json

## 分支
feature/03-4-quality-rag · feature/03-4-vlm · feature/03-4-diagnosis-agent · feature/03-4-report · test/03-4-agent-golden

## 一票否决
无真实质量标准或检测证据直接生成确定性原因；低置信度未转人工复核；Agent 输出不符合 JSON Schema；提示注入绕过系统规则；报告数据与算法实际输出不一致；RAG 引用无法追溯。
