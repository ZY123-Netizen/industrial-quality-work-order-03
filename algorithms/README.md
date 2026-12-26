# algorithms（算法模块索引）

| 子工单 | 目录 | 数据集 | 说明 |
| --- | --- | --- | --- |
| 03-1 视觉缺陷检测与精密测量 | `vision/` | D01、D02、D03 | 见 `vision/README.md` |
| 03-2 水泵音频异常检测与跨工况泛化 | `audio/` | D04、D05 | 见 `audio/README.md` |
| 03-3 视觉与音频多模态融合 | `fusion/` | real_pairs、synthetic_pairs（由 03-1/03-2 输出配对） | 见 `fusion/README.md` |
| 03-4 VLM + RAG + Agent 智能质量诊断 | `diagnosis/` | 知识资料、检测结果 | 见 `diagnosis/README.md` |

模块间依赖：03-1、03-2 → 03-3 → 03-4 → 综合演示。

当前状态：仅骨架与规范文档，代码待实现。