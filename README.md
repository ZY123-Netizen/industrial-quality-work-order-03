# 工业产品智能质检系统 — 工单03（智能化实现）

本目录是**工单03（03-0 ~ 03-4）**的工程骨架，按工单03-0 第 5.2 节「统一工程目录」与五个子工单的任务、目录、Schema、工程化规范综合建立，用于承接工单02 MVP Baseline 之后的核心算法实现、多模态融合与智能质量诊断。

> 工单03 承接关系：**工单01（产业认知）→ 工单02（MVP Baseline）→ 工单03（智能化实现）→ 工单04（部署上线）→ 工单05（运行迭代）**。
> 本目录为工程骨架：目录结构、接口契约、评测与工程规范已就位；数据集原始文件、模型代码与权重、评测脚本、接口实现尚未接入。所有指标必须来自真实测试集上的实测输出，本文件不提供任何占位或编造数值。

---

## 1. 项目定位与总体架构

工单02 的 Baseline 主要解决单一数据类型、单一任务下的检测问题；工单03 要在其基础上完成四项子工单并做一次端到端综合联调，形成**真实可运行、数据可追溯、指标可复算、异常可处理**的工业智能质检系统。

```
输入（产品ID / 外观图 / 尺寸图+标定 / 运行音频）
   │
   ├── 03-1 视觉缺陷检测与精密测量 ──→ 视觉质量结果（缺陷框/热力图/尺寸/OK-NG）
   │         YOLO增强 · PatchCore · ResNet18/EfficientNet · 相机标定+亚像素测量
   │
   ├── 03-2 水泵音频异常检测与泛化 ──→ 音频质量结果（状态/异常分数/置信度）
   │         STFT/Mel/MFCC · CNN/AE/AST · 噪声鲁棒 · 跨工况泛化
   │
   ├── 03-3 视觉与音频多模态融合 ────→ 综合质量结果（关联/融合/冲突/待复核）
   │         统一ID关联 · 规则决策融合 · 特征融合 · 冲突识别
   │
   └── 03-4 VLM+RAG+Agent 智能诊断 ─→ 结构化质量诊断报告
            质量知识库 · Qwen3-VL · LangGraph Agent · 证据校验 · 低置信拦截
   │
   └── 03-0 综合实战：工业水泵多模态智能质检端到端联调 + 报告导出 + 人工复核留痕
```

### 1.1 四个子工单的输入输出依赖

| 子工单 | 输入 | 核心处理 | 输出 |
| --- | --- | --- | --- |
| 03-1 | D01、D02、D03 图像及测量标定数据 | 视觉检测、异常定位、尺寸测量 | 视觉质量结果 |
| 03-2 | D04、D05 音频及工况信息 | 音频预处理、异常识别、泛化评测 | 音频质量结果 |
| 03-3 | 03-1 视觉结果、03-2 音频结果、关联信息 | 多模态关联、融合、质量判定 | 综合质量结果 |
| 03-4 | 检测结果、质量规则、知识资料 | 证据检索、原因分析、报告生成 | 结构化质量诊断报告 |

下游依赖：`03-1 / 03-2 → 03-3、03-4`；`03-3 → 03-4`；`03-4 → 综合 MVP`。
每个子工单必须建立独立开发分支，合并到统一主干；统一接口字段、数据版本、模型版本与实验编号；四个子工单必须进行至少一次端到端联调。

### 1.2 关键数据边界（务必遵守）

- **D03 Casting 与 D04 MIMII Pump 虽然都服务于工业水泵场景，但不能直接视为同一台水泵、同一件产品的同步视觉与音频数据。**
- 03-3 必须建立**可核验的配对数据**：`pairing_type=real` 表示有真实产品或检测事件关联证据；`pairing_type=synthetic` 表示模拟或人工构造配对。
- 模拟配对数据必须标记 `synthetic`，**不得当作真实多模态测试结果**。真实多模态效果必须通过同一产品、同一检测批次的同步采集数据验证。
- 所有基准与指标以工单02 的实际 Baseline 和工单03 的实测结果为准，**不得更换测试集制造指标提升**。

---

## 2. 五个子工单详细内容

### 2.1 工单03-1：视觉缺陷检测与精密测量算法增强

- **数据集**：D01 DeepPCB、D02 MVTec AD、D03 Casting（+ 标定板/标准件）
- **核心技术栈**：YOLO（多尺度特征融合、FPN/PAN、IoU类损失）、PatchCore（ResNet特征、Nearest Neighbor、Anomaly Map）、ResNet18/EfficientNet（迁移学习、Grad-CAM）、OpenCV（相机标定、畸变校正、亚像素边缘、几何测量）
- **五项任务**：
  1. PCB 六类缺陷检测算法增强（小目标检测层、特征金字塔、多尺度训练、数据增强；输出类别/置信度/坐标/可视化）
  2. 未知异常检测与缺陷定位增强（PatchCore 基线，可对比 PaDiM/FastFlow；Image AUROC、Pixel AUROC、AUPRO；输出图像级异常分数与像素级热力图）
  3. 水泵叶轮铸件外观检测增强（OK/NG 分类、类别不均衡、混淆矩阵、Grad-CAM 解释性辅助）
  4. 工业视觉精密测量（相机标定、像素-物理映射、去畸变、亚像素边缘、长度/直径/间距/孔径、标准件真值、公差判定、误差输出）
  5. 视觉结果统一封装与服务化（统一 Schema 供 03-3/03-4 调用）
- **工程红线**：缺陷检测不能只输出图片级 OK/NG；Grad-CAM 只能作解释性可视化，不能冒充真实缺陷分割；精密测量必须有标定数据和真实尺寸标准件作为依据。建议教学验证目标：标准件测量平均绝对误差 ≤ 0.10 mm、重复测量标准差 ≤ 0.05 mm（建议目标，非已实现性能）。

### 2.2 工单03-2：水泵音频异常检测与跨工况泛化

- **数据集**：D04 MIMII Pump（主要训练/验证）、D05 MIMII DUE（跨工况泛化，选做）
- **核心技术栈**：Librosa/SoundFile、STFT/Mel Spectrogram/MFCC、SpecAugment/加噪/混响/SNR控制、CNN/AutoEncoder/AST、重构误差与异常分数、Precision/Recall/F1/AUC/ROC、FastAPI
- **五项任务**：
  1. 音频数据预处理与特征工程（统一采样率/声道/格式、切片补齐、波形/STFT/Mel/MFCC 图、元数据）
  2. 音频异常检测模型增强（复现工单02 Log-Mel + CNN 基线，对比 CNN/AutoEncoder，正常建模 vs 异常分类，设置阈值，输出状态与异常分数）
  3. 噪声鲁棒性与微弱异常识别（噪声增强、不同 SNR 对比、阈值对误报漏报影响）
  4. 跨工况音频泛化测试（D04 训练 → D05 测试，训练域/测试域划分，域适配/归一化/增强）
  5. 音频检测结果服务化（统一输出格式）
- **工程红线**：`anomaly_score` 与 `confidence` 含义不同，须在接口文档明确计算方式，不得混用；人工加噪样本属增强测试数据，不得宣称为真实现场采集；D05 未完成时须保留跨工况验证设计说明，但不得宣称已通过跨工况泛化验证。

### 2.3 工单03-3：视觉与音频多模态融合质量判定

- **核心技术栈**：Pandas/Pydantic（数据关联、统一ID、时间戳）、Feature Concatenation/加权融合/Cross-Attention、Late Fusion/置信度加权/规则引擎/冲突检测、FastAPI/REST API/JSON Schema/pytest
- **五项任务**：
  1. 多模态数据关联与统一 Schema 设计（`product_id`、`batch_id`、`inspection_id`、`timestamp`、`pairing_type`，未配对数据隔离）
  2. 基于规则的多模态决策融合（接收视觉/尺寸/音频结果，统一置信度，设计质量规则，处理冲突，输出 OK/NG/待复核，保留原始结果与融合依据）
  3. 多模态特征融合模型实现（获取 03-1/03-2 中间层特征，统一维度，拼接/加权/Cross-Attention，对比单模态与多模态，记录配对类型与模型版本）
  4. 模态冲突识别与质量决策（一致性/低置信度/关键尺寸超差约束，冲突样本待复核，输出冲突原因与证据，记录人工复核结论）
  5. 多模态融合服务化与可视化（接入工单02 MVP 平台，展示各模态与融合结果、置信度/异常分数、冲突筛选、人工复核回填）
- **验收口径**：真实配对测试集充足时，同批样本分别评估视觉单模态、音频单模态与多模态，建议多模态 F1/AUROC 较最佳单模态提升 ≥ 3 个百分点（挑战目标）；真实配对不足时，以融合接口、规则决策、冲突处理和模拟配对流程验收，不得将模拟结论表述为真实工业效果。至少完成三种融合方案对比，不能只做两个模型结果简单拼接。

### 2.4 工单03-4：VLM + RAG + Agent 智能质量诊断与报告生成

- **核心技术栈**：MinerU/OCR/表格结构提取、BGE Embedding、Milvus/Qdrant、BM25/Dense Retrieval/RRF/BGE-Reranker、Qwen3-VL、LangGraph/Function Calling/状态管理、Pydantic/JSON Schema、RAGAS（Faithfulness/Context Recall/Answer Relevance）
- **六项任务**：
  1. 工业质量知识库建设与 RAG 检索（整理工单01业务资料，文档解析与结构化，提取型号/零件/缺陷/标准/公差，分块与Metadata，向量索引，向量+关键词检索，返回文档/章节/页码证据）
  2. VLM 视觉质量理解（接收原始图/检测框/异常热力图，识别可见缺陷，生成外观描述，与 CV 结果一致性校验，证据不足明确输出无法确认）
  3. 多模态质量诊断 Agent（LangGraph 状态化工作流，统一调用视觉/尺寸/音频/融合/RAG，输出原因、证据来源与处理建议，判断是否人工复核）
  4. 结构化质量诊断结果生成（标准化 Schema，可被前端与业务系统解析）
  5. 质量报告自动生成（含产品信息、时间/编号、外观/尺寸/音频/融合结果、质量等级与诊断说明、原始证据与知识来源、人工复核意见、报告与模型版本；支持 PDF/HTML 导出）
  6. 低置信度拦截和人工复核（置信度阈值、冲突转复核、关键尺寸确定性规则、缺数据禁出完整结论、保存复核与修改记录）
- **建议初始阈值**（须用验证集校准，不得把 LLM 自报置信度当统计概率）：`confidence_score >= 0.80` 允许输出自动诊断建议并保留证据引用；`0.60 <= score < 0.80` 标记待复核；`score < 0.60` 强制人工复核、不输出确定性结论。

### 2.5 工单03-0：综合实战与端到端联调

综合实战案例：**工业水泵产品多模态智能质检**，建议完整流程 9 步：

1. 选择一个具有明确产品 ID 的水泵检测样本
2. 外观图像 → 调用 03-1 视觉检测模型
3. 尺寸图像 + 标定信息 → 完成尺寸测量
4. 同一产品或同一检测事件的音频 → 调用 03-2 音频异常检测模型
5. 03-3 完成视觉、尺寸、音频结果关联与融合
6. 融合结果 → 03-4 质量诊断 Agent
7. Agent 检索质量标准和缺陷知识，生成诊断结果
8. 低置信度或模态冲突样本触发人工复核
9. 生成完整的工业产品质量检测报告

六个验收关卡：产品数据输入（必过）→ 视觉与尺寸检测（一票否决）→ 音频异常检测（一票否决）→ 多模态融合（一票否决）→ 智能质量诊断（一票否决）→ 质量报告与人工复核（必过）。不能只验收四个独立模型，必须验证算法结果能够串联形成完整质检流程。

---

## 3. 目录结构

```
项目3/                                  # 对应统一仓库 industrial-quality-inspection
├── frontend/                           # 前端（检测页面 / 白盒调试工作台）
├── backend/                            # FastAPI 后端服务
├── algorithms/                         # 四大算法模块（对应 03-1 ~ 03-4）
│   ├── vision/                         # 03-1
│   │   ├── detection/                  #   PCB 六类缺陷检测（YOLO 增强）
│   │   ├── anomaly/                    #   未知异常检测与定位（PatchCore）
│   │   ├── classification/             #   铸件 OK/NG 分类（ResNet18/EfficientNet）
│   │   └── measurement/                #   相机标定、精密测量、公差判定
│   ├── audio/                          # 03-2
│   │   ├── preprocessing/  features/  models/  evaluation/  inference/
│   ├── fusion/                         # 03-3
│   │   ├── association/  decision/  feature_fusion/  inference/
│   └── diagnosis/                      # 03-4
│       ├── rag/  vlm/  agent/  evaluation/  report/
├── datasets/                           # 数据（原始数据与权重不入库）
│   ├── D01_DeepPCB/  D02_MVTecAD/  D03_Casting/
│   │   └── (每个数据集同构：raw/ processed/ annotations/ splits/)
│   ├── D04_MIMII_Pump/  D05_MIMII_DUE/
│   ├── calibration/                    # 标定板、尺寸标准件及真值（03-1 任务4）
│   ├── real_pairs/                     # 真实配对数据（pairing_type=real）
│   └── synthetic_pairs/                # 模拟配对数据（pairing_type=synthetic）
├── knowledge_base/                     # 03-4 质量知识库
│   ├── documents/  chunks/  metadata/
├── configs/                            # 统一配置（pcb/anomaly/casting/measurement/model/prompts/workflow）
├── schemas/                            # 统一接口契约（JSON Schema）
├── prompts/  workflows/                # 03-4 Prompt 与 Agent 流程图（版本化）
├── models/                             # 模型权重与版本说明（权重不入库）
├── tests/                              # unit/ integration/ golden/ security/ injection/
├── experiments/                        # 实验记录（配置、日志、结果）
├── badcases/                           # Badcase 归因记录
├── reports/                            # 评测报告与质量报告
├── scripts/  outputs/  docs/  docker/
├── requirements.txt
├── .gitignore
└── README.md
```

每个数据集 D01—D05 同构：`raw/`（原始数据，不入库）、`processed/`（标准化处理后，不入库）、`annotations/`（标注）、`splits/`（训练/验证/测试划分）。

---

## 4. 统一数据映射

| 编号 | 数据集 | 任务类型 | 对应子工单 |
| --- | --- | --- | --- |
| D01 | DeepPCB | 目标检测（六类 PCB 缺陷） | 03-1 |
| D02 | MVTec AD | 异常检测（图像级 + 像素级） | 03-1 |
| D03 | Casting | 分类（铸件 OK/NG）+ 外观 | 03-1 / 03-3（视觉侧） |
| D04 | MIMII Pump | 音频异常检测（正常/异常） | 03-2 |
| D05 | MIMII DUE | 音频跨工况泛化（选做） | 03-2 |

必须使用工单01 确定的数据集，不允许用其他数据集替换必做数据。数据入库六步：原始数据备份 → 格式解析（图片尺寸、音频采样率、标签格式）→ 标签检查 → 重复与损坏检查 → 防同源泄漏划分 → 生成数据集清单与版本号。原始数据与模型权重不入库。

---

## 5. 统一接口契约（schemas/）

统一接口字段、数据版本、模型版本与实验编号；模型结果必须保留来源 ID，不能只保存最终 OK/NG。典型结构示例（仅为格式示例，不是真实检测结果，不适用字段用 `null` 或空数组）：

- **视觉结果（03-1）**：`sample_id`、`dataset_id`、`task_type=visual_inspection`、`model_version`、`inspection_result{status, defects[class_name,confidence,bbox], anomaly_score, measurements[item,measured_mm,reference_mm,tolerance_min_mm,tolerance_max_mm,status]}`
- **音频结果（03-2）**：`sample_id`、`dataset_id`、`task_type=audio_anomaly_detection`、`model_version`、`prediction{status,anomaly_score,confidence}`、`features{sample_rate,duration_seconds}`、`inference_time_ms`
- **多模态关联（03-3）**：`inspection_id`、`product_id`、`batch_id`、`pairing_type=real|synthetic`、`visual_result_id`、`audio_result_id`、`timestamp`
- **融合结果（03-3）**：`inspection_id`、`fusion_result{quality_status,visual_status,measurement_status,audio_status,conflict_detected,review_reason}`（输出 OK / NG / REVIEW）
- **诊断报告（03-4）**：`inspection_id`、`product_info`、`inspection_summary`、`quality_level`、`visual_findings`、`measurement_findings`、`audio_findings`、`fusion_result`、`possible_causes`、`evidence_sources`、`confidence_score`、`handling_suggestion`、`review_required`

具体字段定义见 `schemas/*.schema.json`。

---

## 6. 工程化与协作规范

### 6.1 Git 分支与版本管理

统一仓库、独立分支、合并主干：

| 用途 | 分支 |
| --- | --- |
| 稳定可运行版本 / 集成开发 | `main`、`develop` |
| 03-1 | `feature/03-1-pcb-detection`、`feature/03-1-anomaly`、`feature/03-1-measurement`、`test/03-1-golden` |
| 03-2 | `feature/03-2-audio-preprocess`、`feature/03-2-audio-model`、`feature/03-2-noise-robust`、`feature/03-2-cross-domain` |
| 03-3 | `feature/03-3-data-association`、`feature/03-3-decision-fusion`、`feature/03-3-feature-fusion`、`feature/03-3-conflict-review` |
| 03-4 | `feature/03-4-quality-rag`、`feature/03-4-vlm`、`feature/03-4-diagnosis-agent`、`feature/03-4-report`、`test/03-4-agent-golden` |

- **Commit**：Conventional Commits（`feat` / `fix` / `test` / `docs` / `refactor`），如 `feat(vision): 增加PCB小目标缺陷检测`。
- **Tag 版本**：`wo03-1-v0.1-baseline` / `v0.5-optimized` / `v1.0-release`（其他子工单同理）。
- **过程证据**：每个子工单 ≥ 12~15 次有效 Commit、≥ 2~3 次实质 Code Review；Git 地址、分支与 Commit、合并记录、Tag、测试报告、实验日志、运行截图。

### 6.2 统一实验与版本追溯

每次算法实验必须记录：实验 ID、工单与子工单编号、数据集编号及版本、训练/验证/测试集划分、模型名称/版本/权重文件、训练与推理参数及阈值、核心评测指标、典型 Badcase 和分析结论、Git Commit 与代码版本、AI 辅助研发记录及人工审查结果。

### 6.3 AI 工具应用证据

四个子工单不能只写「使用 ChatGPT、Cursor 辅助开发」，每个子工单**至少提交 3 条**具有实际研发价值的 AI Prompt 记录，含原始 Prompt、AI 输出、人工修改与最终运行结果。注意：AI 不能凭空补齐缺失的真实产品关联关系，不能将没有真实来源的质量标准写入知识库，AI 性能优化建议须经实验验证。

### 6.4 工程红线

- 不提交完整原始数据集、临时图片与中间缓存、本地虚拟环境、模型大文件（用模型仓库/制品管理记录权重）、密钥密码及个人路径。
- 保留测试结果与配置文件；统一测量单位为 mm；正确进行相机畸变校正。
- Prompt 必须独立文件管理；Agent 流程图和节点配置版本化；知识库文档/向量索引/元数据版本关联；模型输出通过 Pydantic 或 JSON Schema 校验；所有工具调用记录输入/输出/异常；RAG 结果保留来源引用；Agent 不得绕过人工复核机制。

---

## 7. 交付物与验收红线

**最终交付物（16 项：必交 15 / 选做 1）**：视觉/音频/多模态/诊断四组算法与模型代码、精密测量与公差判定、统一 API 与 Schema、Golden Test Set 与测试脚本、知识库与 RAG、VLM 模块、LangGraph Agent、低置信拦截与报告生成、综合实战联调记录、Git/PR/Code Review/Tag 与 AI 工具应用证据。其中 D05 跨工况泛化测试报告为选做。

**综合验收红线（一票否决，出现任一即不通过）**：

1. 不得更换测试集制造指标提升；所有指标以工单02 Baseline 与同测试集实测为准
2. D03 与 D04 不可直接配对；须可核验配对，模拟数据标记 `synthetic`
3. 必须完成至少一次四子模块端到端联调，禁止只验收四个独立模型
4. 诊断证据溯源率 100%、Agent 结构化输出合规率 100%、人工复核触发率 100%
5. 提示注入测试至少 5 条、成功执行 0 条；模块化、版本化、可复现
6. 各子工单专项红线：无真实尺寸 Ground Truth 却宣称精密测量精度、只用结果平均不解释融合权重、低置信度未转人工复核、RAG 引用无法追溯、报告数据与算法实际输出不一致等

> 以上为工单验收目标，不是当前项目已取得的实测成绩。

---

## 8. 安装与运行（实现后）

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

## 9. 当前状态

本目录为**工程骨架**：统一目录结构、接口契约、分工单说明、评测与工程规范已就位。数据集原始文件、模型代码与权重、评测脚本、接口实现、页面尚未接入。所有指标必须来自真实测试集上的模型输出，当前不提供任何占位或编造的数值。

---

## 10. 文档索引（按子工单）

| 子工单 | 主文档 | 测试用例 | 其他 |
| --- | --- | --- | --- |
| 03-0 综合实战 | `docs/03-0-综合实战与端到端联调.md` | — | `demos/demo_03_0_main.py` |
| 03-1 视觉 | `algorithms/vision/README.md`、`docs/03-1-视觉缺陷检测与精密测量.md` | `algorithms/vision/docs/test_cases.md`（V01—V12） | `algorithms/vision/configs/`、`src/`、`tests/` |
| 03-2 音频 | `algorithms/audio/README.md`、`docs/03-2-水泵音频异常检测与跨工况泛化.md` | `algorithms/audio/docs/test_cases.md`（A01—A10） | `algorithms/audio/configs/`、`src/`、`tests/` |
| 03-3 多模态融合 | `algorithms/fusion/README.md`、`docs/03-3-视觉与音频多模态融合质量判定.md` | `algorithms/fusion/docs/test_cases.md`（M01—M10）、`docs/fusion_rules.md` | `algorithms/fusion/configs/`、`src/`、`tests/` |
| 03-4 智能诊断 | `algorithms/diagnosis/README.md`、`docs/03-4-VLM-RAG-Agent智能质量诊断与报告生成.md` | `algorithms/diagnosis/docs/test_cases.md`（G01—G12） | `algorithms/diagnosis/prompts/`、`workflows/`、`knowledge_base/`、`tests/injection/` |

公共说明与模板：

- `algorithms/README.md`：四个算法模块的定位、输入输出与统一约定
- `schemas/`：5 个统一 Schema（`visual_result`、`audio_result`、`association`、`fusion_result`、`diagnosis_result`）
- `datasets/README.md`：D01—D05 数据来源、目录约定与 synthetic 标记要求
- `docs/experiment_record_template.md`：实验记录模板（03-0 §5.3 实验记录 9 项口径）
- `docs/ai_usage_record_template.md`：AI 工具应用记录模板（每子工单至少 3 条）
- `frontend/README.md`、`backend/README.md`、`models/README.md`、`experiments/README.md`、`reports/README.md`、`configs/README.md`、`tests/README.md`、`docker/README.md`：各工程目录职责与落地要求
- `demos/`：可运行的流程演示程序（合成数据，不代表真实模型指标）
