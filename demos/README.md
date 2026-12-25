# 工单03 演示程序（黑窗口 + 可视化窗口）

本目录把工单 03-0 ~ 03-4 五个文件里的任务做成了**可以直接运行的演示程序**：
控制台黑窗口逐步打印流程与结果，视觉/音频/融合/诊断任务附带 OpenCV 可视化窗口。

> **重要声明**：所有 demo 使用程序合成数据（`SYNTHETIC`），仅用于跑通流程与交互演示，
> **不代表真实数据集、真实模型或真实指标**。所有指标口径与验收红线见上级 `README.md`。

## 怎么运行

**方式一（推荐）**：双击 `run_all.bat`，黑窗口菜单里选 1~6。

**方式二**：命令行逐个运行（用 Anaconda python，已装 numpy / opencv / matplotlib / scipy）：

```bat
D:\anaconda3\python.exe demo_03_1_vision.py
```

无 GUI 环境自检可加 `--no-gui` 或设环境变量 `NO_GUI=1`，跳过窗口只打印流程。

## 文件对应

| 文件 | 对应工单 | 黑窗口 | 可视化窗口 |
| --- | --- | --- | --- |
| `demo_03_0_main.py` | 03-0 综合实战 | 9 步端到端串联 | 综合看板 |
| `demo_03_1_vision.py` | 03-1 视觉增强 | 5 项任务 | PCB 缺陷框、异常热力图、铸件 Grad-CAM、精密测量、模拟视频流 |
| `demo_03_2_audio.py` | 03-2 音频异常 | 5 项任务 | 波形、STFT、Mel 频谱、MFCC、正常/异常对比 |
| `demo_03_3_fusion.py` | 03-3 多模态融合 | 5 项任务 | 规则融合决策面板、模态冲突案例 |
| `demo_03_4_diagnosis.py` | 03-4 智能诊断 | 6 项任务 | LangGraph Agent 工作流、结构化诊断报告 |
| `common.py` | 公共模块 | 打印/合成数据 | 中文绘制/窗口辅助 |
| `run_all.bat` | 一键菜单 | Windows 批处理 | — |

## 依赖

`numpy`、`opencv-python`、`scipy`、`Pillow`（均在 `D:\anaconda3` 中已就绪）。
中文窗口文字依赖系统字体 `C:\Windows\Fonts\msyh.ttc`（微软雅黑）。
