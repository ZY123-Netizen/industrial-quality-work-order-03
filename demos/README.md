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

## 读取你自己的图片 / 音频文件（真实文件）

把文件**直接拖到** `拖图片检测.bat` 或 `拖音频检测.bat` 图标上即可，或命令行：

```bat
D:\anaconda3\python.exe inspect_image.py "D:\路径\你的图片.png"
D:\anaconda3\python.exe inspect_audio.py "D:\路径\你的音频.wav"
```

- `sample_data/` 里放了两段样例音频和一张样例图片，可先拖它们试效果。
- 图片：读取真实文件 → 背景残差异常热力图 + 候选异常区域框（自适应阈值）+ 前景像素尺寸；支持含中文的路径。
- 音频：读取真实文件 → 波形、STFT、Mel、MFCC + 高频能量占比演示分数；wav 原生支持，mp3/flac/m4a 需本机有 ffmpeg 自动转码。
- **边界**：读的是你的真实文件、做的是真实传统 CV / 信号处理计算，但**不是**已训练的 YOLO / PatchCore / CNN 模型，因此不输出缺陷类别名、不给出真实判定指标（避免违反工单「不得伪造指标」红线）。接入真实模型权重后，替换 `inspect_image.py` / `inspect_audio.py` 里的检测函数即可。

## 文件对应

| 文件 | 对应工单 | 黑窗口 | 可视化窗口 |
| --- | --- | --- | --- |
| `demo_03_0_main.py` | 03-0 综合实战 | 9 步端到端串联 | 综合看板 |
| `demo_03_1_vision.py` | 03-1 视觉增强 | 5 项任务 | PCB 缺陷框、异常热力图、铸件 Grad-CAM、精密测量、模拟视频流 |
| `demo_03_2_audio.py` | 03-2 音频异常 | 5 项任务 | 波形、STFT、Mel 频谱、MFCC、正常/异常对比 |
| `demo_03_3_fusion.py` | 03-3 多模态融合 | 5 项任务 | 规则融合决策面板、模态冲突案例 |
| `demo_03_4_diagnosis.py` | 03-4 智能诊断 | 6 项任务 | LangGraph Agent 工作流、结构化诊断报告 |
| `inspect_image.py` | 03-1 读真实图片 | 尺寸/候选区域/测量 | 异常热力图 + 候选缺陷框 |
| `inspect_audio.py` | 03-2 读真实音频 | 采样率/时长/频谱分数 | 波形/STFT/Mel/MFCC |
| `拖图片检测.bat` / `拖音频检测.bat` | 拖拽入口 | 接收拖入文件 | — |
| `common.py` | 公共模块 | 打印/合成数据 | 中文绘制/中文路径读写/窗口辅助 |
| `run_all.bat` | 一键菜单 | Windows 批处理 | — |
| `sample_data/` | 样例素材 | 1 张 png + 2 段 wav | 供拖拽试运行 |

## 依赖

`numpy`、`opencv-python`、`scipy`、`Pillow`（均在 `D:\anaconda3` 中已就绪）。
中文窗口文字依赖系统字体 `C:\Windows\Fonts\msyh.ttc`（微软雅黑）。
