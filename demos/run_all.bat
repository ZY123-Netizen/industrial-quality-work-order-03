@echo off
chcp 65001 >nul
setlocal
set PY=D:\anaconda3\python.exe
cd /d "%~dp0"

:menu
cls
echo ============================================================
echo   [DEMO ^| SYNTHETIC DATA]  工单03 智能化实现 · 演示程序菜单
echo   全部为合成演示数据，仅跑通流程，不代表真实模型或指标
echo ============================================================
echo.
echo   1  03-0  综合实战（端到端串联四个模块，黑窗口+看板）
echo   2  03-1  视觉缺陷检测与精密测量（PCB框/热力图/测量/视频流）
echo   3  03-2  水泵音频异常检测（波形/STFT/Mel/MFCC）
echo   4  03-3  多模态融合（规则决策/模态冲突面板）
echo   5  03-4  VLM+RAG+Agent 智能诊断（Agent工作流/诊断报告）
echo   6  依次运行全部 5 个工单 demo
echo   0  退出
echo.
set /p c=请选择 [0-6]:

if "%c%"=="1" ( "%PY%" demo_03_0_main.py & goto menu )
if "%c%"=="2" ( "%PY%" demo_03_1_vision.py & goto menu )
if "%c%"=="3" ( "%PY%" demo_03_2_audio.py & goto menu )
if "%c%"=="4" ( "%PY%" demo_03_3_fusion.py & goto menu )
if "%c%"=="5" ( "%PY%" demo_03_4_diagnosis.py & goto menu )
if "%c%"=="6" (
  "%PY%" demo_03_1_vision.py
  "%PY%" demo_03_2_audio.py
  "%PY%" demo_03_3_fusion.py
  "%PY%" demo_03_4_diagnosis.py
  "%PY%" demo_03_0_main.py
  goto menu
)
if "%c%"=="0" ( exit /b )
goto menu
