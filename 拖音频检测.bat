@echo off
chcp 65001 >nul
setlocal
set PY=D:\anaconda3\python.exe
cd /d "%~dp0"
if "%~1"=="" (
  echo 请把音频文件直接拖到本 bat 图标上运行！
  echo 也可以命令行： %PY% inspect_audio.py "音频路径"
  pause
  exit /b
)
"%PY%" inspect_audio.py "%~1"
