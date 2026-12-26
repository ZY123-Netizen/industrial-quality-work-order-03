@echo off
chcp 65001 >nul
setlocal
set PY=D:\anaconda3\python.exe
cd /d "%~dp0"
if "%~1"=="" (
  echo 请把图片文件直接拖到本 bat 图标上运行！
  echo 也可以命令行： %PY% inspect_image.py "图片路径"
  pause
  exit /b
)
"%PY%" inspect_image.py "%~1"
