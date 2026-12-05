@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
  if errorlevel 1 python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo Khong tao duoc Python environment. Hay cai Python 3.11 hoac 3.12.
  pause
  exit /b 1
)
if not exist ".venv\.ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Cai thu vien that bai. Kiem tra ket noi Internet roi chay lai.
    pause
    exit /b 1
  )
  type nul > ".venv\.ready"
)
".venv\Scripts\python.exe" app.py --device auto
pause
