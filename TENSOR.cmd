@echo off
REM Beginner CLI — Livewire Tensor Liquid Surface
REM Usage: TENSOR.cmd          (menu)
REM        TENSOR.cmd smoke
REM        TENSOR.cmd calc --size 64
setlocal
cd /d "%~dp0"
if defined WET_TENSOR_ROOT (
  set "ROOT=%WET_TENSOR_ROOT%"
) else (
  set "ROOT=%~dp0."
)
set "WET_TENSOR_ROOT=%ROOT%"

REM Prefer production venv if present
set "VENV_PY=%LOCALAPPDATA%\Wet\TensorSurface\.venv\Scripts\python.exe"
if exist "%VENV_PY%" (
  "%VENV_PY%" -m tensor_surface %*
  exit /b %ERRORLEVEL%
)

REM Dev tree: ensure repo root on PYTHONPATH
set "PYTHONPATH=%ROOT%;%PYTHONPATH%"
where py >nul 2>&1 && (
  py -3.12 -m tensor_surface %* 2>nul && exit /b %ERRORLEVEL%
  py -3 -m tensor_surface %*
  exit /b %ERRORLEVEL%
)
python -m tensor_surface %*
exit /b %ERRORLEVEL%
