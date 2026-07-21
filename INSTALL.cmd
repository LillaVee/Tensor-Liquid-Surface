@echo off
title Livewire Tensor Liquid Surface - Install
cd /d "%~dp0"
echo.
echo  Livewire Tensor Liquid Surface
echo  (c) 2026 Jeremy Harford ^& Lilian Harford
echo.
echo  Click-through install: dependencies, API, full-h2h on PATH.
echo  This installs a production copy under %%LOCALAPPDATA%%\Wet\TensorSurface
echo  and does not replace your development folder.
echo.
pause
call "%~dp0install\install_tensor_surface.cmd" -SourceRoot "%~dp0."
set ERR=%ERRORLEVEL%
echo.
if %ERR% neq 0 (
  echo INSTALL FAILED code %ERR%
) else (
  echo Done. Open a NEW terminal and try:  tensor
  echo   or:  tensor smoke
  echo   or:  tensor calc --size 64
  echo   or:  full-h2h --quick
)
echo.
pause
exit /b %ERR%
