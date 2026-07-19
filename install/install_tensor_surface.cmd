@echo off
REM Production installer launcher (does not modify the dev clone; copies to LocalAppData)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_tensor_surface.ps1" %*
