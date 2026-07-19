@echo off
cd /d "%~dp0"
python -m pip install -q build wheel
python -m build --wheel -o "%~dp0..\..\wheels"
if errorlevel 1 exit /b 1
echo WHEEL_OK
dir "%~dp0..\..\wheels\ternary_alu*.whl"
