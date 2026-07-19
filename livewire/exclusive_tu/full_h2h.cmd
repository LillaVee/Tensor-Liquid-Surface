@echo off
REM Production full H2H (Python). Usage: full_h2h [--quick] [--lab-mode] [--rescan-cpu|--rescan] [--rescan-gpu]
cd /d "%~dp0"
python "%~dp0full_h2h.py" %*
