@echo off
REM Windows shortcut: run_test.bat <image or PDF> [original or -] [layout] [output folder] [--device cpu^|cuda]
REM Uses the Python of the active environment (activate .venv first, see README.md).
python "%~dp0run_test.py" %*
