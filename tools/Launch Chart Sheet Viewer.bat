@echo off
setlocal
set "ROOT=%~dp0.."
set "PY=%USERPROFILE%\miniconda3\envs\autocharter\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0chart_sheet_viewer.py" %*
endlocal
