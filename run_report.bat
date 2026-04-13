@echo off
cd /d "G:\github-repos\dollar-forecast"
"C:\Users\pablo.mena\PYTHON_ENVS\simulador\Scripts\python.exe" scheduler.py --now >> logs\report.log 2>&1
