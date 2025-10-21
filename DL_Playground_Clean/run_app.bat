@echo off
echo Starting DL Playground...
cd /d "%~dp0"
cd ..\PythonProject_Deep_Learning
call .venv\Scripts\activate.bat
cd ..\DL_Playground_Clean
python -m streamlit run super_app.py
pause
