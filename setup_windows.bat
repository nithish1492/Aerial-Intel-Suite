@echo off
cd /d %~dp0
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\prepare_data.py
echo Setup complete. Run run_backend.bat and run_frontend.bat in separate terminals.
pause
