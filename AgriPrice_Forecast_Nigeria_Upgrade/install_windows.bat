@echo off
setlocal
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python check_setup.py
echo.
echo If there were no installation errors, run: streamlit run app.py
pause
