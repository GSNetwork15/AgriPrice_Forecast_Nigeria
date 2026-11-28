@echo off
call .venv\Scripts\activate
python check_setup.py
streamlit run app.py
pause
