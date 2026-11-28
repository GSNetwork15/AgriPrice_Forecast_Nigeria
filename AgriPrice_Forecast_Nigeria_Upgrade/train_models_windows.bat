@echo off
call .venv\Scripts\activate
python -m models.train_models --data data\prices.xlsx
pause
