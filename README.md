
# AgriPrice Forecast Nigeria — MSc Research Application (continuation build)

This package continues the existing Streamlit project. It is designed for Windows 10, Python, VS Code and Streamlit.

## Research scope
Six commodities: maize, rice, cassava, tomato, cocoa and coffee.
- Price-only approach: preceding 12 monthly prices.
- Combined approach: preceding 12 months of price, rainfall, temperature, inflation and NGN/USD exchange rate.
- Algorithms: LSTM, Random Forest and SVR.
- 36 configurations: 6 commodities × 2 approaches × 3 algorithms.
- Chronological split: first 80% for training, final 20% for testing.
- Validation: final 10% of the training targets, kept separate from the test period.
- Metrics: MAE, MSE, RMSE, MAPE and R².
- Forecast: recursive 12-month horizon.
- Reports: CSV and Excel.
- Farmer usability questionnaire: feedback saved locally in reports/.

## Critical research-data warning
The workbook `objective3_model_evaluation_and_dataset.xlsx` located in the user's Library contains a note saying simulated values must be replaced with verified observations. Its current metric sheets must not be reported as empirical findings. This application checks workbook methodology notes and blocks training if the workbook is marked this way. The simulated workbook is deliberately not bundled as research input.

Use the actual source-verified Excel or CSV dataset. Required columns:
`date`, `commodity`, `price` (or `price_ngn`), `market` (or `market_location`), `rainfall_mm`, `temperature_c`, `inflation_pct`, `exchange_rate_ngn_usd`.
`price_unit` is recommended. Use monthly rows, consistent currency/unit, and one consistent market series per commodity for this implementation. The app rejects duplicate commodity-market-month rows and flags missing months/variables.

## Install on Windows 10
1. Extract this ZIP to a folder, for example `C:\AgriPrice_Forecast_Nigeria`.
2. Open that folder in VS Code.
3. Open Terminal > New Terminal (PowerShell).
4. Run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5. Check the installation:
```powershell
python check_setup.py
```
6. Start the app:
```powershell
streamlit run app.py
```
You can also double-click `install_windows.bat` for installation or `run_app_windows.bat` after installation.
The browser opens at `http://localhost:8501`. Upload the verified Excel/CSV file in the left sidebar.

## Train and test
Open **Train & evaluate** and click **Train all 36 model configurations** after data checks pass. Training artifacts and results are written to `models/artifacts/`. The test report uses identical held-out target months for all three algorithms within each commodity and approach. Open **Research reports** to download CSV/Excel outputs.

TensorFlow is needed for LSTM. If TensorFlow installation fails, confirm Python 3.11 64-bit and reinstall from the activated virtual environment. RF/SVR can be used only as diagnostic runs; the full thesis comparison is incomplete until LSTM results are also produced.

## 12-month forecasting assumptions
Price-only forecasts recursively feed each predicted price into the next monthly input window.
Combined forecasts require future climate and economic variables. Since these are not known 12 months ahead, the current app explicitly carries the user's entered scenario values forward across the horizon. These are scenario-based estimates, not observed future covariates or guaranteed prices. A thesis should disclose this assumption.

## Files
- `app.py`: Streamlit interface.
- `models/data_utils.py`: Excel/CSV loading and validation.
- `models/train_models.py`: 36-model training and evaluation.
- `models/forecast.py`: 12-month recursive forecast.
- `data/prices_template.csv`: schema template only; contains headers, no fabricated observations.
- `models/artifacts/`: generated model files and reports.

## Before farmer usability testing
Run the application locally, verify all forecasts and reports against the final data, test on a phone-sized browser, explain that forecasts are estimates, obtain informed consent, and follow institutional ethics approval requirements. The included questionnaire is a basic usability instrument and does not itself establish validity or reliability.

## Local troubleshooting checklist
- Use Python 3.11 64-bit. Confirm with `py -3.11 --version`.
- Confirm the prompt begins with `(.venv)` before installing or running.
- If `streamlit` is not recognized, run `python -m streamlit run app.py`.
- If TensorFlow fails to install, copy the complete pip error text; do not silently omit TensorFlow because then the LSTM part cannot train.
- Run `python check_setup.py` and share its complete output when asking for troubleshooting.
