from __future__ import annotations
import sys, importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
print("=" * 68)
print("AGRI-PRICE FORECAST NIGERIA — LOCAL ENVIRONMENT CHECK")
print("=" * 68)
print("Python:", sys.version.split()[0], "|", sys.executable)
if sys.version_info[:2] != (3, 11):
    print("WARNING: This project is configured for Python 3.11. Use Python 3.11 (64-bit) for the most predictable TensorFlow installation.")
for pkg in ["streamlit","pandas","numpy","plotly","sklearn","tensorflow","openpyxl","joblib"]:
    spec = importlib.util.find_spec(pkg)
    print(f"{pkg:12}:", "INSTALLED" if spec else "MISSING")
print("-" * 68)
data_dir = ROOT / "data"
candidates = list(data_dir.glob("*.xlsx")) + list(data_dir.glob("*.xls")) + list(data_dir.glob("*.csv"))
candidates = [p for p in candidates if p.name != "prices_template.csv"]
if candidates:
    print("Local data files:")
    for p in candidates: print(" -", p.name, f"({p.stat().st_size:,} bytes)")
else:
    print("No research dataset found in the data folder yet.")
    print("Upload the verified workbook in the Streamlit sidebar after launching.")
print("-" * 68)
missing = [p for p in ["streamlit","pandas","numpy","plotly","sklearn","openpyxl","joblib"] if not importlib.util.find_spec(p)]
if missing:
    print("NEXT ACTION: activate the project virtual environment and run:")
    print("  python -m pip install --upgrade pip")
    print("  pip install -r requirements.txt")
else:
    print("Core application packages are installed.")
if not importlib.util.find_spec("tensorflow"):
    print("TensorFlow is not installed; LSTM training will not run until requirements are installed.")
print("=" * 68)
