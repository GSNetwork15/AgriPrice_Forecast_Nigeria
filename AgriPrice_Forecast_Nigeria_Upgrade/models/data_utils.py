
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

COMMODITIES = ["maize", "rice", "cassava", "tomato", "cocoa", "coffee"]
EXOG = ["rainfall_mm", "temperature_c", "inflation_pct", "exchange_rate_ngn_usd"]
ALIASES = {
    "price_ngn": "price", "price_ngn_per_kg": "price",
    "market_location": "market", "location": "market",
    "date": "date", "commodity_type": "commodity"
}

def read_dataset(source) -> tuple[pd.DataFrame, str | None]:
    """Read CSV/XLSX and return data plus an optional research-data warning."""
    warning = None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in [".xlsx", ".xls"]:
            xls = pd.ExcelFile(path)
            sheet = "Dataset" if "Dataset" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(path, sheet_name=sheet)
            if "Methodology_Notes" in xls.sheet_names:
                notes = pd.read_excel(path, sheet_name="Methodology_Notes")
                details = " ".join(notes.astype(str).values.ravel()).lower()
                if "replace simulated" in details or ("simulated" in details and "verified" in details):
                    warning = ("This workbook's own Methodology_Notes says simulated values must be "
                               "replaced with verified observations. Do not use its metrics as thesis evidence.")
        else:
            df = pd.read_csv(path)
    else:
        name = getattr(source, "name", "uploaded")
        if name.lower().endswith((".xlsx", ".xls")):
            xls = pd.ExcelFile(source)
            sheet = "Dataset" if "Dataset" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(source, sheet_name=sheet)
            if "Methodology_Notes" in xls.sheet_names:
                notes = pd.read_excel(source, sheet_name="Methodology_Notes")
                details = " ".join(notes.astype(str).values.ravel()).lower()
                if "replace simulated" in details or ("simulated" in details and "verified" in details):
                    warning = ("This workbook's own Methodology_Notes says simulated values must be "
                               "replaced with verified observations. Do not use its metrics as thesis evidence.")
        else:
            df = pd.read_csv(source)
    return standardize(df), warning

def standardize(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    d = d.rename(columns={k:v for k,v in ALIASES.items() if k in d.columns and v not in d.columns})
    required = {"date", "commodity", "price"}
    missing = required - set(d.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["commodity"] = d["commodity"].astype(str).str.strip().str.lower()
    d["price"] = pd.to_numeric(d["price"], errors="coerce")
    if "market" not in d: d["market"] = "All markets"
    d["market"] = d["market"].fillna("Unspecified").astype(str).str.strip()
    for c in EXOG:
        if c not in d: d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if "price_unit" not in d: d["price_unit"] = "unit not specified"
    d = d.dropna(subset=["date", "price"])
    d = d[d["commodity"].isin(COMMODITIES)]
    d["date"] = d["date"].dt.to_period("M").dt.to_timestamp()
    d = d.sort_values(["commodity", "market", "date"]).reset_index(drop=True)
    if d.duplicated(["commodity", "market", "date"]).any():
        raise ValueError("Duplicate commodity-market-month rows found. Resolve duplicates explicitly before training.")
    if (d["price"] <= 0).any():
        raise ValueError("Non-positive prices found. Check the source data and units before training.")
    return d

def validate_research_data(df: pd.DataFrame) -> list[str]:
    issues=[]
    found=set(df.commodity.unique())
    missing=set(COMMODITIES)-found
    if missing: issues.append("Missing commodities: "+", ".join(sorted(missing)))
    for c in COMMODITIES:
        s=df[df.commodity==c]
        if s.empty: continue
        if s.market.nunique()!=1:
            issues.append(f"{c}: {s.market.nunique()} markets found. Select/prepare one consistent market series per commodity before model training.")
        if len(s)<48: issues.append(f"{c}: only {len(s)} monthly records; at least 48 are recommended for this experiment.")
        expected=pd.date_range(s.date.min(),s.date.max(),freq="MS")
        absent=expected.difference(pd.DatetimeIndex(s.date))
        if len(absent): issues.append(f"{c}: {len(absent)} missing months; investigate before training.")
        if s[EXOG].isna().any().any():
            n=int(s[EXOG].isna().sum().sum())
            issues.append(f"{c}: {n} missing climate/economic feature cells. Combined-input modelling requires defensible treatment.")
    return issues
