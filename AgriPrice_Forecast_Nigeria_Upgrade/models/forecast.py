
from pathlib import Path
import numpy as np, pandas as pd, joblib
from models.train_models import ROOT, ART, LOOKBACK, APPROACHES

def forecast_12(g, commodity, approach, algorithm, future_exog=None):
    """Recursive 12-month forecast. Combined-input forecasts carry user-supplied or last-known exogenous values forward."""
    features=APPROACHES[approach]
    g=g.sort_values("date").copy()
    if len(g)<LOOKBACK: raise ValueError("At least 12 monthly records are required.")
    key=f"{commodity}__{approach}__{algorithm.lower().replace(' ','_')}"
    window=g[features].tail(LOOKBACK).to_numpy(dtype=float)
    last_date=pd.to_datetime(g.date.max())
    if approach=="combined":
        if future_exog is None: future_exog={}
        exog=[float(future_exog.get(c,g[c].dropna().iloc[-1])) for c in features[1:]]
    out=[]
    if algorithm=="LSTM":
        import tensorflow as tf
        prep=joblib.load(ART/f"{key}_prep.joblib")
        net=tf.keras.models.load_model(ART/f"{key}.keras")
    else:
        pack=joblib.load(ART/f"{key}.joblib")
        model=pack["model"]; imp=pack["imputer"]
        scaler=pack.get("x_scaler")
    for step in range(1,13):
        if algorithm=="LSTM":
            scaled=prep["x_scaler"].transform(window).reshape(1,LOOKBACK,len(features))
            yhat=float(prep["y_scaler"].inverse_transform(net.predict(scaled,verbose=0))[0,0])
        else:
            x=imp.transform(window.reshape(1,-1))
            if algorithm=="SVR": x=scaler.transform(x)
            yhat=float(model.predict(x)[0])
        yhat=max(0.0,yhat)
        dt=last_date+pd.offsets.MonthBegin(step)
        out.append({"date":dt,"commodity":commodity,"approach":approach,"model":algorithm,
                    "forecast_month":step,"forecast_price":yhat})
        next_row=[yhat]+(exog if approach=="combined" else [])
        window=np.vstack([window[1:],np.asarray(next_row,dtype=float)])
    return pd.DataFrame(out)
