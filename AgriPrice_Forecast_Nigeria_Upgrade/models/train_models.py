
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from models.data_utils import read_dataset, COMMODITIES, EXOG, validate_research_data

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/"models"/"artifacts"
LOOKBACK=12
APPROACHES={"price_only":["price"],"combined":["price"]+EXOG}
ALGORITHMS=["LSTM","Random Forest","SVR"]

def score(y, p):
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float)
    return {"MAE":float(mean_absolute_error(y,p)),
            "MSE":float(mean_squared_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p))),
            "MAPE_pct":float(np.mean(np.abs((y-p)/np.maximum(np.abs(y),1e-8)))*100),
            "R2":float(r2_score(y,p)) if len(y)>1 else float("nan")}

def build_windows(g, features):
    values=g[features].to_numpy(dtype=float)
    target=g["price"].to_numpy(dtype=float)
    dates=pd.to_datetime(g["date"]).to_numpy()
    X=[]; y=[]; target_dates=[]; target_positions=[]
    for t in range(LOOKBACK,len(g)):
        X.append(values[t-LOOKBACK:t])
        y.append(target[t])
        target_dates.append(dates[t])
        target_positions.append(t)
    return np.asarray(X),np.asarray(y),np.asarray(target_dates),np.asarray(target_positions)

def fit_one(g, commodity, approach, algorithm):
    features=APPROACHES[approach]
    X,y,dates,positions=build_windows(g,features)
    n=len(y)
    if n<24: raise ValueError(f"{commodity}: only {n} supervised rows after the 12-month lookback.")
    split=int(np.floor(len(g)*0.80))
    # Targets whose original row index is before split belong to training.
    tr=np.where(positions<split)[0]
    te=np.where(positions>=split)[0]
    if len(tr)<12 or len(te)<3: raise ValueError(f"{commodity}: insufficient train/test observations.")
    # Validation is the last 10% of the training targets; it is never drawn from test.
    val_count=max(2,int(np.ceil(len(tr)*0.10)))
    fit_idx=tr[:-val_count]; val_idx=tr[-val_count:]
    if len(fit_idx)<8: raise ValueError(f"{commodity}: insufficient training observations after validation holdout.")
    # All feature imputation/scaling parameters are learned from training windows only.
    flat_fit=X[fit_idx].reshape(len(fit_idx),-1)
    imputer=SimpleImputer(strategy="median")
    flat_fit_imp=imputer.fit_transform(flat_fit)
    flat_all=imputer.transform(X.reshape(len(X),-1))
    X_imp=flat_all.reshape(len(X),LOOKBACK,len(features))
    y_scaler=MinMaxScaler()
    y_scaler.fit(y[tr].reshape(-1,1))
    model=None; pred=None; extra={}
    key=f"{commodity}__{approach}__{algorithm.lower().replace(' ','_')}"
    if algorithm=="LSTM":
        try:
            import tensorflow as tf
        except ImportError as e:
            raise RuntimeError("TensorFlow is required for LSTM. Install the Windows requirements in requirements.txt.") from e
        tf.keras.utils.set_random_seed(42)
        x_scaler=MinMaxScaler()
        x_scaler.fit(X_imp[fit_idx].reshape(-1,len(features)))
        X_scaled=x_scaler.transform(X_imp.reshape(-1,len(features))).reshape(X_imp.shape)
        ys=y_scaler.transform(y.reshape(-1,1)).ravel()
        net=tf.keras.Sequential([
            tf.keras.layers.Input(shape=(LOOKBACK,len(features))),
            tf.keras.layers.LSTM(64,return_sequences=True),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dense(32,activation="relu"),
            tf.keras.layers.Dense(1)
        ])
        net.compile(optimizer="adam",loss="mse",metrics=["mae"])
        cb=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=12,restore_best_weights=True)]
        hist=net.fit(X_scaled[fit_idx],ys[fit_idx],validation_data=(X_scaled[val_idx],ys[val_idx]),
                     epochs=100,batch_size=16,verbose=0,callbacks=cb,shuffle=False)
        pred=y_scaler.inverse_transform(net.predict(X_scaled[te],verbose=0)).ravel()
        model_path=ART/f"{key}.keras"
        net.save(model_path)
        joblib.dump({"imputer":imputer,"x_scaler":x_scaler,"y_scaler":y_scaler,"features":features},ART/f"{key}_prep.joblib")
        extra={"epochs_run":len(hist.history.get("loss",[]))}
    else:
        # Flatten each 12-month window; imputer is trained only on training data.
        Xflat=flat_all
        if algorithm=="SVR":
            x_scaler=StandardScaler()
            x_scaler.fit(Xflat[tr])
            Xfit=x_scaler.transform(Xflat[tr]); Xtest=x_scaler.transform(Xflat[te])
            model=SVR(kernel="rbf",C=10,epsilon=0.1,gamma="scale")
            model.fit(Xfit,y[tr]); pred=model.predict(Xtest)
            joblib.dump({"model":model,"imputer":imputer,"x_scaler":x_scaler,"features":features},ART/f"{key}.joblib")
        else:
            model=RandomForestRegressor(n_estimators=400,max_depth=12,min_samples_leaf=2,
                                        random_state=42,n_jobs=-1)
            model.fit(Xflat[tr],y[tr]); pred=model.predict(Xflat[te])
            joblib.dump({"model":model,"imputer":imputer,"features":features},ART/f"{key}.joblib")
    rows=[]
    for i,p in zip(te,pred):
        rows.append({"commodity":commodity,"approach":approach,"model":algorithm,
                     "date":pd.Timestamp(dates[i]),"actual_price":float(y[i]),"predicted_price":float(p),
                     "absolute_error":float(abs(y[i]-p))})
    metrics={"commodity":commodity,"approach":approach,"model":algorithm,
             "test_observations":len(te),**score(y[te],pred),**extra}
    return metrics,rows

def train_all(data_path, allow_unverified=False):
    ART.mkdir(parents=True,exist_ok=True)
    df,warning=read_dataset(data_path)
    if warning and not allow_unverified:
        raise ValueError(warning+" Training has been blocked to protect the validity of your thesis.")
    issues=validate_research_data(df)
    # Missing exogenous values are a hard stop for combined-input experiments.
    if issues:
        raise ValueError("Dataset validation needs attention:\n- "+"\n- ".join(issues))
    all_metrics=[]; all_predictions=[]; failures=[]
    for commodity in COMMODITIES:
        g=df[df.commodity==commodity].sort_values("date").reset_index(drop=True)
        if g.empty: continue
        for approach in APPROACHES:
            for algorithm in ALGORITHMS:
                try:
                    m,p=fit_one(g,commodity,approach,algorithm)
                    all_metrics.append(m); all_predictions.extend(p)
                    print(f"Completed {commodity} | {approach} | {algorithm}")
                except Exception as e:
                    failures.append({"commodity":commodity,"approach":approach,"model":algorithm,"error":str(e)})
                    print(f"FAILED {commodity} | {approach} | {algorithm}: {e}")
    metrics=pd.DataFrame(all_metrics)
    predictions=pd.DataFrame(all_predictions)
    if not metrics.empty:
        metrics.to_csv(ART/"model_metrics.csv",index=False)
        predictions.to_csv(ART/"test_predictions.csv",index=False)
    pd.DataFrame(failures).to_csv(ART/"training_failures.csv",index=False)
    metadata={"source_file":Path(data_path).name,"lookback_months":LOOKBACK,
              "train_test_split":"first 80% train; final 20% test",
              "validation":"last 10% of training targets; chronological; never test",
              "approaches":list(APPROACHES),"algorithms":ALGORITHMS,
              "successful_configurations":len(metrics),"failed_configurations":len(failures),
              "training_date":pd.Timestamp.now().isoformat()}
    (ART/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return metrics,predictions,pd.DataFrame(failures)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True)
    ap.add_argument("--allow-unverified",action="store_true",help="For interface debugging only; never use outputs as thesis findings.")
    args=ap.parse_args()
    m,p,f=train_all(args.data,args.allow_unverified)
    print("\nMETRICS\n",m.to_string(index=False))
    print(f"\nFinished: {len(m)} configurations succeeded; {len(f)} failed.")
