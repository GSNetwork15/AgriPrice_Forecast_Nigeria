
from pathlib import Path
import io, json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from models.data_utils import read_dataset, COMMODITIES, EXOG, validate_research_data
from models.train_models import train_all, ART
from models.forecast import forecast_12

ROOT=Path(__file__).parent
DATA=ROOT/"data"
st.set_page_config(page_title="AgriPrice Forecast Nigeria",page_icon="🌾",layout="wide")
st.markdown("""
<style>
.block-container{max-width:1450px;padding-top:1.2rem;padding-bottom:2rem}
.hero{padding:1.4rem 1.6rem;border-radius:16px;background:linear-gradient(115deg,#123d2b,#28734d);color:white;margin-bottom:1rem}
.hero h1{color:white;margin:0;font-size:clamp(1.5rem,3vw,2.25rem)}
.hero p{color:#e9f4ec;margin:.45rem 0 0}
.small{color:#68766d;font-size:.86rem}
div[data-testid="stMetric"]{border:1px solid #e7eee8;padding:.8rem;border-radius:12px}
@media(max-width:700px){.block-container{padding-left:.8rem;padding-right:.8rem}}
</style>
""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🌾 AgriPrice Forecast Nigeria</h1><p>Research forecasting platform for six selected Nigerian agricultural commodities</p></div>',unsafe_allow_html=True)
st.caption("MSc research application | LSTM, Random Forest and SVR | Monthly data | Forecasts are estimates, not guaranteed market prices.")

def load_local(path):
    return read_dataset(path)

uploaded=st.sidebar.file_uploader("Upload verified research dataset",type=["xlsx","xls","csv"])
if uploaded is not None:
    suffix=Path(uploaded.name).suffix.lower()
    saved=DATA/("uploaded_research_dataset"+suffix)
    saved.write_bytes(uploaded.getvalue())
    st.session_state["data_path"]=str(saved)
data_path=st.session_state.get("data_path")
if not data_path:
    candidates=[DATA/"prices.xlsx",DATA/"prices.csv"]
    data_path=next((str(x) for x in candidates if x.exists()),None)

if data_path:
    try:
        df,warning=load_local(data_path)
    except Exception as e:
        df=None; warning=None; st.error(f"Dataset could not be loaded: {e}")
else:
    df=None; warning=None

with st.sidebar:
    st.markdown("### Navigation")
    page=st.radio("Open page",["Overview","Historical data","Train & evaluate","12-month forecast","Research reports","Farmer usability test"])
    st.divider()
    st.caption("Research scope")
    st.caption("Maize · Rice · Cassava · Tomato · Cocoa · Coffee")
    st.caption("Two input approaches × three algorithms")

if warning:
    st.error("RESEARCH DATA WARNING: "+warning)
if df is not None:
    st.success(f"Loaded {len(df):,} monthly records from {Path(data_path).name}.")
    issues=validate_research_data(df)
    if issues:
        with st.expander("Dataset quality checks",expanded=True):
            for issue in issues: st.warning(issue)
else:
    st.info("Upload your verified Excel or CSV dataset using the left panel. The application will not invent or silently simulate research observations.")

if page=="Overview":
    st.subheader("Research dashboard")
    if df is not None:
        a,b,c,d=st.columns(4)
        a.metric("Observations",f"{len(df):,}")
        b.metric("Commodities",df.commodity.nunique())
        c.metric("Markets",df.market.nunique())
        d.metric("Latest month",df.date.max().strftime("%b %Y"))
        latest=df.sort_values("date").groupby("commodity",as_index=False).tail(1)
        st.markdown("#### Latest recorded prices")
        st.dataframe(latest[["commodity","market","date","price","price_unit"]],use_container_width=True,hide_index=True)
        commodity=st.selectbox("Historical trend",COMMODITIES)
        s=df[df.commodity==commodity]
        st.plotly_chart(px.line(s,x="date",y="price",color="market",markers=True,title=f"{commodity.title()} historical price"),use_container_width=True)
    else:
        st.markdown("#### Application modules")
        st.write("Historical price analysis · Separate price-only and combined-input models · Model evaluation · 12-month forecasting · CSV/Excel reports · Farmer feedback")
        st.warning("Training and forecasting remain disabled until a verified research dataset is loaded.")

elif page=="Historical data":
    st.subheader("Historical observations")
    if df is not None:
        commodity=st.selectbox("Commodity",COMMODITIES)
        s=df[df.commodity==commodity]
        st.plotly_chart(px.line(s,x="date",y="price",color="market",title=f"{commodity.title()} price history"),use_container_width=True)
        st.dataframe(s,use_container_width=True,hide_index=True)
        st.download_button("Download displayed data",s.to_csv(index=False).encode(),f"{commodity}_historical_data.csv","text/csv")
    else: st.info("Upload a dataset to view historical observations.")

elif page=="Train & evaluate":
    st.subheader("Model training and evaluation")
    st.write("The experiment trains six separate commodity models for each algorithm and input approach: 6 commodities × 2 approaches × 3 algorithms = 36 configurations.")
    st.markdown("**Price-only inputs:** previous 12 monthly prices.  \n**Combined inputs:** previous 12 months of price, rainfall, temperature, inflation and exchange rate.")
    st.markdown("**Split:** first 80% chronological training; last 20% untouched test; validation is the final 10% of the training targets.")
    if warning:
        st.error("Training is blocked because the selected workbook is marked as requiring replacement of simulated values.")
    elif df is not None and not validate_research_data(df):
        if st.button("Train all 36 model configurations",type="primary"):
            with st.spinner("Training models. This may take several minutes, particularly for LSTM."):
                try:
                    m,p,f=train_all(data_path)
                    st.session_state["trained"]=True
                    st.success(f"Training finished: {len(m)} successful configurations; {len(f)} failures.")
                    st.dataframe(m,use_container_width=True,hide_index=True)
                    if len(f): st.warning("Some configurations failed. Review training_failures.csv.")
                except Exception as e: st.error(str(e))
    elif df is not None:
        st.error("Resolve the dataset quality issues shown above before training.")
    else: st.info("Upload verified research data first.")
    metric_path=ART/"model_metrics.csv"
    if metric_path.exists():
        st.markdown("#### Latest saved evaluation")
        m=pd.read_csv(metric_path)
        st.dataframe(m,use_container_width=True,hide_index=True)

elif page=="12-month forecast":
    st.subheader("Twelve-month price forecast")
    metric_path=ART/"model_metrics.csv"
    if df is None: st.info("Upload verified research data first.")
    elif not metric_path.exists(): st.warning("Train the models before requesting a forecast.")
    else:
        commodity=st.selectbox("Commodity",COMMODITIES)
        approach=st.radio("Input approach",["price_only","combined"],horizontal=True,format_func=lambda x:"Price-only" if x=="price_only" else "Combined inputs")
        algorithm=st.selectbox("Forecasting algorithm",["LSTM","Random Forest","SVR"])
        subset=df[df.commodity==commodity].sort_values("date")
        future={}
        if approach=="combined":
            st.caption("Future climate/economic observations are not known. These scenario values are carried forward for all 12 forecast months unless you change them.")
            last=subset.iloc[-1]
            cols=st.columns(2)
            for i,c in enumerate(EXOG):
                future[c]=cols[i%2].number_input(c.replace("_"," ").title(),value=float(last[c]),format="%.3f")
        if st.button("Generate 12-month forecast",type="primary"):
            try:
                fc=forecast_12(subset,commodity,approach,algorithm,future)
                st.session_state["last_forecast"]=fc
                st.success("Forecast generated from the selected trained model.")
            except Exception as e: st.error(f"Forecast unavailable: {e}")
        fc=st.session_state.get("last_forecast")
        if fc is not None and fc.commodity.iloc[0]==commodity and fc.approach.iloc[0]==approach and fc.model.iloc[0]==algorithm:
            st.plotly_chart(px.line(fc,x="date",y="forecast_price",markers=True,title=f"{commodity.title()} — 12-month forecast"),use_container_width=True)
            st.dataframe(fc,use_container_width=True,hide_index=True)
            st.download_button("Download forecast CSV",fc.to_csv(index=False).encode(),f"{commodity}_{approach}_{algorithm}_12_month_forecast.csv","text/csv")

elif page=="Research reports":
    st.subheader("Downloadable research outputs")
    mpath=ART/"model_metrics.csv"; ppath=ART/"test_predictions.csv"; fpath=ART/"training_failures.csv"
    if mpath.exists():
        m=pd.read_csv(mpath)
        st.dataframe(m,use_container_width=True,hide_index=True)
        st.download_button("Download model metrics CSV",mpath.read_bytes(),"model_metrics.csv","text/csv")
        if ppath.exists(): st.download_button("Download test predictions CSV",ppath.read_bytes(),"test_predictions.csv","text/csv")
        if fpath.exists(): st.download_button("Download training log CSV",fpath.read_bytes(),"training_failures.csv","text/csv")
        buf=io.BytesIO()
        with pd.ExcelWriter(buf,engine="openpyxl") as writer:
            m.to_excel(writer,sheet_name="Model_Metrics",index=False)
            if ppath.exists(): pd.read_csv(ppath).to_excel(writer,sheet_name="Test_Predictions",index=False)
            if fpath.exists(): pd.read_csv(fpath).to_excel(writer,sheet_name="Training_Log",index=False)
        st.download_button("Download complete Excel report",buf.getvalue(),"AgriPrice_Research_Results.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else: st.info("No trained evaluation report exists yet.")

elif page=="Farmer usability test":
    st.subheader("Farmer usability assessment")
    st.write("Use this short questionnaire after a participant has tried the forecasting interface. Do not enter sensitive personal information.")
    with st.form("farmer_feedback"):
        role=st.selectbox("Participant category",["Farmer","Trader","Extension worker","Other"])
        used=st.selectbox("Was the application easy to navigate?",["Very easy","Easy","Neutral","Difficult","Very difficult"])
        clarity=st.selectbox("Were the forecast and charts understandable?",["Very clear","Clear","Neutral","Unclear","Very unclear"])
        usefulness=st.selectbox("How useful could the forecast be for market planning?",["Very useful","Useful","Neutral","Not useful","Not sure"])
        confidence=st.selectbox("Was the explanation that forecasts are estimates clear?",["Yes","Partly","No"])
        comment=st.text_area("Suggestions or difficulties (optional)")
        submitted=st.form_submit_button("Submit feedback")
    if submitted:
        record=pd.DataFrame([{"date":pd.Timestamp.now(),"participant_category":role,"navigation":used,"forecast_clarity":clarity,"perceived_usefulness":usefulness,"forecast_limitation_understood":confidence,"comment":comment}])
        path=ROOT/"reports"/"farmer_usability_feedback.csv"
        record.to_csv(path,mode="a",header=not path.exists(),index=False)
        st.success("Feedback saved locally for the researcher's usability analysis.")
        st.caption("Obtain informed consent and follow your institution's research ethics requirements before collecting participant feedback.")
    feedback=ROOT/"reports"/"farmer_usability_feedback.csv"
    if feedback.exists(): st.download_button("Download farmer feedback",feedback.read_bytes(),"farmer_usability_feedback.csv","text/csv")
