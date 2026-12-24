import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import train

ROOT = Path(__file__).parent
st.set_page_config(
    page_title="RideCast | Mobility Intelligence",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Premium visual system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#080d18; --panel:#101a2b; --muted:#91a0b8; --line:rgba(148,163,184,.14); --cyan:#35d6c5; --blue:#6c8cff; }
.stApp { background: radial-gradient(ellipse at 15% 0%, rgba(35,90,120,.18), transparent 35%), #080d18; color:#eef4ff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif; letter-spacing:-.035em; }
.block-container { padding-top:1.5rem; padding-bottom:3rem; max-width:1500px; }
[data-testid="stSidebar"] { background:#0b1322; border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#dce7f7; }
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(21,34,55,.98),rgba(14,24,40,.98)); border:1px solid var(--line); padding:18px 20px; border-radius:17px; box-shadow:0 12px 32px rgba(0,0,0,.12); }
[data-testid="stMetricLabel"] { color:#9babc3 !important; font-size:.82rem; }
[data-testid="stMetricValue"] { color:#f4f8ff; font-family:'Space Grotesk',sans-serif; }
[data-testid="stMetricDelta"] { font-size:.78rem; }
.hero { padding:30px 34px; border-radius:24px; background:linear-gradient(115deg,rgba(15,118,110,.38),rgba(37,68,132,.55)), linear-gradient(135deg,#13243b,#10182a); border:1px solid rgba(89,213,204,.22); margin-bottom:22px; position:relative; overflow:hidden; }
.hero:after { content:'↗'; position:absolute; right:34px; top:8px; font-size:110px; font-weight:800; color:rgba(255,255,255,.06); }
.eyebrow { color:#63e4d4; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:800; }
.hero h1 { font-size:2.45rem; margin:.35rem 0 .3rem; color:#f4f8ff; }
.hero p { color:#b7c7dc; margin:0; max-width:720px; }
.section-head { margin:1.3rem 0 .8rem; }
.section-head p { color:#91a0b8; margin-top:-.4rem; }
.panel { background:linear-gradient(145deg,rgba(17,29,48,.96),rgba(12,21,36,.96)); border:1px solid var(--line); border-radius:18px; padding:19px 21px; }
.pill { display:inline-block; border:1px solid rgba(53,214,197,.28); background:rgba(53,214,197,.09); color:#72e8dc; padding:5px 10px; border-radius:100px; font-size:.75rem; font-weight:700; }
div[data-testid="stTabs"] button { color:#a9b8ce; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#5fe2d3; border-bottom-color:#35d6c5; }
.stButton>button, .stDownloadButton>button { border-radius:11px; border:1px solid rgba(53,214,197,.35); background:linear-gradient(110deg,#0f766e,#2563a6); color:white; font-weight:700; }
.stButton>button:hover, .stDownloadButton>button:hover { border-color:#62e7d9; color:white; }
div[data-testid="stSelectbox"] label, div[data-testid="stSlider"] label, div[data-testid="stDateInput"] label { color:#c5d1e2; }
hr { border-color:var(--line); }
small, .muted { color:#91a0b8; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training and loading the best demand model...")
def get_assets():
    model_path = ROOT / "model.joblib"
    metrics_path = ROOT / "metrics.json"
    if not model_path.exists() or not metrics_path.exists():
        train.main()
    return joblib.load(model_path), json.loads(metrics_path.read_text())

@st.cache_data
def get_data():
    return train.load()

model, metrics = get_assets()
df = get_data().copy()
df["date"] = pd.to_datetime("2011-01-01") + pd.to_timedelta(df["days_since_2011"], unit="D")
df["month_name"] = df["date"].dt.strftime("%b")
df["year"] = df["date"].dt.year

# Sidebar
with st.sidebar:
    st.markdown("## 🚲 RideCast")
    st.markdown("<span class='pill'>MOBILITY INTELLIGENCE</span>", unsafe_allow_html=True)
    st.write("")
    page = st.radio("WORKSPACE", ["Overview", "Demand Forecast", "Explore Analytics", "Model Lab"], label_visibility="visible")
    st.divider()
    st.markdown("**DATASET STATUS**")
    st.caption("Capital Bikeshare · Daily records")
    st.metric("Records loaded", f"{len(df):,}")
    st.metric("Coverage", "2011 — 2012")
    st.divider()
    st.caption("RideCast v2.0 · Built with Streamlit & scikit-learn")

# Hero
st.markdown("""
<div class="hero">
  <div class="eyebrow">Urban mobility · Demand intelligence</div>
  <h1>RideCast Dashboard</h1>
  <p>Understand historical bike-share patterns, explore demand drivers, and estimate daily rental demand with machine learning.</p>
</div>
""", unsafe_allow_html=True)

def section(title, subtitle=None):
    st.markdown(f"<div class='section-head'><h2>{title}</h2><p>{subtitle or ''}</p></div>", unsafe_allow_html=True)

def style_fig(fig, height=340):
    fig.update_layout(
        height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=8,r=8,t=45,b=8),
        font=dict(family="DM Sans", color="#b9c7da"),
        title_font=dict(family="Space Grotesk", size=16, color="#edf4ff"),
        legend_title_text="", hoverlabel=dict(bgcolor="#111c2d", font_color="#fff"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(148,163,184,.12)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zeroline=False)
    return fig

if page == "Overview":
    section("Your mobility snapshot", "A high-level view of the dataset and historical bike rental activity.")
    total = int(df["cnt"].sum())
    avg = float(df["cnt"].mean())
    peak = int(df["cnt"].max())
    peak_day = df.loc[df["cnt"].idxmax(), "date"].strftime("%d %b %Y")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total rentals", f"{total:,.0f}")
    c2.metric("Average / day", f"{avg:,.0f}")
    c3.metric("Highest demand day", f"{peak:,.0f}")
    c4.metric("Best day", peak_day)
    section("Demand at a glance", "Daily rentals over the full historical period.")
    monthly = df.set_index("date").resample("MS")["cnt"].sum().reset_index()
    left,right = st.columns([1.65,1])
    with left:
        fig = px.area(monthly, x="date", y="cnt", title="Monthly rental volume")
        fig.update_traces(line_color="#35d6c5", fillcolor="rgba(53,214,197,.13)")
        st.plotly_chart(style_fig(fig,360), use_container_width=True)
    with right:
        season = df.groupby("season", as_index=False)["cnt"].mean().sort_values("cnt")
        fig = px.bar(season, x="cnt", y="season", orientation="h", title="Average demand by season", color="cnt", color_continuous_scale=["#2563a6","#35d6c5"])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig,360), use_container_width=True)
    section("What influences demand?", "Quick signals from the available historical records.")
    a,b,c = st.columns(3)
    with a:
        fig=px.scatter(df.sample(min(500,len(df)),random_state=7),x="temp",y="cnt",color="season",title="Temperature vs rentals",opacity=.7)
        st.plotly_chart(style_fig(fig,300),use_container_width=True)
    with b:
        weather=df.groupby("weather",as_index=False)["cnt"].mean()
        fig=px.bar(weather,x="weather",y="cnt",title="Average rentals by weather",color="cnt",color_continuous_scale=["#315b91","#35d6c5"])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig,300),use_container_width=True)
    with c:
        wk=df.groupby("weekday",as_index=False)["cnt"].mean()
        order=["MON","TUE","WED","THU","FRI","SAT","SUN"]
        wk["weekday"]=pd.Categorical(wk["weekday"],order,ordered=True); wk=wk.sort_values("weekday")
        fig=px.bar(wk,x="weekday",y="cnt",title="Average rentals by weekday",color="cnt",color_continuous_scale=["#315b91","#35d6c5"])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig,300),use_container_width=True)

elif page == "Demand Forecast":
    section("Demand forecast studio", "Set the conditions for a day and generate an estimated rental count.")
    st.markdown("<span class='pill'>LIVE MODEL INFERENCE</span>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("#### 01 · Choose the day")
        x1,x2,x3 = st.columns(3)
        chosen_date = x1.date_input("Date", value=date(2012,6,15), min_value=date(2011,1,1), max_value=date(2012,12,31))
        holiday = x2.toggle("Public holiday", value=False)
        weather = x3.selectbox("Weather condition", sorted(df["weather"].unique()))
        st.markdown("#### 02 · Set weather conditions")
        p1,p2,p3 = st.columns(3)
        temp = p1.slider("Temperature (°C)", -6.0, 36.0, 22.0, .5)
        hum = p2.slider("Humidity (%)", 0, 100, 60)
        wind = p3.slider("Wind speed (km/h)", 0.0, 35.0, 12.0, .5)
        run = st.button("✦ Generate demand estimate", type="primary", use_container_width=True)
    ts = pd.Timestamp(chosen_date)
    season = {12:"WINTER",1:"WINTER",2:"WINTER",3:"SPRING",4:"SPRING",5:"SPRING",6:"SUMMER",7:"SUMMER",8:"SUMMER"}.get(ts.month,"FALL")
    weekday = ts.strftime("%a").upper()
    row = pd.DataFrame([{
        "temp":temp,"hum":hum,"windspeed":wind,"days_since_2011":(ts-pd.Timestamp("2011-01-01")).days,
        "season":season,"mnth":ts.strftime("%b").upper(),"weekday":weekday,
        "holiday":"Y" if holiday else "N","workday":"N" if holiday or weekday in ("SAT","SUN") else "Y","weather":weather
    }])
    if run:
        estimate = max(0, float(model.predict(row)[0]))
        st.session_state["last_prediction"] = {"estimate":estimate,"date":chosen_date.isoformat(),"inputs":row.iloc[0].to_dict()}
    if "last_prediction" in st.session_state:
        result=st.session_state["last_prediction"]
        st.markdown("")
        l,r=st.columns([1.15,1])
        with l:
            st.markdown("<div class='panel'><div class='eyebrow'>MODEL ESTIMATE</div><h1 style='font-size:3.2rem;margin:.25rem 0;color:#67e5d6'>"+f"{result['estimate']:,.0f}"+"</h1><div style='color:#aabbd0'>estimated rentals · "+pd.Timestamp(result["date"]).strftime("%d %B %Y")+"</div></div>",unsafe_allow_html=True)
        with r:
            st.metric("Day profile", weekday)
            st.metric("Season", season.title())
            st.metric("Selected model", metrics["best"])
        st.caption("This is a model estimate, not a guaranteed count. The model was trained on historical 2011–2012 data.")
        out=pd.DataFrame([{"date":result["date"],"estimated_rentals":round(result["estimate"]),**result["inputs"]}])
        st.download_button("⬇ Download this prediction (CSV)",out.to_csv(index=False).encode("utf-8"),"ridecast_prediction.csv","text/csv")
    else:
        st.info("Adjust the inputs above and select **Generate demand estimate** to see your prediction.")

elif page == "Explore Analytics":
    section("Explore the data", "Filter the historical dataset and investigate demand patterns.")
    min_d,max_d=df["date"].min().date(),df["date"].max().date()
    d1,d2,d3=st.columns([1,1,1])
    start=d1.date_input("From",min_d,min_value=min_d,max_value=max_d)
    end=d2.date_input("To",max_d,min_value=min_d,max_value=max_d)
    seasons=d3.multiselect("Season",sorted(df["season"].unique()),default=sorted(df["season"].unique()))
    if start>end:
        st.error("The start date must be before the end date.")
        filtered=df.iloc[0:0]
    else:
        filtered=df[(df["date"].dt.date>=start)&(df["date"].dt.date<=end)&(df["season"].isin(seasons))]
    k1,k2,k3=st.columns(3)
    k1.metric("Days in selection",f"{len(filtered):,}")
    k2.metric("Average rentals",f"{filtered['cnt'].mean():,.0f}" if len(filtered) else "—")
    k3.metric("Total rentals",f"{filtered['cnt'].sum():,.0f}" if len(filtered) else "—")
    if len(filtered):
        trend=px.line(filtered,x="date",y="cnt",title="Daily rental demand",labels={"cnt":"Rentals","date":"Date"})
        st.plotly_chart(style_fig(trend,380),use_container_width=True)
        l,r=st.columns(2)
        with l:
            fig=px.box(filtered,x="weather",y="cnt",color="weather",title="Demand distribution by weather")
            st.plotly_chart(style_fig(fig,330),use_container_width=True)
        with r:
            fig=px.scatter(filtered,x="hum",y="cnt",color="season",title="Humidity vs rentals",labels={"hum":"Humidity (%)","cnt":"Rentals"})
            st.plotly_chart(style_fig(fig,330),use_container_width=True)
        st.download_button("⬇ Export filtered data (CSV)",filtered.to_csv(index=False).encode("utf-8"),"ridecast_filtered_data.csv","text/csv")
        with st.expander("Preview records"):
            st.dataframe(filtered.drop(columns=["month_name","year"]),use_container_width=True,hide_index=True)
    else:
        st.warning("No records match these filters.")

elif page == "Model Lab":
    section("Model performance lab", "Compare candidate regression models and inspect the model selected by cross-validation.")
    best=metrics["best"]
    st.markdown(f"<span class='pill'>SELECTED MODEL · {best.upper()}</span>",unsafe_allow_html=True)
    results=pd.DataFrame(metrics["results"]).T.reset_index(names="Model")
    a,b,c=st.columns(3)
    selected=metrics["results"][best]
    a.metric("Cross-validation R²",f"{selected['cv_r2']:.3f}")
    b.metric("Test R²",f"{selected['test_r2']:.3f}")
    c.metric("Mean absolute error",f"{selected['mae']:,.1f} rentals")
    left,right=st.columns(2)
    with left:
        fig=px.bar(results,x="Model",y="cv_r2",title="Cross-validation R²",color="cv_r2",color_continuous_scale=["#315b91","#35d6c5"],text_auto=".3f")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig,350),use_container_width=True)
    with right:
        fig=px.bar(results,x="Model",y="mae",title="Mean absolute error (lower is better)",color="mae",color_continuous_scale=["#35d6c5","#315b91"],text_auto=".1f")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig,350),use_container_width=True)
    st.markdown("#### Full benchmark")
    st.dataframe(results.set_index("Model").style.format({"cv_r2":"{:.3f}","test_r2":"{:.3f}","mae":"{:,.1f}","rmse":"{:,.1f}"}),use_container_width=True)
    st.caption("The selected model is chosen using cross-validation on the training split. Test metrics are reported on a held-out random split; they do not represent a future-time forecasting test.")

st.divider()
st.markdown("<div style='text-align:center;color:#71829b;font-size:.78rem'>RIDECAST · MOBILITY INTELLIGENCE PLATFORM · Historical Capital Bikeshare dataset (2011–2012)</div>",unsafe_allow_html=True)
