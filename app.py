import streamlit as st
import re
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="SalesCast Intelligence", page_icon="📈", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #07130f; color: #f4f8f6; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#101d19,#101513); border-right:1px solid #263a32; }
[data-testid="stSidebar"] * { color:#eaf5ef !important; }
.hero { padding: 26px 30px; border:1px solid #245b49; border-radius:22px;
        background: radial-gradient(circle at 90% 10%,#1c7658 0,transparent 35%),
        linear-gradient(120deg,#10271f,#0d1713 70%); margin-bottom:20px; }
.hero h1 {font-family:'Space Grotesk';font-size:35px;margin:0;color:#f5fff9;}
.hero p {color:#a9c7b8;margin:7px 0 0 0;}
.eyebrow {color:#6de5b3;text-transform:uppercase;letter-spacing:2px;font-size:11px;font-weight:700;}
.metric {background:linear-gradient(145deg,#142820,#111b17);border:1px solid #2a4b3d;
         border-radius:17px;padding:18px 20px;min-height:118px;}
.metric .label {color:#a8c4b6;font-size:13px;}
.metric .value {font-family:'Space Grotesk';font-size:29px;font-weight:700;color:#f7fffa;margin-top:7px;}
.metric .hint {font-size:11px;color:#68dca9;margin-top:5px;}
.section-title {font-family:'Space Grotesk';font-size:20px;font-weight:600;color:#f4fff8;margin:12px 0;}
.panel {background:#111c17;border:1px solid #263d32;border-radius:18px;padding:18px;}
div[data-testid="stMetric"] {background:#142820;border:1px solid #2a4b3d;padding:15px;border-radius:15px;}
div[data-testid="stMetric"] label {color:#a8c4b6 !important;}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#f7fffa;}
.stButton>button {background:#62e4b0;color:#062016;border:0;border-radius:30px;font-weight:700;}
.stButton>button:hover {background:#8af0c6;color:#062016;}
div[data-testid="stFileUploader"] {background:#111c17;border:1px dashed #39735a;border-radius:14px;padding:10px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ---------- Data helpers ----------
@st.cache_data
def load_sample():
    return pd.read_csv("data/sample_sales.csv", parse_dates=["date"])

def clean_data(df, date_col, sales_col):
    """Normalize transaction-level or already-aggregated CSV data."""
    out = df[[date_col, sales_col]].copy()
    out.columns = ["date", "sales"]
    # Handle common date strings and Excel-exported date values.
    out["date"] = pd.to_datetime(out["date"], errors="coerce", format="mixed")
    # Handle values such as "$1,250.50", "1,250.50" and "(250.00)".
    sales = out["sales"].astype(str).str.strip()
    sales = sales.str.replace(r"[$£€,]", "", regex=True)
    sales = sales.str.replace(r"^\\((.*)\\)$", r"-\\1", regex=True)
    out["sales"] = pd.to_numeric(sales, errors="coerce")
    out = out.dropna(subset=["date", "sales"])
    out = out[np.isfinite(out["sales"])]
    out = out.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    return out

def guess_column(columns, kind):
    """Find likely date or sales columns without requiring exact header names."""
    normalized = {col: re.sub(r"[^a-z0-9]+", "", str(col).lower()) for col in columns}
    if kind == "date":
        preferred = ["saledate", "transactiondate", "orderdate", "invoicedate", "date"]
        for key in preferred:
            for col, norm in normalized.items():
                if norm == key or norm.endswith(key):
                    return col
        for col, norm in normalized.items():
            if "date" in norm or "time" in norm:
                return col
    else:
        preferred = ["salesamount", "revenue", "netsales", "sales", "amount", "total"]
        for key in preferred:
            for col, norm in normalized.items():
                if norm == key:
                    return col
        for col, norm in normalized.items():
            if any(token in norm for token in ["sales", "revenue", "amount", "total"]):
                return col
    return list(columns)[0]

def make_features(series):
    frame = pd.DataFrame({"sales": series})
    for lag in (1, 2, 3, 6, 12):
        frame[f"lag_{lag}"] = frame["sales"].shift(lag)
    frame["rolling_3"] = frame["sales"].shift(1).rolling(3).mean()
    frame["rolling_6"] = frame["sales"].shift(1).rolling(6).mean()
    idx = pd.DatetimeIndex(frame.index)
    frame["month"] = idx.month
    frame["quarter"] = idx.quarter
    frame["year"] = idx.year
    return frame.dropna()

def get_model(name):
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=350, max_depth=8, min_samples_leaf=2, random_state=42)
    if name == "Gradient Boosting":
        return HistGradientBoostingRegressor(max_iter=180, learning_rate=0.07, max_leaf_nodes=15, random_state=42)
    return make_pipeline(StandardScaler(), LinearRegression())

def forecast_monthly(monthly, horizon, model_name):
    s = monthly.set_index("date")["sales"].asfreq("MS").interpolate().ffill().bfill()
    features = make_features(s)
    if len(features) < 3:
        # Short-history fallback: a fitted linear trend keeps the app usable,
        # while the UI still explains that longer history improves reliability.
        x = np.arange(len(s)).reshape(-1, 1)
        trend_model = LinearRegression().fit(x, s.values)
        future = []
        for step in range(1, horizon + 1):
            value = max(0, float(trend_model.predict([[len(s) - 1 + step]])[0]))
            future.append({"date": s.index[-1] + pd.offsets.MonthBegin(step), "forecast": value})
        return pd.DataFrame(future), trend_model
    X, y = features.drop(columns="sales"), features["sales"]
    model = get_model(model_name)
    model.fit(X, y)
    history = s.copy()
    future = []
    for _ in range(horizon):
        next_date = history.index[-1] + pd.offsets.MonthBegin(1)
        row = {
            "lag_1": history.iloc[-1],
            "lag_2": history.iloc[-2],
            "lag_3": history.iloc[-3],
            "lag_6": history.iloc[-6],
            "lag_12": history.iloc[-12],
            "rolling_3": history.iloc[-3:].mean(),
            "rolling_6": history.iloc[-6:].mean(),
            "month": next_date.month,
            "quarter": next_date.quarter,
            "year": next_date.year
        }
        pred = max(0, float(model.predict(pd.DataFrame([row]))[0]))
        future.append({"date": next_date, "forecast": pred})
        history.loc[next_date] = pred
    return pd.DataFrame(future), model

def evaluate_model(monthly, model_name):
    s = monthly.set_index("date")["sales"].asfreq("MS").interpolate().ffill().bfill()
    feat = make_features(s)
    if len(feat) < 10:
        return None
    split = max(6, int(len(feat) * 0.8))
    train, test = feat.iloc[:split], feat.iloc[split:]
    if len(test) == 0:
        return None
    model = get_model(model_name)
    model.fit(train.drop(columns="sales"), train["sales"])
    pred = np.maximum(0, model.predict(test.drop(columns="sales")))
    actual = test["sales"].values
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    nonzero = actual != 0
    mape = np.mean(np.abs((actual[nonzero] - pred[nonzero]) / actual[nonzero])) * 100 if nonzero.any() else np.nan
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "actual": actual, "predicted": pred, "dates": test.index}

def money(x):
    return f"${x:,.0f}"

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("<div style='padding:8px 4px 22px'><div style='font-size:25px'>◈ <b>SalesCast</b></div><div style='color:#7ce5b8;font-size:11px;letter-spacing:2px'>INTELLIGENCE PLATFORM</div></div>", unsafe_allow_html=True)
    page = st.radio("WORKSPACE", ["Overview", "Sales Analysis", "Forecast Studio", "Model Evaluation", "Data Manager"], label_visibility="visible")
    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    st.caption("Upload a CSV from Data Manager or use the included demo dataset.")
    st.markdown("<div style='color:#70e6b6;font-size:12px'>● Forecast engine ready</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#71877c;font-size:11px;margin-top:35px'>SALESCAST INTELLIGENCE · v1.0</div>", unsafe_allow_html=True)

# ---------- Load and configure data ----------
if "raw_data" not in st.session_state:
    st.session_state.raw_data = load_sample()
raw = st.session_state.raw_data.copy()
if "date" not in raw.columns or "sales" not in raw.columns:
    st.error("Dataset must contain mapped date and sales columns. Open Data Manager.")
    st.stop()
data = clean_data(raw, "date", "sales")
if data.empty:
    st.error("No valid date and sales rows found.")
    st.stop()
monthly = data.set_index("date").resample("MS")["sales"].sum().reset_index()
monthly = monthly[monthly["sales"].notna()]

# ---------- Header ----------
st.markdown(f"""
<div class="hero">
 <div class="eyebrow">AI-POWERED SALES ANALYTICS</div>
 <h1>{page if page != "Overview" else "Sales overview"} <span style="color:#67e6b3">✦</span></h1>
 <p>Understand performance, uncover trends and make confident decisions with predictive analytics.</p>
</div>""", unsafe_allow_html=True)

# ---------- Overview ----------
if page == "Overview":
    total = data["sales"].sum()
    avg = monthly["sales"].mean()
    last = monthly["sales"].iloc[-1]
    prev = monthly["sales"].iloc[-2] if len(monthly) > 1 else np.nan
    growth = ((last-prev)/prev*100) if pd.notna(prev) and prev else 0
    try:
        fc, _ = forecast_monthly(monthly, 3, "Random Forest")
        next_q = fc["forecast"].sum()
    except Exception:
        next_q = np.nan
    cols = st.columns(4)
    metrics = [("TOTAL REVENUE", money(total), "Across uploaded history"),
               ("AVG. MONTHLY SALES", money(avg), "Historical monthly average"),
               ("LATEST MONTH", money(last), f"{growth:+.1f}% vs previous month"),
               ("NEXT 3 MONTHS", money(next_q) if pd.notna(next_q) else "—", "Machine-learning projection")]
    for c, (label, value, hint) in zip(cols, metrics):
        with c:
            st.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.65, 1])
    with left:
        st.markdown('<div class="section-title">Revenue performance</div>', unsafe_allow_html=True)
        fig = px.area(monthly, x="date", y="sales", template="plotly_dark")
        fig.update_traces(line_color="#63e6b2", fillcolor="rgba(99,230,178,.18)", line_width=3)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=15,b=10), height=330, xaxis_title="", yaxis_title="Sales", font_color="#dcebe3")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section-title">Monthly snapshot</div>', unsafe_allow_html=True)
        snap = monthly.tail(6).copy()
        fig2 = px.bar(snap, x="date", y="sales", template="plotly_dark")
        fig2.update_traces(marker_color="#63e6b2", marker_line_width=0)
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=5,r=5,t=15,b=5), height=330, xaxis_title="", yaxis_title="", font_color="#dcebe3")
        st.plotly_chart(fig2, use_container_width=True)
    st.markdown('<div class="section-title">Recent sales activity</div>', unsafe_allow_html=True)
    st.dataframe(data.sort_values("date", ascending=False).head(8), use_container_width=True, hide_index=True)

# ---------- Analysis ----------
elif page == "Sales Analysis":
    st.markdown('<div class="section-title">Explore historical performance</div>', unsafe_allow_html=True)
    granularity = st.selectbox("Time grouping", ["Monthly", "Quarterly", "Yearly"])
    indexed = data.set_index("date")["sales"]
    rule = {"Monthly":"MS", "Quarterly":"QS", "Yearly":"YS"}[granularity]
    grouped = indexed.resample(rule).sum().reset_index()
    c1, c2 = st.columns([1.6,1])
    with c1:
        fig = px.line(grouped, x="date", y="sales", markers=True, template="plotly_dark")
        fig.update_traces(line_color="#63e6b2", line_width=3, marker_size=7)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=390, xaxis_title="", yaxis_title="Sales", font_color="#dcebe3")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        by_month = data.assign(month=data.date.dt.month).groupby("month")["sales"].mean().reindex(range(1,13))
        season = pd.DataFrame({"Month": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], "Average sales": by_month.values})
        fig = px.bar(season, x="Month", y="Average sales", template="plotly_dark")
        fig.update_traces(marker_color="#63e6b2")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=390, xaxis_title="", font_color="#dcebe3")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="section-title">Period summary</div>', unsafe_allow_html=True)
    st.dataframe(grouped.rename(columns={"date":"Period"}), use_container_width=True, hide_index=True)

# ---------- Forecast ----------
elif page == "Forecast Studio":
    st.markdown('<div class="section-title">Configure your forecast</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a: horizon = st.selectbox("Forecast horizon", [3,6,9,12,18,24], index=3, format_func=lambda x:f"{x} months")
    with b: model_name = st.selectbox("Forecast model", ["Random Forest","Gradient Boosting","Linear Regression"])
    with c: st.metric("Training observations", f"{len(monthly)} months")
    try:
        forecast, model = forecast_monthly(monthly, horizon, model_name)
        hist = monthly.tail(36).rename(columns={"sales":"value"}).assign(series="Historical")
        future = forecast.rename(columns={"forecast":"value"}).assign(series="Forecast")
        combined = pd.concat([hist[["date","value","series"]], future[["date","value","series"]]])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.date, y=hist.value, name="Historical sales", mode="lines", line=dict(color="#63e6b2",width=3)))
        fig.add_trace(go.Scatter(x=future.date, y=future.value, name="Forecast", mode="lines+markers", line=dict(color="#f5c76b",width=3,dash="dash"), marker=dict(size=7)))
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=430, xaxis_title="", yaxis_title="Sales", legend=dict(orientation="h",y=1.12), font_color="#dcebe3")
        st.plotly_chart(fig, use_container_width=True)
        k1,k2,k3 = st.columns(3)
        k1.metric("Forecast total", money(forecast.forecast.sum()))
        k2.metric("Average forecast / month", money(forecast.forecast.mean()))
        k3.metric("Peak forecast", money(forecast.forecast.max()))
        st.markdown('<div class="section-title">Forecast values</div>', unsafe_allow_html=True)
        show = forecast.copy()
        show["forecast"] = show["forecast"].round(2)
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download forecast CSV", forecast.to_csv(index=False).encode("utf-8"), "sales_forecast.csv", "text/csv")
        if len(monthly) < 20:
            st.warning(f"This dataset contains {len(monthly)} months of history. The forecast can run, but results are less reliable with fewer than 20 monthly observations.")
        st.caption("Forecasts are estimates based on historical patterns. They are not guarantees of future performance.")
    except Exception as e:
        st.warning(str(e))

# ---------- Evaluation ----------
elif page == "Model Evaluation":
    st.markdown('<div class="section-title">Out-of-sample model performance</div>', unsafe_allow_html=True)
    model_name = st.selectbox("Model to evaluate", ["Random Forest","Gradient Boosting","Linear Regression"])
    result = evaluate_model(monthly, model_name)
    if result is None:
        st.warning("There is not enough monthly history for a reliable holdout evaluation. Add more data (ideally 20+ months).")
    else:
        cols = st.columns(3)
        for col, key, desc in zip(cols, ["MAE","RMSE","MAPE"], ["Mean absolute error","Root mean squared error","Mean absolute percentage error"]):
            with col:
                val = result[key]
                display = f"{val:.2f}%" if key == "MAPE" else money(val)
                st.markdown(f'<div class="metric"><div class="label">{key}</div><div class="value">{display}</div><div class="hint">{desc}</div></div>', unsafe_allow_html=True)
        compare = pd.DataFrame({"date":result["dates"],"Actual":result["actual"],"Predicted":result["predicted"]})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=compare.date,y=compare.Actual,name="Actual",line=dict(color="#63e6b2",width=3)))
        fig.add_trace(go.Scatter(x=compare.date,y=compare.Predicted,name="Predicted",line=dict(color="#f5c76b",width=3,dash="dash")))
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=390,xaxis_title="",yaxis_title="Sales",font_color="#dcebe3")
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Evaluation uses a chronological 80/20 train-test split after lag-feature creation. MAPE excludes zero-valued actuals.")

# ---------- Data Manager ----------
elif page == "Data Manager":
    st.markdown('<div class="section-title">Bring your own sales data</div>', unsafe_allow_html=True)
    st.write("Upload a CSV containing a date column and a numeric sales/revenue column. The app aggregates duplicate dates automatically.")
    uploaded = st.file_uploader("Upload sales CSV", type=["csv"])
    if uploaded is not None:
        try:
            candidate = pd.read_csv(uploaded, sep=None, engine="python")
            if len(candidate.columns) < 2:
                st.error("This CSV needs at least two columns: one date column and one numeric sales/revenue column.")
            else:
                c1,c2 = st.columns(2)
                cols = list(candidate.columns)
                default_date = guess_column(cols, "date")
                default_sales = guess_column(cols, "sales")
                with c1:
                    date_col = st.selectbox("Date column", cols, index=cols.index(default_date))
                with c2:
                    sales_col = st.selectbox("Sales / revenue column", cols, index=cols.index(default_sales))
                mapped = clean_data(candidate, date_col, sales_col)
                st.write(f"Preview · {len(mapped):,} valid dated sales rows from {len(candidate):,} source rows")
                if mapped.empty:
                    st.error("No valid rows were found. Check that the selected date column contains dates and the selected sales column contains numbers.")
                    st.caption(f"Detected columns: {', '.join(map(str, candidate.columns))}")
                else:
                    st.dataframe(mapped.head(10),use_container_width=True,hide_index=True)
                    st.info("Your file can contain transaction-level rows. The dashboard combines transactions by date and then calculates monthly totals.")
                    if st.button("Use this dataset", type="primary"):
                        st.session_state.raw_data = mapped
                        st.session_state.uploaded_dataset_name = uploaded.name
                        st.success("Dataset loaded. Open Overview or Forecast Studio.")
                        st.rerun()
        except Exception as e:
            st.error(f"Could not read this CSV: {e}")
    st.markdown("---")
    st.markdown("**Expected format**")
    st.code("date,sales\n2024-01-01,12500\n2024-02-01,13800\n2024-03-01,13100", language="csv")
    st.download_button("Download sample dataset", pd.read_csv("data/sample_sales.csv").to_csv(index=False).encode("utf-8"), "sample_sales.csv", "text/csv")
