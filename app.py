# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os
import altair as alt
from datetime import datetime

st.set_page_config(page_title="Infusion Pump Digital Twin (MVP)", layout="wide")

st.title("Infusion Pump — Digital Twin (MVP)")
st.markdown(
    """
    Streamlit demo: train a RandomForest on `infusion_pump_data.csv`, visualize data,
    and run live inference (risk_score + recommendation).
    """
)

# ---------- Helpers ----------
MODEL_PATH = "rf_model.joblib"

@st.cache_data
def load_data_from_file(file_path):
    df = pd.read_csv(file_path, parse_dates=["timestamp"])
    return df

def train_model(df, feature_cols, target_col="pump_status"):
    X = df[feature_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(y.unique()) > 1 else None
    )
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    # eval
    probs = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None
    preds = clf.predict(X_test)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    auc = roc_auc_score(y_test, probs) if probs is not None and len(np.unique(y_test)) > 1 else None
    return clf, report, auc

def recommend_rule_based(row):
    # row: dict-like with keys matching features
    pressure = row.get("pressure_line_mmHg", None)
    flow = row.get("flow_rate_ml_h", None)
    air = row.get("air_bubble_detected", 0)
    occl = row.get("occlusion_detected", 0)
    valve = row.get("valve_status", 1)
    recs = []
    # Safety-critical rules - immediate overrides
    if pressure is not None and pressure > 380:
        recs.append("Immediate check: Very high pressure → possible occlusion (stop infusion and inspect).")
    if air == 1:
        recs.append("Immediate check: Air bubble detected → stop infusion and inspect tubing.")
    if flow is not None and flow < 1:
        recs.append("Low flow → check infusion line/reservoir or pump state.")
    if occl == 1:
        recs.append("Occlusion flagged in sensor → follow occlusion restart protocol.")
    if not recs:
        # fallback generic suggestions
        recs.append("No critical rule triggered. Monitor or follow ML recommendation.")
    return " | ".join(recs)

# ---------- Load / Upload data ----------
st.sidebar.header("Data / Model")
uploaded = st.sidebar.file_uploader("Upload infusion_pump_data.csv (optional)", type=["csv"])

if uploaded is not None:
    df = load_data_from_file(uploaded)
    st.sidebar.success("Uploaded CSV loaded.")
elif os.path.exists("infusion_pump_data.csv"):
    df = load_data_from_file("infusion_pump_data.csv")
    st.sidebar.info("Loaded local infusion_pump_data.csv")
else:
    st.warning("No data found. Upload `infusion_pump_data.csv` or place it in the app folder.")
    st.stop()

# quick preview
with st.expander("Dataset preview & stats", expanded=False):
    st.write(df.head(8))
    st.write("Rows:", len(df))
    st.write(df.describe(include="all"))

# ---------- Features selection ----------
# Set default feature columns based on typical simulation columns
default_features = [
    "flow_rate_ml_h",
    "pressure_line_mmHg",
    "valve_status",
    "drug_timer_min",
    "air_bubble_detected",
    "occlusion_detected"
]
available_cols = list(df.columns)
feature_cols = [c for c in default_features if c in available_cols]
if not feature_cols:
    # fallback to numeric cols apart from timestamp and pump_status
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != "pump_status"]
st.sidebar.markdown("**Selected features (used for training):**")
st.sidebar.write(feature_cols)

# ---------- Train or load model ----------
retrain = st.sidebar.button("Train model now")
model = None
report = None
auc = None

if os.path.exists(MODEL_PATH) and not retrain:
    try:
        model = joblib.load(MODEL_PATH)
        st.sidebar.success("Loaded existing model (`rf_model.joblib`).")
    except Exception as e:
        st.sidebar.error(f"Failed loading model: {e}")

if model is None:
    with st.spinner("Training model... (this may take a few seconds)"):
        model, report, auc = train_model(df, feature_cols, target_col="pump_status")
        joblib.dump(model, MODEL_PATH)
        st.sidebar.success("Model trained and saved to rf_model.joblib")

if report is None:
    # if we loaded a pre-trained model and want to provide report, re-run quick eval split
    try:
        _, report, auc = train_model(df, feature_cols, target_col="pump_status")
    except Exception:
        report = None

# show evaluation
with st.expander("Model evaluation (on hold-out test set)", expanded=True):
    if report:
        st.write(pd.DataFrame(report).transpose())
    if auc is not None:
        st.write("ROC AUC:", round(auc, 3))

# ---------- Visualizations ----------
st.markdown("## Visualizations")
c1, c2 = st.columns([2, 1])

with c1:
    st.markdown("### Scatter: Pressure vs Flow (color = pump_status)")
    if "pressure_line_mmHg" in df.columns and "flow_rate_ml_h" in df.columns:
        chart_df = df.sample(min(5000, len(df)))  # sample for performance
        scatter = alt.Chart(chart_df).mark_circle(size=60).encode(
            x=alt.X("pressure_line_mmHg", title="Pressure (mmHg)"),
            y=alt.Y("flow_rate_ml_h", title="Flow rate (ml/h)"),
            color=alt.Color("pump_status:N", title="Pump Status"),
            tooltip=["timestamp", "pressure_line_mmHg", "flow_rate_ml_h", "pump_status"]
        ).interactive()
        st.altair_chart(scatter, use_container_width=True)
    else:
        st.info("Columns pressure_line_mmHg or flow_rate_ml_h not found for scatter.")

with c2:
    st.markdown("### Status distribution")
    if "pump_status" in df.columns:
        st.write(df["pump_status"].value_counts().rename_axis("pump_status").reset_index(name="count"))
    else:
        st.info("pump_status column not found.")

# time series
st.markdown("### Time series (select range)")
if "timestamp" in df.columns and "flow_rate_ml_h" in df.columns:
    df_sorted = df.sort_values("timestamp")
    min_t, max_t = df_sorted["timestamp"].min(), df_sorted["timestamp"].max()
    start_t = st.slider("Start time", min_value=min_t, max_value=max_t, value=min_t)
    end_t = st.slider("End time", min_value=min_t, max_value=max_t, value=max_t)
    mask = (df_sorted["timestamp"] >= pd.to_datetime(start_t)) & (df_sorted["timestamp"] <= pd.to_datetime(end_t))
    ts_df = df_sorted.loc[mask]
    if len(ts_df) == 0:
        st.info("No rows in the selected range.")
    else:
        flow_line = alt.Chart(ts_df).mark_line().encode(
            x="timestamp:T", y="flow_rate_ml_h:Q", tooltip=["timestamp", "flow_rate_ml_h"]
        )
        pressure_line = alt.Chart(ts_df).mark_line(strokeDash=[4,2]).encode(
            x="timestamp:T", y="pressure_line_mmHg:Q", tooltip=["timestamp", "pressure_line_mmHg"]
        )
        layered = alt.layer(flow_line, pressure_line).resolve_scale(y="independent")
        st.altair_chart(layered, use_container_width=True)

# ---------- Live inference UI ----------
st.markdown("---")
st.markdown("## Live inference (enter values or use recent sample)")

col1, col2, col3 = st.columns(3)
sample_row = None
if st.button("Use random recent sample"):
    sample_row = df.sample(1).iloc[0].to_dict()

with col1:
    flow_in = st.number_input("Flow rate (ml/h)", value=float(sample_row.get("flow_rate_ml_h", 100.0) if sample_row else 100.0))
    pressure_in = st.number_input("Line pressure (mmHg)", value=float(sample_row.get("pressure_line_mmHg", 200.0) if sample_row else 200.0))
    valve_in = st.selectbox("Valve status", options=[0,1], index=1 if (sample_row and sample_row.get("valve_status",1)==1) else 0)

with col2:
    drug_timer_in = st.number_input("Drug timer (min)", value=int(sample_row.get("drug_timer_min", 30) if sample_row else 30))
    air_in = st.selectbox("Air bubble detected", options=[0,1], index=1 if (sample_row and sample_row.get("air_bubble_detected",0)==1) else 0)
    occl_in = st.selectbox("Occlusion detected (sensor)", options=[0,1], index=1 if (sample_row and sample_row.get("occlusion_detected",0)==1) else 0)

with col3:
    st.write("Model:")
    st.write("RandomForest (balanced)")
    st.write("---")
    st.write("Press ▶️ Predict to run inference")

if st.button("Predict"):
    input_dict = {
        "flow_rate_ml_h": flow_in,
        "pressure_line_mmHg": pressure_in,
        "valve_status": valve_in,
        "drug_timer_min": drug_timer_in,
        "air_bubble_detected": air_in,
        "occlusion_detected": occl_in
    }
    X_input = pd.DataFrame([input_dict])[feature_cols]  # keep feature order
    prob = model.predict_proba(X_input)[0][1] if hasattr(model, "predict_proba") else None
    pred = model.predict(X_input)[0]
    rec_rule = recommend_rule_based(input_dict)
    st.metric("Risk score (ML)", f"{prob:.3f}" if prob is not None else "N/A", delta=None)
    st.write("AI prediction:", "Fault" if pred == 1 else "Normal")
    st.write("Rule-based recommendation:")
    st.info(rec_rule)

# ---------- Download model ----------
with st.expander("Model & artifacts"):
    st.write("Model file:", MODEL_PATH if os.path.exists(MODEL_PATH) else "Not saved yet")
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            st.download_button("Download model (.joblib)", f, file_name="rf_model.joblib")

st.markdown("---")
st.caption("Developed by Daniel Spak — AI-Powered Digital Twin MVP")
