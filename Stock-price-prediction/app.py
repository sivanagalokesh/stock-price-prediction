import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ====================================================
# PAGE CONFIG
# ====================================================
st.set_page_config(
    page_title="Explainable Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

# ====================================================
# FIXED HIGH-CONTRAST CSS (IMPORTANT)
# ====================================================
st.markdown("""
<style>
.kpi-box {
    background-color: #f6f8fa;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    border: 1px solid #e0e0e0;
}

.kpi-title {
    font-size: 14px;
    color: #374151;   /* Dark gray */
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 30px;
    font-weight: 700;
    color: #111827;   /* Almost black */
    letter-spacing: 0.5px;
}

.kpi-value.prediction {
    color: #2563eb;   /* Blue highlight for prediction */
}

.section {
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ====================================================
# LOAD MODEL & SCALER
# ====================================================
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return model, scaler

model, scaler = load_artifacts()

# ====================================================
# LOAD DATA (FOR CONTEXT)
# ====================================================
@st.cache_data
def load_data():
    return pd.read_csv("stock_details_5_years.csv")

df = load_data()

FEATURES = ["Open", "High", "Low", "Volume", "Dividends", "Stock Splits"]
TARGET = "Close"

latest = df.iloc[-1]

# ====================================================
# HEADER
# ====================================================
st.title("📊 Explainable Stock Closing Price Prediction")
st.caption("Clean UI • Transparent ML • Production-safe deployment")

# ====================================================
# INPUT SECTION (WHAT-IF SLIDERS)
# ====================================================
st.subheader("🔮 What-If Prediction Inputs")

col1, col2, col3 = st.columns(3)

with col1:
    open_p = st.slider(
        "Open Price",
        float(0.8 * latest.Open),
        float(1.2 * latest.Open),
        float(latest.Open)
    )
    high = st.slider(
        "High Price",
        float(0.8 * latest.High),
        float(1.2 * latest.High),
        float(latest.High)
    )

with col2:
    low = st.slider(
        "Low Price",
        float(0.8 * latest.Low),
        float(1.2 * latest.Low),
        float(latest.Low)
    )
    volume = st.slider(
        "Volume",
        float(0.5 * latest.Volume),
        float(1.5 * latest.Volume),
        float(latest.Volume)
    )

with col3:
    dividends = st.slider("Dividends", 0.0, 5.0, float(latest.Dividends))
    splits = st.slider("Stock Splits", 0.0, 5.0, float(latest["Stock Splits"]))

# ====================================================
# PREDICTION
# ====================================================
input_df = pd.DataFrame(
    [[open_p, high, low, volume, dividends, splits]],
    columns=FEATURES
)

input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)[0]

# ====================================================
# KPI DISPLAY (FIXED VISIBILITY)
# ====================================================
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
k1, k2, k3 = st.columns(3)

k1.markdown(f"""
<div class="kpi-box">
    <div class="kpi-title">Predicted Closing Price</div>
    <div class="kpi-value prediction">{prediction:.2f}</div>
</div>
""", unsafe_allow_html=True)

k2.markdown(f"""
<div class="kpi-box">
    <div class="kpi-title">Open Price</div>
    <div class="kpi-value">{open_p:.2f}</div>
</div>
""", unsafe_allow_html=True)

k3.markdown(f"""
<div class="kpi-box">
    <div class="kpi-title">High Price</div>
    <div class="kpi-value">{high:.2f}</div>
</div>
""", unsafe_allow_html=True)

# ====================================================
# FEATURE CONTRIBUTION (STABLE, SHAP-LIKE)
# ====================================================
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.subheader("🧠 Feature Contributions (Why this prediction?)")

scaled_vals = input_scaled[0]
contributions = model.coef_ * scaled_vals

contrib_df = pd.DataFrame({
    "Feature": FEATURES,
    "Contribution": contributions
}).sort_values(by="Contribution", key=abs, ascending=False)

fig, ax = plt.subplots()
ax.barh(contrib_df["Feature"], contrib_df["Contribution"])
ax.set_xlabel("Contribution to Prediction")
ax.set_title("Positive → pushes price up | Negative → pulls it down")
st.pyplot(fig)

# ====================================================
# SENSITIVITY ANALYSIS
# ====================================================
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.subheader("📈 Sensitivity Analysis")

feature_to_test = st.selectbox("Select feature to vary", FEATURES)

base_val = input_df[feature_to_test].values[0]
test_vals = np.linspace(base_val * 0.8, base_val * 1.2, 30)

preds = []
for v in test_vals:
    temp = input_df.copy()
    temp[feature_to_test] = v
    preds.append(model.predict(scaler.transform(temp))[0])

fig, ax = plt.subplots()
ax.plot(test_vals, preds, linewidth=2)
ax.set_xlabel(feature_to_test)
ax.set_ylabel("Predicted Close Price")
ax.set_title("What-If Sensitivity Curve")
st.pyplot(fig)

# ====================================================
# HISTORICAL CONTEXT
# ====================================================
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.subheader("📉 Prediction vs Recent History")

fig, ax = plt.subplots()
ax.plot(df[TARGET].tail(60).values, label="Historical Close", alpha=0.7)
ax.axhline(prediction, color="red", linestyle="--", label="Predicted Close")
ax.legend()
st.pyplot(fig)

# ====================================================
# FOOTER
# ====================================================
st.markdown("---")
st.caption("Explainable ML • High-contrast UI • Windows-safe • Deployment-ready")
