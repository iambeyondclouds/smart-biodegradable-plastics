# app.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os
import io
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

MODEL_DIR = 'models'
 # we will offer to download a small sample

# ---------- Helpers ----------
@st.cache_data
def load_models():
    """Load trained scaler and models from models/ (created by train_model.py)."""
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
    deg_model = joblib.load(os.path.join(MODEL_DIR, 'deg_model.joblib'))
    str_model = joblib.load(os.path.join(MODEL_DIR, 'str_model.joblib'))
    clf = joblib.load(os.path.join(MODEL_DIR, 'envclf_model.joblib'))
    return scaler, deg_model, str_model, clf

def predict_with_uncertainty_rf(rf_model, X):
    """
    For RandomForestRegressor: return mean prediction and std (across trees).
    X is 2D numpy array (n_samples, n_features)
    """
    # collect predictions from each tree
    all_preds = np.vstack([est.predict(X) for est in rf_model.estimators_])  # shape: (n_trees, n_samples)
    mean_pred = all_preds.mean(axis=0)
    std_pred = all_preds.std(axis=0)
    return mean_pred, std_pred

def simulate_mass_loss_curve(days_to_major_breakdown, steps=50):
    """
    Make a simple mass-loss curve (%) over time (days).
    We'll simulate as a sigmoid/exponential to visualise approximate behaviour.
    Return (time_array, mass_percent_remaining)
    """
    # choose a timescale window: from 0 to 1.2*days_to_major_breakdown
    horizon = max(10, days_to_major_breakdown * 1.2)
    t = np.linspace(0, horizon, steps)
    # normalize t
    tau = days_to_major_breakdown / 6.0  # shape factor, heuristic
    # use exponential-like decay curve
    remaining = 100.0 * np.exp(-(t / (tau + 1e-6))**1.2)
    remaining = np.clip(remaining, 0, 100)
    return t, remaining

def make_downloadable_csv(df, filename='predictions.csv'):
    """Return bytes for st.download_button"""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode('utf-8')

def indicator_zone_label(days):
    """Return label and color for biodegradation speed"""
    if days <= 60:
        return "Fast (<= 60 days)", "green"
    elif days <= 365:
        return "Moderate (61 - 365 days)", "orange"
    else:
        return "Slow (> 365 days)", "red"

# ---------- UI ----------
st.set_page_config(page_title="Smart Biodegradable Plastics — Enhanced", layout="wide")
st.title("🧪 Smart Biodegradable Plastics — Enhanced Predictor")

st.sidebar.header("Input: formulation & environment (slide to change)")

# Composition sliders
pct_PLA = st.sidebar.slider("PLA (%)", 0.0, 100.0, 40.0, 0.1)
pct_PHA = st.sidebar.slider("PHA (%)", 0.0, 100.0, 15.0, 0.1)
pct_starch = st.sidebar.slider("Starch (%)", 0.0, 100.0, 20.0, 0.1)
pct_additives = st.sidebar.slider("Additives (%)", 0.0, 20.0, 5.0, 0.1)
filler_pct = st.sidebar.slider("Filler (%)", 0.0, 50.0, 10.0, 0.1)
plasticizer_pct = st.sidebar.slider("Plasticizer (%)", 0.0, 15.0, 3.0, 0.1)

# Environment sliders
st.sidebar.header("Environment")
UV = st.sidebar.slider("Annual UV exposure (kJ/m²)", 0.0, 4000.0, 600.0, 1.0)
temp = st.sidebar.slider("Temperature (°C)", -5.0, 60.0, 25.0, 0.1)
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 60.0, 0.1)
micro_idx = st.sidebar.slider("Microbial activity index (0-10)", 0.0, 10.0, 5.0, 0.1)
pH = st.sidebar.slider("pH (environment)", 2.0, 11.0, 7.0, 0.1)

# small target for recommendation
st.sidebar.header("Recommendation targets (optional)")
target_strength = st.sidebar.number_input("Min tensile strength (MPa)", min_value=0.1, value=25.0, step=0.5)
target_degradation_days = st.sidebar.number_input("Max desirable degradation days", min_value=1, value=180, step=1)

# input dataframe
features = pd.DataFrame([{
    'pct_PLA': pct_PLA,
    'pct_PHA': pct_PHA,
    'pct_starch': pct_starch,
    'pct_additives': pct_additives,
    'filler_pct': filler_pct,
    'plasticizer_pct': plasticizer_pct,
    'UV': UV,
    'temperature_C': temp,
    'humidity_pct': humidity,
    'microbial_index': micro_idx,
    'pH': pH 
}])

# show input
st.subheader("Input summary")
st.table(features.T)

# Load models
try:
    scaler, deg_model, str_model, clf = load_models()
except Exception as e:
    st.error("Could not load models. Make sure you ran `python train_model.py` and that a 'models' folder exists.\n"
             f"Error: {e}")
    st.stop()


# if pH is very acidic or alkaline, accelerate degradation slightly (common in many environments).
def apply_pH_adjustment(pred_days, pH_val):
    # pH 6-8 neutral => no change
    # acidic pH <5 increases degradation (lower days) by up to 15%
    # alkaline pH >9 increases degradation slightly by up to 10%
    adj = 1.0
    if pH_val < 5.0:
        adj = 0.85 + 0.03 * (pH_val - 2.0)  # pH 2 => 0.85, pH4 => 0.91
    elif pH_val > 9.0:
        adj = 0.95 + 0.01 * (pH_val - 9.0)
    return pred_days * adj

# Prepare features for models (drop pH when scaling because model scaler expects original columns)
X_for_model = features.drop(columns=['pH'])
X_scaled = scaler.transform(X_for_model)

# Predictions + uncertainty for regressors
deg_mean_arr, deg_std_arr = predict_with_uncertainty_rf(deg_model, X_scaled)
str_mean_arr, str_std_arr = predict_with_uncertainty_rf(str_model, X_scaled)

pred_deg = float(deg_mean_arr[0])
pred_deg_unc = float(deg_std_arr[0])
pred_deg_adj = apply_pH_adjustment(pred_deg, float(pH))

pred_str = float(str_mean_arr[0])
pred_str_unc = float(str_std_arr[0])

# classifier
pred_safe = int(clf.predict(X_scaled)[0])
try:
    pred_safe_proba = clf.predict_proba(X_scaled)[0]
except Exception:
    pred_safe_proba = None

# Display predictions
st.subheader("Predictions")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Degradation (days)", f"{pred_deg_adj:.1f} days", delta=f"±{pred_deg_unc:.1f} (uncertainty)")
    zone_label, zone_color = indicator_zone_label(pred_deg_adj)
    st.markdown(f"**Zone:** <span style='color:{zone_color};font-weight:600'>{zone_label}</span>", unsafe_allow_html=True)
with col2:
    st.metric("Tensile strength (MPa)", f"{pred_str:.2f} MPa", delta=f"±{pred_str_unc:.2f}")
with col3:
    safety_label = "Safe (likely low-risk byproducts)" if pred_safe == 1 else "Potentially unsafe"
    st.markdown(f"**Environmental safety:** **{safety_label}**")
    if pred_safe_proba is not None:
        st.write(f"Prob (safe, unsafe): {pred_safe_proba.round(3).tolist()}")

# --- Mass loss plot ---
st.subheader("Simulated mass-loss curve (visual)")
t, remaining = simulate_mass_loss_curve(pred_deg_adj, steps=100)
fig1, ax1 = plt.subplots(figsize=(6,3))
ax1.plot(t, remaining)
ax1.set_xlabel("Time (days)")
ax1.set_ylabel("Mass remaining (%)")
ax1.grid(alpha=0.3)
st.pyplot(fig1)

# --- Feature importances ---
st.subheader("Model interpretability")
feat_names = X_for_model.columns.tolist()
deg_feat_imp = pd.Series(deg_model.feature_importances_, index=feat_names).sort_values(ascending=False)
str_feat_imp = pd.Series(str_model.feature_importances_, index=feat_names).sort_values(ascending=False)

c1, c2 = st.columns(2)
with c1:
    st.write("Top features (degradation model)")
    fig2, ax2 = plt.subplots(figsize=(5,3))
    deg_feat_imp.head(8).plot.bar(ax=ax2)
    ax2.set_ylabel("Importance")
    st.pyplot(fig2)
with c2:
    st.write("Top features (strength model)")
    fig3, ax3 = plt.subplots(figsize=(5,3))
    str_feat_imp.head(8).plot.bar(ax=ax3)
    ax3.set_ylabel("Importance")
    st.pyplot(fig3)

# --- Download prediction CSV ---
st.subheader("Export / Save")
out_df = pd.DataFrame([{
    'pct_PLA': pct_PLA, 'pct_PHA': pct_PHA, 'pct_starch': pct_starch,
    'pct_additives': pct_additives, 'filler_pct': filler_pct, 'plasticizer_pct': plasticizer_pct,
    'UV': UV, 'temperature_C': temp, 'humidity_pct': humidity, 'microbial_index': micro_idx, 'pH': pH,
    'pred_degradation_days': pred_deg_adj, 'pred_degradation_uncertainty': pred_deg_unc,
    'pred_tensile_MPa': pred_str, 'pred_tensile_uncertainty': pred_str_unc,
    'env_safe': pred_safe
}])
csv_bytes = make_downloadable_csv(out_df)
st.download_button("Download prediction CSV", csv_bytes, file_name='prediction.csv', mime='text/csv')

# --- Recommend formulations ---
st.subheader("Find recommended formulations (automated search)")
st.write("This runs a simple random search over formulation space (keeps environment fixed) to find candidates that match your targets.")
if st.button("Find recommended formulations"):
    N = 1200  # number of random candidates to try (fast)
    rng = np.random.default_rng(12345)
    candidates = input("ABC")
    for _ in range(N):
        # sample random composition (ensure realistic sums)
        a = rng.normal(40, 12)
        b = rng.normal(15, 8)
        c = rng.normal(20, 10)
        d = rng.normal(5, 4)
        e = rng.normal(10, 8)
        f = rng.normal(3, 2)
        comps = np.clip([a,b,c,d,e,f], 0, 100)
        total = comps.sum()
        if total > 100:
            comps = comps / total * 100
        cand = {
            'pct_PLA': round(float(comps[0]),2),
            'pct_PHA': round(float(comps[1]),2),
            'pct_starch': round(float(comps[2]),2),
            'pct_additives': round(float(comps[3]),2),
            'filler_pct': round(float(comps[4]),2),
            'plasticizer_pct': round(float(comps[5]),2)
        }
        # build feature vector with current environment (including microbial index)
        feat_c = pd.DataFrame([{
            'pct_PLA': cand['pct_PLA'], 'pct_PHA': cand['pct_PHA'], 'pct_starch': cand['pct_starch'],
            'pct_additives': cand['pct_additives'], 'filler_pct': cand['filler_pct'],
            'plasticizer_pct': cand['plasticizer_pct'], 'UV': UV, 'temperature_C': temp,
            'humidity_pct': humidity, 'microbial_index': micro_idx
        }])
        Xc = scaler.transform(feat_c)
        deg_c = float(np.mean([est.predict(Xc)[0] for est in deg_model.estimators_]))
        # apply same pH adjustment
        deg_c = apply_pH_adjustment(deg_c, pH)
        str_c = float(np.mean([est.predict(Xc)[0] for est in str_model.estimators_]))
        safe_c = int(clf.predict(Xc)[0])
        # check targets
        if safe_c == 1 and str_c >= target_strength and deg_c <= target_degradation_days:
            cand.update({'pred_deg_days': round(float(deg_c),1), 'pred_str_MPa': round(float(str_c),2), 'env_safe': safe_c})
            candidates.append(cand)
    if len(candidates) == 0:
        st.warning("No candidate matched the strict targets. Try a larger 'Max desirable degradation days' or lower min strength.")
    else:
        res_df = pd.DataFrame(candidates).sort_values(by=['pred_deg_days','pred_str_MPa'])
        st.success(f"Found {len(res_df)} candidate(s). Showing top 10:")
        st.dataframe(res_df.head(10))
        st.download_button("Download recommended formulations", make_downloadable_csv(res_df), file_name='recommended_formulations.csv', mime='text/csv')



# --- Notes & next steps ---
st.write("---")
st.write("""
**Notes**
- pH is applied as a small heuristic on top of the model (the original training data didn't include pH). If you collect real data including pH, retrain the models with pH included for best accuracy.
- The 'recommend' function uses a simple random search; for better results you can replace it with a genetic algorithm or grid search.
- Uncertainty for regressions is estimated by the standard deviation of predictions from individual trees in the Random Forest.
""")

