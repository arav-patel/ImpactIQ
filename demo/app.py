"""
ImpactIQ — Interactive Concussion Risk Prediction Demo
A Streamlit web application demonstrating real-time concussion risk assessment
using integrated kinematic sensor telemetry and post-impact neuro-cognitive metrics.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="ImpactIQ — Concussion Risk Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #0E1117;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .risk-badge {
        padding: 12px 24px;
        border-radius: 8px;
        font-size: 1.5rem;
        font-weight: 700;
        text-align: center;
        color: white;
        margin-top: 10px;
        margin-bottom: 20px;
    }
    .risk-low { background-color: #2e7d32; }
    .risk-moderate { background-color: #f9a825; }
    .risk-high { background-color: #ef6c00; }
    .risk-extreme { background-color: #c62828; }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #0066cc;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_artifact():
    script_dir = os.path.dirname(__file__)
    model_path = os.path.normpath(os.path.join(script_dir, "..", "models", "combined_model.joblib"))
    if not os.path.exists(model_path):
        st.error(f"Model artifact not found at `{model_path}`. Please run `models/train_models.py` first.")
        st.stop()
    return joblib.load(model_path)

# Header
st.markdown('<div class="main-title">🧠 ImpactIQ — Concussion Risk Assessment Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Multi-modal Machine Learning Combining Head Kinematics & Neuro-Cognitive Testing</div>', unsafe_allow_html=True)

# Synthetic Data Disclaimer Callout
st.info(
    "ℹ️ **Research & Data Disclaimer:** This demo uses a synthetic dataset generated from published biomechanical "
    "injury risk functions (Rowson & Duma, Crisco et al., Domel et al., Doppenberg et al.). It serves as a software "
    "proof-of-concept for multi-modal concussion risk integration and is **not intended for clinical diagnosis**."
)

# Load Artifact
artifact = load_model_artifact()
model = artifact["model"]
feature_names = artifact["feature_names"]
class_names = artifact["class_names"]

# Sidebar Inputs
st.sidebar.header("🕹️ Impact & Athlete Input Controls")

st.sidebar.subheader("1. Sensor Telemetry (Kinematics)")
linear_accel_g = st.sidebar.slider("Linear Acceleration (g)", min_value=5.0, max_value=200.0, value=45.0, step=1.0, help="Peak linear impact acceleration measured by sensor.")
angular_vel_deg_s = st.sidebar.slider("Angular Velocity (deg/s)", min_value=100.0, max_value=2000.0, value=1250.0, step=25.0, help="Peak rotational velocity during impact.")

# Derived angular acceleration (typical ~15ms duration)
angular_accel_rad_s2 = (angular_vel_deg_s * np.pi / 180.0) / 0.015

st.sidebar.subheader("2. Neuro-Cognitive Assessment")
reaction_time_ms = st.sidebar.slider("Reaction Time (ms)", min_value=150.0, max_value=450.0, value=265.0, step=5.0, help="Post-impact cognitive reaction time score.")
balance_score = st.sidebar.slider("Balance Score (0-100)", min_value=0.0, max_value=100.0, value=82.0, step=1.0, help="Post-impact balance stability test score.")
coordination_score = st.sidebar.slider("Coordination Score (0-100)", min_value=0.0, max_value=100.0, value=80.0, step=1.0, help="Post-impact motor coordination test score.")

st.sidebar.subheader("3. Seasonal Athlete History")
concussion_count = st.sidebar.number_input("Prior Concussions This Season", min_value=0, max_value=5, value=0, step=1)
cumulative_load = st.sidebar.number_input("Cumulative Subconcussive Load (g)", min_value=0.0, max_value=2500.0, value=250.0, step=25.0)

# Construct Input Vector
input_dict = {
    "linear_acceleration_g": linear_accel_g,
    "angular_velocity_deg_s": angular_vel_deg_s,
    "angular_acceleration_rad_s2": angular_accel_rad_s2,
    "reaction_time_ms": reaction_time_ms,
    "balance_score": balance_score,
    "coordination_score": coordination_score,
    "concussion_count_this_season": concussion_count,
    "cumulative_subconcussive_load": cumulative_load
}

input_df = pd.DataFrame([input_dict])[feature_names]

# Main Dashboard Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🎯 Model Risk Prediction")

    # Model inference
    prediction = model.predict(input_df)[0]
    probs = model.predict_proba(input_df)[0]
    prob_dict = dict(zip(model.classes_, probs))

    # Badge styling
    badge_class = {
        "Low": "risk-low",
        "Moderate": "risk-moderate",
        "High": "risk-high",
        "Extreme": "risk-extreme"
    }.get(prediction, "risk-low")

    st.markdown(f'<div class="risk-badge {badge_class}">Predicted Risk Level: {prediction}</div>', unsafe_allow_html=True)

    st.write("#### Class Probabilities Breakdown")
    prob_df = pd.DataFrame({
        "Risk Category": class_names,
        "Probability": [f"{prob_dict.get(c, 0.0):.1%}" for c in class_names],
        "Raw Score": [prob_dict.get(c, 0.0) for c in class_names]
    })

    for _, row in prob_df.iterrows():
        st.write(f"**{row['Risk Category']}**: {row['Probability']}")
        st.progress(float(row['Raw Score']))

with col2:
    st.subheader("📊 Single-Prediction Feature Contributions")

    # Global feature importances weighted by normalized single-sample inputs
    feature_importances = model.feature_importances_

    # Reference baseline values (approximating sample averages)
    baselines = {
        "linear_acceleration_g": 25.0,
        "angular_velocity_deg_s": 1200.0,
        "angular_acceleration_rad_s2": 1400.0,
        "reaction_time_ms": 245.0,
        "balance_score": 88.0,
        "coordination_score": 88.0,
        "concussion_count_this_season": 0.0,
        "cumulative_subconcussive_load": 200.0
    }

    # Relative deviation from normal baseline * global feature importance
    contributions = []
    labels = []

    pretty_names = {
        "linear_acceleration_g": "Linear Accel (g)",
        "angular_velocity_deg_s": "Angular Vel (deg/s)",
        "angular_acceleration_rad_s2": "Angular Accel (rad/s²)",
        "reaction_time_ms": "Reaction Time (ms)",
        "balance_score": "Balance Score",
        "coordination_score": "Coordination Score",
        "concussion_count_this_season": "Prior Concussions",
        "cumulative_subconcussive_load": "Cumulative Load"
    }

    for i, feature in enumerate(feature_names):
        val = input_dict[feature]
        base = baselines[feature]

        # Calculate deviation metric
        if "score" in feature:  # Lower score = higher risk
            dev = max(0.0, (base - val) / base)
        elif "reaction_time" in feature:  # Higher RT = higher risk
            dev = max(0.0, (val - base) / base)
        else:  # Kinematics and count
            dev = max(0.0, (val - base) / max(base, 1.0))

        weight = feature_importances[i] * (1.0 + dev)
        contributions.append(weight)
        labels.append(pretty_names.get(feature, feature))

    # Normalize contributions for display
    contributions = np.array(contributions)
    if contributions.sum() > 0:
        contributions = (contributions / contributions.sum()) * 100.0

    # Plot single prediction contribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, contributions, color="#0066cc", align="center")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Relative Input Impact Contribution (%)", fontsize=10)
    ax.set_title("Feature Contribution to Current Prediction", fontsize=11, fontweight="bold")
    plt.tight_layout()

    st.pyplot(fig)

# Input Parameter Summary
st.markdown("---")
st.subheader("📋 Current Input Parameters Overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Linear Accel", f"{linear_accel_g:.1f} g")
m2.metric("Angular Vel", f"{angular_vel_deg_s:.0f} deg/s")
m3.metric("Reaction Time", f"{reaction_time_ms:.1f} ms")
m4.metric("Balance / Coord", f"{balance_score:.0f} / {coordination_score:.0f}")
