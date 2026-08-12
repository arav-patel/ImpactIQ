import joblib
import pandas as pd
import numpy as np

# Load the model artifact
artifact = joblib.load('models/combined_model.joblib')
model = artifact["model"]
feature_names = artifact["feature_names"]

# Create two different input vectors
input1 = {
    "linear_acceleration_g": 45.0,
    "angular_velocity_deg_s": 1250.0,
    "angular_acceleration_rad_s2": 1454.4,
    "reaction_time_ms": 265.0,
    "balance_score": 82.0,
    "coordination_score": 80.0,
    "concussion_count_this_season": 0,
    "cumulative_subconcussive_load": 250.0
}

input2 = {
    "linear_acceleration_g": 150.0,
    "angular_velocity_deg_s": 1800.0,
    "angular_acceleration_rad_s2": 2000.0,
    "reaction_time_ms": 400.0,
    "balance_score": 50.0,
    "coordination_score": 50.0,
    "concussion_count_this_season": 5,
    "cumulative_subconcussive_load": 2000.0
}

df1 = pd.DataFrame([input1])[feature_names]
df2 = pd.DataFrame([input2])[feature_names]

pred1 = model.predict(df1)[0]
prob1 = model.predict_proba(df1)[0]
pred2 = model.predict(df2)[0]
prob2 = model.predict_proba(df2)[0]

print(f"Pred 1: {pred1}, Probs: {prob1}")
print(f"Pred 2: {pred2}, Probs: {prob2}")
