"""
ImpactIQ - Synthetic Data Generator
Generates a research-grounded synthetic dataset simulating head impact biomechanics,
athlete susceptibility traits, sequential concussion history, and post-impact neuro-cognitive assessments.

Biomechanical Injury Risk Formulation:
Modeled after the general approach of Rowson & Duma (2013) [Annals of Biomedical Engineering, 41(5), 873-882],
incorporating peak linear acceleration (g), peak rotational/angular acceleration (rad/s^2), and an interaction term (a * alpha):
z = beta_0 + beta_1 * a_linear + beta_2 * alpha_angular + beta_3 * (a_linear * alpha_angular)

Data Leakage Prevention:
Target labels (`injury_probability` and `risk_category`) are derived strictly from `true_injury_prob`
(biomechanical risk x athlete susceptibility multiplier x concussion history x cumulative subconcussive load).
Neuro-cognitive test scores (reaction time, balance score, coordination score) are generated downstream as a
noisy observational effect of true injury impairment, but DO NOT feed back into the ground truth label.
"""

import os
import numpy as np
import pandas as pd

def generate_synthetic_impacts(num_athletes=250, impacts_per_athlete=1000, seed=42):
    np.random.seed(seed)

    impact_data = []

    for athlete_id in range(1, num_athletes + 1):
        # 1. Per-athlete fixed traits
        # Individual vulnerability multiplier (Log-normal, centered at 1.0, std=0.75)
        # Represents unobservable biological variation (neck strength, cerebral anatomy, micro-vascular resilience)
        susceptibility_multiplier = np.random.lognormal(mean=0.0, sigma=0.75)

        # Baseline neuro-cognitive metrics
        baseline_reaction_time_ms = np.random.normal(loc=245.0, scale=10.0)
        baseline_balance_score = np.clip(np.random.normal(loc=88.0, scale=3.0), 75, 100)
        baseline_coordination_score = np.clip(np.random.normal(loc=88.0, scale=3.0), 75, 100)

        # Impairment profile weights (Dirichlet distribution summing to 1.0)
        impairment_weights = np.random.dirichlet(alpha=[1.5, 1.5, 1.5])
        w_rt, w_bal, w_coord = impairment_weights

        # Seasonal state tracking
        concussion_count_this_season = 0
        cumulative_subconcussive_load = 0.0

        for impact_idx in range(1, impacts_per_athlete + 1):
            # 2. Biomechanical features (Log-normal distributions matching empirical ranges)
            # Linear acceleration (g): median ~25g, right skew reaching 150-200g (Jones et al. 2023)
            linear_accel_g = np.random.lognormal(mean=3.15, sigma=0.55)
            linear_accel_g = np.clip(linear_accel_g, 5.0, 200.0)

            # Angular velocity (deg/s): median ~1200 deg/s, tail capped near 2000 deg/s (Domel et al. 2021)
            angular_vel_deg_s = np.random.lognormal(mean=7.0, sigma=0.45)
            angular_vel_deg_s = np.clip(angular_vel_deg_s, 100.0, 2000.0)

            # Impact duration (seconds): typical ~12 - 20 ms
            impact_duration_s = np.random.uniform(0.012, 0.020)

            # Angular acceleration (rad/s^2): derived from angular velocity in rad/s divided by duration + variation
            angular_vel_rad_s = angular_vel_deg_s * (np.pi / 180.0)
            angular_accel_rad_s2 = (angular_vel_rad_s / impact_duration_s) * np.random.uniform(0.85, 1.15)
            angular_accel_rad_s2 = np.clip(angular_accel_rad_s2, 500.0, 12000.0)

            # 3. Biomechanical Injury Risk (Rowson & Duma 4-term logistic structure with interaction term)
            # Increased coefficients to improve biomechanical signal separation
            beta_0 = -6.0
            beta_1 = 0.040
            beta_2 = 0.00045
            beta_3 = 0.0000005

            interaction_term = linear_accel_g * angular_accel_rad_s2
            logit_z = beta_0 + (beta_1 * linear_accel_g) + (beta_2 * angular_accel_rad_s2) + (beta_3 * interaction_term)
            biomechanical_risk = 1.0 / (1.0 + np.exp(-logit_z))

            # History and cumulative subconcussive load multipliers
            # Reduced history multiplier impact (0.18 -> 0.07) to balance feature importance
            history_multiplier = 1.0 + (0.07 * concussion_count_this_season)
            load_multiplier = 1.0 + (0.00004 * cumulative_subconcussive_load)

            # True biological injury probability (STRICT GROUND TRUTH LABEL SOURCE)
            true_injury_prob = biomechanical_risk * susceptibility_multiplier * history_multiplier * load_multiplier
            true_injury_prob = np.clip(true_injury_prob, 0.0, 0.999)

            # Binary concussion outcome sampled from true probability
            is_concussed = int(np.random.rand() < true_injury_prob)

            # 4. Neuro-cognitive Test Scores (Generated downstream from true_injury_prob + observation noise)
            impairment_factor = true_injury_prob

            # Reaction time increases with impairment
            rt_noise = np.random.normal(loc=0.0, scale=1.8)
            reaction_time_ms = baseline_reaction_time_ms + (impairment_factor * w_rt * 170.0) + rt_noise
            reaction_time_ms = max(150.0, reaction_time_ms)

            # Balance score decreases with impairment
            bal_noise = np.random.normal(loc=0.0, scale=0.7)
            balance_score = baseline_balance_score - (impairment_factor * w_bal * 45.0) + bal_noise
            balance_score = np.clip(balance_score, 0.0, 100.0)

            # Coordination score decreases with impairment
            coord_noise = np.random.normal(loc=0.0, scale=0.7)
            coordination_score = baseline_coordination_score - (impairment_factor * w_coord * 45.0) + coord_noise
            coordination_score = np.clip(coordination_score, 0.0, 100.0)

            # 5. Risk Category Labeling (Binned strictly from true_injury_prob — ZERO DATA LEAKAGE)
            if true_injury_prob < 0.05:
                risk_category = "Low"
            elif true_injury_prob < 0.20:
                risk_category = "Moderate"
            elif true_injury_prob < 0.50:
                risk_category = "High"
            else:
                risk_category = "Extreme"

            # Append row data
            impact_data.append({
                "athlete_id": athlete_id,
                "impact_id": impact_idx,
                "linear_acceleration_g": round(linear_accel_g, 2),
                "angular_velocity_deg_s": round(angular_vel_deg_s, 2),
                "angular_acceleration_rad_s2": round(angular_accel_rad_s2, 2),
                "concussion_count_this_season": concussion_count_this_season,
                "cumulative_subconcussive_load": round(cumulative_subconcussive_load, 2),
                "reaction_time_ms": round(reaction_time_ms, 1),
                "balance_score": round(balance_score, 1),
                "coordination_score": round(coordination_score, 1),
                "injury_probability": round(true_injury_prob, 4),
                "concussed": is_concussed,
                "risk_category": risk_category
            })

            # Update athlete state for next impact
            if is_concussed == 1:
                concussion_count_this_season += 1
            cumulative_subconcussive_load += linear_accel_g

    df = pd.DataFrame(impact_data)
    return df

if __name__ == "__main__":
    output_dir = os.path.dirname(__file__)
    csv_path = os.path.join(output_dir, "impactiq_dataset.csv")

    print("Generating synthetic concussion impact dataset (leak-free)...")
    df = generate_synthetic_impacts(num_athletes=250, impacts_per_athlete=1000)

    df.to_csv(csv_path, index=False)
    print(f"Dataset successfully created at: {csv_path}")
    print(f"Total rows: {len(df):,}")
    print("\nRisk Category Distribution:")
    print(df["risk_category"].value_counts(normalize=True).apply(lambda x: f"{x:.2%}"))
    print("\nTotal Concussions Sampled:", df["concussed"].sum())
