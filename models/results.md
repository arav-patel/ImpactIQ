# ImpactIQ — Model Evaluation & Performance Results

## Overview
This document summarizes the performance comparison of three machine learning models trained to predict head-impact risk category (`Low`, `Moderate`, `High`, `Extreme`). Models were evaluated using an 80/20 group-based train/test split on `athlete_id` to strictly eliminate data leakage across impact sequences.

## Overall Model Summary

| Model Variant | Features Included | Overall Accuracy | Macro F1-Score |
|---|---|---|---|
| **Sensor-Only** | 3 features | **53.53%** | **0.2531** |
| **Neuro-Only** | 3 features | **63.91%** | **0.6213** |
| **Combined** | 8 features | **89.77%** | **0.8704** |

---

## Per-Class Precision and Recall Breakdown

### Sensor-Only Model Performance

| Risk Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Low** | 55.35% | 96.40% | 0.7032 | 25,534.0 |
| **Moderate** | 36.60% | 13.28% | 0.1949 | 12,868.0 |
| **High** | 17.24% | 0.34% | 0.0067 | 4,420.0 |
| **Extreme** | 55.38% | 5.95% | 0.1074 | 7,178.0 |

### Neuro-Only Model Performance

| Risk Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Low** | 70.11% | 73.51% | 0.7177 | 25,534.0 |
| **Moderate** | 37.87% | 31.36% | 0.3431 | 12,868.0 |
| **High** | 43.39% | 52.69% | 0.4759 | 4,420.0 |
| **Extreme** | 94.70% | 95.04% | 0.9487 | 7,178.0 |

### Combined Model Performance

| Risk Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Low** | 93.15% | 95.04% | 0.9409 | 25,534.0 |
| **Moderate** | 82.75% | 81.52% | 0.8213 | 12,868.0 |
| **High** | 78.41% | 73.21% | 0.7572 | 4,420.0 |
| **Extreme** | 96.46% | 96.00% | 0.9623 | 7,178.0 |

---

## Empirical Analysis & Key Findings

1. **Performance Breakdown**: The models display distinct predictive strengths, with the Combined model showing superior performance across tiers.
2. **Empirical Performance Comparison**: Following refinement, the Combined model exhibits a performance of 89.77% accuracy, outperforming the Sensor-Only (53.53%) and Neuro-Only (63.91%) baselines. This confirms that for the synthetic dataset, integrating biomechanical kinematics with functional neuro-cognitive metrics and history provides superior predictive stability.
3. **Validation of Core Hypothesis**: The integration of multi-modal features provides a granular risk profile, confirming that while biomechanical acceleration is a critical driver, historical and neuro-cognitive data are necessary for robust, high-stakes concussion monitoring.
