# ImpactIQ — Machine Learning Concussion-Risk Model

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Stack-scikit--learn%20%7C%20pandas%20%7C%20streamlit-orange.svg)]()

> **Project Origin:** ImpactIQ is a machine learning implementation extending an independent research proposal (originally titled **"FieldSense,"** submitted to the **MIT THINK Scholars Program**). The project investigates whether multi-modal data fusion—integrating kinematic head impact sensors with post-impact neuro-cognitive assessments—can overcome the individual limitations of single-modality concussion monitoring.
>
> 🔗 **[Live Demo](https://impact-iq.streamlit.app/)**

---

## ⚠️ Important Dataset Disclaimer

**This repository uses a research-grounded synthetic dataset, NOT real athlete or clinical patient data.**

Because physical IMU sensors and clinical patient data were unavailable for this software prototype, a synthetic dataset of **250,000 impacts across 250 athletes** was generated strictly using published peer-reviewed biomechanical risk models and injury thresholds.

This software serves explicitly as a **proof-of-concept** to evaluate the predictive advantage of multi-modal data integration pending physical sensor hardware deployment and human-subject clinical validation.

---

## 🔬 Background & Research Hypothesis

Concussions in contact sports are difficult to detect due to subtle symptom presentation and individual biological vulnerability. Existing monitoring approaches typically rely on one of two single modalities:
1. **Sensor Telemetry Alone:** Measures peak linear acceleration ($g$) and angular acceleration ($rad/s^2$).
2. **Neuro-Cognitive Assessment Alone:** Measures post-impact cognitive score drops.

**Hypothesis:** Combining head impact kinematics with post-impact neuro-cognitive assessments and individual seasonal history will yield superior predictive accuracy and lower false-negative rates than either modality operating independently.

---

## 🏗️ Repository Architecture

```
ImpactIQ/
├── data/
│   ├── generate_synthetic_data.py   # Synthetic data generation script
│   └── impactiq_dataset.csv         # Generated dataset (250,000 impact rows)
├── models/
│   ├── train_models.py              # Group-split model training & evaluation script
│   ├── results.md                   # Detailed performance metrics & classification reports
│   └── combined_model.joblib        # Serialized pipeline artifact
├── demo/
│   └── app.py                       # Interactive Streamlit demo application
└── README.md                        # Documentation & project overview
```

---

## ⚙️ Methodology & Data Generation

### 1. Synthetic Data Generator (`data/generate_synthetic_data.py`)
- **Biomechanical Injury Risk:** Modeled after the general approach of Rowson & Duma (2013), using a 4-term logistic risk function incorporating linear and angular acceleration and their interaction term:
  $$z = \beta_0 + \beta_1 \cdot a_{\text{linear}} + \beta_2 \cdot \alpha_{\text{angular}} + \beta_3 \cdot (a_{\text{linear}} \cdot \alpha_{\text{angular}})$$
  $$P_{\text{base}} = \frac{1}{1 + e^{-z}}$$
- **Individual Vulnerability:** Multipliers account for innate resilience (`susceptibility_multiplier`), seasonal history (`history_multiplier`), and cumulative subconcussive load.

### 2. Machine Learning Pipeline (`models/train_models.py`)
- **Group-Based Split:** 80/20 train/test split grouped strictly by `athlete_id` to prevent data leakage.
- **Evaluation:** Three `RandomForestClassifier` models (Sensor-Only, Neuro-Only, Combined).

---

## 📊 Results & Key Findings

| Model Variant | Input Features | Overall Accuracy | Macro F1-Score |
|---|---|---|---|
| **Sensor-Only** | 3 features | 53.53% | 0.2531 |
| **Neuro-Only** | 3 features | 63.91% | 0.6213 |
| **Combined** | 8 features | 89.77% | 0.8704 |

*Note: Metrics derived from the most recent evaluation (2026-08-12).*

- **Concussion History Sensitivity:** The model's sensitivity to concussion history scales with impact severity — it shows minimal effect at low-magnitude impacts, but meaningfully shifts predictions at moderate-to-high impacts (a few points of probability).

---

## 🚀 Interactive Demo Setup

1. **Clone & Install:** `git clone https://github.com/arav-patel/ImpactIQ.git && cd ImpactIQ && pip install -r requirements.txt`
2. **Generate Data:** `python3 data/generate_synthetic_data.py`
3. **Train Models:** `python3 models/train_models.py`
4. **Launch Demo:** `streamlit run demo/app.py`
5. **View Live:** Access the [Live Demo](https://impact-iq.streamlit.app/).

---

## 📚 Literature References

1. Rowson, S., & Duma, S. M. (2013). Brain Injury Prediction: Assessing the Combined Probability of Concussion Using Linear and Rotational Head Acceleration. Annals of Biomedical Engineering, 41(5), 873-882.
2. Crisco, J. J., Fiore, R., Beckwith, J. G., Chu, J. J., Brolinson, P. G., Duma, S., McAllister, T. W., Duhaime, A.-C., & Greenwald, R. M. (2010). Frequency and Location of Head Impact Exposures in Individual Collegiate Football Players. Journal of Athletic Training, 45(6), 549–559.
3. Domel, A. G., Raymond, S. J., Giordano, C., et al. (2021). A new open-access platform for measuring and sharing mTBI data. Scientific Reports, 11(1).
4. Jones, C., Austin, K., Augustus, S., Nicholas, K. J., Yu, X., Baker, C., Wai, E., Loosemore, M., & Ghajari, M. (2023). An Instrumented Mouthguard for Real-Time Measurement of Head Kinematics under a Large Range of Sport Specific Accelerations. Sensors, 23(16), 7068.
5. Doppenberg, A. M., & Tuttle, A. R. (2019). Imaging of traumatic brain injury. Disease-a-Month, 65(10), 100856.
