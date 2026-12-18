# Concrete Compressive Strength Predictor & Cost Optimizer

**Author:** Dhatri  
**Live App:** https://concrete-strength-predictor-qbpzsylt7zhmgvcazqzysh.streamlit.app/

An end-to-end, 100% offline machine learning pipeline and interactive **Streamlit** web application for predicting concrete compressive strength (MPa), quantifying per-mix prediction uncertainty, and identifying lowest-cost structurally safe mix designs.

---

## Overview

Concrete mix design requires balancing structural strength requirements against raw material costs and curing timelines. Traditional physical cylinder compression testing takes 7 to 28+ days to yield results, slowing down recipe iteration and increasing trial-batch waste.

This project combines civil-engineering domain ratios with an ensemble regression pipeline (`ExtraTreesRegressor`) to:
1. **Predict compressive strength** instantly from 8 raw mix inputs (kg/m³ and curing age in days).
2. **Quantify prediction risk** using both a global `+1 RMSE` (`+5.2 MPa`) safety buffer and per-mix tree-ensemble spread (standard deviation and 10th–90th percentile across trees).
3. **Score & optimize costs** by ranking safe formulations by material cost per cubic meter (`$/m³`) under a realistic `1 m³` concrete density constraint (`2,200–2,500 kg/m³`).

---

## Key ML & Engineering Highlights

* **Leakage-Free Group Cross-Validation:** Uses `StratifiedGroupKFold` grouped by mix recipe (all ingredients except `age_days`) so repeated curing-age measurements of the same concrete mix never leak across train and validation folds.
* **Domain Feature Engineering Inside the Pipeline:** `ConcreteFeatureEngineer` (`features.py`) computes `total_binder_kg_m3`, `water_cement_ratio`, `water_binder_ratio`, and `superplasticizer_binder_ratio` directly inside the `scikit-learn` `Pipeline` so training and inference stay identical.
* **Model Performance (5-Fold Group CV):**
  * **Estimator:** `ExtraTreesRegressor`
  * **R² Score:** `~0.87` (`0.844–0.885` across folds)
  * **RMSE:** `~5.2–5.9 MPa`
* **Risk-Mitigated Safety Thresholding:** To protect against under-design on a `40.0 MPa` target, the default safe pass threshold enforces a `+5.2 MPa` (`+1 RMSE`) buffer (`>= 45.2 MPa`).

---

## Web Application Features (`app.py`)

* **Single-Mix Simulator:** Interactive ingredient controls, quick preset mixes, live predicted MPa with tree-ensemble uncertainty (`± std` and 10th–90th percentile), `$/m³` cost breakdown, engineered ratios, and a 1–365 day curing strength curve.
* **Batch CSV Scoring:** Downloadable sample CSV template, one-click sample batch scoring, CSV upload with schema validation, `PASS`-only filtering, cost sorting, and scored CSV export.
* **Offline Mix Optimizer:** Evaluates thousands of candidate mixes locally in ~1 second (enforcing `2,200–2,500 kg/m³` density) and ranks the lowest-cost safe formulations.
* **Model & Risk Diagnostics:** Inspects pipeline steps, `ExtraTreesRegressor` feature importances, and the safety buffer rationale.

---

## Project Structure

```text
├── app.py                               # Streamlit interactive web application
├── features.py                          # ConcreteFeatureEngineer, cost, uncertainty & optimizer helpers
├── app_config.json                      # App metadata and feature schema
├── concrete_strength_pipeline.joblib    # Serialized scikit-learn Pipeline
├── Concrete strength_regression.ipynb   # EDA, group CV, model comparison & error analysis
├── tests/
│   └── test_app_logic.py                # Automated pytest suite
├── PROJECT_GUIDE.md                     # Detailed technical & interview study guide
├── requirements.txt                     # Pinned Python dependencies
└── README.md                            # Project documentation
```

---

## Getting Started (Offline Setup)

### 1. Create a Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Launch the Streamlit App
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Tech Stack

* **Language:** Python 3.12
* **Machine Learning:** `scikit-learn==1.9.0` (`Pipeline`, `BaseEstimator`, `TransformerMixin`, `ExtraTreesRegressor`, `StratifiedGroupKFold`)
* **Data & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
* **App & Serialization:** `streamlit`, `joblib`, `pytest`
