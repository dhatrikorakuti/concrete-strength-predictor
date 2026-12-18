"""Feature engineering, model loading, cost calculation, and offline mix optimization."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURE_COLS: list[str] = [
    "cement_kg_m3",
    "blast_furnace_slag_kg_m3",
    "fly_ash_kg_m3",
    "water_kg_m3",
    "superplasticizer_kg_m3",
    "coarse_aggregate_kg_m3",
    "fine_aggregate_kg_m3",
    "age_days",
]

INGREDIENT_COLS: list[str] = FEATURE_COLS[:-1]

CURING_AGES: list[int] = [1, 3, 7, 14, 28, 56, 90, 180, 365]

DEFAULT_PRICES_PER_KG: dict[str, float] = {
    "cement_kg_m3": 0.13,
    "blast_furnace_slag_kg_m3": 0.08,
    "fly_ash_kg_m3": 0.06,
    "water_kg_m3": 0.002,
    "superplasticizer_kg_m3": 2.50,
    "coarse_aggregate_kg_m3": 0.015,
    "fine_aggregate_kg_m3": 0.012,
}

PRESET_MIXES: dict[str, dict[str, float | int]] = {
    "Standard 28-Day Mix": {
        "cement_kg_m3": 320.0,
        "blast_furnace_slag_kg_m3": 100.0,
        "fly_ash_kg_m3": 0.0,
        "water_kg_m3": 165.0,
        "superplasticizer_kg_m3": 6.0,
        "coarse_aggregate_kg_m3": 1020.0,
        "fine_aggregate_kg_m3": 780.0,
        "age_days": 28,
    },
    "50/50 Cement-Slag Low-Cost (180d)": {
        "cement_kg_m3": 190.0,
        "blast_furnace_slag_kg_m3": 190.0,
        "fly_ash_kg_m3": 0.0,
        "water_kg_m3": 160.0,
        "superplasticizer_kg_m3": 0.0,
        "coarse_aggregate_kg_m3": 1040.0,
        "fine_aggregate_kg_m3": 800.0,
        "age_days": 180,
    },
    "High-Early-Strength (7d)": {
        "cement_kg_m3": 450.0,
        "blast_furnace_slag_kg_m3": 0.0,
        "fly_ash_kg_m3": 0.0,
        "water_kg_m3": 155.0,
        "superplasticizer_kg_m3": 12.0,
        "coarse_aggregate_kg_m3": 980.0,
        "fine_aggregate_kg_m3": 760.0,
        "age_days": 7,
    },
}


class ConcreteFeatureEngineer(BaseEstimator, TransformerMixin):
    """Computes civil-engineering binder and water ratios for concrete mixes."""

    def fit(self, X: pd.DataFrame, y=None) -> "ConcreteFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        total_binder = (
            X_out["cement_kg_m3"]
            + X_out["blast_furnace_slag_kg_m3"]
            + X_out["fly_ash_kg_m3"]
        )
        X_out["total_binder_kg_m3"] = total_binder
        X_out["water_cement_ratio"] = np.where(
            X_out["cement_kg_m3"] > 0,
            X_out["water_kg_m3"] / X_out["cement_kg_m3"],
            0.0,
        )
        X_out["water_binder_ratio"] = np.where(
            total_binder > 0,
            X_out["water_kg_m3"] / total_binder,
            0.0,
        )
        X_out["superplasticizer_binder_ratio"] = np.where(
            total_binder > 0,
            X_out["superplasticizer_kg_m3"] / total_binder,
            0.0,
        )
        return X_out


def load_pipeline(model_path: str | Path):
    """Load a serialized scikit-learn pipeline that references ConcreteFeatureEngineer."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    # The original .joblib was pickled when ConcreteFeatureEngineer lived in __main__.
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "ConcreteFeatureEngineer"):
        setattr(main_mod, "ConcreteFeatureEngineer", ConcreteFeatureEngineer)

    return joblib.load(path)


def predict_with_uncertainty(
    pipeline, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict strength and per-mix ensemble spread (std, p10, p90) from tree estimators."""
    preds = np.asarray(pipeline.predict(X), dtype=float)
    steps = getattr(pipeline, "steps", [])
    if len(steps) >= 2:
        X_transformed = X
        for _, step in steps[:-1]:
            X_transformed = step.transform(X_transformed)
        estimator = steps[-1][1]
    else:
        X_transformed = X
        estimator = pipeline

    if hasattr(estimator, "estimators_") and estimator.estimators_:
        X_arr = np.asarray(X_transformed)
        tree_preds = np.vstack([tree.predict(X_arr) for tree in estimator.estimators_])
        std = tree_preds.std(axis=0)
        p10 = np.percentile(tree_preds, 10, axis=0)
        p90 = np.percentile(tree_preds, 90, axis=0)
    else:
        std = np.zeros_like(preds)
        p10 = preds.copy()
        p90 = preds.copy()

    return preds, std, p10, p90
def compute_mix_cost(
    df: pd.DataFrame, prices_per_kg: Mapping[str, float] | None = None
) -> pd.Series:
    """Calculate total material cost ($/m3) for each concrete mix row."""
    prices = prices_per_kg or DEFAULT_PRICES_PER_KG
    cost = pd.Series(0.0, index=df.index, dtype=float)
    for col in INGREDIENT_COLS:
        cost = cost + df[col].astype(float) * float(prices.get(col, 0.0))
    return cost


def classify_safety(
    pred_mpa: float | pd.Series,
    target_mpa: float = 40.0,
    safety_margin_mpa: float = 5.2,
) -> str | pd.Series:
    """Classify predicted strength against target and safety-buffered thresholds."""
    safe_threshold = target_mpa + safety_margin_mpa
    if isinstance(pred_mpa, pd.Series):
        return pd.Series(
            np.where(
                pred_mpa >= safe_threshold,
                "PASS",
                np.where(pred_mpa >= target_mpa, "BORDERLINE", "FAIL"),
            ),
            index=pred_mpa.index,
        )
    if pred_mpa >= safe_threshold:
        return "PASS"
    if pred_mpa >= target_mpa:
        return "BORDERLINE"
    return "FAIL"


def score_mixes_df(
    df: pd.DataFrame,
    pipeline,
    prices_per_kg: Mapping[str, float] | None = None,
    target_mpa: float = 40.0,
    safety_margin_mpa: float = 5.2,
) -> pd.DataFrame:
    """Validate, engineer ratios, predict strength, compute cost, and classify safety."""
    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    scored = df.copy()
    for col in FEATURE_COLS:
        scored[col] = pd.to_numeric(scored[col], errors="raise")

    engineered = ConcreteFeatureEngineer().transform(scored[FEATURE_COLS])
    for col in [
        "total_binder_kg_m3",
        "water_cement_ratio",
        "water_binder_ratio",
        "superplasticizer_binder_ratio",
    ]:
        scored[col] = engineered[col].round(4)

    preds, std, _, _ = predict_with_uncertainty(pipeline, scored[FEATURE_COLS])
    scored["total_mass_kg_m3"] = scored[INGREDIENT_COLS].sum(axis=1).round(1)
    scored["predicted_strength_mpa"] = np.round(preds, 2)
    scored["uncertainty_std_mpa"] = np.round(std, 2)
    scored["cost_per_m3"] = compute_mix_cost(scored, prices_per_kg).round(2)
    scored["safety_status"] = classify_safety(
        scored["predicted_strength_mpa"],
        target_mpa=target_mpa,
        safety_margin_mpa=safety_margin_mpa,
    )
    return scored


def optimize_mixes(
    pipeline,
    age_days: int = 28,
    target_mpa: float = 40.0,
    safety_margin_mpa: float = 5.2,
    prices_per_kg: Mapping[str, float] | None = None,
    n_candidates: int = 3000,
    top_k: int = 10,
    seed: int = 42,
    min_density_kg_m3: float = 2200.0,
    max_density_kg_m3: float = 2500.0,
) -> pd.DataFrame:
    """Search physically valid (~1 m3 density) mixes offline to find lowest-cost safe formulations."""
    rng = np.random.default_rng(seed)
    candidates = pd.DataFrame(
        {
            "cement_kg_m3": rng.uniform(120.0, 520.0, n_candidates).round(1),
            "blast_furnace_slag_kg_m3": rng.uniform(0.0, 260.0, n_candidates).round(1),
            "fly_ash_kg_m3": rng.uniform(0.0, 200.0, n_candidates).round(1),
            "water_kg_m3": rng.uniform(135.0, 220.0, n_candidates).round(1),
            "superplasticizer_kg_m3": rng.uniform(0.0, 20.0, n_candidates).round(1),
            "coarse_aggregate_kg_m3": rng.uniform(800.0, 1150.0, n_candidates).round(1),
            "fine_aggregate_kg_m3": rng.uniform(600.0, 920.0, n_candidates).round(1),
            "age_days": np.full(n_candidates, int(age_days)),
        }
    )

    total_mass = candidates[INGREDIENT_COLS].sum(axis=1)
    candidates = candidates[
        (total_mass >= min_density_kg_m3) & (total_mass <= max_density_kg_m3)
    ].reset_index(drop=True)
    if candidates.empty:
        return candidates

    scored = score_mixes_df(
        candidates,
        pipeline=pipeline,
        prices_per_kg=prices_per_kg,
        target_mpa=target_mpa,
        safety_margin_mpa=safety_margin_mpa,
    )
    safe_only = scored[scored["safety_status"] == "PASS"].sort_values(
        by=["cost_per_m3", "predicted_strength_mpa"], ascending=[True, False]
    )
    return safe_only.head(top_k).reset_index(drop=True)
