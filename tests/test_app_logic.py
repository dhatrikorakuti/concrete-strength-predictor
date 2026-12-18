"""Unit tests for ConcreteFeatureEngineer, pipeline loading, cost, and scoring."""

from pathlib import Path

import pandas as pd
import pytest

from features import (
    FEATURE_COLS,
    ConcreteFeatureEngineer,
    classify_safety,
    compute_mix_cost,
    load_pipeline,
    optimize_mixes,
    predict_with_uncertainty,
    score_mixes_df,
)

REPO_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_DIR / "concrete_strength_pipeline.joblib"


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "cement_kg_m3": 320.0,
                "blast_furnace_slag_kg_m3": 100.0,
                "fly_ash_kg_m3": 0.0,
                "water_kg_m3": 165.0,
                "superplasticizer_kg_m3": 6.0,
                "coarse_aggregate_kg_m3": 1020.0,
                "fine_aggregate_kg_m3": 780.0,
                "age_days": 28,
            },
            {
                "cement_kg_m3": 0.0,
                "blast_furnace_slag_kg_m3": 0.0,
                "fly_ash_kg_m3": 0.0,
                "water_kg_m3": 180.0,
                "superplasticizer_kg_m3": 2.0,
                "coarse_aggregate_kg_m3": 1000.0,
                "fine_aggregate_kg_m3": 800.0,
                "age_days": 7,
            },
        ]
    )


def test_feature_engineer_computes_ratios_and_handles_zero_binder():
    df = _sample_df()
    out = ConcreteFeatureEngineer().transform(df)

    assert out.loc[0, "total_binder_kg_m3"] == pytest.approx(420.0)
    assert out.loc[0, "water_cement_ratio"] == pytest.approx(165.0 / 320.0)
    assert out.loc[0, "water_binder_ratio"] == pytest.approx(165.0 / 420.0)
    assert out.loc[0, "superplasticizer_binder_ratio"] == pytest.approx(6.0 / 420.0)

    assert out.loc[1, "total_binder_kg_m3"] == pytest.approx(0.0)
    assert out.loc[1, "water_cement_ratio"] == pytest.approx(0.0)
    assert out.loc[1, "water_binder_ratio"] == pytest.approx(0.0)
    assert out.loc[1, "superplasticizer_binder_ratio"] == pytest.approx(0.0)


def test_classify_safety_thresholds():
    assert classify_safety(45.2, target_mpa=40.0, safety_margin_mpa=5.2) == "PASS"
    assert classify_safety(42.0, target_mpa=40.0, safety_margin_mpa=5.2) == "BORDERLINE"
    assert classify_safety(39.9, target_mpa=40.0, safety_margin_mpa=5.2) == "FAIL"


def test_pipeline_loads_and_scores_batch():
    pipeline = load_pipeline(MODEL_PATH)
    df = _sample_df().iloc[[0]].copy()
    scored = score_mixes_df(df, pipeline=pipeline)

    assert "predicted_strength_mpa" in scored.columns
    assert "cost_per_m3" in scored.columns
    assert "safety_status" in scored.columns
    assert 10.0 < float(scored.loc[0, "predicted_strength_mpa"]) < 100.0
    assert float(scored.loc[0, "cost_per_m3"]) == pytest.approx(
        float(compute_mix_cost(df).iloc[0]), abs=0.01
    )


def test_score_mixes_df_rejects_missing_columns():
    pipeline = load_pipeline(MODEL_PATH)
    bad_df = pd.DataFrame([{"cement_kg_m3": 300.0}])
    with pytest.raises(ValueError, match="Missing required columns"):
        score_mixes_df(bad_df, pipeline=pipeline)


def test_predict_with_uncertainty_returns_tree_spread():
    pipeline = load_pipeline(MODEL_PATH)
    df = _sample_df().iloc[[0]].copy()
    preds, std, p10, p90 = predict_with_uncertainty(pipeline, df)

    assert len(preds) == 1
    assert float(std[0]) >= 0.0
    assert float(p10[0]) <= float(p90[0])


def test_optimize_mixes_returns_safe_sorted_candidates():
    pipeline = load_pipeline(MODEL_PATH)
    opt_df = optimize_mixes(
        pipeline=pipeline,
        age_days=28,
        target_mpa=35.0,
        safety_margin_mpa=5.2,
        n_candidates=600,
        top_k=5,
    )
    assert not opt_df.empty
    assert (opt_df["safety_status"] == "PASS").all()
    assert opt_df["cost_per_m3"].is_monotonic_increasing
    assert (opt_df["total_mass_kg_m3"] >= 2200.0).all()
    assert (opt_df["total_mass_kg_m3"] <= 2500.0).all()
    assert list(FEATURE_COLS) == [c for c in FEATURE_COLS if c in opt_df.columns]
