"""Streamlit application for Concrete Compressive Strength Prediction & Cost Optimization."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from features import (
    CURING_AGES,
    DEFAULT_PRICES_PER_KG,
    FEATURE_COLS,
    INGREDIENT_COLS,
    PRESET_MIXES,
    ConcreteFeatureEngineer,
    classify_safety,
    compute_mix_cost,
    load_pipeline,
    optimize_mixes,
    predict_with_uncertainty,
    score_mixes_df,
)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "app_config.json"
MODEL_PATH = BASE_DIR / "concrete_strength_pipeline.joblib"


@st.cache_resource
def get_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "app_title": "Concrete Compressive Strength Predictor",
        "model_path": "concrete_strength_pipeline.joblib",
        "feature_names": FEATURE_COLS,
        "target_name": "compressive_strength_mpa",
    }


@st.cache_resource
def get_pipeline(model_path: str):
    return load_pipeline(BASE_DIR / model_path)


def _init_mix_state() -> None:
    default_mix = PRESET_MIXES["Standard 28-Day Mix"]
    for key, val in default_mix.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(preset_name: str) -> None:
    for key, val in PRESET_MIXES[preset_name].items():
        st.session_state[key] = val


def _build_sample_batch_df() -> pd.DataFrame:
    rows = []
    for mix in PRESET_MIXES.values():
        rows.append(dict(mix))
    rows.extend(
        [
            {
                "cement_kg_m3": 260.0,
                "blast_furnace_slag_kg_m3": 140.0,
                "fly_ash_kg_m3": 60.0,
                "water_kg_m3": 162.0,
                "superplasticizer_kg_m3": 7.5,
                "coarse_aggregate_kg_m3": 1000.0,
                "fine_aggregate_kg_m3": 770.0,
                "age_days": 28,
            },
            {
                "cement_kg_m3": 160.0,
                "blast_furnace_slag_kg_m3": 80.0,
                "fly_ash_kg_m3": 40.0,
                "water_kg_m3": 195.0,
                "superplasticizer_kg_m3": 0.0,
                "coarse_aggregate_kg_m3": 1050.0,
                "fine_aggregate_kg_m3": 820.0,
                "age_days": 28,
            },
            {
                "cement_kg_m3": 380.0,
                "blast_furnace_slag_kg_m3": 95.0,
                "fly_ash_kg_m3": 0.0,
                "water_kg_m3": 152.0,
                "superplasticizer_kg_m3": 10.0,
                "coarse_aggregate_kg_m3": 990.0,
                "fine_aggregate_kg_m3": 760.0,
                "age_days": 56,
            },
        ]
    )
    return pd.DataFrame(rows, columns=FEATURE_COLS)


def main() -> None:
    config = get_config()
    st.set_page_config(
        page_title=config.get("app_title", "Concrete Strength Predictor"),
        page_icon="🧱",
        layout="wide",
    )

    pipeline = get_pipeline(config.get("model_path", MODEL_PATH.name))
    _init_mix_state()

    st.title("🧱 Concrete Compressive Strength Predictor & Cost Optimizer")
    st.caption(
        "Trained scikit-learn `ExtraTreesRegressor` pipeline for structural safety screening, "
        "uncertainty quantification, and ready-mix cost optimization."
    )

    with st.expander("ℹ️ New here? How this app works (3 quick steps)", expanded=False):
        st.markdown(
            """
            1. **Test a Recipe (`Single-Mix Simulator`):** Adjust ingredient weights (kg per m³) and curing days—or pick a preset—to see the predicted strength (MPa) and material cost ($/m³).
            2. **Score Many Recipes (`Batch CSV Scoring`):** Upload a CSV of candidate mixes (or click *Score Built-in Sample Batch*) to check which ones are safe and rank them from cheapest to most expensive.
            3. **Auto-Find the Cheapest Mix (`Offline Mix Optimizer`):** Let the ML model test thousands of combinations in ~1 second to find the lowest-cost mix that still meets your safety threshold.
            """
        )

    # Sidebar: Design Thresholds & Material Unit Prices
    with st.sidebar:
        st.header("Design & Safety Criteria")
        target_mpa = st.number_input(
            "Target Strength (MPa)", min_value=10.0, max_value=90.0, value=40.0, step=1.0
        )
        safety_margin_mpa = st.number_input(
            "Safety Buffer (+1 RMSE, MPa)",
            min_value=0.0,
            max_value=20.0,
            value=5.2,
            step=0.2,
            help="Accounts for model residual uncertainty (+1 RMSE) to prevent under-design.",
        )
        safe_threshold = target_mpa + safety_margin_mpa
        st.info(f"**Safe Pass Threshold:** {safe_threshold:.1f} MPa")

        st.divider()
        with st.expander("Material Unit Prices ($/kg)", expanded=False):
            prices_per_kg: dict[str, float] = {}
            labels = {
                "cement_kg_m3": "Cement ($/kg)",
                "blast_furnace_slag_kg_m3": "Blast Furnace Slag ($/kg)",
                "fly_ash_kg_m3": "Fly Ash ($/kg)",
                "water_kg_m3": "Water ($/kg)",
                "superplasticizer_kg_m3": "Superplasticizer ($/kg)",
                "coarse_aggregate_kg_m3": "Coarse Aggregate ($/kg)",
                "fine_aggregate_kg_m3": "Fine Aggregate ($/kg)",
            }
            for col in INGREDIENT_COLS:
                prices_per_kg[col] = st.number_input(
                    labels[col],
                    min_value=0.0,
                    max_value=20.0,
                    value=float(DEFAULT_PRICES_PER_KG[col]),
                    step=0.005,
                    format="%.3f",
                )

    tab_sim, tab_batch, tab_opt, tab_diag = st.tabs(
        [
            "🧪 Single-Mix Simulator",
            "📄 Batch CSV Scoring",
            "💰 Offline Mix Optimizer",
            "📊 Model & Risk Diagnostics",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Single-Mix Simulator
    # ------------------------------------------------------------------
    with tab_sim:
        preset_col, btn_col = st.columns([3, 1])
        with preset_col:
            selected_preset = st.selectbox(
                "Load Preset Mix", list(PRESET_MIXES.keys()), index=0
            )
        with btn_col:
            st.write("")
            st.write("")
            if st.button("Apply Preset", use_container_width=True):
                _apply_preset(selected_preset)
                st.rerun()

        col1, col2 = st.columns(2)
        with col1:
            cement = st.number_input(
                "Cement (kg/m³)",
                100.0,
                600.0,
                step=5.0,
                key="cement_kg_m3",
                help="Primary binding agent (Portland cement). Adds strength quickly, but is the most expensive binder.",
            )
            slag = st.number_input(
                "Blast Furnace Slag (kg/m³)",
                0.0,
                400.0,
                step=5.0,
                key="blast_furnace_slag_kg_m3",
                help="Cheaper industrial byproduct that can partially replace cement and build strong long-term strength.",
            )
            fly_ash = st.number_input(
                "Fly Ash (kg/m³)",
                0.0,
                300.0,
                step=5.0,
                key="fly_ash_kg_m3",
                help="Low-cost supplementary binder that improves workability and long-term durability.",
            )
            water = st.number_input(
                "Water (kg/m³)",
                100.0,
                260.0,
                step=2.0,
                key="water_kg_m3",
                help="Too much water weakens concrete; lower water-to-binder ratios generally give higher strength.",
            )

        with col2:
            superplasticizer = st.number_input(
                "Superplasticizer (kg/m³)",
                0.0,
                35.0,
                step=0.5,
                key="superplasticizer_kg_m3",
                help="Chemical admixture that keeps concrete easy to pour even with less water.",
            )
            coarse_agg = st.number_input(
                "Coarse Aggregate (kg/m³)",
                700.0,
                1200.0,
                step=10.0,
                key="coarse_aggregate_kg_m3",
                help="Crushed stone or gravel that provides bulk and structural volume.",
            )
            fine_agg = st.number_input(
                "Fine Aggregate (kg/m³)",
                500.0,
                1000.0,
                step=10.0,
                key="fine_aggregate_kg_m3",
                help="Sand that fills gaps between coarse aggregate and paste.",
            )
            age = st.selectbox(
                "Curing Age (Days)",
                CURING_AGES,
                key="age_days",
                help="How many days the concrete cures before strength is measured (28 days is the standard benchmark).",
            )

        input_df = pd.DataFrame(
            [
                {
                    "cement_kg_m3": cement,
                    "blast_furnace_slag_kg_m3": slag,
                    "fly_ash_kg_m3": fly_ash,
                    "water_kg_m3": water,
                    "superplasticizer_kg_m3": superplasticizer,
                    "coarse_aggregate_kg_m3": coarse_agg,
                    "fine_aggregate_kg_m3": fine_agg,
                    "age_days": age,
                }
            ]
        )

        preds, stds, p10s, p90s = predict_with_uncertainty(pipeline, input_df)
        pred_mpa = float(preds[0])
        pred_std = float(stds[0])
        pred_p10 = float(p10s[0])
        pred_p90 = float(p90s[0])
        mix_cost = float(compute_mix_cost(input_df, prices_per_kg).iloc[0])
        eng_df = ConcreteFeatureEngineer().transform(input_df)
        total_binder = float(eng_df["total_binder_kg_m3"].iloc[0])
        wb_ratio = float(eng_df["water_binder_ratio"].iloc[0])
        total_mass = float(input_df[INGREDIENT_COLS].sum(axis=1).iloc[0])
        status = classify_safety(pred_mpa, target_mpa, safety_margin_mpa)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Predicted Strength",
            f"{pred_mpa:.2f} MPa",
            delta=f"±{pred_std:.2f} MPa tree std",
            delta_color="off",
        )
        m2.metric("Estimated Cost", f"${mix_cost:.2f} / m³")
        m3.metric("Water / Binder Ratio", f"{wb_ratio:.3f}")
        m4.metric("Mix Density", f"{total_mass:.0f} kg/m³")

        st.caption(
            f"Tree ensemble 10th–90th percentile range: **{pred_p10:.1f} – {pred_p90:.1f} MPa** "
            f"| Total binder: **{total_binder:.0f} kg/m³**"
        )

        margin_vs_target = pred_mpa - target_mpa
        if status == "PASS":
            st.success(
                f"**PASS** — Predicted strength (**{pred_mpa:.2f} MPa** at {age} days) is "
                f"**+{margin_vs_target:.2f} MPa** above your {target_mpa:.1f} MPa target and clears "
                f"the **{safe_threshold:.1f} MPa** safety threshold (estimated cost: **${mix_cost:.2f}/m³**)."
            )
        elif status == "BORDERLINE":
            st.warning(
                f"**BORDERLINE** — Predicted strength (**{pred_mpa:.2f} MPa** at {age} days) is "
                f"above {target_mpa:.1f} MPa, but falls short of the **{safe_threshold:.1f} MPa** "
                f"(+{safety_margin_mpa:.1f} MPa) safety buffer. Consider reducing water or adding binder."
            )
        else:
            st.error(
                f"**FAIL** — Predicted strength (**{pred_mpa:.2f} MPa** at {age} days) is "
                f"**{abs(margin_vs_target):.2f} MPa below** your {target_mpa:.1f} MPa target."
            )

        left_detail, right_detail = st.columns(2)
        with left_detail:
            st.subheader("Engineered Ratios & Cost Breakdown")
            scm_pct = ((slag + fly_ash) / total_binder * 100.0) if total_binder > 0 else 0.0
            ratio_df = pd.DataFrame(
                {
                    "Metric": [
                        "Water / Cement Ratio",
                        "Water / Binder Ratio",
                        "Superplasticizer / Binder",
                        "SCM Replacement (%)",
                    ],
                    "Value": [
                        f"{float(eng_df['water_cement_ratio'].iloc[0]):.3f}",
                        f"{wb_ratio:.3f}",
                        f"{float(eng_df['superplasticizer_binder_ratio'].iloc[0]):.4f}",
                        f"{scm_pct:.1f}%",
                    ],
                }
            )
            st.dataframe(ratio_df, use_container_width=True, hide_index=True)

            cost_rows = [
                {
                    "Ingredient": col.replace("_kg_m3", "").replace("_", " ").title(),
                    "Weight (kg/m³)": float(input_df[col].iloc[0]),
                    "Cost ($/m³)": round(
                        float(input_df[col].iloc[0]) * prices_per_kg[col], 2
                    ),
                }
                for col in INGREDIENT_COLS
            ]
            st.dataframe(
                pd.DataFrame(cost_rows), use_container_width=True, hide_index=True
            )

        with right_detail:
            st.subheader("Strength Gain Over Curing Age")
            curve_df = pd.concat([input_df] * len(CURING_AGES), ignore_index=True)
            curve_df["age_days"] = CURING_AGES
            curve_df["predicted_mpa"] = pipeline.predict(curve_df)

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(
                curve_df["age_days"],
                curve_df["predicted_mpa"],
                marker="o",
                linewidth=2,
                color="#1f77b4",
                label="Predicted Strength",
            )
            ax.axhline(
                target_mpa,
                color="#ff7f0e",
                linestyle="--",
                label=f"Target ({target_mpa:.1f} MPa)",
            )
            ax.axhline(
                safe_threshold,
                color="#2ca02c",
                linestyle="-.",
                label=f"Safe Threshold ({safe_threshold:.1f} MPa)",
            )
            ax.set_xscale("log")
            ax.set_xticks(CURING_AGES)
            ax.set_xticklabels([str(d) for d in CURING_AGES])
            ax.set_xlabel("Curing Age (Days, log scale)")
            ax.set_ylabel("Predicted Strength (MPa)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

    # ------------------------------------------------------------------
    # TAB 2: Batch CSV Scoring
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Score & Rank Candidate Concrete Mixes")
        st.write(
            "Upload a CSV spreadsheet of concrete recipes to predict strength, check safety "
            "status, and rank safe mixes from lowest to highest cost—or try the built-in sample."
        )
        sample_df = _build_sample_batch_df()

        dl_col, demo_col = st.columns(2)
        with dl_col:
            st.download_button(
                "Download Sample CSV Template",
                data=sample_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_concrete_mixes.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with demo_col:
            use_sample = st.button(
                "Score Built-in Sample Batch", use_container_width=True
            )

        uploaded = st.file_uploader(
            "Upload a CSV containing the 8 required mix columns", type=["csv"]
        )

        batch_df: pd.DataFrame | None = None
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
        elif use_sample:
            batch_df = sample_df

        if batch_df is not None:
            try:
                scored_df = score_mixes_df(
                    batch_df,
                    pipeline=pipeline,
                    prices_per_kg=prices_per_kg,
                    target_mpa=target_mpa,
                    safety_margin_mpa=safety_margin_mpa,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                safe_df = scored_df[scored_df["safety_status"] == "PASS"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Mixes", len(scored_df))
                c2.metric("Safe (PASS) Mixes", len(safe_df))
                c3.metric(
                    "Lowest Safe Cost",
                    f"${safe_df['cost_per_m3'].min():.2f}"
                    if not safe_df.empty
                    else "N/A",
                )
                c4.metric(
                    "Max Safe Strength",
                    f"{safe_df['predicted_strength_mpa'].max():.2f} MPa"
                    if not safe_df.empty
                    else "N/A",
                )

                only_pass = st.checkbox("Show PASS mixes only", value=False)
                display_df = safe_df if only_pass else scored_df
                display_df = display_df.sort_values(
                    by=["cost_per_m3", "predicted_strength_mpa"],
                    ascending=[True, False],
                ).reset_index(drop=True)

                st.dataframe(display_df, use_container_width=True)
                st.download_button(
                    "Download Scored Results CSV",
                    data=display_df.to_csv(index=False).encode("utf-8"),
                    file_name="scored_concrete_mixes.csv",
                    mime="text/csv",
                )

    # ------------------------------------------------------------------
    # TAB 3: Offline Mix Optimizer
    # ------------------------------------------------------------------
    with tab_opt:
        st.subheader("Find Lowest-Cost Safe Mixes (Offline Search)")
        st.write(
            "Don't want to tweak sliders by hand? Pick a curing age and click **Run Cost Optimization**. "
            "The trained ML model evaluates thousands of physically valid mixes (`2,200–2,500 kg/m³` density) "
            "in ~1 second (fully offline) and lists the cheapest ones that clear your safety threshold."
        )

        o1, o2, o3 = st.columns(3)
        with o1:
            opt_age = st.selectbox("Target Curing Age (Days)", CURING_AGES, index=4)
        with o2:
            n_candidates = st.slider(
                "Candidate Mixes to Evaluate", 1000, 10000, 3000, step=500
            )
        with o3:
            top_k = st.slider("Top Mixes to Display", 5, 25, 10, step=5)

        if st.button("Run Cost Optimization", type="primary"):
            with st.spinner("Evaluating candidate formulations..."):
                opt_df = optimize_mixes(
                    pipeline=pipeline,
                    age_days=int(opt_age),
                    target_mpa=target_mpa,
                    safety_margin_mpa=safety_margin_mpa,
                    prices_per_kg=prices_per_kg,
                    n_candidates=n_candidates,
                    top_k=top_k,
                )

            if opt_df.empty:
                st.warning(
                    "No sampled mixes cleared the safety threshold for this curing age "
                    "and target. Try increasing curing age, lowering target strength, or "
                    "increasing candidate samples."
                )
            else:
                best = opt_df.iloc[0]
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Best Safe Cost", f"${best['cost_per_m3']:.2f} / m³")
                b2.metric("Predicted Strength", f"{best['predicted_strength_mpa']:.2f} MPa")
                b3.metric("Cement / Slag / Fly Ash", f"{best['cement_kg_m3']:.0f} / {best['blast_furnace_slag_kg_m3']:.0f} / {best['fly_ash_kg_m3']:.0f}")
                b4.metric("Water / Binder", f"{best['water_binder_ratio']:.3f}")

                st.dataframe(opt_df, use_container_width=True)

                fig_opt, ax_opt = plt.subplots(figsize=(7, 3.8))
                ax_opt.scatter(
                    opt_df["cost_per_m3"],
                    opt_df["predicted_strength_mpa"],
                    color="#2b7bba",
                    s=70,
                    alpha=0.85,
                    label="Safe Candidate Mixes (PASS)",
                )
                ax_opt.scatter(
                    [best["cost_per_m3"]],
                    [best["predicted_strength_mpa"]],
                    color="#2ca02c",
                    s=140,
                    marker="*",
                    label=f"Lowest-Cost Safe Mix (${best['cost_per_m3']:.2f}/m³)",
                )
                ax_opt.axhline(
                    safe_threshold,
                    color="#ff7f0e",
                    linestyle="--",
                    label=f"Safe Threshold ({safe_threshold:.1f} MPa)",
                )
                ax_opt.set_xlabel("Estimated Cost ($/m³)")
                ax_opt.set_ylabel("Predicted Strength (MPa)")
                ax_opt.set_title("Cost vs. Strength Trade-off (Top Safe Mixes)")
                ax_opt.grid(True, alpha=0.3)
                ax_opt.legend(fontsize=8)
                st.pyplot(fig_opt)
                plt.close(fig_opt)

    # ------------------------------------------------------------------
    # TAB 4: Model & Risk Diagnostics
    # ------------------------------------------------------------------
    with tab_diag:
        st.subheader("Pipeline Architecture & Feature Importance")
        steps_desc = [
            {"Step": name, "Component": type(step).__name__}
            for name, step in getattr(pipeline, "steps", [])
        ]
        if steps_desc:
            st.dataframe(
                pd.DataFrame(steps_desc), use_container_width=True, hide_index=True
            )

        estimator = getattr(pipeline, "steps", [("", pipeline)])[-1][1]
        if hasattr(estimator, "feature_importances_"):
            feature_names = list(FEATURE_COLS) + [
                "total_binder_kg_m3",
                "water_cement_ratio",
                "water_binder_ratio",
                "superplasticizer_binder_ratio",
            ]
            importances = estimator.feature_importances_
            if len(importances) == len(feature_names):
                imp_df = pd.DataFrame(
                    {"Feature": feature_names, "Importance": importances}
                ).sort_values("Importance", ascending=True)

                fig, ax = plt.subplots(figsize=(7, 4.5))
                ax.barh(imp_df["Feature"], imp_df["Importance"], color="#2b7bba")
                ax.set_xlabel("Relative Importance")
                ax.set_title("Tree Ensemble Feature Importances")
                ax.grid(True, axis="x", alpha=0.3)
                st.pyplot(fig)
                plt.close(fig)

        st.info(
            "**Why the +5.2 MPa Safety Buffer?** Cross-validation (`StratifiedGroupKFold` "
            "grouped by mix recipe) showed RMSE around 5.2–5.9 MPa, with higher variance "
            "at extreme curing ages and high supplementary binder blends. Enforcing "
            "`Target + 1 RMSE` prevents under-designing structural concrete."
        )


if __name__ == "__main__":
    main()
