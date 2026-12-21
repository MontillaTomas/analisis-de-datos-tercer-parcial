"""Pruebas del pipeline de diagnóstico y fine-tuning por clúster (07)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.refinement import (
    _build_fold_feature_matrices,
    diagnose_cluster_residuals,
    diagnose_clusters_baseline,
    load_refinement_inputs,
    run_regression_ablations_c0,
    save_refinement_artifacts,
)
from src.tracking import log_refinement_runs_to_mlflow


def test_fold_builder_anti_leakage_and_c0_ablation() -> None:
    inp = load_refinement_inputs()
    tr, te = inp["train"], inp["test"]
    cols = inp["features_supervised"]
    c0_tr = tr[tr["cluster_market_id"] == 0].reset_index(drop=True)
    c0_te = te[te["cluster_market_id"] == 0].reset_index(drop=True)

    # Categoría nueva en validación NO debe romper ni filtrar info
    c0_va_fake = c0_te.copy()
    c0_va_fake.loc[0, "district"] = "DISTRITO_INEXISTENTE"
    Xtr, Xva, fnames = _build_fold_feature_matrices(
        c0_tr,
        c0_va_fake,
        cols,
        use_poly=True,
        use_year_ohe=True,
        use_district_ohe=True,
        use_subcluster_k=3,
        min_freq_dist=10,
    )
    assert Xtr.shape[1] == Xva.shape[1] == len(fnames)
    assert "okrug_NAO" not in fnames  # columna 0-var eliminada
    assert np.isfinite(Xva).all()

    diag_df = diagnose_clusters_baseline(
        tr, te, inp["reg_preds_test"], inp["clf_preds_test"], cols, inp["p90_cutoff_train"], cv_splits=3
    )
    assert len(diag_df) == 5
    # C0 debe ser el clúster con mayor MAE_RUB_test en 05
    assert int(diag_df.loc[diag_df["MAE_RUB_test_05"].idxmax(), "cluster_id"]) == 0

    c0_res = diagnose_cluster_residuals(tr, 0, cols, cv_splits=3)
    assert len(c0_res["zero_var_cols"]) >= 3
    assert "year_posted_z²" in set(c0_res["nl_corr_df"]["termino"])

    abl = run_regression_ablations_c0(tr, cols, cluster_id=0, cv_splits=3)
    rmse_base = float(abl.loc[abl["configuracion"].str.startswith("0."), "RMSE_log"].iloc[0])
    rmse_comb = float(abl.loc[abl["configuracion"].str.startswith("6."), "RMSE_log"].iloc[0])
    assert rmse_comb < 0.75 * rmse_base  # >25% mejora en RMSE_log en C0


def test_refinement_exports_and_mlflow_idempotency(tmp_path) -> None:
    inp = load_refinement_inputs()
    te = inp["test"]
    fake_reg = {
        "cluster_winners_df": pd.DataFrame(
            [
                {
                    "cluster_id": 0,
                    "segmento": "Centro Histórico Premium",
                    "n_train": 2079,
                    "n_test": 537,
                    "mejor_features": "+Poly+Year+Dist(min=10)",
                    "mejor_modelo": "RidgeCV",
                    "hiperparam": "alpha=10",
                    "p_cols": 85,
                    "RMSE_log_CV_07": 0.096,
                    "MAE_RUB_test_05": 10881.1,
                    "MAE_RUB_test_07": 6900.0,
                    "Delta_MAE_RUB": -3981.1,
                    "Mejora_MAE_pct": 36.6,
                    "RMSE_log_test_05": 0.145,
                    "RMSE_log_test_07": 0.096,
                    "R2_RUB_test_05": 0.863,
                    "R2_RUB_test_07": 0.941,
                }
            ]
        ),
        "global_comparison_test_df": pd.DataFrame(
            [
                {"pipeline": "05: Segmentado RidgeCV (45 base)", "RMSE_log": 0.119, "R2_log": 0.952, "MAE_RUB": 5243.5, "RMSE_RUB": 8109.8, "R2_RUB": 0.928, "Skew": 0.09, "Kurtosis": 3.04},
                {"pipeline": "07: Especialistas Fine-Tuned por clúster", "RMSE_log": 0.089, "R2_log": 0.973, "MAE_RUB": 3800.0, "RMSE_RUB": 5650.0, "R2_RUB": 0.964, "Skew": 0.05, "Kurtosis": 3.01},
            ]
        ),
        "c0_models_test_df": pd.DataFrame([{"modelo": "RidgeCV", "RMSE_log": 0.096, "MAE_RUB": 6900.0}]),
        "cluster_drivers": {0: {"segmento": "Centro Histórico Premium", "distritos_mas_caros": ["Khamovniki"], "distritos_mas_baratos": ["Krasnoselsky"]}},
        "global_test_pred_rub": inp["reg_preds_test"]["pred_rub_segmentado_log"].to_numpy() * 0.99,
    }
    fake_clf = {
        "cluster_clf_summary_df": pd.DataFrame([{"cluster_id": 0, "F1_test_06": 0.894, "F1_test_07": 0.910, "AUC_test_06": 0.973, "AUC_test_07": 0.985}]),
        "global_clf_test_df": pd.DataFrame(
            [
                {"estrategia": "06: XGBoost Global (umbral=0,30)", "Accuracy": 0.9695, "Precision": 0.809, "Recall": 0.916, "Specificity": 0.976, "F1": 0.859, "AUC": 0.992, "FP": 88, "FN": 34},
                {"estrategia": "07: Router especialistas C0/C1/C2", "Accuracy": 0.975, "Precision": 0.85, "Recall": 0.92, "Specificity": 0.98, "F1": 0.884, "AUC": 0.995, "FP": 66, "FN": 32},
                {"estrategia": "07: Regresor afinado + corte p90", "Accuracy": 0.978, "Precision": 0.89, "Recall": 0.90, "Specificity": 0.99, "F1": 0.895, "AUC": 0.996, "FP": 45, "FN": 41},
            ]
        ),
        "router_test_proba": inp["clf_preds_test"]["proba_premium_best"].to_numpy(),
        "router_test_pred": inp["clf_preds_test"]["pred_premium_best_opt"].to_numpy(),
    }

    proc_dir = tmp_path / "processed"
    paths = save_refinement_artifacts(te, inp["reg_preds_test"], fake_reg, fake_clf, inp["p90_cutoff_train"], processed_dir=proc_dir)
    assert paths["predictions_test"].is_file() and paths["manifest"].is_file()
    assert len(pd.read_csv(paths["predictions_test"])) == len(te)
    assert "business_opportunities_test" in json.loads(paths["manifest"].read_text(encoding="utf-8"))

    ml_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    cfg, runs_df = log_refinement_runs_to_mlflow(
        fake_reg, fake_clf, tracking_uri=ml_uri, experiment_name="AlquilerRefinTest", figures_dir=tmp_path / "figs", processed_dir=proc_dir
    )
    assert cfg["experiment_name"] == "AlquilerRefinTest"
    assert len(runs_df) == 4
    assert set(runs_df["accion"]) == {"registrado"}

    _, runs_df2 = log_refinement_runs_to_mlflow(
        fake_reg, fake_clf, tracking_uri=ml_uri, experiment_name="AlquilerRefinTest", figures_dir=tmp_path / "figs", processed_dir=proc_dir
    )
    assert set(runs_df2["accion"]) == {"reutilizado"}
