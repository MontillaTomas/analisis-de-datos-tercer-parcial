"""Pruebas del pipeline de clasificación (binario desbalanceado + multiclase + MLflow)."""

from __future__ import annotations

import json

import pandas as pd

from src.classification import (
    compute_binary_metrics,
    evaluate_binary_classifiers_cv,
    evaluate_binary_on_test,
    evaluate_multiclass_rent_segment,
    load_classification_inputs,
    save_classification_artifacts,
    study_xgboost_learning_rate_and_early_stopping,
    tune_knn_and_tree,
)
from src.tracking import log_classification_runs_to_mlflow


def test_classification_inputs_and_metrics_anti_leakage() -> None:
    inp = load_classification_inputs()
    tr, te = inp["train"], inp["test"]
    cols = inp["features_supervised"]
    assert len(tr) == 16000 and len(te) == 4000
    assert set(tr["id"]).isdisjoint(te["id"])
    assert "monthly_rent_rub" not in cols and "log_rent" not in cols and "rent_segment" not in cols
    assert abs(float(tr["monthly_rent_rub"].quantile(0.90)) - inp["p90_cutoff_train"]) < 1e-6
    assert 0.08 < float(inp["y_bin_train"].mean()) < 0.12

    m = compute_binary_metrics(
        y_true=pd.Series([0, 0, 0, 1]).to_numpy(),
        y_pred=pd.Series([0, 0, 0, 0]).to_numpy(),
    )
    assert m["Accuracy"] == 0.75
    assert m["Recall"] == 0.0
    assert m["Specificity"] == 1.0
    assert m["F1"] == 0.0


def test_end_to_end_classification_exports_and_mlflow(tmp_path) -> None:
    inp = load_classification_inputs()
    # Submuestra estratificada determinista para test rápido y estable
    tr_sub = (
        inp["train"]
        .assign(_yb=inp["y_bin_train"], _ys=inp["y_seg_train"])
        .groupby("_yb", group_keys=False)
        .apply(lambda g: g.sample(n=int(round(len(g) * 0.25)), random_state=42), include_groups=False)
        .reset_index(drop=True)
    )
    y_bin_tr = (tr_sub["monthly_rent_rub"] >= inp["p90_cutoff_train"]).astype(int).to_numpy()
    seg_map = {"Bajo": 0, "Medio": 1, "Alto": 2}
    y_seg_tr = tr_sub["rent_segment"].map(seg_map).astype(int).to_numpy()
    cols = inp["features_supervised"]

    tuning = tune_knn_and_tree(tr_sub, cols, y_bin_tr, k_grid=[5, 15], depth_grid=[3, 6], cv_splits=3)
    assert tuning["best_k"] in (5, 15)
    assert tuning["best_depth"] in (3, 6)

    xgb_es = study_xgboost_learning_rate_and_early_stopping(
        tr_sub, cols, y_bin_tr, learning_rates=(0.3, 0.1), max_estimators=120, patience=15
    )
    assert len(xgb_es["summary_df"]) == 2
    assert xgb_es["best_n_trees"] >= 1

    bin_cv = evaluate_binary_classifiers_cv(
        tr_sub,
        cols,
        y_bin_tr,
        best_k=tuning["best_k"],
        best_depth=tuning["best_depth"],
        xgb_lr=xgb_es["best_learning_rate"],
        xgb_n_trees=xgb_es["best_n_trees"],
        cv_splits=3,
    )
    cv_df = bin_cv["cv_summary_df"]
    rec_std = float(cv_df.loc[cv_df["modelo"] == "XGBoost (estándar)", "Recall"].iloc[0])
    rec_bal = float(cv_df.loc[cv_df["modelo"] == "XGBoost (balanceado)", "Recall"].iloc[0])
    rec_dum = float(cv_df.loc[cv_df["modelo"] == "Dummy (Siempre No)", "Recall"].iloc[0])
    assert rec_dum == 0.0
    assert rec_bal >= rec_std

    bin_te = evaluate_binary_on_test(
        inp["test"], cols, inp["y_bin_test"], bin_cv, inp["reg_preds_test"], inp["p90_cutoff_train"]
    )
    assert "Regresor 05 + corte p90" in set(bin_te["benchmark_test_df"]["modelo"])
    assert "Specificity" in bin_te["benchmark_test_df"].columns

    mc = evaluate_multiclass_rent_segment(
        tr_sub,
        inp["test"],
        cols,
        y_seg_tr,
        inp["y_seg_test"],
        inp["reg_preds_test"],
        inp["tertile_cutoffs_train"],
        cv_splits=3,
    )
    assert "Regresor 05 + cortes" in set(mc["benchmark_test_df"]["modelo"])
    assert mc["confusion_matrices"][mc["best_direct_model"]].shape == (3, 3)

    proc_dir = tmp_path / "processed"
    paths = save_classification_artifacts(
        inp["test"],
        inp["y_bin_test"],
        inp["y_seg_test"],
        inp["p90_cutoff_train"],
        inp["tertile_cutoffs_train"],
        tuning,
        xgb_es,
        bin_cv,
        bin_te,
        mc,
        processed_dir=proc_dir,
    )
    assert paths["predictions_test"].is_file()
    assert paths["manifest"].is_file()
    assert len(pd.read_csv(paths["predictions_test"])) == len(inp["test"])
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert "binary_best_test" in manifest and "multiclass_test_benchmark" in manifest

    ml_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    cfg, runs_df = log_classification_runs_to_mlflow(
        tuning,
        xgb_es,
        bin_cv,
        bin_te,
        mc,
        inp["p90_cutoff_train"],
        inp["tertile_cutoffs_train"],
        tracking_uri=ml_uri,
        experiment_name="AlquilerClfTest",
        figures_dir=tmp_path / "figs",
        processed_dir=proc_dir,
    )
    assert cfg["experiment_name"] == "AlquilerClfTest"
    expected_n = len(bin_te["benchmark_test_df"]) + len(mc["benchmark_test_df"])
    assert len(runs_df) == expected_n
    assert set(runs_df["accion"]) == {"registrado"}

    _, runs_df2 = log_classification_runs_to_mlflow(
        tuning,
        xgb_es,
        bin_cv,
        bin_te,
        mc,
        inp["p90_cutoff_train"],
        inp["tertile_cutoffs_train"],
        tracking_uri=ml_uri,
        experiment_name="AlquilerClfTest",
        figures_dir=tmp_path / "figs",
        processed_dir=proc_dir,
    )
    assert set(runs_df2["accion"]) == {"reutilizado"}
