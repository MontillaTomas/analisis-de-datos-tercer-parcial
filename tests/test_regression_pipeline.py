"""Pruebas automatizadas del pipeline de Regresión, Selección, Regularización y Segmentación."""

from __future__ import annotations

import json

import pandas as pd

from src.cleaning import scrub_rentals, split_and_fit_train_preprocessors
from src.clustering import analyze_gis_density_clustering, fit_final_market_segmentation
from src.features import fit_transform_features
from src.regression import (
    bootstrap_ols_coefficients,
    build_feature_blocks,
    evaluate_models_on_test,
    evaluate_pcr_and_pls,
    evaluate_resampling_methods,
    TARGET,
    compare_raw_vs_log_segmented,
    evaluate_bias_variance_feature_path,
    evaluate_segmented_regression,
    evaluate_shrinkage_models,
    fit_ols_and_diagnostics,
    run_best_subset_blocks,
    run_stepwise_comparison,
    save_regression_artifacts,
)
from src.tracking import log_pipeline_runs_to_mlflow


def _build_clustered_splits() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    clean = scrub_rentals()
    sp = split_and_fit_train_preprocessors(clean)
    fe = fit_transform_features(sp["train"], sp["test"])
    tr_fe, te_fe = fe["train_fe"], fe["test_fe"]
    gis_res = analyze_gis_density_clustering(tr_fe, te_fe, eps_grid_km=(1.1,), chosen_eps_km=1.1)
    seg = fit_final_market_segmentation(tr_fe, te_fe, gis_res, k_final=5)
    return seg["train_clustered"], seg["test_clustered"], fe["manifest"], seg["manifest"]


def test_ols_selection_and_resampling() -> None:
    train_cl, _, f_man, _ = _build_clustered_splits()
    f38, f45 = list(f_man["features_core_38"]), list(f_man["features_supervised"])
    ols45 = fit_ols_and_diagnostics(train_cl, f45, "OLS Completo (45)", compute_vif=True)
    assert ols45["summary"]["R2"] > 0.94
    assert 1.5 < ols45["summary"]["Durbin_Watson"] < 2.5
    assert ols45["summary"]["vif_max"] < 5.0
    assert abs(ols45["summary"]["Skew"]) < 0.25
    assert "high_leverage_pct" in ols45["summary"]
    assert "cook_gt_4_n_pct" not in ols45["summary"]

    blocks = build_feature_blocks(f38)
    assert len(blocks) == 11
    bs = run_best_subset_blocks(train_cl, f38, cv_splits=5)
    assert bs["total_subsets"] == 2048
    assert bs["winners"]["k_min_BIC"] <= 11

    sw = run_stepwise_comparison(train_cl, f45, cv_splits=5)
    assert set(sw["runs"].keys()) == {
        "forward_BIC",
        "forward_AIC",
        "backward_BIC",
        "backward_AIC",
        "hybrid_BIC",
        "hybrid_AIC",
    }
    assert sw["runs"]["hybrid_BIC"]["p_cols"] <= len(f45)

    sel_cols = sw["runs"]["hybrid_BIC"]["cols"]
    resamp = evaluate_resampling_methods(train_cl, sel_cols)
    assert len(resamp["summary_df"]) == 6
    assert abs(resamp["loocv_rmse"] - ols45["summary"]["LOOCV_RMSE"]) < 0.002

    boot = bootstrap_ols_coefficients(train_cl, sel_cols, n_boot=60)
    area_stab = float(boot.loc[boot["variable"] == "log_area_z", "estabilidad_signo_pct"].iloc[0])
    assert area_stab == 100.0

    bv = evaluate_bias_variance_feature_path(train_cl, f45, cv_splits=5, n_boot_var=40)
    assert len(bv["path_df"]) == len(f45)
    assert {"boot_pred_std", "boot_pred_var", "train_RMSE", "gap_CV_train"}.issubset(bv["path_df"].columns)
    assert bv["p_1se_cv"] < len(f45)
    var_1se = float(bv["path_df"].loc[bv["path_df"]["p"] == bv["p_1se_cv"], "boot_pred_var"].iloc[0])
    var_45 = float(bv["path_df"].loc[bv["path_df"]["p"] == len(f45), "boot_pred_var"].iloc[0])
    assert var_1se < var_45

    sw_cols = run_stepwise_comparison(train_cl, f45, cv_splits=5, group_blocks=False)
    assert sw_cols["runs"]["hybrid_BIC"]["p_cols"] < len(f45)


def test_shrinkage_dim_reduction_segmentation_and_exports(tmp_path) -> None:
    train_cl, test_cl, f_man, c_man = _build_clustered_splits()
    f38, f45 = list(f_man["features_core_38"]), list(f_man["features_supervised"])
    ols38 = fit_ols_and_diagnostics(train_cl, f38, "OLS Core (38) [log_rent]", compute_vif=False)
    ols45 = fit_ols_and_diagnostics(train_cl, f45, "OLS Completo (45) [log_rent]", compute_vif=False)
    ols45_raw = fit_ols_and_diagnostics(
        train_cl, f45, "OLS Completo (45) [RUB crudo]", compute_vif=False, target_col=TARGET
    )
    assert abs(ols45["summary"]["Skew"]) < abs(ols45_raw["summary"]["Skew"])

    sw = run_stepwise_comparison(train_cl, f45, cv_splits=5)
    shr = evaluate_shrinkage_models(train_cl, f45, cv_splits=5)
    assert len(shr["summary_df"]) == 5
    assert len(shr["lasso"]["kept_cols_1se"]) < len(f45)

    pp = evaluate_pcr_and_pls(train_cl, f45, cv_splits=5)
    assert len(pp["curve_df"]) == len(f45)
    assert pp["pls_1se_m"] < pp["pcr_1se_m"]

    sw_raw = run_stepwise_comparison(train_cl, f45, target_col=TARGET, cv_splits=5)
    shr_raw = evaluate_shrinkage_models(train_cl, f45, target_col=TARGET, cv_splits=5)
    pp_raw = evaluate_pcr_and_pls(train_cl, f45, target_col=TARGET, cv_splits=5)
    bv_log = evaluate_bias_variance_feature_path(train_cl, f45, cv_splits=5, n_boot_var=30)
    bv_raw = evaluate_bias_variance_feature_path(train_cl, f45, target_col=TARGET, cv_splits=5, n_boot_var=30)
    raw_track = {
        "stepwise_cols": sw_raw["runs"]["hybrid_BIC"]["cols"],
        "parsimonious_cols": bv_raw["cols_1se"],
        "shrinkage_res": shr_raw,
        "pcr_pls_res": pp_raw,
    }

    seg_comp = compare_raw_vs_log_segmented(
        train_cl,
        f45,
        ridge_alpha_raw=shr_raw["ridge"]["alpha_min"],
        ridge_alpha_log=shr["ridge"]["alpha_min"],
        cv_splits=5,
    )
    comb_cv = seg_comp["combined_cv_df"]
    assert set(comb_cv["target_scale"]) == {"RUB crudo", "log_rent"}
    cv_global_log = float(seg_comp["log"]["comparison_cv_df"].loc[seg_comp["log"]["comparison_cv_df"]["estrategia"] == "Global Ridge (45)", "RMSE_log"].iloc[0])
    cv_seg_log = float(seg_comp["log"]["comparison_cv_df"].loc[seg_comp["log"]["comparison_cv_df"]["estrategia"] == "Segmentado RidgeCV (5 rectas)", "RMSE_log"].iloc[0])
    assert cv_seg_log < cv_global_log
    cv_global_raw_mae = float(seg_comp["raw"]["comparison_cv_df"].loc[seg_comp["raw"]["comparison_cv_df"]["estrategia"] == "Global Ridge (45)", "MAE_RUB"].iloc[0])
    cv_seg_raw_mae = float(seg_comp["raw"]["comparison_cv_df"].loc[seg_comp["raw"]["comparison_cv_df"]["estrategia"] == "Segmentado RidgeCV (5 rectas)", "MAE_RUB"].iloc[0])
    assert cv_seg_raw_mae < cv_global_raw_mae

    test_eval = evaluate_models_on_test(
        train_cl,
        test_cl,
        f38,
        f45,
        sw["runs"]["hybrid_BIC"]["cols"],
        shr,
        pp,
        raw_track=raw_track,
        cols_parsimonious_log=bv_log["cols_1se"],
    )
    bench = test_eval["benchmark_test_df"]
    assert {"log_rent", "RUB crudo"} == set(bench["target_scale"])
    assert "MAE_RUB_test" in bench.columns
    assert "RMSE_RUB_test" in bench.columns
    assert "MedAE_RUB_test" not in bench.columns
    assert float(bench.loc[bench["modelo"] == "Segmentado RidgeCV (5 clústeres) [log_rent]", "R2_log_test"].iloc[0]) > 0.95
    assert float(bench.loc[bench["modelo"] == "OLS Completo (45) [log_rent]", "R2_log_test"].iloc[0]) > 0.94
    assert int(bench.loc[bench["modelo"] == "OLS Completo (45) [log_rent]", "preds_neg_test"].iloc[0]) == 0
    mae_seg_log = float(bench.loc[bench["modelo"] == "Segmentado RidgeCV (5 clústeres) [log_rent]", "MAE_RUB_test"].iloc[0])
    mae_seg_raw = float(bench.loc[bench["modelo"] == "Segmentado RidgeCV (5 clústeres) [RUB crudo]", "MAE_RUB_test"].iloc[0])
    assert mae_seg_log < mae_seg_raw

    proc_dir = tmp_path / "processed"
    paths = save_regression_artifacts(
        test_cl,
        ols45_raw["summary"],
        ols45["summary"],
        sw,
        shr,
        pp,
        seg_comp,
        test_eval,
        processed_dir=proc_dir,
    )
    assert paths["predictions_test"].is_file()
    assert paths["manifest"].is_file()
    pred_df = pd.read_csv(paths["predictions_test"])
    assert len(pred_df) == len(test_cl)
    assert "pred_rub_segmentado_crudo" in pred_df.columns
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["best_test_model"]["modelo"] == "Segmentado RidgeCV (5 clústeres) [log_rent]"

    ml_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    cfg, runs_df = log_pipeline_runs_to_mlflow(
        ols38,
        ols45,
        ols45_raw,
        sw,
        shr,
        pp,
        seg_comp,
        test_eval,
        f_man,
        c_man,
        raw_track=raw_track,
        tracking_uri=ml_uri,
        experiment_name="AlquilerTest",
        figures_dir=tmp_path / "figs",
        processed_dir=proc_dir,
    )
    assert cfg["experiment_name"] == "AlquilerTest"
    assert len(runs_df) == 2 + len(bench)
    assert set(runs_df["estado"]) == {"FINISHED"}
    assert set(runs_df["accion"]) == {"registrado"}

    _, runs_df2 = log_pipeline_runs_to_mlflow(
        ols38,
        ols45,
        ols45_raw,
        sw,
        shr,
        pp,
        seg_comp,
        test_eval,
        f_man,
        c_man,
        raw_track=raw_track,
        tracking_uri=ml_uri,
        experiment_name="AlquilerTest",
        figures_dir=tmp_path / "figs",
        processed_dir=proc_dir,
    )
    assert set(runs_df2["accion"]) == {"reutilizado"}
