"""Pruebas automatizadas del pipeline de Feature Engineering anti-fuga."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.cleaning import scrub_rentals, split_and_fit_train_preprocessors
from src.config import LOG_TARGET, TARGET
from src.features import (
    CLUSTER_COLS_A,
    CLUSTER_COLS_B,
    TARGET_PROXY_CTX_COLS,
    audit_categorical_encodings,
    audit_numeric_functional_forms,
    extract_candidate_features,
    fit_transform_features,
    save_fe_artifacts,
)


def test_extraction_and_functional_form_audits() -> None:
    clean = scrub_rentals()
    split_res = split_and_fit_train_preprocessors(clean)
    train_df = extract_candidate_features(split_res["train"])

    for col in [
        "log_area",
        "log_center",
        "log_metro",
        "floor_ratio",
        "year_posted",
        "month_sin",
        "month_cos",
        "building_age_at_post",
        "station_age",
    ]:
        assert col in train_df.columns
        assert int(train_df[col].isna().sum()) == 0

    univar, cv_df, proxy_audit = audit_numeric_functional_forms(train_df)
    assert len(univar) == 3
    assert len(cv_df) == 6
    assert float(proxy_audit.loc[0, "corr_con_rental_distrital"]) > 0.999

    steps_df, enc_cv = audit_categorical_encodings(train_df)
    assert len(steps_df) == 8
    assert len(enc_cv) == 3


def test_fit_transform_anti_leakage_and_exports(tmp_path) -> None:
    clean = scrub_rentals()
    split_res = split_and_fit_train_preprocessors(clean)
    fe_res = fit_transform_features(split_res["train"], split_res["test"])

    train_fe = fe_res["train_fe"]
    test_fe = fe_res["test_fe"]
    manifest = fe_res["manifest"]
    sup_cols = manifest["features_supervised"]

    assert len(train_fe) == 16_000 and len(test_fe) == 4_000
    assert len(manifest["features_core_38"]) == 38
    assert len(sup_cols) == 45
    assert manifest["cluster_features_a"] == CLUSTER_COLS_A
    assert manifest["cluster_features_b"] == CLUSTER_COLS_B
    assert float(fe_res["vifs"].max()) < 6.0

    prog = fe_res["selection_progression"]
    for col in ["CV_R2", "CV_RMSE", "CV_RMSE_SE", "Adj_R2", "AIC", "BIC"]:
        assert col in prog.columns
    assert (prog["CV_RMSE_SE"] > 0).all()
    assert manifest["supervised_cv_rmse"] > 0
    assert manifest["supervised_bic_train"] < 0

    # Ningún proxy distrital del target ni fuga debe sobrevivir en los CSV finales
    for forbidden in ["rent_per_sqm", *TARGET_PROXY_CTX_COLS]:
        assert forbidden not in train_fe.columns
        assert forbidden not in test_fe.columns
    for forbidden_pred in [TARGET, LOG_TARGET, "rent_segment", "id", *TARGET_PROXY_CTX_COLS]:
        assert forbidden_pred not in sup_cols
        assert forbidden_pred not in CLUSTER_COLS_B

    # Estandarización ajustada exclusivamente en train
    z_check = [f"{c}_z" for c in ["log_area", "log_center", "year_posted"]]
    assert np.allclose(train_fe[z_check].mean().to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(train_fe[z_check].std(ddof=0).to_numpy(), 1.0, atol=1e-9)
    assert not np.allclose(
        fe_res["scaler_audit"]["media_train_usada"].to_numpy(),
        fe_res["scaler_audit"]["media_global_no_usada"].to_numpy(),
    )

    paths = save_fe_artifacts(train_fe, test_fe, manifest, out_dir=tmp_path)
    reloaded = pd.read_csv(paths["test_fe"])
    assert reloaded.shape == test_fe.shape
    loaded_manifest = json.loads(paths["manifest"].read_text())
    assert loaded_manifest["features_supervised"] == sup_cols
