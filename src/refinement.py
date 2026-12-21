"""Pipeline de diagnóstico de residuales, fine-tuning por clúster (C0..C4) y decisiones de negocio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as _scipy_kurtosis, skew as _scipy_skew
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeCV,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.config import LOG_TARGET, PROCESSED_DIR, SEED, TARGET


def load_refinement_inputs(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Carga matrices segmentadas, predicciones base de 05/06 y contratos sin fuga."""
    train = pd.read_csv(processed_dir / "rentals_train_clustered.csv")
    test = pd.read_csv(processed_dir / "rentals_test_clustered.csv")
    reg_preds = pd.read_csv(processed_dir / "rentals_test_reg_predictions.csv")
    clf_preds = pd.read_csv(processed_dir / "rentals_test_clf_predictions.csv")
    feat_manifest = json.loads((processed_dir / "features_manifest.json").read_text(encoding="utf-8"))
    reg_manifest = json.loads((processed_dir / "regression_manifest.json").read_text(encoding="utf-8"))
    clf_manifest = json.loads((processed_dir / "classification_manifest.json").read_text(encoding="utf-8"))

    cols = list(feat_manifest["features_supervised"])
    forbidden = {TARGET, LOG_TARGET, "rent_segment", "rent_per_sqm", "id", *feat_manifest["excluded_target_or_proxies"]}
    if forbidden.intersection(cols):
        raise ValueError("Fuga detectada en FEATURES_SUPERVISED.")
    if not set(train["id"]).isdisjoint(test["id"]):
        raise ValueError("Fuga detectada: IDs compartidos entre train y test.")

    reg_preds = test[["id"]].merge(reg_preds, on="id", how="left", validate="one_to_one")
    clf_preds = test[["id"]].merge(clf_preds, on="id", how="left", validate="one_to_one")
    p90_cutoff = float(train[TARGET].quantile(0.90))

    return {
        "train": train,
        "test": test,
        "reg_preds_test": reg_preds,
        "clf_preds_test": clf_preds,
        "features_supervised": cols,
        "p90_cutoff_train": p90_cutoff,
        "reg_manifest": reg_manifest,
        "clf_manifest": clf_manifest,
    }


def diagnose_clusters_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    reg_preds_test: pd.DataFrame,
    clf_preds_test: pd.DataFrame,
    cols: list[str],
    p90_cutoff: float,
    cv_splits: int = 5,
    seed: int = SEED,
) -> pd.DataFrame:
    """Evalúa los 5 clústeres de 04 bajo los modelos actuales de 05 y 06 para priorizar refinamiento."""
    rows: list[dict[str, Any]] = []
    seg_map = {"Bajo": 0, "Medio": 1, "Alto": 2}
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    for cid in sorted(int(c) for c in train_df["cluster_market_id"].unique()):
        g = train_df[train_df["cluster_market_id"] == cid].reset_index(drop=True)
        pr = reg_preds_test[reg_preds_test["cluster_market_id"] == cid]
        pc = clf_preds_test[clf_preds_test["cluster_market_id"] == cid]

        active = [c for c in cols if g[c].std() > 0]
        Xg = g[active].astype(float).to_numpy()
        yg = g[LOG_TARGET].astype(float).to_numpy()
        oof = np.zeros_like(yg)
        for ti, vi in kf.split(Xg):
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 25))).fit(Xg[ti], yg[ti])
            oof[vi] = m.predict(Xg[vi])
        resid = yg - oof

        err_rub = pr[TARGET].to_numpy() - pr["pred_rub_segmentado_log"].to_numpy()
        yb_tr = (g[TARGET].to_numpy() >= p90_cutoff).astype(int)
        yb_te = pc["is_premium_p90_real"].to_numpy()
        yp_te = pc["pred_premium_best_opt"].to_numpy()
        pr_te = pc["proba_premium_best"].to_numpy()

        rows.append(
            {
                "cluster_id": cid,
                "segmento": str(g["cluster_market_label"].iloc[0]),
                "n_train": len(g),
                "n_test": len(pr),
                "n_distritos_train": int(g["district"].nunique()),
                "alquiler_med_rub": round(float(g[TARGET].median()), 0),
                "RMSE_log_CV_05": round(float(np.sqrt(mean_squared_error(yg, oof))), 5),
                "R2_log_CV_05": round(float(r2_score(yg, oof)), 5),
                "MAE_RUB_test_05": round(float(np.mean(np.abs(err_rub))), 1),
                "RMSE_RUB_test_05": round(float(np.sqrt(np.mean(err_rub**2))), 1),
                "resid_skew_05": round(float(_scipy_skew(resid)), 3),
                "resid_kurt_05": round(float(_scipy_kurtosis(resid, fisher=False)), 2),
                "prem_pct_train": round(100.0 * float(yb_tr.mean()), 2),
                "prem_n_test": int(yb_te.sum()),
                "F1_prem_test_06": round(float(f1_score(yb_te, yp_te, zero_division=0)), 4),
                "AUC_prem_test_06": round(float(roc_auc_score(yb_te, pr_te)), 4) if len(np.unique(yb_te)) == 2 else np.nan,
                "Acc_seg_test_06": round(float((pc["segment_id_real"] == pc["pred_segment_direct"].map(seg_map)).mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def diagnose_cluster_residuals(
    train_df: pd.DataFrame,
    cluster_id: int,
    cols: list[str],
    cv_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Diagnostica residuales OOF dentro de un clúster por okrug, district, year y términos no lineales."""
    g = train_df[train_df["cluster_market_id"] == cluster_id].reset_index(drop=True)
    zero_var = [c for c in cols if g[c].std() == 0]
    active = [c for c in cols if g[c].std() > 0]
    X = g[active].astype(float).to_numpy()
    y = g[LOG_TARGET].astype(float).to_numpy()
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y)
    for ti, vi in kf.split(X):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 25))).fit(X[ti], y[ti])
        oof[vi] = m.predict(X[vi])
    resid = y - oof

    by_okrug = (
        pd.Series(resid).groupby(g["okrug"]).agg(n="count", media="mean", std="std").sort_values("std", ascending=False).reset_index()
    )
    by_district = (
        pd.Series(resid).groupby(g["district"]).agg(n="count", media="mean", std="std").reset_index()
    )
    by_district = by_district[by_district["n"] >= 20].sort_values("media", ascending=False).reset_index(drop=True)
    by_year = pd.Series(resid).groupby(g["year_posted"]).agg(n="count", media="mean", std="std").reset_index()

    nl_terms = {
        "year_posted_z²": g["year_posted_z"] ** 2,
        "year_posted_z × cbr_key_rate_pct_z": g["year_posted_z"] * g["cbr_key_rate_pct_z"],
        "log_metro_z²": g["log_metro_z"] ** 2,
        "cbr_key_rate_pct_z²": g["cbr_key_rate_pct_z"] ** 2,
        "log_area_z²": g["log_area_z"] ** 2,
        "log_area_z × log_metro_z": g["log_area_z"] * g["log_metro_z"],
        "log_area_z × renovation_designer": g["log_area_z"] * g["renovation_designer"],
        "log_metro_z × renovation_designer": g["log_metro_z"] * g["renovation_designer"],
        "floor_ratio_z²": g["floor_ratio_z"] ** 2,
        "building_age_at_post_z²": g["building_age_at_post_z"] ** 2,
    }
    corr_rows = [
        {"termino": k, "corr_residuo": round(float(np.corrcoef(resid, v)[0, 1]), 4)}
        for k, v in nl_terms.items()
    ]
    nl_corr_df = pd.DataFrame(corr_rows).assign(abs_r=lambda d: d["corr_residuo"].abs()).sort_values("abs_r", ascending=False).drop(columns=["abs_r"]).reset_index(drop=True)

    return {
        "cluster_id": cluster_id,
        "n_train": len(g),
        "zero_var_cols": zero_var,
        "oof_pred": oof,
        "residuals": resid,
        "by_okrug_df": by_okrug,
        "by_district_df": by_district,
        "by_year_df": by_year,
        "nl_corr_df": nl_corr_df,
    }


def _build_fold_feature_matrices(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    base_cols: list[str],
    drop_zero_var: bool = True,
    use_poly: bool = False,
    use_year_ohe: bool = False,
    use_district_ohe: bool = False,
    use_subcluster_k: int | None = None,
    min_freq_dist: int = 10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Construye matrices (X_tr, X_va, names) ajustando encoders/KMeans SOLO en df_tr."""
    if drop_zero_var:
        active = [c for c in base_cols if float(df_tr[c].std()) > 0.0]
    else:
        active = list(base_cols)

    parts_tr = [df_tr[active].astype(float).to_numpy()]
    parts_va = [df_va[active].astype(float).to_numpy()]
    feat_names = list(active)

    if use_poly:
        poly_defs = [
            ("year_posted_z^2", lambda d: d["year_posted_z"].to_numpy() ** 2),
            ("log_metro_z^2", lambda d: d["log_metro_z"].to_numpy() ** 2),
            ("log_area_z^2", lambda d: d["log_area_z"].to_numpy() ** 2),
            ("cbr_key_rate_pct_z^2", lambda d: d["cbr_key_rate_pct_z"].to_numpy() ** 2),
            ("year_x_cbr", lambda d: (d["year_posted_z"] * d["cbr_key_rate_pct_z"]).to_numpy()),
            ("area_x_metro", lambda d: (d["log_area_z"] * d["log_metro_z"]).to_numpy()),
        ]
        parts_tr.append(np.column_stack([fn(df_tr) for _, fn in poly_defs]))
        parts_va.append(np.column_stack([fn(df_va) for _, fn in poly_defs]))
        feat_names.extend([n for n, _ in poly_defs])

    if use_year_ohe:
        ohe_y = OneHotEncoder(drop="first", handle_unknown="infrequent_if_exist", sparse_output=False)
        parts_tr.append(ohe_y.fit_transform(df_tr[["year_posted"]]))
        parts_va.append(ohe_y.transform(df_va[["year_posted"]]))
        feat_names.extend(list(ohe_y.get_feature_names_out(["year_posted"])))

    if use_district_ohe:
        ohe_d = OneHotEncoder(
            drop="first",
            min_frequency=min_freq_dist,
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        )
        parts_tr.append(ohe_d.fit_transform(df_tr[["district"]]))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Found unknown categories in columns")
            parts_va.append(ohe_d.transform(df_va[["district"]]))
        feat_names.extend(list(ohe_d.get_feature_names_out(["district"])))

    if use_subcluster_k is not None and use_subcluster_k >= 2:
        sc_cols = ["log_center_z", "log_metro_z", "log_area_z", "lat_z", "lon_z"]
        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(df_tr[sc_cols].astype(float).to_numpy())
        Z_va = scaler.transform(df_va[sc_cols].astype(float).to_numpy())
        km = KMeans(n_clusters=use_subcluster_k, n_init=10, random_state=seed).fit(Z_tr)
        ohe_s = OneHotEncoder(drop="first", handle_unknown="infrequent_if_exist", sparse_output=False)
        parts_tr.append(ohe_s.fit_transform(km.predict(Z_tr).reshape(-1, 1)))
        parts_va.append(ohe_s.transform(km.predict(Z_va).reshape(-1, 1)))
        feat_names.extend([f"subcl_k{use_subcluster_k}_{i}" for i in range(parts_tr[-1].shape[1])])

    return np.hstack(parts_tr), np.hstack(parts_va), feat_names


def _reg_metrics(y_log_true: np.ndarray, y_log_pred: np.ndarray) -> dict[str, float]:
    y_rub_true = np.expm1(y_log_true)
    y_rub_pred = np.expm1(y_log_pred)
    resid = y_log_true - y_log_pred
    return {
        "RMSE_log": round(float(np.sqrt(mean_squared_error(y_log_true, y_log_pred))), 5),
        "R2_log": round(float(r2_score(y_log_true, y_log_pred)), 5),
        "MAE_RUB": round(float(mean_absolute_error(y_rub_true, y_rub_pred)), 1),
        "RMSE_RUB": round(float(np.sqrt(mean_squared_error(y_rub_true, y_rub_pred))), 1),
        "R2_RUB": round(float(r2_score(y_rub_true, y_rub_pred)), 5),
        "Skew": round(float(_scipy_skew(resid)), 3),
        "Kurtosis": round(float(_scipy_kurtosis(resid, fisher=False)), 2),
    }


def run_regression_ablations_c0(
    train_df: pd.DataFrame,
    cols: list[str],
    cluster_id: int = 0,
    cv_splits: int = 5,
    seed: int = SEED,
) -> pd.DataFrame:
    """Evalúa paso a paso en CV 5-Fold el aporte de cada mejora sobre C0."""
    g = train_df[train_df["cluster_market_id"] == cluster_id].reset_index(drop=True)
    y = g[LOG_TARGET].astype(float).to_numpy()
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    configs: list[tuple[str, dict[str, Any]]] = [
        ("0. Base RidgeCV (45)", {"drop_zero_var": False}),
        ("1. Sin columnas 0-var", {"drop_zero_var": True}),
        ("2. + Sub-cluster K-Means (K=3)", {"use_subcluster_k": 3}),
        ("3. + Poly / Interacciones", {"use_poly": True}),
        ("4. + Year One-Hot", {"use_year_ohe": True}),
        ("5. + District One-Hot (min=10)", {"use_district_ohe": True, "min_freq_dist": 10}),
        ("6. + Poly + Year OHE + District OHE", {"use_poly": True, "use_year_ohe": True, "use_district_ohe": True, "min_freq_dist": 10}),
        ("7. Todo + Sub-cluster K=3", {"use_poly": True, "use_year_ohe": True, "use_district_ohe": True, "use_subcluster_k": 3, "min_freq_dist": 10}),
    ]

    rows: list[dict[str, Any]] = []
    for label, kw in configs:
        oof = np.zeros_like(y)
        n_feats: list[int] = []
        for ti, vi in kf.split(g):
            Xtr, Xva, fnames = _build_fold_feature_matrices(g.iloc[ti], g.iloc[vi], cols, seed=seed, **kw)
            n_feats.append(len(fnames))
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3.5, 30))).fit(Xtr, y[ti])
            oof[vi] = m.predict(Xva)
        rows.append({"configuracion": label, "p_medio": round(float(np.mean(n_feats)), 1), **_reg_metrics(y, oof)})
    return pd.DataFrame(rows)


def _feature_cfg_candidates() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("Base (activas)", {"drop_zero_var": True}),
        ("+Poly+YearOHE", {"drop_zero_var": True, "use_poly": True, "use_year_ohe": True}),
        ("+District(min=10)", {"drop_zero_var": True, "use_district_ohe": True, "min_freq_dist": 10}),
        ("+Poly+Year+Dist(min=5)", {"drop_zero_var": True, "use_poly": True, "use_year_ohe": True, "use_district_ohe": True, "min_freq_dist": 5}),
        ("+Poly+Year+Dist(min=10)", {"drop_zero_var": True, "use_poly": True, "use_year_ohe": True, "use_district_ohe": True, "min_freq_dist": 10}),
        ("+Poly+Year+Dist(min=20)", {"drop_zero_var": True, "use_poly": True, "use_year_ohe": True, "use_district_ohe": True, "min_freq_dist": 20}),
    ]


def _fit_predict_reg_model(
    family: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, str, int]:
    """Entrena una familia de regresión (fine-tuning interno en X_tr) y predice X_va."""
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xva_s = scaler.transform(X_va)

    if family == "OLS":
        m = LinearRegression().fit(Xtr_s, y_tr)
        return m.predict(Xva_s), "sin regularizar", X_tr.shape[1]
    if family == "RidgeCV":
        m = RidgeCV(alphas=np.logspace(-2, 3.5, 40)).fit(Xtr_s, y_tr)
        return m.predict(Xva_s), f"alpha={m.alpha_:.3g}", X_tr.shape[1]
    if family == "LassoCV":
        m = LassoCV(cv=5, alphas=50, max_iter=15000, random_state=seed).fit(Xtr_s, y_tr)
        nz = int(np.sum(np.abs(m.coef_) > 1e-6))
        return m.predict(Xva_s), f"alpha={m.alpha_:.4g} ({nz} vars)", nz
    if family == "ElasticNetCV":
        m = ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95], cv=5, alphas=40, max_iter=15000, random_state=seed).fit(Xtr_s, y_tr)
        nz = int(np.sum(np.abs(m.coef_) > 1e-6))
        return m.predict(Xva_s), f"alpha={m.alpha_:.4g}, l1={m.l1_ratio_} ({nz} vars)", nz
    if family == "PLS":
        max_m = min(30, Xtr_s.shape[1])
        m_grid = [m for m in (6, 10, 14, 18, 24, 30) if m <= max_m]
        inner_kf = KFold(n_splits=4, shuffle=True, random_state=seed)
        best_m, best_mse = m_grid[0], np.inf
        for mc in m_grid:
            mses = []
            for iti, ivi in inner_kf.split(Xtr_s):
                pm = PLSRegression(n_components=mc, scale=False).fit(Xtr_s[iti], y_tr[iti])
                mses.append(mean_squared_error(y_tr[ivi], pm.predict(Xtr_s[ivi]).ravel()))
            if np.mean(mses) < best_mse:
                best_mse = float(np.mean(mses))
                best_m = mc
        pm = PLSRegression(n_components=best_m, scale=False).fit(Xtr_s, y_tr)
        return pm.predict(Xva_s).ravel(), f"M={best_m}", best_m
    if family == "Random Forest":
        m = RandomForestRegressor(n_estimators=220, max_depth=16, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
        return m.predict(X_va), "n=220, depth=16", X_tr.shape[1]
    if family == "Gradient Boosting":
        m = GradientBoostingRegressor(n_estimators=260, learning_rate=0.05, max_depth=4, random_state=seed).fit(X_tr, y_tr)
        return m.predict(X_va), "n=260, lr=0.05, d=4", X_tr.shape[1]
    if family == "XGBoost":
        Xs, Xiv, ys, yiv = train_test_split(X_tr, y_tr, test_size=0.15, random_state=seed)
        m = XGBRegressor(
            n_estimators=900,
            learning_rate=0.035,
            max_depth=4,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            reg_lambda=2.0,
            early_stopping_rounds=40,
            eval_metric="rmse",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
        m.fit(Xs, ys, eval_set=[(Xiv, yiv)], verbose=False)
        best_it = int(m.best_iteration) + 1
        m_final = XGBRegressor(
            n_estimators=best_it,
            learning_rate=0.035,
            max_depth=4,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        ).fit(X_tr, y_tr)
        return m_final.predict(X_va), f"n={best_it}, lr=0.035, d=4", X_tr.shape[1]
    raise ValueError(f"Familia desconocida: {family}")


def finetune_best_model_per_cluster(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    reg_preds_test: pd.DataFrame,
    cv_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Encuentra la mejor combinación (features + modelo + hiperparámetros) por clúster en CV y evalúa en test."""
    families = ["OLS", "RidgeCV", "LassoCV", "ElasticNetCV", "PLS", "Random Forest", "Gradient Boosting", "XGBoost"]
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    cluster_winners_rows: list[dict[str, Any]] = []
    c0_models_cv_rows: list[dict[str, Any]] = []
    c0_models_test_rows: list[dict[str, Any]] = []
    c0_oof_best = None
    c0_oof_base = None
    c0_district_premiums_df = pd.DataFrame()
    cluster_feat_selection_rows: list[dict[str, Any]] = []
    cluster_drivers: dict[int, dict[str, Any]] = {}

    global_pred_log = np.zeros(len(test_df), dtype=float)
    global_pred_rub = np.zeros(len(test_df), dtype=float)
    y_test_log = test_df[LOG_TARGET].astype(float).to_numpy()
    y_test_rub = test_df[TARGET].astype(float).to_numpy()
    base_pred_rub_05 = reg_preds_test["pred_rub_segmentado_log"].astype(float).to_numpy()

    for cid in sorted(int(c) for c in train_df["cluster_market_id"].unique()):
        g_tr = train_df[train_df["cluster_market_id"] == cid].reset_index(drop=True)
        te_mask = (test_df["cluster_market_id"].to_numpy() == cid)
        g_te = test_df.loc[te_mask].reset_index(drop=True)
        lbl = str(g_tr["cluster_market_label"].iloc[0])
        y_tr = g_tr[LOG_TARGET].astype(float).to_numpy()
        y_te = g_te[LOG_TARGET].astype(float).to_numpy()

        # 1. Seleccionar mejor configuración de features estrictamente en CV con RidgeCV
        best_cfg_name, best_cfg_kw, best_cfg_rmse = "", {}, np.inf
        for cfg_name, cfg_kw in _feature_cfg_candidates():
            oof_c = np.zeros_like(y_tr)
            for ti, vi in kf.split(g_tr):
                Xtr_f, Xva_f, _ = _build_fold_feature_matrices(g_tr.iloc[ti], g_tr.iloc[vi], cols, seed=seed, **cfg_kw)
                m_c = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3.5, 30))).fit(Xtr_f, y_tr[ti])
                oof_c[vi] = m_c.predict(Xva_f)
            rm = float(np.sqrt(mean_squared_error(y_tr, oof_c)))
            cluster_feat_selection_rows.append(
                {"cluster_id": cid, "segmento": lbl, "config_features": cfg_name, **_reg_metrics(y_tr, oof_c)}
            )
            if rm < best_cfg_rmse:
                best_cfg_rmse = rm
                best_cfg_name = cfg_name
                best_cfg_kw = cfg_kw
            if cid == 0 and cfg_name == "Base (activas)":
                c0_oof_base = oof_c

        # 2. Comparar y ajustar las 8 familias de regresión sobre el set óptimo de features de este clúster
        best_fam, best_cv_rmse, best_oof = "", np.inf, np.zeros_like(y_tr)
        for fam in families:
            oof_m = np.zeros_like(y_tr)
            hp_last, p_last = "", 0
            for ti, vi in kf.split(g_tr):
                Xtr_f, Xva_f, _ = _build_fold_feature_matrices(g_tr.iloc[ti], g_tr.iloc[vi], cols, seed=seed, **best_cfg_kw)
                oof_m[vi], hp_last, p_last = _fit_predict_reg_model(fam, Xtr_f, y_tr[ti], Xva_f, seed=seed)
            met_cv = _reg_metrics(y_tr, oof_m)
            if cid == 0:
                c0_models_cv_rows.append({"modelo": fam, "hiperparam": hp_last, "p_efectivas": p_last, **met_cv})
            if met_cv["RMSE_log"] < best_cv_rmse:
                best_cv_rmse = met_cv["RMSE_log"]
                best_fam = fam
                best_oof = oof_m

        # 3. Ajustar ganador sobre todo g_tr y evaluar UNA vez en g_te
        Xtr_full, Xte_full, fnames_full = _build_fold_feature_matrices(g_tr, g_te, cols, seed=seed, **best_cfg_kw)
        if cid == 0:
            c0_oof_best = best_oof
            for fam in families:
                pte_f, hp_f, p_f = _fit_predict_reg_model(fam, Xtr_full, y_tr, Xte_full, seed=seed)
                c0_models_test_rows.append({"modelo": fam, "hiperparam": hp_f, "p_efectivas": p_f, **_reg_metrics(y_te, pte_f)})

        p_te_win, hp_win, p_win = _fit_predict_reg_model(best_fam, Xtr_full, y_tr, Xte_full, seed=seed)
        global_pred_log[te_mask] = p_te_win
        global_pred_rub[te_mask] = np.expm1(p_te_win)

        # Métricas base 05 en test para este mismo clúster
        base_te_log = np.log1p(np.maximum(base_pred_rub_05[te_mask], 1.0))
        met_base_te = _reg_metrics(y_te, base_te_log)
        met_win_te = _reg_metrics(y_te, p_te_win)

        # Primas de negocio por distrito usando Ridge sobre las features refinadas (coeficientes estables)
        ridge_biz = RidgeCV(alphas=np.logspace(-2, 3.5, 40)).fit(Xtr_full, y_tr)
        coef_map = dict(zip(fnames_full, ridge_biz.coef_))
        dist_coefs = [
            {"district": k.replace("district_", ""), "beta_log": round(float(v), 4), "efecto_pct": round(100.0 * (np.expm1(v)), 1)}
            for k, v in coef_map.items()
            if k.startswith("district_") and "infrequent" not in k
        ]
        dist_df = pd.DataFrame(dist_coefs).sort_values("beta_log", ascending=False).reset_index(drop=True)
        if cid == 0:
            c0_district_premiums_df = dist_df
        top_pos = dist_df.head(2)["district"].tolist() if len(dist_df) >= 2 else []
        top_neg = dist_df.tail(2)["district"].tolist() if len(dist_df) >= 2 else []
        cluster_drivers[cid] = {
            "segmento": lbl,
            "distritos_mas_caros": top_pos,
            "distritos_mas_baratos": top_neg,
        }

        cluster_winners_rows.append(
            {
                "cluster_id": cid,
                "segmento": lbl,
                "n_train": len(g_tr),
                "n_test": len(g_te),
                "mejor_features": best_cfg_name,
                "mejor_modelo": best_fam,
                "hiperparam": hp_win,
                "p_cols": len(fnames_full),
                "RMSE_log_CV_07": round(best_cv_rmse, 5),
                "MAE_RUB_test_05": met_base_te["MAE_RUB"],
                "MAE_RUB_test_07": met_win_te["MAE_RUB"],
                "Delta_MAE_RUB": round(met_win_te["MAE_RUB"] - met_base_te["MAE_RUB"], 1),
                "Mejora_MAE_pct": round(100.0 * (1.0 - met_win_te["MAE_RUB"] / met_base_te["MAE_RUB"]), 1),
                "RMSE_log_test_05": met_base_te["RMSE_log"],
                "RMSE_log_test_07": met_win_te["RMSE_log"],
                "R2_RUB_test_05": met_base_te["R2_RUB"],
                "R2_RUB_test_07": met_win_te["R2_RUB"],
            }
        )

    global_base_met = _reg_metrics(y_test_log, np.log1p(np.maximum(base_pred_rub_05, 1.0)))
    global_win_met = _reg_metrics(y_test_log, global_pred_log)

    return {
        "cluster_winners_df": pd.DataFrame(cluster_winners_rows),
        "cluster_feat_selection_df": pd.DataFrame(cluster_feat_selection_rows),
        "c0_models_cv_df": pd.DataFrame(c0_models_cv_rows).sort_values("RMSE_log").reset_index(drop=True),
        "c0_models_test_df": pd.DataFrame(c0_models_test_rows).sort_values("RMSE_log").reset_index(drop=True),
        "c0_oof_base": c0_oof_base,
        "c0_oof_best": c0_oof_best,
        "c0_district_premiums_df": c0_district_premiums_df,
        "cluster_drivers": cluster_drivers,
        "global_test_pred_log": global_pred_log,
        "global_test_pred_rub": global_pred_rub,
        "global_comparison_test_df": pd.DataFrame(
            [
                {"pipeline": "05: Segmentado RidgeCV (45 base)", **global_base_met},
                {"pipeline": "07: Especialistas Fine-Tuned por clúster", **global_win_met},
            ]
        ),
    }


def finetune_classification_per_cluster(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    clf_preds_test: pd.DataFrame,
    reg_global_test_rub: np.ndarray,
    p90_cutoff: float,
    cv_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Ajusta clasificadores especialistas por clúster con masa Premium (C0, C1, C2) vs 06 global."""
    target_clusters = [0, 1, 2]  # C3 tiene ~0.2% y C4 tiene 0.0%
    y_bin_test_all = (test_df[TARGET].to_numpy() >= p90_cutoff).astype(int)
    global_06_proba = clf_preds_test["proba_premium_best"].to_numpy()
    global_06_pred = clf_preds_test["pred_premium_best_opt"].to_numpy()

    router_proba = global_06_proba.copy()
    router_pred = global_06_pred.copy()
    summary_rows: list[dict[str, Any]] = []
    c0_models_rows: list[dict[str, Any]] = []
    roc_c0: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    from sklearn.metrics import roc_curve

    for cid in target_clusters:
        g_tr = train_df[train_df["cluster_market_id"] == cid].reset_index(drop=True)
        te_mask = (test_df["cluster_market_id"].to_numpy() == cid)
        g_te = test_df.loc[te_mask].reset_index(drop=True)
        lbl = str(g_tr["cluster_market_label"].iloc[0])
        y_tr = (g_tr[TARGET].to_numpy() >= p90_cutoff).astype(int)
        y_te = (g_te[TARGET].to_numpy() >= p90_cutoff).astype(int)
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
        feat_kw = {"drop_zero_var": True, "use_poly": True, "use_year_ohe": True, "use_district_ohe": True, "min_freq_dist": 10}

        def build_clf_set() -> dict[str, Any]:
            return {
                "Logística (refinada)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, alpha=1.0, class_weight="balanced" if spw > 3 else None, random_state=seed)),
                "Random Forest (refinado)": RandomForestClassifier(n_estimators=220, max_depth=14, min_samples_leaf=3, class_weight="balanced" if spw > 3 else None, random_state=seed, n_jobs=-1),
                "Gradient Boosting (refinado)": GradientBoostingClassifier(n_estimators=220, learning_rate=0.05, max_depth=4, random_state=seed),
                "XGBoost (refinado)": XGBClassifier(
                    n_estimators=360,
                    learning_rate=0.035,
                    max_depth=4,
                    subsample=0.85,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    scale_pos_weight=spw if spw > 3 else 1.0,
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=-1,
                ),
            }

        best_name, best_auc, best_f1_t, best_t = "", -1.0, -1.0, 0.50
        best_oof_p = np.zeros(len(g_tr))
        for mname in build_clf_set().keys():
            oof_p = np.zeros(len(g_tr))
            for ti, vi in skf.split(g_tr, y_tr):
                Xtr_f, Xva_f, _ = _build_fold_feature_matrices(g_tr.iloc[ti], g_tr.iloc[vi], cols, seed=seed, **feat_kw)
                clf = build_clf_set()[mname].fit(Xtr_f, y_tr[ti])
                oof_p[vi] = clf.predict_proba(Xva_f)[:, 1]
            auc_cv = float(roc_auc_score(y_tr, oof_p))
            # Calibrar umbral en OOF de train
            ts = np.round(np.arange(0.15, 0.86, 0.02), 2)
            f1s = [f1_score(y_tr, (oof_p >= t).astype(int), zero_division=0) for t in ts]
            idx_t = int(np.argmax(f1s))
            t_opt, f1_opt = float(ts[idx_t]), float(f1s[idx_t])

            if cid == 0:
                c0_models_rows.append({"modelo": mname, "AUC_CV": round(auc_cv, 5), "F1_CV_opt": round(f1_opt, 4), "umbral_OOF": t_opt})
            if (auc_cv > best_auc) or (abs(auc_cv - best_auc) < 1e-4 and f1_opt > best_f1_t):
                best_auc, best_f1_t, best_name, best_t, best_oof_p = auc_cv, f1_opt, mname, t_opt, oof_p

        # Ajustar ganador en todo g_tr y evaluar UNA vez en g_te
        Xtr_full, Xte_full, _ = _build_fold_feature_matrices(g_tr, g_te, cols, seed=seed, **feat_kw)
        win_clf = build_clf_set()[best_name].fit(Xtr_full, y_tr)
        p_te = win_clf.predict_proba(Xte_full)[:, 1]
        pred_te = (p_te >= best_t).astype(int)

        router_proba[te_mask] = p_te
        router_pred[te_mask] = pred_te

        base_pr_c = global_06_proba[te_mask]
        base_pd_c = global_06_pred[te_mask]
        if cid == 0:
            fpr_b, tpr_b, _ = roc_curve(y_te, base_pr_c)
            fpr_w, tpr_w, _ = roc_curve(y_te, p_te)
            roc_c0["06 Global XGBoost"] = (fpr_b, tpr_b, float(roc_auc_score(y_te, base_pr_c)))
            roc_c0[f"07 C0 {best_name}"] = (fpr_w, tpr_w, float(roc_auc_score(y_te, p_te)))

        summary_rows.append(
            {
                "cluster_id": cid,
                "segmento": lbl,
                "pos_pct_train": round(100.0 * float(y_tr.mean()), 1),
                "pos_n_test": int(y_te.sum()),
                "mejor_clasif_07": best_name,
                "umbral_OOF": best_t,
                "AUC_test_06": round(float(roc_auc_score(y_te, base_pr_c)), 5),
                "AUC_test_07": round(float(roc_auc_score(y_te, p_te)), 5),
                "F1_test_06": round(float(f1_score(y_te, base_pd_c, zero_division=0)), 4),
                "F1_test_07": round(float(f1_score(y_te, pred_te, zero_division=0)), 4),
                "Recall_test_06": round(float(recall_score(y_te, base_pd_c, zero_division=0)), 4),
                "Recall_test_07": round(float(recall_score(y_te, pred_te, zero_division=0)), 4),
                "Prec_test_06": round(float(precision_score(y_te, base_pd_c, zero_division=0)), 4),
                "Prec_test_07": round(float(precision_score(y_te, pred_te, zero_division=0)), 4),
            }
        )

    # C3/C4: comparar impacto global en test incluyendo Regresor 07 + corte p90
    reg07_pred = (reg_global_test_rub >= p90_cutoff).astype(int)

    def _glob_row(label: str, pred_v: np.ndarray, score_v: np.ndarray) -> dict[str, Any]:
        tn, fp, fn, tp = confusion_matrix(y_bin_test_all, pred_v, labels=[0, 1]).ravel()
        return {
            "estrategia": label,
            "Accuracy": round(float(accuracy_score(y_bin_test_all, pred_v)), 5),
            "Precision": round(float(precision_score(y_bin_test_all, pred_v, zero_division=0)), 5),
            "Recall": round(float(recall_score(y_bin_test_all, pred_v, zero_division=0)), 5),
            "Specificity": round(float(tn / max(tn + fp, 1)), 5),
            "F1": round(float(f1_score(y_bin_test_all, pred_v, zero_division=0)), 5),
            "AUC": round(float(roc_auc_score(y_bin_test_all, score_v)), 5),
            "FP": int(fp),
            "FN": int(fn),
        }

    global_clf_df = pd.DataFrame(
        [
            _glob_row("06: XGBoost Global (umbral=0,30)", global_06_pred, global_06_proba),
            _glob_row("07: Router especialistas C0/C1/C2", router_pred, router_proba),
            _glob_row("07: Regresor afinado + corte p90", reg07_pred, reg_global_test_rub),
        ]
    ).sort_values(["F1", "AUC"], ascending=False).reset_index(drop=True)

    return {
        "cluster_clf_summary_df": pd.DataFrame(summary_rows),
        "c0_clf_cv_df": pd.DataFrame(c0_models_rows).sort_values("AUC_CV", ascending=False).reset_index(drop=True),
        "global_clf_test_df": global_clf_df,
        "router_test_proba": router_proba,
        "router_test_pred": router_pred,
        "roc_c0": roc_c0,
    }


def save_refinement_artifacts(
    test_df: pd.DataFrame,
    reg_preds_test: pd.DataFrame,
    reg_res: dict[str, Any],
    clf_res: dict[str, Any],
    p90_cutoff: float,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Exporta predicciones refinadas en test y manifiesto JSON de 07."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    out = test_df[["id", TARGET, LOG_TARGET, "cluster_market_id", "cluster_market_label", "district"]].copy()
    out["pred_rub_05"] = reg_preds_test["pred_rub_segmentado_log"].to_numpy()
    out["pred_rub_07"] = np.round(reg_res["global_test_pred_rub"], 1)
    out["err_pct_05"] = np.round(100.0 * (out[TARGET] - out["pred_rub_05"]) / out["pred_rub_05"], 2)
    out["err_pct_07"] = np.round(100.0 * (out[TARGET] - out["pred_rub_07"]) / out["pred_rub_07"], 2)
    out["is_premium_p90_real"] = (out[TARGET] >= p90_cutoff).astype(int)
    out["proba_premium_07_router"] = np.round(clf_res["router_test_proba"], 5)
    out["pred_premium_07_router"] = clf_res["router_test_pred"]

    preds_path = processed_dir / "rentals_test_refined_predictions.csv"
    out.to_csv(preds_path, index=False)

    manifest = {
        "cluster_regression_winners": reg_res["cluster_winners_df"].to_dict(orient="records"),
        "global_regression_test": reg_res["global_comparison_test_df"].to_dict(orient="records"),
        "cluster_classification_winners": clf_res["cluster_clf_summary_df"].to_dict(orient="records"),
        "global_classification_test": clf_res["global_clf_test_df"].to_dict(orient="records"),
        "c0_models_test": reg_res["c0_models_test_df"].to_dict(orient="records"),
        "cluster_drivers": reg_res["cluster_drivers"],
        "business_opportunities_test": {
            "pct_below_15_05": round(100.0 * float((out["err_pct_05"] < -15).mean()), 2),
            "pct_below_15_07": round(100.0 * float((out["err_pct_07"] < -15).mean()), 2),
            "pct_above_15_05": round(100.0 * float((out["err_pct_05"] > 15).mean()), 2),
            "pct_above_15_07": round(100.0 * float((out["err_pct_07"] > 15).mean()), 2),
        },
    }
    manifest_path = processed_dir / "refinement_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"predictions_test": preds_path, "manifest": manifest_path}
