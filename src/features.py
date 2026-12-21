"""Pipeline de Feature Engineering (Extraction -> Transformation -> Selection)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import LOG_TARGET, PROCESSED_DIR, RENOVATION_ORDER, SEED, TARGET

CAT_MODEL_COLS = ["rooms", "building_type", "renovation", "okrug", "metro_line"]
HIGH_CARDINALITY_COLS = ["district", "metro_station"]
TARGET_PROXY_CTX_COLS = [
    "rental_price_per_sqm_monthly",
    "secondary_price_per_sqm",
    "newbuild_price_per_sqm",
]
CORE_Z_SRC = ["log_area", "log_center", "log_metro"]
SUPERVISED_Z_SRC = [
    "log_area",
    "log_center",
    "log_metro",
    "floor_ratio",
    "building_age_at_post",
    "year_posted",
    "month_sin",
    "month_cos",
    "cbr_key_rate_pct",
    "station_age",
]
CLUSTER_Z_EXTRA = ["lat", "lon"]
CONTROL_UNSCALED_COLS = ["deposit_months", "furnished", "pets_allowed"]
CLUSTER_COLS_A = [
    "log_area_z",
    "log_center_z",
    "log_metro_z",
    "floor_ratio_z",
    "building_age_at_post_z",
]
CLUSTER_COLS_B = [*CLUSTER_COLS_A, "lat_z", "lon_z"]
RENT_SEGMENT_LABELS = ["Bajo", "Medio", "Alto"]


def extract_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extraction fila a fila sin parámetros aprendidos de la distribución."""
    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out["date_posted"]):
        out["date_posted"] = pd.to_datetime(out["date_posted"], errors="raise")

    out["log_area"] = np.log1p(out["total_area"])
    out["log_center"] = np.log1p(out["to_center_km"])
    out["log_metro"] = np.log1p(out["metro_distance_min"])
    out["floor_ratio"] = out["floor"] / out["total_floors"]

    out["year_posted"] = out["date_posted"].dt.year.astype("int16")
    month = out["date_posted"].dt.month
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    out["building_age_at_post"] = (out["year_posted"] - out["building_year"]).astype("int16")
    out["station_age"] = (2026 - out["year_opened"]).astype("int16")
    return out


def _cv_metrics(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> dict[str, float]:
    """Calcula R² promedio, RMSE promedio y error estándar (SE) en 5-fold CV."""
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv_out = cross_validate(
        LinearRegression(),
        X,
        y,
        cv=kf,
        scoring={"r2": "r2", "neg_rmse": "neg_root_mean_squared_error"},
    )
    rmses = -cv_out["test_neg_rmse"]
    return {
        "CV_R2": float(cv_out["test_r2"].mean()),
        "CV_RMSE": float(rmses.mean()),
        "CV_RMSE_SE": float(rmses.std(ddof=1) / np.sqrt(len(rmses))),
    }


def _cv_r2(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> float:
    return _cv_metrics(X, y, seed=seed)["CV_R2"]


def audit_numeric_functional_forms(
    train_df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compara cruda, log1p y sqrt en continuas con cola y audita proxies distritales."""
    transforms = {
        "cruda": lambda s: s.astype(float),
        "log1p": np.log1p,
        "sqrt": np.sqrt,
    }
    univar_rows = []
    for col in ["total_area", "to_center_km", "metro_distance_min"]:
        row: dict[str, Any] = {"variable": col}
        for fname, fn in transforms.items():
            vals = fn(train_df[col])
            row[f"skew_{fname}"] = round(float(stats.skew(vals)), 3)
            row[f"r_{fname}"] = round(float(vals.corr(train_df[LOG_TARGET])), 4)
        univar_rows.append(row)

    def _num_frame(area: str = "log1p", center: str = "log1p", metro: str = "log1p") -> pd.DataFrame:
        return pd.DataFrame(
            {
                "area": transforms[area](train_df["total_area"]),
                "center": transforms[center](train_df["to_center_km"]),
                "metro": transforms[metro](train_df["metro_distance_min"]),
                "deposit": train_df["deposit_months"].astype(float),
            },
            index=train_df.index,
        )

    configs = [
        ("area log1p | centro log1p | metro log1p", _num_frame("log1p", "log1p", "log1p")),
        ("area log1p | centro sqrt | metro sqrt", _num_frame("log1p", "sqrt", "sqrt")),
        ("area cruda | centro sqrt | metro sqrt", _num_frame("cruda", "sqrt", "sqrt")),
        ("area cruda | centro cruda | metro cruda", _num_frame("cruda", "cruda", "cruda")),
        ("solo centro log1p (sin metro)", _num_frame().drop(columns=["metro"])),
        ("solo metro log1p (sin centro)", _num_frame().drop(columns=["center"])),
    ]
    cv_df = pd.DataFrame(
        [
            {"configuracion": label, "CV_R2": round(_cv_r2(mat, train_df[LOG_TARGET], seed=seed), 5)}
            for label, mat in configs
        ]
    )

    sec_ratio = train_df["secondary_price_per_sqm"] / train_df["rental_price_per_sqm_monthly"]
    new_ratio = train_df["newbuild_price_per_sqm"] / train_df["rental_price_per_sqm_monthly"]
    proxy_audit = pd.DataFrame(
        [
            {
                "variable_contexto": "secondary_price_per_sqm",
                "corr_con_rental_distrital": round(
                    float(train_df["secondary_price_per_sqm"].corr(train_df["rental_price_per_sqm_monthly"])),
                    6,
                ),
                "ratio_medio_sobre_alquiler_m2": round(float(sec_ratio.mean()), 2),
                "ratio_std": round(float(sec_ratio.std()), 4),
                "decision": "Excluir (múltiplo exacto ~240x del agregado distrital del target)",
            },
            {
                "variable_contexto": "newbuild_price_per_sqm",
                "corr_con_rental_distrital": round(
                    float(train_df["newbuild_price_per_sqm"].corr(train_df["rental_price_per_sqm_monthly"])),
                    6,
                ),
                "ratio_medio_sobre_alquiler_m2": round(float(new_ratio.mean()), 2),
                "ratio_std": round(float(new_ratio.std()), 4),
                "decision": "Excluir (colineal ~0.998 con agregado distrital del target)",
            },
            {
                "variable_contexto": "rental_price_per_sqm_monthly",
                "corr_con_rental_distrital": 1.0,
                "ratio_medio_sobre_alquiler_m2": 1.0,
                "ratio_std": 0.0,
                "decision": "Excluir (agregado distrital directo del target)",
            },
        ]
    )
    return pd.DataFrame(univar_rows), cv_df, proxy_audit


def _fit_majority_onehot(
    train_df: pd.DataFrame,
) -> tuple[OneHotEncoder, dict[str, str], pd.DataFrame]:
    bases = {c: str(train_df[c].mode().iloc[0]) for c in CAT_MODEL_COLS}
    enc = OneHotEncoder(
        handle_unknown="ignore",
        drop=[bases[c] for c in CAT_MODEL_COLS],
        sparse_output=False,
    ).fit(train_df[CAT_MODEL_COLS].astype(str))
    dum_cols = list(enc.get_feature_names_out(CAT_MODEL_COLS))
    dum_tr = pd.DataFrame(
        enc.transform(train_df[CAT_MODEL_COLS].astype(str)),
        columns=dum_cols,
        index=train_df.index,
    )
    return enc, bases, dum_tr


def audit_categorical_encodings(
    train_df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evalúa saltos de log_rent en rooms/renovation y compara One-Hot k-1 vs ordinal/numérica."""
    step_rows = []
    for col, order in [
        ("rooms", sorted(train_df["rooms"].unique())),
        ("renovation", RENOVATION_ORDER),
    ]:
        grp = train_df.groupby(col, observed=True)[LOG_TARGET].agg(["count", "mean"]).reindex(order)
        grp["salto_vs_anterior"] = grp["mean"].diff()
        for lvl, r in grp.iterrows():
            step_rows.append(
                {
                    "variable": col,
                    "nivel": str(lvl),
                    "n_train": int(r["count"]),
                    "media_log_rent": round(float(r["mean"]), 4),
                    "salto_vs_anterior": None if pd.isna(r["salto_vs_anterior"]) else round(float(r["salto_vs_anterior"]), 4),
                }
            )

    _, _, dum_tr = _fit_majority_onehot(train_df)

    def _build_enc_mat(ren_mode: str = "onehot", rooms_mode: str = "onehot") -> pd.DataFrame:
        mat = train_df[[*CORE_Z_SRC, *CONTROL_UNSCALED_COLS]].astype(float).copy()
        if ren_mode == "ordinal":
            ord_map = {k: float(i) for i, k in enumerate(RENOVATION_ORDER)}
            mat["renovation_ord"] = train_df["renovation"].astype(str).map(ord_map)
        else:
            ren_cols = [c for c in dum_tr.columns if c.startswith("renovation_")]
            mat = pd.concat([mat, dum_tr[ren_cols]], axis=1)
        if rooms_mode == "numeric":
            mat["rooms_num"] = train_df["rooms"].astype(float)
        else:
            rm_cols = [c for c in dum_tr.columns if c.startswith("rooms_")]
            mat = pd.concat([mat, dum_tr[rm_cols]], axis=1)
        other_cols = [c for c in dum_tr.columns if not c.startswith(("renovation_", "rooms_"))]
        return pd.concat([mat, dum_tr[other_cols]], axis=1)

    cv_variants = [
        ("renovation one-hot + rooms one-hot", "onehot", "onehot"),
        ("renovation ordinal + rooms one-hot", "ordinal", "onehot"),
        ("renovation one-hot + rooms numérica", "onehot", "numeric"),
    ]
    cv_rows = []
    for label, rm, rms in cv_variants:
        mat = _build_enc_mat(rm, rms)
        cv_rows.append(
            {
                "codificacion": label,
                "p": int(mat.shape[1]),
                "CV_R2": round(_cv_r2(mat, train_df[LOG_TARGET], seed=seed), 5),
            }
        )
    return pd.DataFrame(step_rows), pd.DataFrame(cv_rows)


def _compute_vifs(X: pd.DataFrame) -> pd.Series:
    M = sm.add_constant(X.astype(float), has_constant="add")
    vals = [variance_inflation_factor(M.to_numpy(), i) for i in range(M.shape[1])]
    return pd.Series(vals, index=M.columns).drop("const").sort_values(ascending=False)


def fit_transform_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = SEED
) -> dict[str, Any]:
    """Ajusta codificadores, escalado y discretización SOLO en train; selecciona matriz final."""
    tr = extract_candidate_features(train_df)
    te = extract_candidate_features(test_df)

    # One-Hot k-1 con categoría mayoritaria de train como base
    enc, bases, dum_tr = _fit_majority_onehot(tr)
    dum_cols = list(dum_tr.columns)
    dum_te = pd.DataFrame(enc.transform(te[CAT_MODEL_COLS].astype(str)), columns=dum_cols, index=te.index)

    # Estandarización ajustada exclusivamente en train (supervisado + lat/lon para clustering B)
    scale_cols = [*SUPERVISED_Z_SRC, *CLUSTER_Z_EXTRA]
    scaler = StandardScaler().fit(tr[scale_cols])
    z_names = [f"{c}_z" for c in scale_cols]
    z_tr = pd.DataFrame(scaler.transform(tr[scale_cols]), columns=z_names, index=tr.index)
    z_te = pd.DataFrame(scaler.transform(te[scale_cols]), columns=z_names, index=te.index)

    global_means = pd.concat([tr[scale_cols], te[scale_cols]]).mean().to_numpy()
    scaler_audit = pd.DataFrame(
        {
            "media_train_usada": scaler.mean_,
            "desvio_train_usado": scaler.scale_,
            "media_global_no_usada": global_means,
        },
        index=scale_cols,
    )

    # Discretización del target auxiliar en terciles (Bajo/Medio/Alto) usando SOLO train
    q_edges = np.quantile(tr[TARGET], [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    bins = [-np.inf, float(q_edges[1]), float(q_edges[2]), np.inf]
    tr["rent_segment"] = pd.cut(tr[TARGET], bins=bins, labels=RENT_SEGMENT_LABELS).astype(str)
    te["rent_segment"] = pd.cut(te[TARGET], bins=bins, labels=RENT_SEGMENT_LABELS).astype(str)

    # Diagnóstico evolutivo del pool candidato (CV R², CV RMSE ± 1 SE, Adj R², AIC y BIC)
    # Nota: evalúa capacidad informativa por bloque sin elegir aquí la complejidad final óptima.
    features_core_38 = [f"{c}_z" for c in CORE_Z_SRC] + CONTROL_UNSCALED_COLS + dum_cols
    features_supervised = [f"{c}_z" for c in SUPERVISED_Z_SRC] + CONTROL_UNSCALED_COLS + dum_cols

    X_core = pd.concat([z_tr[[f"{c}_z" for c in CORE_Z_SRC]], tr[CONTROL_UNSCALED_COLS], dum_tr], axis=1)[features_core_38]
    X_struct = pd.concat([X_core, z_tr[["floor_ratio_z", "building_age_at_post_z"]]], axis=1)
    X_temp = pd.concat([X_struct, z_tr[["year_posted_z", "month_sin_z", "month_cos_z"]]], axis=1)
    X_sup = pd.concat([z_tr[[f"{c}_z" for c in SUPERVISED_Z_SRC]], tr[CONTROL_UNSCALED_COLS], dum_tr], axis=1)[features_supervised]

    stages = [
        ("Núcleo base (área, distancias, controles + 32 dummies)", X_core),
        ("+ Estructura inmueble (floor_ratio, building_age_at_post)", X_struct),
        ("+ Temporalidad (year_posted, month_sin, month_cos)", X_temp),
        ("+ Contexto sin fuga (cbr_key_rate_pct, station_age) -> POOL FINAL", X_sup),
    ]
    prog_rows = []
    ols_check = None
    for stage_label, X_mat in stages:
        cv_m = _cv_metrics(X_mat, tr[LOG_TARGET], seed=seed)
        ols_fit = sm.OLS(tr[LOG_TARGET], sm.add_constant(X_mat.astype(float), has_constant="add")).fit()
        ols_check = ols_fit
        prog_rows.append(
            {
                "etapa_pool": stage_label,
                "p": int(X_mat.shape[1]),
                "CV_R2": round(cv_m["CV_R2"], 5),
                "CV_RMSE": round(cv_m["CV_RMSE"], 5),
                "CV_RMSE_SE": round(cv_m["CV_RMSE_SE"], 5),
                "Adj_R2": round(float(ols_fit.rsquared_adj), 5),
                "AIC": round(float(ols_fit.aic), 1),
                "BIC": round(float(ols_fit.bic), 1),
            }
        )
    selection_progression = pd.DataFrame(prog_rows)

    vifs = _compute_vifs(X_sup)

    # Ensamblado limpio eliminando las 3 columnas de precios distritales proxy del target
    drop_ctx = [c for c in TARGET_PROXY_CTX_COLS if c in tr.columns]
    tr_base = tr.drop(columns=drop_ctx)
    te_base = te.drop(columns=drop_ctx)

    train_fe = pd.concat([tr_base, z_tr, dum_tr], axis=1)
    test_fe = pd.concat([te_base, z_te, dum_te], axis=1)

    manifest = {
        "n_train": int(len(train_fe)),
        "n_test": int(len(test_fe)),
        "features_core_38": features_core_38,
        "features_supervised": features_supervised,
        "cluster_features_a": CLUSTER_COLS_A,
        "cluster_features_b": CLUSTER_COLS_B,
        "categorical_bases_train": bases,
        "excluded_high_cardinality": HIGH_CARDINALITY_COLS,
        "excluded_target_or_proxies": [TARGET, LOG_TARGET, "rent_segment", "rent_per_sqm", *TARGET_PROXY_CTX_COLS],
        "rent_tercile_cutoffs_train": [round(float(q_edges[1]), 2), round(float(q_edges[2]), 2)],
        "supervised_cv_r2": round(float(selection_progression.iloc[-1]["CV_R2"]), 5),
        "supervised_cv_rmse": round(float(selection_progression.iloc[-1]["CV_RMSE"]), 5),
        "supervised_cv_rmse_se": round(float(selection_progression.iloc[-1]["CV_RMSE_SE"]), 5),
        "supervised_adj_r2_train": round(float(ols_check.rsquared_adj), 5),
        "supervised_bic_train": round(float(ols_check.bic), 1),
        "max_vif_train": round(float(vifs.max()), 3),
    }

    return {
        "train_fe": train_fe,
        "test_fe": test_fe,
        "scaler_audit": scaler_audit,
        "selection_progression": selection_progression,
        "vifs": vifs,
        "manifest": manifest,
    }


def save_fe_artifacts(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    manifest: dict[str, Any],
    out_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Exporta matrices de features (train/test) y manifiesto de contratos en data/processed/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train_fe": out_dir / "rentals_train_fe.csv",
        "test_fe": out_dir / "rentals_test_fe.csv",
        "manifest": out_dir / "features_manifest.json",
    }
    train_fe.to_csv(paths["train_fe"], index=False)
    test_fe.to_csv(paths["test_fe"], index=False)
    paths["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return paths
