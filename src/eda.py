"""Funciones estadísticas, auditoría de calidad y proyecciones 2D para EDA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    BOOL_COLS,
    CONTINUOUS_COLS,
    DISCRETE_COLS,
    ID_COLS,
    LEAKAGE_COLS,
    NOMINAL_COLS,
    ORDINAL_COLS,
    RENOVATION_ORDER,
    SEED,
    TARGET,
    TEMPORAL_COLS,
)

DISGUISED_MISSING_TOKENS = {"", "na", "n/a", "#na", "null", "none", "ninguno", "nan"}


def build_variable_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica cada columna según su tipo analítico y su rol en el flujo."""
    role_map = {
        "id": "Identificador (solo trazabilidad)",
        "date_posted": "Temporal (deriva year_month)",
        "monthly_rent_rub": "TARGET principal",
        "rent_per_sqm": "FUGA directa del target (excluir)",
        "district": "Join mensual / alta cardinalidad",
        "metro_station": "Join metro / alta cardinalidad",
    }

    def infer_kind(col: str) -> str:
        if col in ID_COLS:
            return "Identificador"
        if col in LEAKAGE_COLS:
            return "Numérica continua (fuga)"
        if col in TEMPORAL_COLS:
            return "Temporal"
        if col in BOOL_COLS:
            return "Booleana"
        if col in ORDINAL_COLS:
            return "Ordinal"
        if col in NOMINAL_COLS:
            return "Categórica nominal"
        if col in DISCRETE_COLS:
            return "Numérica discreta"
        if col in CONTINUOUS_COLS:
            return "Numérica continua"
        return "Derivada"

    rows = []
    for col in df.columns:
        s = df[col]
        rows.append(
            {
                "columna": col,
                "tipo_analitico": infer_kind(col),
                "dtype": str(s.dtype),
                "n_nulos": int(s.isna().sum()),
                "pct_nulos": round(100.0 * float(s.isna().mean()), 3),
                "n_unicos": int(s.nunique()),
                "ejemplo": str(s.dropna().iloc[0]) if s.notna().any() else "NaN",
                "rol_previsto": role_map.get(col, "Candidata a análisis/modelado"),
            }
        )
    return pd.DataFrame(rows)


def audit_data_quality(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Paso 1 ('Encontrar la suciedad'): audita calidad sin mutar los datos."""
    date_dt = pd.to_datetime(df["date_posted"], errors="coerce")
    str_cols = list(df.select_dtypes(include=["object", "str", "string"]).columns)

    disguised_hits = 0
    coercion_rows = []
    case_diff_cols = []
    for col in str_cols:
        s_str = df[col].astype(str).str.strip()
        disguised_hits += int(s_str.str.lower().isin(DISGUISED_MISSING_TOKENS).sum())
        if s_str.nunique() != s_str.str.lower().nunique():
            case_diff_cols.append(col)
        coercion_rows.append(
            {
                "columna": col,
                "pct_convertible_numero": round(
                    100.0 * float(pd.to_numeric(df[col], errors="coerce").notna().mean()), 2
                ),
            }
        )

    dup_df = pd.DataFrame(
        [
            {"variante": "Filas idénticas completas", "filas": int(df.duplicated().sum())},
            {
                "variante": "Iguales sin considerar id",
                "filas": int(df.duplicated(subset=[c for c in df.columns if c != "id"]).sum()),
            },
            {"variante": "ID repetido", "filas": int(df.duplicated(subset=["id"]).sum())},
            {
                "variante": "Clave de negocio (district, total_area, rooms, rent, date)",
                "filas": int(
                    df.duplicated(
                        subset=["district", "total_area", "rooms", TARGET, "date_posted"]
                    ).sum()
                ),
            },
        ]
    )

    pre_construction = df[date_dt.dt.year < df["building_year"]].copy()
    leak_diff = (df["rent_per_sqm"] - (df[TARGET] / df["total_area"])).abs()

    checks = [
        ("Nulos explícitos (NaN)", int(df.isna().sum().sum()), "Sin huecos en crudo"),
        ("Nulos disfrazados en texto ('', NA, null...)", disguised_hits, "Ninguno detectado"),
        ("Filas duplicadas exactas", int(df.duplicated().sum()), "Sin duplicados exactos"),
        ("Columnas texto con diferencias solo case/espacios", len(case_diff_cols), "Strings consistentes"),
        ("floor > total_floors", int((df["floor"] > df["total_floors"]).sum()), "Regla física de edificio"),
        ("floor < 1 o total_floors < 1", int(((df["floor"] < 1) | (df["total_floors"] < 1)).sum()), "Regla física"),
        ("total_area <= 0 o alquiler <= 0", int(((df["total_area"] <= 0) | (df[TARGET] <= 0)).sum()), "Regla de negocio"),
        ("date_posted.year < building_year", len(pre_construction), "Se omite marcado: deptos listos para alquiler ese año"),
        ("distancias negativas (metro o centro)", int(((df["metro_distance_min"] < 0) | (df["to_center_km"] < 0)).sum()), "Regla métrica"),
        ("metro_distance_min == 0", int((df["metro_distance_min"] == 0).sum()), "Inmuebles junto a la estación"),
        ("lat/lon fuera de Moscú [55-56.2, 36.5-38]", int((~df["lat"].between(55.0, 56.2) | ~df["lon"].between(36.5, 38.0)).sum()), "Coordenadas válidas"),
        ("rent_per_sqm ≈ monthly_rent_rub / total_area (|diff|<=5 RUB/m²)", int((leak_diff <= 5.0).sum()), f"Fuga directa del target (max diff={leak_diff.max():.2f})"),
    ]

    summary_df = pd.DataFrame(checks, columns=["chequeo", "casos", "lectura"])
    details = {
        "duplicates": dup_df,
        "numeric_coercion": pd.DataFrame(coercion_rows),
        "pre_construction": pre_construction,
    }
    return summary_df, details


def _skew_label(val: float) -> str:
    a = abs(val)
    if a <= 0.5:
        return "simétrico"
    if a <= 1.0:
        return "sesgo moderado"
    return "muy sesgado"


def univariate_numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Estadísticos univariados completos (tendencia central, dispersión, percentiles y Jarque-Bera)."""
    rows = []
    for col in cols:
        s = df[col].dropna()
        arr = s.to_numpy(dtype=float)
        jb = stats.jarque_bera(arr)
        mode_vals = s.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        skew_val = float(stats.skew(arr))
        rows.append(
            {
                "variable": col,
                "n": len(arr),
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
                "mode": mode_val,
                "std": float(np.std(arr, ddof=1)),
                "var": float(np.var(arr, ddof=1)),
                "min": float(np.min(arr)),
                "p10": float(np.percentile(arr, 10)),
                "q25": q1,
                "q75": q3,
                "p90": float(np.percentile(arr, 90)),
                "max": float(np.max(arr)),
                "rango": float(np.max(arr) - np.min(arr)),
                "iqr": q3 - q1,
                "skew": skew_val,
                "lectura_skew": _skew_label(skew_val),
                "kurtosis": float(stats.kurtosis(arr)),
                "jb_stat": float(jb.statistic),
                "jb_pvalue": float(jb.pvalue),
            }
        )
    return pd.DataFrame(rows).set_index("variable")


def bivariate_numeric_correlations(
    df: pd.DataFrame, cols: list[str], target: str, log_target: str
) -> pd.DataFrame:
    """Evalúa asociación lineal (Pearson) y monotónica (Spearman) con p-valores."""
    rows = []
    for col in cols:
        valid = df[[col, target, log_target]].dropna()
        x = valid[col].to_numpy(dtype=float)
        y = valid[target].to_numpy(dtype=float)
        yl = valid[log_target].to_numpy(dtype=float)
        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)
        pr_l, pp_l = stats.pearsonr(x, yl)
        sr_l, sp_l = stats.spearmanr(x, yl)
        rows.append(
            {
                "variable": col,
                "pearson_target": pr,
                "p_pearson": pp,
                "spearman_target": sr,
                "p_spearman": sp,
                "pearson_log_target": pr_l,
                "p_pearson_log": pp_l,
                "spearman_log_target": sr_l,
                "delta_abs_spearman_pearson": abs(sr) - abs(pr),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("spearman_target", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )


def correlation_pairs_comparison(
    df: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calcula matrices Pearson y Spearman y compara pares únicos para detectar no linealidad."""
    sub = df[cols].astype(float)
    corr_pearson = sub.corr(method="pearson")
    corr_spearman = sub.corr(method="spearman")

    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            r_p = float(corr_pearson.loc[c1, c2])
            r_s = float(corr_spearman.loc[c1, c2])
            rows.append(
                {
                    "var_a": c1,
                    "var_b": c2,
                    "pearson_r": r_p,
                    "spearman_rho": r_s,
                    "abs_pearson": abs(r_p),
                    "abs_spearman": abs(r_s),
                    "diff_abs_spearman_pearson": abs(r_s) - abs(r_p),
                    "max_abs": max(abs(r_p), abs(r_s)),
                }
            )
    pairs_df = (
        pd.DataFrame(rows)
        .sort_values("max_abs", ascending=False)
        .reset_index(drop=True)
    )
    return corr_pearson, corr_spearman, pairs_df


def categorical_group_summary(
    df: pd.DataFrame, cat_col: str, target: str
) -> pd.DataFrame:
    """Resumen bivariado de variable categórica/discreta frente a un target numérico."""
    return (
        df.groupby(cat_col, observed=True)[target]
        .agg(["count", "mean", "median", "std"])
        .sort_values("mean", ascending=False)
    )


def ordinal_step_analysis(
    df: pd.DataFrame, col: str, target: str, order: list[Any] | None = None
) -> pd.DataFrame:
    """Analiza medias por nivel ordinal y saltos consecutivos para evaluar equidistancia."""
    if order is None and col == "renovation":
        order = RENOVATION_ORDER
    grp = df.groupby(col, observed=True)[target].agg(["count", "mean", "median", "std"])
    if order is not None:
        grp = grp.reindex([o for o in order if o in grp.index])
    else:
        grp = grp.sort_index()
    grp["salto_media"] = grp["mean"].diff()
    grp["salto_mediana"] = grp["median"].diff()
    return grp


def preliminary_vif(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Calcula VIF y Tolerancia (1/VIF) preliminares añadiendo constante."""
    x_df = df[cols].dropna().astype(float)
    x_mat = np.column_stack([np.ones(len(x_df)), x_df.to_numpy()])
    rows = []
    for idx, col in enumerate(cols, start=1):
        vif_val = float(variance_inflation_factor(x_mat, idx))
        rows.append(
            {
                "variable": col,
                "VIF": vif_val,
                "Tolerancia": 1.0 / vif_val if vif_val > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def hopkins_statistic(
    X: np.ndarray | pd.DataFrame, sample_size: int = 1000, seed: int = SEED
) -> float:
    """Estima el estadístico de Hopkins H en (0, 1) sobre matriz ya escalada.

    Usa suma de distancias euclídeas al vecino más cercano (exponente 1) para evitar
    desbordamiento numérico en espacios con muchas dimensiones:
    H ~= 0.5 sugiere datos aleatorios uniformes; H -> 1.0 indica fuerte tendencia a agruparse.
    """
    arr = np.asarray(X, dtype=float)
    n, d = arr.shape
    m = min(sample_size, max(10, n // 10))
    rng = np.random.default_rng(seed)

    sample_idx = rng.choice(n, size=m, replace=False)
    x_sample = arr[sample_idx]
    mins, maxs = arr.min(axis=0), arr.max(axis=0)
    u_sample = rng.uniform(low=mins, high=maxs, size=(m, d))

    nn = NearestNeighbors(n_neighbors=2).fit(arr)
    w_dists, _ = nn.kneighbors(x_sample, n_neighbors=2)
    u_dists, _ = nn.kneighbors(u_sample, n_neighbors=1)

    w_sum = float(w_dists[:, 1].sum())
    u_sum = float(u_dists[:, 0].sum())
    denom = u_sum + w_sum
    return float(u_sum / denom) if denom > 0 else 0.5


def prepare_clustering_feature_spaces(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Construye 3 espacios candidatos estandarizados (sin target ni fugas) para comparar en 2D."""
    base_num = pd.DataFrame(
        {
            "log_area": np.log1p(df["total_area"]),
            "log_center": np.log1p(df["to_center_km"]),
            "log_metro": np.log1p(df["metro_distance_min"]),
            "floor_ratio": df["floor"] / df["total_floors"],
            "building_age": df["building_age_at_post"].astype(float),
        },
        index=df.index,
    )
    geo_num = base_num.copy()
    geo_num["lat"] = df["lat"].astype(float)
    geo_num["lon"] = df["lon"].astype(float)

    cat_part = pd.concat(
        [
            df[["furnished", "pets_allowed"]].astype(float),
            df[["deposit_months"]].astype(float),
            pd.get_dummies(
                df[["rooms", "building_type", "renovation", "okrug"]].astype(str),
                drop_first=False,
                dtype=float,
            ),
        ],
        axis=1,
    )
    mixed_full = pd.concat([geo_num, cat_part], axis=1)

    spaces: dict[str, pd.DataFrame] = {}
    for name, mat in [
        ("A_estructural_espacial", base_num),
        ("B_con_lat_lon", geo_num),
        ("C_con_categoricas_onehot", mixed_full),
    ]:
        scaled = StandardScaler().fit_transform(mat.to_numpy(dtype=float))
        spaces[name] = pd.DataFrame(scaled, columns=mat.columns, index=df.index)
    return spaces
