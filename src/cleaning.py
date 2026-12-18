"""Pipeline automatizado de limpieza de datos en 3 pasos para alquileres."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    LOG_TARGET,
    OKRUG_MACRO_MAP,
    PROCESSED_DIR,
    RENOVATION_ORDER,
    SEED,
    TARGET,
)
from src.data import haversine_km, load_metro, load_monthly, load_rentals
from src.eda import DISGUISED_MISSING_TOKENS

TEXT_CLEAN_COLS = [
    "district",
    "okrug",
    "building_type",
    "renovation",
    "metro_station",
    "metro_line",
]
MODEL_CAT_COLS = ["rooms", "building_type", "renovation", "okrug", "metro_line"]
MODEL_NUM_AUDIT_COLS = [TARGET, "total_area", "metro_distance_min", "to_center_km"]


def find_dirt_report(
    rentals: pd.DataFrame,
    monthly: pd.DataFrame | None = None,
    metro: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Paso 1 ('Encontrar la suciedad'): diagnostica sin mutar el DataFrame crudo."""
    date_dt = pd.to_datetime(rentals["date_posted"], errors="coerce")
    str_cols = list(rentals.select_dtypes(include=["object", "str", "string"]).columns)

    disguised_hits = 0
    case_space_cols = 0
    coercion_rows = []
    for col in str_cols:
        raw_s = rentals[col].astype(str)
        stripped = raw_s.str.strip()
        disguised_hits += int(stripped.str.lower().isin(DISGUISED_MISSING_TOKENS).sum())
        if stripped.nunique() != raw_s.nunique() or stripped.nunique() != stripped.str.lower().nunique():
            case_space_cols += 1
        coercion_rows.append(
            {
                "columna": col,
                "pct_convertible_numero": round(
                    100.0 * float(pd.to_numeric(rentals[col], errors="coerce").notna().mean()), 2
                ),
            }
        )

    const_cols = [c for c in rentals.columns if rentals[c].nunique(dropna=False) <= 1]
    leak_diff = (rentals["rent_per_sqm"] - (rentals[TARGET] / rentals["total_area"])).abs()
    pre_delivery = rentals[date_dt.dt.year < rentals["building_year"]]

    bad_domain = {
        "floor > total_floors": int((rentals["floor"] > rentals["total_floors"]).sum()),
        "floor < 1 o total_floors < 1": int(
            ((rentals["floor"] < 1) | (rentals["total_floors"] < 1)).sum()
        ),
        "total_area <= 0 o alquiler <= 0": int(
            ((rentals["total_area"] <= 0) | (rentals[TARGET] <= 0)).sum()
        ),
        "rooms fuera de {1..4}": int((~rentals["rooms"].isin([1, 2, 3, 4])).sum()),
        "deposit_months fuera de {0..2}": int((~rentals["deposit_months"].isin([0, 1, 2])).sum()),
        "building_year < 1800 o > 2024": int(
            ((rentals["building_year"] < 1800) | (rentals["building_year"] > 2024)).sum()
        ),
        "distancias negativas": int(
            ((rentals["metro_distance_min"] < 0) | (rentals["to_center_km"] < 0)).sum()
        ),
        "lat/lon fuera de Moscú [55-56.2, 36.5-38]": int(
            (~rentals["lat"].between(55.0, 56.2) | ~rentals["lon"].between(36.5, 38.0)).sum()
        ),
    }

    dup_df = pd.DataFrame(
        [
            {"variante": "Filas idénticas completas", "filas": int(rentals.duplicated().sum())},
            {
                "variante": "Iguales sin considerar id",
                "filas": int(rentals.duplicated(subset=[c for c in rentals.columns if c != "id"]).sum()),
            },
            {"variante": "ID repetido", "filas": int(rentals.duplicated(subset=["id"]).sum())},
            {
                "variante": "Clave de negocio (district, total_area, rooms, rent, date)",
                "filas": int(
                    rentals.duplicated(
                        subset=["district", "total_area", "rooms", TARGET, "date_posted"]
                    ).sum()
                ),
            },
        ]
    )

    structural_district_conflict = int((rentals.groupby("district")["okrug"].nunique() > 1).sum())
    structural_metro_conflict = int((rentals.groupby("metro_station")["metro_line"].nunique() > 1).sum())

    findings = [
        ("Nulos explícitos (NaN)", int(rentals.isna().sum().sum()), "Sin valores faltantes; se prepara red de seguridad en split"),
        ("Nulos disfrazados ('', NA, null, inf...)", disguised_hits, "Ningún token disfrazado detectado"),
        ("Columnas constantes (varianza cero)", len(const_cols), "Todas las columnas aportan variación"),
        ("Strings con diferencias de case o espacios", case_space_cols, "Se aplica strip() preventivo en Paso 2"),
        ("Duplicados en cualquiera de las 4 claves", int(dup_df["filas"].sum()), "0 duplicados: no se eliminan filas"),
        ("Conflictos estructurales district->okrug / estación->línea", structural_district_conflict + structural_metro_conflict, "Relaciones jerárquicas 1-a-1 limpias"),
        ("Reglas físicas o de dominio imposibles", sum(bad_domain.values()), "0 registros imposibles en 8 reglas validadas"),
        ("Publicados antes de building_year", len(pre_delivery), "Se omite marcado: unidades próximas a entrega listas ese año"),
        ("Fuga directa en rent_per_sqm", int((leak_diff <= 5.0).sum()), f"Deriva de alquiler/m² (max diff={leak_diff.max():.2f}): eliminar en Paso 2"),
    ]

    if monthly is not None and metro is not None:
        monthly_nans = int(monthly.isna().sum().sum())
        ym_nan = sorted(
            monthly.loc[monthly["secondary_mom_change_pct"].isna(), "year_month"].unique()
        )
        findings.append(
            (
                "Nulos en tabla de contexto mensual (MoM%)",
                monthly_nans,
                f"Solo en {ym_nan}; rentals inicia en {rentals['date_posted'].min()[:7]}",
            )
        )

    summary_df = pd.DataFrame(findings, columns=["problema_auditado", "casos", "decision_paso_2"])
    domain_df = pd.DataFrame(
        [{"regla": k, "violaciones": v} for k, v in bad_domain.items()]
    )
    return {
        "summary": summary_df,
        "duplicates": dup_df,
        "domain_rules": domain_df,
        "coercion": pd.DataFrame(coercion_rows),
    }


def _assert_domain_and_structure(df: pd.DataFrame) -> None:
    """Valida reglas físicas y jerarquías territoriales antes de avanzar."""
    invalid_mask = (
        (df["floor"] > df["total_floors"])
        | (df["floor"] < 1)
        | (df["total_floors"] < 1)
        | (df["total_area"] <= 0)
        | (df[TARGET] <= 0)
        | (~df["rooms"].isin([1, 2, 3, 4]))
        | (~df["deposit_months"].isin([0, 1, 2]))
        | (df["building_year"] < 1800)
        | (df["building_year"] > 2024)
        | (df["metro_distance_min"] < 0)
        | (df["to_center_km"] < 0)
        | (~df["lat"].between(55.0, 56.2))
        | (~df["lon"].between(36.5, 38.0))
    )
    if invalid_mask.any():
        raise ValueError(f"Se detectaron {int(invalid_mask.sum())} filas que violan reglas de dominio.")
    if (df.groupby("district")["okrug"].nunique() > 1).any():
        raise ValueError("Inconsistencia estructural: un district mapea a múltiples okrug.")
    if (df.groupby("metro_station")["metro_line"].nunique() > 1).any():
        raise ValueError("Inconsistencia estructural: una estación mapea a múltiples líneas.")


def scrub_rentals(
    rentals: pd.DataFrame | None = None,
    monthly: pd.DataFrame | None = None,
    metro: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Paso 2 ('Refregar la suciedad'): limpia tipos, texto, fuga y joins sin alterar filas válidas.

    Omite explícitamente cualquier marcado o exclusión sobre avisos con
    date_posted.year < building_year (unidades que estarán listas ese año).
    """
    raw = load_rentals() if rentals is None else rentals.copy()
    monthly = load_monthly() if monthly is None else monthly.copy()
    metro = load_metro() if metro is None else metro.copy()

    if raw.duplicated(subset=["id"]).any() or raw.duplicated().any():
        raise ValueError("Se detectaron filas duplicadas en crudo.")
    if monthly.duplicated(["district", "year_month"]).any():
        raise ValueError("Clave (district, year_month) duplicada en contexto mensual.")
    if metro.duplicated(["station_name"]).any():
        raise ValueError("Clave station_name duplicada en estaciones de metro.")

    _assert_domain_and_structure(raw)

    # Normalización preventiva de espacios en cadenas
    for col in ["id", "date_posted", *TEXT_CLEAN_COLS]:
        raw[col] = raw[col].astype(str).str.strip()

    # Eliminación de fuga directa del target
    clean = raw.drop(columns=["rent_per_sqm"]).copy()

    # Conversión estricta de tipos y columnas base derivadas para joins y diagnóstico
    clean["date_posted"] = pd.to_datetime(clean["date_posted"], errors="raise")
    clean["year_month"] = clean["date_posted"].dt.strftime("%Y-%m")
    for bool_col in ["furnished", "pets_allowed"]:
        clean[bool_col] = clean[bool_col].astype("int8")
    clean[LOG_TARGET] = np.log1p(clean[TARGET])
    clean["macro_region"] = clean["okrug"].map(OKRUG_MACRO_MAP).fillna("Otro")

    # Joins estructurales verificando 100% de match y preservación exacta de filas
    n0 = len(clean)
    joined = clean.merge(
        monthly,
        on=["district", "year_month"],
        how="left",
        suffixes=("", "_distmes"),
        indicator="_m1",
    )
    if len(joined) != n0 or (joined["_m1"] != "both").any():
        raise ValueError("El join distrital-mensual modificó filas o dejó registros sin match.")
    joined = joined.drop(columns=["_m1", "okrug_distmes"], errors="ignore")

    joined = joined.merge(
        metro,
        left_on="metro_station",
        right_on="station_name",
        how="left",
        suffixes=("", "_metro"),
        indicator="_m2",
    )
    if len(joined) != n0 or (joined["_m2"] != "both").any():
        raise ValueError("El join de metro modificó filas o dejó registros sin match.")
    if not (joined["metro_line"] == joined["line"]).all():
        raise ValueError("Discrepancia entre metro_line de rentals y line de metro_stations.")

    joined = joined.drop(columns=["_m2", "station_name", "line"]).rename(
        columns={
            "lat_metro": "station_lat",
            "lon_metro": "station_lon",
            "to_center_km_metro": "station_to_center_km",
        }
    )
    joined["dist_to_station_km"] = haversine_km(
        joined["lat"], joined["lon"], joined["station_lat"], joined["station_lon"]
    )

    if int(joined.isna().sum().sum()) != 0:
        raise ValueError("Quedaron valores faltantes inesperados tras los joins.")

    # Tipado categórico final (incluyendo ordinalidad de renovation)
    joined["renovation"] = pd.Categorical(
        joined["renovation"], categories=RENOVATION_ORDER, ordered=True
    )
    for cat_col in ["district", "okrug", "building_type", "metro_station", "metro_line", "macro_region", "rooms"]:
        joined[cat_col] = joined[cat_col].astype("category")

    return joined


def summarize_tail_extremes(
    df: pd.DataFrame, cols: list[str] = MODEL_NUM_AUDIT_COLS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Diagnostica colas extremas por cuantiles y segmento geográfico sin recortar."""
    q_table = (
        df[cols]
        .quantile([0.01, 0.50, 0.95, 0.99, 0.999, 1.0])
        .T.rename(
            columns={
                0.01: "p01",
                0.50: "mediana",
                0.95: "p95",
                0.99: "p99",
                0.999: "p99.9",
                1.0: "max",
            }
        )
    )
    segment_rows = []
    for col in cols:
        p99 = float(df[col].quantile(0.99))
        top_seg = df.loc[df[col] >= p99, "macro_region"].value_counts()
        dominant = str(top_seg.index[0])
        share = 100.0 * float(top_seg.iloc[0]) / float(top_seg.sum())
        segment_rows.append(
            {
                "variable": col,
                "umbral_p99": round(p99, 2),
                "casos_sobre_p99": int(top_seg.sum()),
                "macro_region_dominante": dominant,
                "pct_en_dominante": round(share, 1),
            }
        )
    return q_table, pd.DataFrame(segment_rows)


def split_and_fit_train_preprocessors(
    clean_df: pd.DataFrame,
    test_size: float = 0.20,
    seed: int = SEED,
) -> dict[str, Any]:
    """Divide 80/20 estratificado por okrug y ajusta transformadores de auditoría solo en train."""
    train_df, test_df = train_test_split(
        clean_df,
        test_size=test_size,
        random_state=seed,
        stratify=clean_df["okrug"],
    )
    train_df = train_df.copy()
    test_df = test_df.copy()

    # Red de seguridad contra nulos futuros: SimpleImputer ajustado únicamente en train
    num_audit_cols = [TARGET, "total_area", "metro_distance_min", "to_center_km"]
    imputer = SimpleImputer(strategy="median").fit(train_df[num_audit_cols])
    imputer_audit = pd.DataFrame(
        {
            "mediana_train_ajustada": pd.Series(imputer.statistics_, index=num_audit_cols),
            "mediana_global_no_usada": clean_df[num_audit_cols].median(),
        }
    )

    # Auditoría de cobertura de categorías en train vs test (sin categorías inéditas en test)
    cat_input_train = train_df[MODEL_CAT_COLS].astype(str)
    cat_input_test = test_df[MODEL_CAT_COLS].astype(str)
    ohe = OneHotEncoder(handle_unknown="error", drop="first", sparse_output=False).fit(
        cat_input_train
    )
    n_ohe_cols = int(ohe.transform(cat_input_test).shape[1])

    return {
        "train": train_df,
        "test": test_df,
        "imputer": imputer,
        "imputer_audit": imputer_audit,
        "n_ohe_cols_verified": n_ohe_cols,
    }


def rinse_and_verify(
    clean_df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame
) -> pd.DataFrame:
    """Paso 3 ('Enjuagar y repetir'): re-audita integridad, anti-fuga y balance post-split."""
    case_issues = 0
    for col in clean_df.select_dtypes(include=["object", "str", "string", "category"]).columns:
        s = clean_df[col].astype(str)
        if s.nunique() != s.str.strip().str.lower().nunique():
            case_issues += 1

    impossible_left = int(
        (
            (clean_df["floor"] > clean_df["total_floors"])
            | (clean_df[TARGET] <= 0)
            | (clean_df["total_area"] <= 0)
        ).sum()
    )
    train_okrug_pct = train_df["okrug"].value_counts(normalize=True).sort_index()
    test_okrug_pct = test_df["okrug"].value_counts(normalize=True).sort_index()
    max_okrug_gap_pp = 100.0 * float((train_okrug_pct - test_okrug_pct).abs().max())

    pre_delivery_count = int((clean_df["date_posted"].dt.year < clean_df["building_year"]).sum())
    overlap_ids = len(set(train_df["id"]) & set(test_df["id"]))

    checks = [
        ("Nulos en clean / train / test", f"{int(clean_df.isna().sum().sum())} / {int(train_df.isna().sum().sum())} / {int(test_df.isna().sum().sum())}"),
        ("Duplicados exactos en clean", int(clean_df.duplicated().sum())),
        ("rent_per_sqm ausente (fuga removida)", str("rent_per_sqm" not in clean_df.columns)),
        ("flag_invalido omitido (339 pre-entrega conservados tal cual)", f"presente={'flag_invalido' in clean_df.columns} | pre_entrega={pre_delivery_count}"),
        ("Imposibles físicos restantes", impossible_left),
        ("Columnas con inconsistencia de case/espacios", case_issues),
        ("Filas train / test | solape de id", f"{len(train_df):,} / {len(test_df):,} | solape={overlap_ids}"),
        ("Brecha máxima por okrug train vs test (pp)", f"{max_okrug_gap_pp:.4f}"),
        ("Skew monthly_rent_rub -> log_rent", f"{stats.skew(clean_df[TARGET]):.3f} -> {stats.skew(clean_df[LOG_TARGET]):.3f}"),
    ]

    assert int(clean_df.isna().sum().sum()) == 0
    assert int(train_df.isna().sum().sum()) == 0
    assert int(test_df.isna().sum().sum()) == 0
    assert int(clean_df.duplicated().sum()) == 0
    assert "rent_per_sqm" not in clean_df.columns
    assert "flag_invalido" not in clean_df.columns
    assert impossible_left == 0 and case_issues == 0 and overlap_ids == 0
    assert max_okrug_gap_pp < 0.1

    return pd.DataFrame(checks, columns=["verificacion_paso_3", "resultado"])


def save_clean_artifacts(
    clean_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Guarda los tres artefactos limpios en data/processed/ sin modificar los crudos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "clean": out_dir / "rentals_clean.csv",
        "train": out_dir / "rentals_train.csv",
        "test": out_dir / "rentals_test.csv",
    }
    clean_df.to_csv(paths["clean"], index=False)
    train_df.to_csv(paths["train"], index=False)
    test_df.to_csv(paths["test"], index=False)
    return paths
