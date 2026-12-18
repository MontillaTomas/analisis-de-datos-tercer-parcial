"""Pruebas unitarias y de integración ligera para src/data.py y src/eda.py."""

from __future__ import annotations

import numpy as np

from src.config import LOG_TARGET, TARGET
from src.data import build_rentals_context, load_rentals
from src.eda import (
    audit_data_quality,
    bivariate_numeric_correlations,
    build_variable_taxonomy,
    categorical_group_summary,
    correlation_pairs_comparison,
    hopkins_statistic,
    ordinal_step_analysis,
    preliminary_vif,
    prepare_clustering_feature_spaces,
    univariate_numeric_summary,
)


def test_load_and_enrich_preserves_rows_and_spatial_consistency() -> None:
    raw = load_rentals()
    assert raw.shape == (20000, 22)

    enr = build_rentals_context(raw)
    assert len(enr) == 20000
    assert enr[LOG_TARGET].isna().sum() == 0
    corr_metro = enr["metro_distance_min"].corr(enr["dist_to_station_km"])
    assert corr_metro > 0.99


def test_taxonomy_and_quality_audit() -> None:
    raw = load_rentals()
    tax = build_variable_taxonomy(raw)
    assert len(tax) == 22
    assert set(tax["columna"]) == set(raw.columns)

    summary, details = audit_data_quality(raw)
    assert "chequeo" in summary.columns
    assert len(details["pre_construction"]) == 339
    assert (details["duplicates"]["filas"] == 0).all()

    leak_row = summary.loc[summary["chequeo"].str.contains("rent_per_sqm"), "casos"].iloc[0]
    assert leak_row == 20000


def test_univariate_bivariate_and_vif_stats() -> None:
    enr = build_rentals_context()
    uni = univariate_numeric_summary(enr, [TARGET, "total_area", "to_center_km"])
    assert {"mean", "median", "mode", "skew", "jb_pvalue"} <= set(uni.columns)
    assert "shapiro_pvalue" not in uni.columns
    assert uni.loc[TARGET, "skew"] > 1.0

    biv = bivariate_numeric_correlations(enr, ["total_area", "to_center_km"], TARGET, LOG_TARGET)
    assert len(biv) == 2
    assert "kendall_target" not in biv.columns
    assert abs(biv.loc[biv["variable"] == "to_center_km", "spearman_target"].iloc[0]) > 0.5

    corr_p, corr_s, pairs_df = correlation_pairs_comparison(
        enr, [TARGET, "total_area", "to_center_km", "metro_distance_min"]
    )
    assert corr_p.shape == (4, 4) and corr_s.shape == (4, 4)
    assert len(pairs_df) == 6

    grp = categorical_group_summary(enr, "okrug", TARGET)
    assert len(grp) == 11

    steps = ordinal_step_analysis(enr, "renovation", LOG_TARGET)
    assert list(steps.index) == ["no_renovation", "cosmetic", "euro", "designer"]

    vif = preliminary_vif(enr, ["total_area", "rooms", "to_center_km", "metro_distance_min"])
    assert len(vif) == 4
    assert (vif["VIF"] > 1.0).all()


def test_hopkins_and_clustering_spaces() -> None:
    enr = build_rentals_context()
    spaces = prepare_clustering_feature_spaces(enr)
    assert set(spaces.keys()) == {
        "A_estructural_espacial",
        "B_con_lat_lon",
        "C_con_categoricas_onehot",
    }
    for name, mat in spaces.items():
        assert len(mat) == 20000, name
        assert mat.isna().sum().sum() == 0, name
        assert TARGET not in mat.columns and "rent_per_sqm" not in mat.columns

    h_val = hopkins_statistic(spaces["B_con_lat_lon"], sample_size=250)
    assert 0.5 < h_val < 1.0
