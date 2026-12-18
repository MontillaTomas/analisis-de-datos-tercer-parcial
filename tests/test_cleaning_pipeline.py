"""Pruebas automatizadas del pipeline de limpieza en 3 pasos para alquileres."""

from __future__ import annotations

import pandas as pd

from src.cleaning import (
    find_dirt_report,
    rinse_and_verify,
    save_clean_artifacts,
    scrub_rentals,
    split_and_fit_train_preprocessors,
    summarize_tail_extremes,
)
from src.config import LOG_TARGET, TARGET
from src.data import load_metro, load_monthly, load_rentals


def test_find_dirt_report_and_scrub_preserves_all_20k_rows() -> None:
    rentals = load_rentals()
    monthly = load_monthly()
    metro = load_metro()

    report = find_dirt_report(rentals, monthly, metro)
    assert int(report["duplicates"]["filas"].sum()) == 0
    assert int(report["domain_rules"]["violaciones"].sum()) == 0

    clean = scrub_rentals(rentals, monthly, metro)
    assert len(clean) == 20_000
    assert "rent_per_sqm" not in clean.columns
    assert "flag_invalido" not in clean.columns
    assert int(clean.isna().sum().sum()) == 0
    assert int((clean["date_posted"].dt.year < clean["building_year"]).sum()) == 339
    assert str(clean[LOG_TARGET].dtype) == "float64"


def test_tail_extremes_and_train_test_split_anti_leakage(tmp_path) -> None:
    clean = scrub_rentals()
    q_table, seg_df = summarize_tail_extremes(clean)
    assert set(["p01", "mediana", "p99", "max"]).issubset(q_table.columns)
    assert (seg_df["casos_sobre_p99"] >= 200).all()

    split_res = split_and_fit_train_preprocessors(clean)
    train_df = split_res["train"]
    test_df = split_res["test"]
    assert len(train_df) == 16_000
    assert len(test_df) == 4_000
    assert set(train_df["id"]).isdisjoint(test_df["id"])
    assert split_res["n_ohe_cols_verified"] > 0

    paso3 = rinse_and_verify(clean, train_df, test_df)
    assert len(paso3) >= 8

    paths = save_clean_artifacts(clean, train_df, test_df, out_dir=tmp_path)
    reloaded = pd.read_csv(paths["train"])
    assert reloaded.shape == train_df.shape
    assert TARGET in reloaded.columns and "rent_per_sqm" not in reloaded.columns
