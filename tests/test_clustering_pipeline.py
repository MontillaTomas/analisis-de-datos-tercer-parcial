"""Pruebas automatizadas del pipeline de Clustering y Segmentación anti-fuga."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.cleaning import scrub_rentals, split_and_fit_train_preprocessors
from src.clustering import (
    MARKET_CLUSTER_COLS,
    analyze_gis_density_clustering,
    compare_algorithms_and_metrics,
    compute_silhouette_diagnostics,
    evaluate_k_criteria,
    evaluate_space_candidates,
    fit_final_market_segmentation,
    save_clustering_artifacts,
)
from src.features import CLUSTER_COLS_A, CLUSTER_COLS_B, fit_transform_features


def _build_fe_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = scrub_rentals()
    sp = split_and_fit_train_preprocessors(clean)
    fe = fit_transform_features(sp["train"], sp["test"])
    return fe["train_fe"], fe["test_fe"]


def test_space_diagnostics_and_k_selection() -> None:
    train_fe, _ = _build_fe_splits()
    space_df, pca_df = evaluate_space_candidates(train_fe, CLUSTER_COLS_A, CLUSTER_COLS_B, k_eval=(2, 4, 5))
    assert len(pca_df) == len(CLUSTER_COLS_B)
    assert float(pca_df["varianza_acumulada"].iloc[-1]) == 1.0

    sil_b5 = float(space_df.loc[(space_df["espacio"] == "B_completo_7D") & (space_df["K"] == 5), "silhouette"].iloc[0])
    sil_mkt5 = float(space_df.loc[(space_df["espacio"] == "Mkt_3D") & (space_df["K"] == 5), "silhouette"].iloc[0])
    assert sil_mkt5 > sil_b5

    crit_df = evaluate_k_criteria(train_fe[MARKET_CLUSTER_COLS].to_numpy(), k_max=6, n_gap_refs=6, n_boot=4)
    assert len(crit_df) == 6
    ari_k3 = float(crit_df.loc[crit_df["K"] == 3, "ari_boot_mean"].iloc[0])
    ari_k5 = float(crit_df.loc[crit_df["K"] == 5, "ari_boot_mean"].iloc[0])
    assert ari_k5 > ari_k3

    sil_diag = compute_silhouette_diagnostics(train_fe, k_candidates=(2, 3, 4, 5), sample_size=600)
    assert set(sil_diag["k_partitions"].keys()) == {2, 3, 4, 5}
    assert sil_diag["k_partitions"][5]["sil_mean"] > sil_diag["k_partitions"][4]["sil_mean"]
    assert list(sil_diag["x_vis_mkt"].columns) == MARKET_CLUSTER_COLS
    assert len(sil_diag["id_to_label"]) == 5


def test_gis_algorithms_generalization_and_exports(tmp_path) -> None:
    train_fe, test_fe = _build_fe_splits()
    x_mkt = train_fe[MARKET_CLUSTER_COLS].to_numpy()
    algo_df, labels_map = compare_algorithms_and_metrics(x_mkt, k=5)
    assert len(algo_df) == 5
    assert len(labels_map["K-Means++ (Euclídea²)"]) == len(train_fe)
    assert "K-Medoids (Mahalanobis)" in labels_map

    gis_res = analyze_gis_density_clustering(train_fe, test_fe, eps_grid_km=(1.1,), chosen_eps_km=1.1)
    assert len(gis_res["dbscan_train_labels"]) == len(train_fe)
    assert len(gis_res["dbscan_test_labels"]) == len(test_fe)

    seg = fit_final_market_segmentation(train_fe, test_fe, gis_res, k_final=5)
    tr_c, te_c = seg["train_clustered"], seg["test_clustered"]
    assert tr_c.shape == (16_000, train_fe.shape[1] + 3)
    assert te_c.shape == (4_000, test_fe.shape[1] + 3)
    assert set(tr_c["cluster_market_id"]) == {0, 1, 2, 3, 4}
    assert set(te_c["cluster_market_id"]).issubset({0, 1, 2, 3, 4})
    assert float(seg["manifest"]["test_silhouette"]) > 0.25
    assert seg["manifest"]["gis_algorithm"] == "DBSCAN (Haversine)"

    # Orden descendente de renta mediana en train (cluster 0 más caro que cluster 4)
    meds = tr_c.groupby("cluster_market_id")["monthly_rent_rub"].median()
    assert float(meds.loc[0]) > float(meds.loc[4])

    paths = save_clustering_artifacts(tr_c, te_c, seg["manifest"], out_dir=tmp_path)
    reloaded = pd.read_csv(paths["test_clustered"])
    assert reloaded.shape == te_c.shape
    assert int(reloaded["cluster_market_id"].isna().sum()) == 0
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["k_clusters"] == 5
