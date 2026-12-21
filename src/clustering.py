"""Pipeline de Clustering y Segmentación de Alquileres (K-Means, K-Medoids y DBSCAN)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    rand_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from src.config import LOG_TARGET, PROCESSED_DIR, SEED, TARGET
from src.eda import hopkins_statistic

EARTH_RADIUS_KM = 6371.0088

MARKET_CLUSTER_COLS = ["log_area_z", "log_center_z", "log_metro_z"]
GEOMARKET_CLUSTER_COLS = [*MARKET_CLUSTER_COLS, "lat_z", "lon_z"]
GEO_RAW_COLS = ["lat", "lon"]

# Ponderación orientada a geografía radial/anillos concéntricos:
# WCSS/TSS, Silueta y ARI concentran 90% del peso; BIC aporta 10% (bajo);
# Dunn queda en 0% (informativo) porque colapsa cerca de cero cuando el centro
# y los anillos contiguos se tocan en la frontera.
DEFAULT_K_WEIGHTS: dict[str, float] = {
    "WCSS_TSS_pct": 0.30,
    "silhouette": 0.30,
    "ari_boot_mean": 0.30,
    "bic": 0.10,
    "dunn": 0.00,
}


def prepare_clustering_matrices(
    train_df: pd.DataFrame,
    cluster_cols_a: list[str],
    cluster_cols_b: list[str],
) -> dict[str, np.ndarray]:
    """Construye espacios continuos candidatos (sin target ni dummies One-Hot)."""
    pca5 = PCA(n_components=5, random_state=SEED).fit(train_df[cluster_cols_b].to_numpy(dtype=float))
    x_pca5 = pca5.transform(train_df[cluster_cols_b].to_numpy(dtype=float))
    return {
        "A_estructural_5D": train_df[cluster_cols_a].to_numpy(dtype=float),
        "B_completo_7D": train_df[cluster_cols_b].to_numpy(dtype=float),
        "PCA_B_88pct_5D": x_pca5,
        "GeoMkt_5D": train_df[GEOMARKET_CLUSTER_COLS].to_numpy(dtype=float),
        "Mkt_3D": train_df[MARKET_CLUSTER_COLS].to_numpy(dtype=float),
        "Geo_2D": train_df[["lat_z", "lon_z"]].to_numpy(dtype=float),
    }


def _dunn_index_sampled(
    X: np.ndarray, labels: np.ndarray, sample_size: int = 2000, seed: int = SEED
) -> float:
    """Estima el índice de Dunn (separación mínima / diámetro máximo) en muestra."""
    mask = labels != -1
    Xm, lm = X[mask], labels[mask]
    uniq = np.unique(lm)
    if len(uniq) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    if len(Xm) > sample_size:
        idx = rng.choice(len(Xm), size=sample_size, replace=False)
        Xm, lm = Xm[idx], lm[idx]
    D = cdist(Xm, Xm, metric="euclidean")
    diameters = [
        float(D[np.ix_(lm == c, lm == c)].max()) if (lm == c).sum() > 1 else 0.0
        for c in uniq
    ]
    min_inter = np.inf
    for i, c1 in enumerate(uniq):
        m1 = lm == c1
        for c2 in uniq[i + 1 :]:
            m2 = lm == c2
            if m1.any() and m2.any():
                d12 = float(D[np.ix_(m1, m2)].min())
                if d12 < min_inter:
                    min_inter = d12
    max_diam = max(diameters) if diameters else 0.0
    if max_diam <= 0.0 or not np.isfinite(min_inter):
        return float("nan")
    return float(min_inter / max_diam)


def _internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
    metric_kwargs: dict[str, Any] | None = None,
    sample_size: int = 4000,
    seed: int = SEED,
) -> dict[str, float]:
    """Calcula Silueta (con % negativo), Calinski-Harabasz y Davies-Bouldin excluyendo ruido (-1)."""
    valid = labels != -1
    Xv, lv = X[valid], labels[valid]
    if len(np.unique(lv)) < 2:
        return {
            "silhouette": float("nan"),
            "neg_silhouette_pct": float("nan"),
            "calinski_harabasz": float("nan"),
            "davies_bouldin": float("nan"),
        }
    rng = np.random.default_rng(seed)
    n_s = min(sample_size, len(Xv))
    s_idx = rng.choice(len(Xv), size=n_s, replace=False) if len(Xv) > n_s else np.arange(len(Xv))
    kwargs = metric_kwargs or {}
    ss = silhouette_samples(Xv[s_idx], lv[s_idx], metric=metric, **kwargs)
    return {
        "silhouette": float(np.mean(ss)),
        "neg_silhouette_pct": float(100.0 * np.mean(ss < 0.0)),
        "calinski_harabasz": float(calinski_harabasz_score(Xv, lv)),
        "davies_bouldin": float(davies_bouldin_score(Xv, lv)),
    }


def evaluate_space_candidates(
    train_df: pd.DataFrame,
    cluster_cols_a: list[str],
    cluster_cols_b: list[str],
    k_eval: tuple[int, ...] = (2, 3, 4, 5),
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audita Hopkins, PCA (~80% varianza) y calidad de K-Means en cada espacio candidato."""
    spaces = prepare_clustering_matrices(train_df, cluster_cols_a, cluster_cols_b)
    pca_b = PCA(random_state=seed).fit(train_df[cluster_cols_b].to_numpy(dtype=float))
    pca_summary = pd.DataFrame(
        {
            "componente": [f"PC{i}" for i in range(1, len(cluster_cols_b) + 1)],
            "varianza_explicada": np.round(pca_b.explained_variance_ratio_, 4),
            "varianza_acumulada": np.round(np.cumsum(pca_b.explained_variance_ratio_), 4),
        }
    )

    rows = []
    for sname, X in spaces.items():
        hop = hopkins_statistic(X, sample_size=1000, seed=seed)
        corr = np.corrcoef(X, rowvar=False)
        corr_max = float(np.max(np.abs(corr - np.eye(X.shape[1])))) if X.shape[1] > 1 else 0.0
        for k in k_eval:
            km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(X)
            m = _internal_metrics(X, km.labels_, seed=seed)
            rows.append(
                {
                    "espacio": sname,
                    "dim": int(X.shape[1]),
                    "hopkins": round(hop, 4),
                    "corr_max": round(corr_max, 3),
                    "K": k,
                    "silhouette": round(m["silhouette"], 4),
                    "neg_sil_pct": round(m["neg_silhouette_pct"], 2),
                    "calinski_harabasz": round(m["calinski_harabasz"], 1),
                    "davies_bouldin": round(m["davies_bouldin"], 4),
                }
            )
    return pd.DataFrame(rows), pca_summary


def _compute_gap_statistic(
    X: np.ndarray,
    k_values: list[int],
    n_refs: int = 25,
    sample_size: int = 5000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Calcula el estadístico Gap con cajas alineadas por PCA y criterio sK de parsimonia."""
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), size=min(sample_size, len(X)), replace=False)] if len(X) > sample_size else X
    mean_x = Xs.mean(axis=0)
    _, _, vt = np.linalg.svd(Xs - mean_x, full_matrices=False)
    zp = (Xs - mean_x) @ vt.T
    zmin, zmax = zp.min(axis=0), zp.max(axis=0)

    refs = [(rng.uniform(zmin, zmax, size=Xs.shape) @ vt + mean_x) for _ in range(n_refs)]
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, init="k-means++", n_init=8, random_state=seed).fit(Xs)
        log_wk = float(np.log(km.inertia_))
        ref_logs = np.array(
            [
                np.log(KMeans(n_clusters=k, init="k-means++", n_init=3, random_state=seed + b + 1).fit(ref).inertia_)
                for b, ref in enumerate(refs)
            ]
        )
        gap = float(ref_logs.mean() - log_wk)
        sd_k = float(ref_logs.std(ddof=1))
        s_k = float(sd_k * np.sqrt(1.0 + 1.0 / n_refs))
        rows.append({"K": k, "log_Wk": round(log_wk, 4), "gap": round(gap, 4), "gap_sK": round(s_k, 4)})
    return pd.DataFrame(rows)


def _bootstrap_stability_for_k(
    X: np.ndarray,
    k: int,
    n_boot: int = 12,
    seed: int = SEED,
) -> dict[str, float]:
    """Evalúa ARI, APN (Average Proportion of Non-overlap) y ADM por remuestreo bootstrap."""
    km_ref = KMeans(n_clusters=k, init="k-means++", n_init=12, random_state=seed).fit(X)
    ref_lbl = km_ref.labels_
    ref_ctr = km_ref.cluster_centers_
    rng = np.random.default_rng(seed + k * 100)

    aris, apns, adms = [], [], []
    for b in range(n_boot):
        b_idx = rng.choice(len(X), size=len(X), replace=True)
        km_b = KMeans(n_clusters=k, init="k-means++", n_init=8, random_state=seed + b + 1).fit(X[b_idx])
        pred_b = km_b.predict(X)
        aris.append(adjusted_rand_score(ref_lbl, pred_b))

        conf = np.zeros((k, k), dtype=int)
        np.add.at(conf, (ref_lbl, pred_b), 1)
        row_ind, col_ind = linear_sum_assignment(-conf)
        aligned_b = np.zeros_like(pred_b)
        for r, c in zip(row_ind, col_ind):
            aligned_b[pred_b == c] = r
        apns.append(float(np.mean(aligned_b != ref_lbl)))
        matched_ctr = km_b.cluster_centers_[col_ind]
        adms.append(float(np.mean(np.linalg.norm(ref_ctr - matched_ctr, axis=1))))

    return {
        "ari_boot_mean": round(float(np.mean(aris)), 4),
        "ari_boot_std": round(float(np.std(aris)), 4),
        "apn_boot": round(float(np.mean(apns)), 4),
        "adm_boot": round(float(np.mean(adms)), 4),
    }


def _minmax_01(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    span = float(np.nanmax(arr) - np.nanmin(arr))
    if not np.isfinite(span) or span <= 0.0:
        return np.zeros_like(arr, dtype=float)
    norm = (arr - float(np.nanmin(arr))) / span
    return norm if higher_is_better else (1.0 - norm)


def _wcss_elbow_distance(k_all: np.ndarray, wcss_tss_pct: np.ndarray) -> np.ndarray:
    """Distancia perpendicular de cada (K, WCSS/TSS) a la cuerda entre K=1 y K=Kmax."""
    ks = np.asarray(k_all, dtype=float)
    ys = np.asarray(wcss_tss_pct, dtype=float)
    xn = _minmax_01(ks, higher_is_better=True)
    yn = _minmax_01(ys, higher_is_better=True)
    ab_x = xn[-1] - xn[0]
    ab_y = yn[-1] - yn[0]
    denom = float(np.hypot(ab_x, ab_y))
    if denom <= 0.0:
        return np.zeros_like(ks)
    return np.abs(ab_x * (yn - yn[0]) - ab_y * (xn - xn[0])) / denom


def score_k_candidates(
    crit_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    wcss_mode: str = "raw",
) -> tuple[pd.DataFrame, int]:
    """Calcula el score compuesto ponderado para K >= 2 (↑ mejor) según pesos definidos."""
    if wcss_mode not in {"raw", "elbow"}:
        raise ValueError("wcss_mode debe ser 'raw' o 'elbow'.")
    w = dict(DEFAULT_K_WEIGHTS if weights is None else weights)
    total_w = float(sum(w.values()))
    if total_w <= 0.0:
        raise ValueError("La suma de pesos debe ser positiva.")
    if abs(total_w - 1.0) > 1e-9:
        w = {k: v / total_w for k, v in w.items()}

    sub = crit_df[crit_df["K"] >= 2].copy().reset_index(drop=True)
    wcss_ratio = (
        sub["WCSS_TSS_pct"].to_numpy(dtype=float)
        if "WCSS_TSS_pct" in sub.columns
        else (100.0 - sub["BSS_TSS_pct"].to_numpy(dtype=float))
    )
    sub["WCSS_TSS_pct"] = np.round(wcss_ratio, 2)

    if wcss_mode == "raw":
        sub["norm_WCSS_TSS"] = _minmax_01(wcss_ratio, higher_is_better=False)
    else:
        full_ratio = (
            crit_df["WCSS_TSS_pct"].to_numpy(dtype=float)
            if "WCSS_TSS_pct" in crit_df.columns
            else (100.0 - crit_df["BSS_TSS_pct"].to_numpy(dtype=float))
        )
        elbow_all = _wcss_elbow_distance(crit_df["K"].to_numpy(dtype=float), full_ratio)
        elbow_k2 = elbow_all[crit_df["K"].to_numpy() >= 2]
        sub["norm_WCSS_TSS"] = _minmax_01(elbow_k2, higher_is_better=True)

    sub["norm_silhouette"] = _minmax_01(sub["silhouette"].to_numpy(dtype=float), higher_is_better=True)
    sub["norm_ari"] = _minmax_01(sub["ari_boot_mean"].to_numpy(dtype=float), higher_is_better=True)
    sub["norm_bic"] = _minmax_01(sub["bic"].to_numpy(dtype=float), higher_is_better=False)
    sub["norm_dunn"] = _minmax_01(sub["dunn"].to_numpy(dtype=float), higher_is_better=True)

    score = (
        w.get("WCSS_TSS_pct", 0.0) * sub["norm_WCSS_TSS"]
        + w.get("silhouette", 0.0) * sub["norm_silhouette"]
        + w.get("ari_boot_mean", 0.0) * sub["norm_ari"]
        + w.get("bic", 0.0) * sub["norm_bic"]
        + w.get("dunn", 0.0) * sub["norm_dunn"]
    )
    sub["score_ponderado"] = np.round(score.to_numpy(dtype=float), 4)
    sub["ranking"] = sub["score_ponderado"].rank(ascending=False, method="min").astype(int)
    best_k = int(sub.loc[sub["score_ponderado"].idxmax(), "K"])
    out_cols = [
        "K",
        "WCSS_TSS_pct",
        "silhouette",
        "ari_boot_mean",
        "bic",
        "dunn",
        "norm_WCSS_TSS",
        "norm_silhouette",
        "norm_ari",
        "norm_bic",
        "norm_dunn",
        "score_ponderado",
        "ranking",
    ]
    return sub[out_cols].round(4), best_k


def compare_k_weight_schemes(crit_df: pd.DataFrame) -> pd.DataFrame:
    """Evalúa sensibilidad del K ganador bajo esquemas alternativos de ponderación."""
    schemes: list[tuple[str, dict[str, float], str]] = [
        ("Base (WCSS/TSS↓ 30%, Sil↑ 30%, ARI↑ 30%, BIC↓ 10%, Dunn 0%)", DEFAULT_K_WEIGHTS, "raw"),
        (
            "Curvatura codo (Codo↑ 30%, Sil↑ 30%, ARI↑ 30%, BIC↓ 10%, Dunn 0%)",
            {"WCSS_TSS_pct": 0.30, "silhouette": 0.30, "ari_boot_mean": 0.30, "bic": 0.10, "dunn": 0.00},
            "elbow",
        ),
        (
            "Mayor peso WCSS/TSS (40%, Sil↑ 25%, ARI↑ 25%, BIC↓ 10%, Dunn 0%)",
            {"WCSS_TSS_pct": 0.40, "silhouette": 0.25, "ari_boot_mean": 0.25, "bic": 0.10, "dunn": 0.00},
            "raw",
        ),
        (
            "Sin BIC (WCSS/TSS↓ 33%, Sil↑ 34%, ARI↑ 33%, BIC 0%, Dunn 0%)",
            {"WCSS_TSS_pct": 0.33, "silhouette": 0.34, "ari_boot_mean": 0.33, "bic": 0.00, "dunn": 0.00},
            "raw",
        ),
        (
            "Dunn mínimo (WCSS/TSS↓ 30%, Sil↑ 30%, ARI↑ 28%, BIC↓ 8%, Dunn 4%)",
            {"WCSS_TSS_pct": 0.30, "silhouette": 0.30, "ari_boot_mean": 0.28, "bic": 0.08, "dunn": 0.04},
            "raw",
        ),
        (
            "Pesos iguales incl. Dunn (20% c/u, WCSS/TSS↓)",
            {"WCSS_TSS_pct": 0.20, "silhouette": 0.20, "ari_boot_mean": 0.20, "bic": 0.20, "dunn": 0.20},
            "raw",
        ),
    ]
    rows = []
    for label, w_cfg, mode in schemes:
        sc_df, best_k = score_k_candidates(crit_df, weights=w_cfg, wcss_mode=mode)
        ordered = sc_df.sort_values("score_ponderado", ascending=False).reset_index(drop=True)
        k2 = int(ordered.loc[1, "K"])
        s1 = float(ordered.loc[0, "score_ponderado"])
        s2 = float(ordered.loc[1, "score_ponderado"])
        rows.append(
            {
                "esquema": label,
                "modo_wcss": mode,
                "K_ganador": best_k,
                "score_1ro": round(s1, 4),
                "K_2do": k2,
                "score_2do": round(s2, 4),
                "margen": round(s1 - s2, 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_k_criteria(
    X: np.ndarray,
    k_max: int = 8,
    n_gap_refs: int = 25,
    n_boot: int = 12,
    seed: int = SEED,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Evalúa los criterios de selección de K (incluyendo WCSS/TSS y score compuesto ponderado)."""
    k_all = list(range(1, k_max + 1))
    gap_df = _compute_gap_statistic(X, k_all, n_refs=n_gap_refs, seed=seed).set_index("K")
    tss = float(np.sum((X - X.mean(axis=0)) ** 2))

    rows = []
    for k in k_all:
        km = KMeans(n_clusters=k, init="k-means++", n_init=12, random_state=seed).fit(X)
        wcss = float(km.inertia_)
        wcss_tss = float(min(1.0, max(0.0, wcss / tss)))
        bss_tss = float(1.0 - wcss_tss)
        gmm_bic_fit = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=seed).fit(X)
        row: dict[str, Any] = {
            "K": k,
            "WCSS": round(wcss, 1),
            "WCSS_TSS_pct": round(100.0 * wcss_tss, 2),
            "BSS_TSS_pct": round(100.0 * bss_tss, 2),
            "gap": float(gap_df.loc[k, "gap"]),
            "gap_sK": float(gap_df.loc[k, "gap_sK"]),
            "bic": round(float(gmm_bic_fit.bic(X)), 1),
            "aic": round(float(gmm_bic_fit.aic(X)), 1),
        }
        if k >= 2:
            m = _internal_metrics(X, km.labels_, seed=seed)
            stab = _bootstrap_stability_for_k(X, k, n_boot=n_boot, seed=seed)
            dunn = _dunn_index_sampled(X, km.labels_, sample_size=1500, seed=seed)
            row.update(
                {
                    "silhouette": round(m["silhouette"], 4),
                    "neg_sil_pct": round(m["neg_silhouette_pct"], 2),
                    "calinski_harabasz": round(m["calinski_harabasz"], 1),
                    "davies_bouldin": round(m["davies_bouldin"], 4),
                    "dunn": round(dunn, 4),
                    **stab,
                }
            )
        else:
            row.update(
                {
                    "silhouette": np.nan,
                    "neg_sil_pct": np.nan,
                    "calinski_harabasz": np.nan,
                    "davies_bouldin": np.nan,
                    "dunn": np.nan,
                    "ari_boot_mean": 1.0,
                    "ari_boot_std": 0.0,
                    "apn_boot": 0.0,
                    "adm_boot": 0.0,
                }
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    df["gap_cumple_parsimonia"] = [
        bool(i < len(df) - 1 and df.loc[i, "gap"] >= df.loc[i + 1, "gap"] - df.loc[i + 1, "gap_sK"])
        for i in range(len(df))
    ]
    if k_max >= 2:
        sc_df, _ = score_k_candidates(df, weights=weights, wcss_mode="raw")
        score_map = sc_df.set_index("K")["score_ponderado"].to_dict()
        df["score_ponderado"] = df["K"].map(score_map)
    else:
        df["score_ponderado"] = np.nan
    return df


def fit_kmedoids_sampled(
    X: np.ndarray,
    k: int,
    metric: str = "cityblock",
    metric_kwargs: dict[str, Any] | None = None,
    sample_size: int = 2500,
    max_iter: int = 20,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Ajusta K-Medoids (PAM sobre muestra representativa) y asigna todo X al medoide más cercano."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    Xs = X[idx]
    kwargs = metric_kwargs or {}
    D = cdist(Xs, Xs, metric=metric, **kwargs)

    medoids = [int(rng.integers(len(Xs)))]
    for _ in range(1, k):
        min_d2 = np.min(D[:, medoids], axis=1) ** 2
        total = float(min_d2.sum())
        probs = min_d2 / total if total > 0 else np.full(len(Xs), 1.0 / len(Xs))
        medoids.append(int(rng.choice(len(Xs), p=probs)))
    medoids_arr = np.array(medoids, dtype=int)

    for _ in range(max_iter):
        labels_s = np.argmin(D[:, medoids_arr], axis=1)
        new_medoids = medoids_arr.copy()
        for c in range(k):
            members = np.where(labels_s == c)[0]
            if len(members) == 0:
                continue
            sub_d = D[np.ix_(members, members)]
            new_medoids[c] = members[int(np.argmin(sub_d.sum(axis=1)))]
        if np.array_equal(np.sort(new_medoids), np.sort(medoids_arr)):
            break
        medoids_arr = new_medoids

    medoid_vectors = Xs[medoids_arr]
    labels_full = np.argmin(cdist(X, medoid_vectors, metric=metric, **kwargs), axis=1)
    return labels_full, medoid_vectors


def compare_algorithms_and_metrics(
    X_mkt: np.ndarray,
    k: int = 5,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compara K-Means++ y K-Medoids (Euclídea L2, Manhattan L1, Chebyshev L∞ y Mahalanobis)."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=seed).fit(X_mkt)
    ref_labels = km.labels_

    vi_mahal = np.linalg.inv(np.cov(X_mkt, rowvar=False))

    med_euc, _ = fit_kmedoids_sampled(X_mkt, k, metric="euclidean", seed=seed)
    med_man, _ = fit_kmedoids_sampled(X_mkt, k, metric="cityblock", seed=seed)
    med_cheb, _ = fit_kmedoids_sampled(X_mkt, k, metric="chebyshev", seed=seed)
    med_mahal, _ = fit_kmedoids_sampled(
        X_mkt, k, metric="mahalanobis", metric_kwargs={"VI": vi_mahal}, seed=seed
    )

    candidates: list[tuple[str, np.ndarray, str, dict[str, Any], str]] = [
        ("K-Means++ (Euclídea²)", ref_labels, "euclidean", {}, "Centroide media (sensible a colas)"),
        ("K-Medoids (Euclídea L2)", med_euc, "euclidean", {}, "Medoide real observado (p=2)"),
        ("K-Medoids (Manhattan L1)", med_man, "manhattan", {}, "Medoide robusto a outliers (p=1)"),
        ("K-Medoids (Chebyshev L∞)", med_cheb, "chebyshev", {}, "Máxima diferencia en un eje (p→∞)"),
        ("K-Medoids (Mahalanobis)", med_mahal, "mahalanobis", {"VI": vi_mahal}, "Descuenta correlación centro–metro"),
    ]

    rows = []
    labels_map: dict[str, np.ndarray] = {}
    for algo_name, lbl, sk_metric, sk_kwargs, note in candidates:
        m = _internal_metrics(X_mkt, lbl, metric=sk_metric, metric_kwargs=sk_kwargs, seed=seed)
        sil_euc = _internal_metrics(X_mkt, lbl, metric="euclidean", seed=seed)["silhouette"]
        rows.append(
            {
                "algoritmo_metrica": algo_name,
                "K_clusters": int(len(set(lbl) - {-1})),
                "silueta_metrica_propia": round(m["silhouette"], 4),
                "silueta_euclidea_mkt": round(sil_euc, 4),
                "neg_sil_pct": round(m["neg_silhouette_pct"], 2),
                "davies_bouldin": round(m["davies_bouldin"], 4),
                "ARI_vs_KMeans": round(float(adjusted_rand_score(ref_labels, lbl)), 4),
                "observacion": note,
            }
        )
        labels_map[algo_name] = lbl
    return pd.DataFrame(rows), labels_map


def analyze_gis_density_clustering(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eps_grid_km: tuple[float, ...] = (0.9, 1.1, 1.4),
    chosen_eps_km: float = 1.1,
    min_samples_dbscan: int = 30,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evalúa DBSCAN geoespacial (métrica haversine) a distintas escalas y generaliza a test."""
    tr_rad = np.radians(train_df[GEO_RAW_COLS].to_numpy(dtype=float))
    te_rad = np.radians(test_df[GEO_RAW_COLS].to_numpy(dtype=float))

    # Gráfico k-distance (k=min_samples_dbscan vecinos en km) para calibrar eps
    nn = NearestNeighbors(n_neighbors=min_samples_dbscan, metric="haversine").fit(tr_rad)
    kdist_km = np.sort(nn.kneighbors(tr_rad)[0][:, -1] * EARTH_RADIUS_KM)

    rows = []
    chosen_db: DBSCAN | None = None
    for eps_km in eps_grid_km:
        db = DBSCAN(eps=eps_km / EARTH_RADIUS_KM, min_samples=min_samples_dbscan, metric="haversine").fit(tr_rad)
        if np.isclose(eps_km, chosen_eps_km):
            chosen_db = db
        lbl = db.labels_
        n_cl = len(set(lbl) - {-1})
        noise_pct = float(100.0 * np.mean(lbl == -1))
        m = _internal_metrics(train_df[["lat_z", "lon_z"]].to_numpy(), lbl, seed=seed)
        max_sz = int(pd.Series(lbl[lbl != -1]).value_counts().max()) if n_cl > 0 else 0
        rows.append(
            {
                "modelo_dbscan_gis": f"DBSCAN (eps={eps_km:.2f} km, min_samples={min_samples_dbscan})",
                "clusters_hallados": n_cl,
                "ruido_pct": round(noise_pct, 2),
                "cluster_mayor_n": max_sz,
                "silueta_sin_ruido": round(m["silhouette"], 4) if np.isfinite(m["silhouette"]) else np.nan,
            }
        )

    if chosen_db is None:
        chosen_db = DBSCAN(
            eps=chosen_eps_km / EARTH_RADIUS_KM, min_samples=min_samples_dbscan, metric="haversine"
        ).fit(tr_rad)

    db_lbl = chosen_db.labels_

    # DBSCAN no tiene .predict(): asignamos puntos de test alcanzables (distancia <= eps) desde puntos núcleo de train
    core_idx = chosen_db.core_sample_indices_
    core_rad = tr_rad[core_idx]
    core_lbl = db_lbl[core_idx]
    nn_core = NearestNeighbors(n_neighbors=1, metric="haversine").fit(core_rad)
    d_te_km, idx_te = nn_core.kneighbors(te_rad)
    d_te_km = d_te_km[:, 0] * EARTH_RADIUS_KM
    db_test_lbl = np.where(d_te_km <= chosen_eps_km, core_lbl[idx_te[:, 0]], -1)

    # Agrupar clusters de DBSCAN en zonas GIS legibles (Núcleo central vs Enclaves vs Ruido -1)
    major_cluster_id = int(pd.Series(db_lbl[db_lbl != -1]).value_counts().index[0])

    def _gis_zone_names(raw_df: pd.DataFrame, lbl: np.ndarray) -> pd.Series:
        out = pd.Series("Enclaves periféricos (DBSCAN)", index=raw_df.index, dtype=object)
        out.loc[lbl == -1] = "Ruido espacial (-1)"
        out.loc[lbl == major_cluster_id] = "Núcleo Continuo Central (MKAD)"
        return out

    # También evaluar DBSCAN en Mkt_3D para demostrar por qué densidad única fusiona segmentos continuos
    x_mkt = train_df[MARKET_CLUSTER_COLS].to_numpy(dtype=float)
    nn_mkt = NearestNeighbors(n_neighbors=15, metric="euclidean").fit(x_mkt)
    d_mkt_q92 = float(np.quantile(nn_mkt.kneighbors(x_mkt)[0][:, -1], 0.92))
    db_mkt = DBSCAN(eps=d_mkt_q92, min_samples=15, metric="euclidean").fit(x_mkt)
    db_mkt_n_cl = len(set(db_mkt.labels_) - {-1})
    db_mkt_noise = round(float(100.0 * np.mean(db_mkt.labels_ == -1)), 2)

    return {
        "gis_table": pd.DataFrame(rows),
        "kdist_km": kdist_km,
        "chosen_eps_km": chosen_eps_km,
        "min_samples_dbscan": min_samples_dbscan,
        "dbscan_train_labels": db_lbl,
        "dbscan_test_labels": db_test_lbl,
        "gis_zones_train": _gis_zone_names(train_df, db_lbl),
        "gis_zones_test": _gis_zone_names(test_df, db_test_lbl),
        "mkt_3d_dbscan_summary": {
            "eps_q92": round(d_mkt_q92, 3),
            "clusters_hallados": db_mkt_n_cl,
            "ruido_pct": db_mkt_noise,
        },
    }


def _name_market_cluster(row: pd.Series) -> str:
    """Asigna etiqueta de negocio interpretable según centro, metro y superficie."""
    ctr = float(row["to_center_mediana_km"])
    metro = float(row["metro_mediana_min"])
    area = float(row["area_mediana_m2"])
    if ctr < 6.0:
        return "Centro Histórico Premium"
    if ctr >= 25.0:
        return "Periferia Extendida (NAO/TAO)"
    if metro <= 25.0:
        return "Anillo Interior / Metro Inmediato"
    if area >= 60.0:
        return "Anillo Amplio Familiar"
    return "Anillo Compacto Estándar"


def _pairwise_jaccard(labels_a: np.ndarray | pd.Series, labels_b: np.ndarray | pd.Series) -> float:
    """Calcula el índice Jaccard de pares de muestras agrupadas juntas en ambas particiones."""
    a_codes = pd.Categorical(labels_a).codes
    b_codes = pd.Categorical(labels_b).codes
    tab = pd.crosstab(a_codes, b_codes).to_numpy(dtype=np.int64)
    a_and_b = int(np.sum(tab * (tab - 1) // 2))
    row_sums = tab.sum(axis=1)
    col_sums = tab.sum(axis=0)
    pairs_a = int(np.sum(row_sums * (row_sums - 1) // 2))
    pairs_b = int(np.sum(col_sums * (col_sums - 1) // 2))
    denom = pairs_a + pairs_b - a_and_b
    return float(a_and_b / denom) if denom > 0 else 0.0


def _ordered_kmeans(
    x_mat: np.ndarray, rent_series: pd.Series, k: int, seed: int = SEED
) -> tuple[KMeans, np.ndarray, dict[int, int]]:
    """Ajusta KMeans++ en train y renumera clústeres 0..K-1 de mayor a menor renta mediana."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=seed).fit(x_mat)
    raw = km.labels_
    order_raw = (
        pd.DataFrame({"raw": raw, "rent": rent_series.to_numpy()})
        .groupby("raw")["rent"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    raw_to_id = {int(old): int(new_id) for new_id, old in enumerate(order_raw)}
    ordered_ids = np.array([raw_to_id[int(r)] for r in raw], dtype=int)
    return km, ordered_ids, raw_to_id


def compute_silhouette_diagnostics(
    train_df: pd.DataFrame,
    k_candidates: tuple[int, ...] = (2, 3, 4, 5),
    sample_size: int = 3500,
    seed: int = SEED,
) -> dict[str, Any]:
    """Calcula silueta por observación, ejes reales Mkt_3D y proyecciones t-SNE 2D para K=2..5."""
    x_tr = train_df[MARKET_CLUSTER_COLS].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    vis_idx = np.sort(rng.choice(len(train_df), size=min(sample_size, len(train_df)), replace=False))
    x_vis = x_tr[vis_idx]

    pca2_model = PCA(n_components=2, random_state=seed).fit(x_vis)
    vis_pca2 = pca2_model.transform(x_vis)
    vis_pca2_var_ratio = [round(float(v), 4) for v in pca2_model.explained_variance_ratio_]
    vis_tsne2 = TSNE(
        n_components=2,
        perplexity=35.0,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(x_vis)

    k_partitions: dict[int, dict[str, Any]] = {}
    id_k5_full: np.ndarray | None = None
    for k in k_candidates:
        _, ids_full, _ = _ordered_kmeans(x_tr, train_df[TARGET], k=k, seed=seed)
        if k == 5:
            id_k5_full = ids_full
        lbl_vis = ids_full[vis_idx]
        sil_vals = silhouette_samples(x_vis, lbl_vis)
        k_partitions[k] = {
            "labels_vis": lbl_vis,
            "sil_vals": sil_vals,
            "sil_mean": float(np.mean(sil_vals)),
            "neg_pct": float(100.0 * np.mean(sil_vals < 0.0)),
        }

    assert id_k5_full is not None
    tmp = train_df.copy()
    tmp["_cid"] = id_k5_full
    id_to_label: dict[int, str] = {}
    for cid in range(5):
        sub = tmp[tmp["_cid"] == cid]
        id_to_label[cid] = _name_market_cluster(
            pd.Series(
                {
                    "to_center_mediana_km": float(sub["to_center_km"].median()),
                    "metro_mediana_min": float(sub["metro_distance_min"].median()),
                    "area_mediana_m2": float(sub["total_area"].median()),
                }
            )
        )

    return {
        "vis_idx": vis_idx,
        "x_vis_mkt": pd.DataFrame(x_vis, columns=MARKET_CLUSTER_COLS),
        "k_partitions": k_partitions,
        "sil_k4_vals": k_partitions[4]["sil_vals"],
        "sil_k4_labels": k_partitions[4]["labels_vis"],
        "sil_k5_vals": k_partitions[5]["sil_vals"],
        "sil_k5_labels": k_partitions[5]["labels_vis"],
        "vis_pca2": vis_pca2,
        "vis_pca2_var_ratio": vis_pca2_var_ratio,
        "vis_tsne2": vis_tsne2,
        "vis_labels": k_partitions[5]["labels_vis"],
        "id_to_label": id_to_label,
    }


def fit_final_market_segmentation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    gis_res: dict[str, Any],
    k_final: int = 5,
    seed: int = SEED,
    k_selection_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ajusta el modelo final K-Means++ (Mkt_3D) en train y evalúa generalización en test sin fuga."""
    x_tr = train_df[MARKET_CLUSTER_COLS].to_numpy(dtype=float)
    x_te = test_df[MARKET_CLUSTER_COLS].to_numpy(dtype=float)

    km, id_tr, raw_to_id = _ordered_kmeans(x_tr, train_df[TARGET], k=k_final, seed=seed)
    raw_te = km.predict(x_te)
    id_te = np.array([raw_to_id[int(r)] for r in raw_te], dtype=int)

    def _build_profile(df: pd.DataFrame, cl_ids: np.ndarray) -> pd.DataFrame:
        tmp = df.copy()
        tmp["_cid"] = cl_ids
        rows = []
        for cid in range(k_final):
            sub = tmp[tmp["_cid"] == cid]
            row = {
                "cluster_id": cid,
                "n": int(len(sub)),
                "pct": round(100.0 * len(sub) / len(tmp), 1),
                "renta_mediana_rub": round(float(sub[TARGET].median()), 0),
                "log_rent_std": round(float(sub[LOG_TARGET].std()), 4),
                "area_mediana_m2": round(float(sub["total_area"].median()), 1),
                "to_center_mediana_km": round(float(sub["to_center_km"].median()), 1),
                "metro_mediana_min": round(float(sub["metro_distance_min"].median()), 1),
                "macro_region_top": str(sub["macro_region"].mode().iloc[0]),
                "rooms_top": str(sub["rooms"].mode().iloc[0]),
            }
            row["segmento_negocio"] = _name_market_cluster(pd.Series(row))
            rows.append(row)
        return pd.DataFrame(rows)

    profile_train = _build_profile(train_df, id_tr)
    id_to_label = profile_train.set_index("cluster_id")["segmento_negocio"].to_dict()
    profile_test = _build_profile(test_df, id_te)
    profile_test["segmento_negocio"] = profile_test["cluster_id"].map(id_to_label)

    # Desempeño interno train vs test + FOM (desviación intra-clúster fuera de muestra en log_rent)
    m_tr = _internal_metrics(x_tr, id_tr, seed=seed)
    m_te = _internal_metrics(x_te, id_te, seed=seed)
    fom_tr = float(np.mean([train_df.loc[id_tr == c, LOG_TARGET].std() for c in range(k_final)]))
    fom_te = float(np.mean([test_df.loc[id_te == c, LOG_TARGET].std() for c in range(k_final)]))

    generalization_df = pd.DataFrame(
        [
            {
                "particion": "train (ajuste)",
                "n": int(len(train_df)),
                "silhouette": round(m_tr["silhouette"], 4),
                "neg_sil_pct": round(m_tr["neg_silhouette_pct"], 2),
                "calinski_harabasz": round(m_tr["calinski_harabasz"], 1),
                "davies_bouldin": round(m_tr["davies_bouldin"], 4),
                "fom_std_log_rent": round(fom_tr, 4),
            },
            {
                "particion": "test (solo .predict sin reajustar)",
                "n": int(len(test_df)),
                "silhouette": round(m_te["silhouette"], 4),
                "neg_sil_pct": round(m_te["neg_silhouette_pct"], 2),
                "calinski_harabasz": round(m_te["calinski_harabasz"], 1),
                "davies_bouldin": round(m_te["davies_bouldin"], 4),
                "fom_std_log_rent": round(fom_te, 4),
            },
        ]
    )

    # Validación externa contra particiones de referencia conocidas
    ext_rows = []
    for ref_name, ref_col in [
        ("Región geográfica (macro_region)", "macro_region"),
        ("Okrug administrativo (11 niveles)", "okrug"),
        ("Tramos de renta (rent_segment)", "rent_segment"),
    ]:
        ext_rows.append(
            {
                "referencia_externa": ref_name,
                "RI_train": round(float(rand_score(train_df[ref_col], id_tr)), 4),
                "ARI_train": round(float(adjusted_rand_score(train_df[ref_col], id_tr)), 4),
                "Jaccard_pares_train": round(_pairwise_jaccard(train_df[ref_col], id_tr), 4),
                "ARI_test": round(float(adjusted_rand_score(test_df[ref_col], id_te)), 4),
            }
        )
    external_validation = pd.DataFrame(ext_rows)

    def _attach_cols(df: pd.DataFrame, ids: np.ndarray, gis_series: pd.Series) -> pd.DataFrame:
        out = df.copy()
        out["cluster_market_id"] = ids
        out["cluster_market_label"] = pd.Series(ids, index=df.index).map(id_to_label)
        out["cluster_gis_zone"] = gis_series.to_numpy()
        return out

    train_clustered = _attach_cols(train_df, id_tr, gis_res["gis_zones_train"])
    test_clustered = _attach_cols(test_df, id_te, gis_res["gis_zones_test"])

    inv_map = {new_id: old for old, new_id in raw_to_id.items()}
    ordered_centers = np.vstack([km.cluster_centers_[inv_map[i]] for i in range(k_final)])

    manifest = {
        "primary_space": "Mkt_3D",
        "primary_features": MARKET_CLUSTER_COLS,
        "primary_algorithm": "KMeans++ (Euclidean^2)",
        "k_clusters": k_final,
        "cluster_labels": {str(k): v for k, v in id_to_label.items()},
        "train_centers_z": [[round(float(x), 5) for x in row] for row in ordered_centers],
        "train_silhouette": round(m_tr["silhouette"], 4),
        "test_silhouette": round(m_te["silhouette"], 4),
        "train_fom_std_log_rent": round(fom_tr, 4),
        "test_fom_std_log_rent": round(fom_te, 4),
        "gis_algorithm": "DBSCAN (Haversine)",
        "gis_eps_km": float(gis_res["chosen_eps_km"]),
        "gis_min_samples": int(gis_res["min_samples_dbscan"]),
        "gis_noise_pct_train": round(float(100.0 * np.mean(gis_res["dbscan_train_labels"] == -1)), 2),
        "added_columns": [
            "cluster_market_id",
            "cluster_market_label",
            "cluster_gis_zone",
        ],
    }
    if k_selection_meta is not None:
        manifest["k_selection"] = k_selection_meta

    return {
        "train_clustered": train_clustered,
        "test_clustered": test_clustered,
        "profile_train": profile_train,
        "profile_test": profile_test,
        "generalization_df": generalization_df,
        "external_validation": external_validation,
        "id_to_label": id_to_label,
        "manifest": manifest,
    }


def save_clustering_artifacts(
    train_clustered: pd.DataFrame,
    test_clustered: pd.DataFrame,
    manifest: dict[str, Any],
    out_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Exporta datasets segmentados (train/test) y manifiesto de clustering en data/processed/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train_clustered": out_dir / "rentals_train_clustered.csv",
        "test_clustered": out_dir / "rentals_test_clustered.csv",
        "manifest": out_dir / "clustering_manifest.json",
    }
    train_clustered.to_csv(paths["train_clustered"], index=False)
    test_clustered.to_csv(paths["test_clustered"], index=False)
    paths["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return paths
