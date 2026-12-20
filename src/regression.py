"""Pipeline de Regresión Lineal, Selección, Regularización, Reducción y Segmentación."""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as _scipy_kurtosis, skew as _scipy_skew
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, ShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera, omni_normtest

from src.config import LOG_TARGET, PROCESSED_DIR, SEED, TARGET

BLOCK_PREFIXES = ("rooms_", "building_type_", "renovation_", "okrug_", "metro_line_")


def load_regression_inputs(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Carga matrices segmentadas de train/test y contratos de features/clustering."""
    train = pd.read_csv(processed_dir / "rentals_train_clustered.csv")
    test = pd.read_csv(processed_dir / "rentals_test_clustered.csv")
    feat_manifest = json.loads((processed_dir / "features_manifest.json").read_text(encoding="utf-8"))
    clust_manifest = json.loads((processed_dir / "clustering_manifest.json").read_text(encoding="utf-8"))

    if len(train) == 0 or len(test) == 0:
        raise ValueError("Las matrices train/test no pueden estar vacías.")
    if train["cluster_market_id"].isna().any() or test["cluster_market_id"].isna().any():
        raise ValueError("Se detectaron valores nulos en cluster_market_id.")

    return {
        "train": train,
        "test": test,
        "features_core_38": list(feat_manifest["features_core_38"]),
        "features_supervised": list(feat_manifest["features_supervised"]),
        "features_manifest": feat_manifest,
        "clustering_manifest": clust_manifest,
    }


def build_feature_blocks(cols: list[str]) -> dict[str, list[str]]:
    """Agrupa columnas one-hot y estacionales en bloques conceptuales sin perder columnas."""
    blocks: dict[str, list[str]] = {}
    seasonal: list[str] = []
    for col in cols:
        if col in ("month_sin_z", "month_cos_z"):
            seasonal.append(col)
            continue
        matched_prefix = next((p for p in BLOCK_PREFIXES if col.startswith(p)), None)
        if matched_prefix is not None:
            key = matched_prefix.rstrip("_")
            blocks.setdefault(key, []).append(col)
        else:
            blocks[col] = [col]
    if seasonal:
        # Insertar estacionalidad en posición consistente
        blocks["estacionalidad"] = seasonal
    return blocks


def _to_design_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].astype(float).to_numpy()


def _regression_metrics_log(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 5),
        "RMSE_log": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 5),
        "MAE_log": round(float(mean_absolute_error(y_true, y_pred)), 5),
    }


def _rub_metrics(y_true_rub: np.ndarray, y_pred_rub: np.ndarray) -> dict[str, Any]:
    return {
        "R2_RUB": round(float(r2_score(y_true_rub, y_pred_rub)), 5),
        "MAE_RUB": round(float(mean_absolute_error(y_true_rub, y_pred_rub)), 1),
        "RMSE_RUB": round(float(np.sqrt(mean_squared_error(y_true_rub, y_pred_rub))), 1),
        "preds_neg": int(np.sum(y_pred_rub <= 0.0)),
    }


def _to_rub_scale(vals: np.ndarray, is_log: bool) -> np.ndarray:
    return np.expm1(vals) if is_log else vals


def fit_ols_and_diagnostics(
    train_df: pd.DataFrame,
    cols: list[str],
    model_name: str = "OLS",
    target_col: str = LOG_TARGET,
    compute_vif: bool = True,
) -> dict[str, Any]:
    """Ajusta OLS en statsmodels y extrae métricas globales, supuestos, influencia y VIF."""
    X_df = train_df[cols].astype(float)
    X_const = sm.add_constant(X_df, has_constant="add")
    y = train_df[target_col].astype(float)
    ols = sm.OLS(y, X_const).fit()

    resid = np.asarray(ols.resid, dtype=float)
    fitted = np.asarray(ols.fittedvalues, dtype=float)
    jb_stat, jb_p, skew_val, kurt_val = jarque_bera(resid)
    omni_stat, omni_p = omni_normtest(resid)
    dw_val = float(durbin_watson(resid))

    infl = ols.get_influence()
    hat_diag = np.asarray(infl.hat_matrix_diag, dtype=float)
    std_resid = np.asarray(infl.resid_studentized_internal, dtype=float)
    denom = np.clip(1.0 - hat_diag, 1e-6, None)
    loocv_rmse = float(np.sqrt(np.mean((resid / denom) ** 2)))
    lev_thr = 2.0 * (len(cols) + 1) / len(train_df)

    ci = ols.conf_int()
    coef_df = pd.DataFrame(
        {
            "variable": ols.params.index,
            "coef": np.round(ols.params.to_numpy(), 5),
            "std_err": np.round(ols.bse.to_numpy(), 5),
            "t_value": np.round(ols.tvalues.to_numpy(), 3),
            "p_valor": ols.pvalues.to_numpy(),
            "IC95_inf": np.round(ci[0].to_numpy(), 5),
            "IC95_sup": np.round(ci[1].to_numpy(), 5),
            "sig_005": ols.pvalues.to_numpy() < 0.05,
        }
    )

    if compute_vif:
        x_mat = X_const.to_numpy()
        vif_vals = [np.nan] + [float(variance_inflation_factor(x_mat, i)) for i in range(1, x_mat.shape[1])]
        coef_df["VIF"] = np.round(vif_vals, 3)
        coef_df["tolerancia"] = np.round([np.nan if np.isnan(v) or v == 0 else 1.0 / v for v in vif_vals], 3)

    is_log = target_col == LOG_TARGET
    y_rub = train_df[TARGET].astype(float).to_numpy()
    fitted_rub = _to_rub_scale(fitted, is_log=is_log)
    rub_tr = _rub_metrics(y_rub, fitted_rub)

    summary_row = {
        "modelo": model_name,
        "target_col": target_col,
        "p_cols": len(cols),
        "n_train": len(train_df),
        "R2": round(float(ols.rsquared), 5),
        "Adj_R2": round(float(ols.rsquared_adj), 5),
        "R2_RUB_train": rub_tr["R2_RUB"],
        "RMSE_train": round(float(np.sqrt(np.mean(resid**2))), 5),
        "MAE_train": round(float(np.mean(np.abs(resid))), 5),
        "MAE_RUB_train": rub_tr["MAE_RUB"],
        "RMSE_RUB_train": rub_tr["RMSE_RUB"],
        "preds_neg_train": rub_tr["preds_neg"],
        "LOOCV_RMSE": round(loocv_rmse, 5),
        "F_stat": round(float(ols.fvalue), 2),
        "Prob_F": float(ols.f_pvalue),
        "AIC": round(float(ols.aic), 1),
        "BIC": round(float(ols.bic), 1),
        "Durbin_Watson": round(dw_val, 3),
        "Skew": round(float(skew_val), 3),
        "Kurtosis": round(float(kurt_val), 3),
        "Omnibus": round(float(omni_stat), 2),
        "Prob_Omnibus": float(omni_p),
        "Jarque_Bera": round(float(jb_stat), 2),
        "Prob_JB": float(jb_p),
        "Cond_No": round(float(ols.condition_number), 1),
        "high_leverage_pct": round(float(np.mean(hat_diag > lev_thr) * 100.0), 2),
        "outlier_std_resid_pct": round(float(np.mean(np.abs(std_resid) > 3.0) * 100.0), 2),
        "vif_max": round(float(coef_df["VIF"].dropna().max()), 2) if compute_vif else np.nan,
    }

    return {
        "model": ols,
        "cols": list(cols),
        "summary": summary_row,
        "coef_df": coef_df,
        "diagnostics_arrays": {
            "fitted": fitted,
            "resid": resid,
            "std_resid": std_resid,
            "leverage": hat_diag,
        },
    }


def _score_subset_gram(
    xtx: np.ndarray,
    xty: np.ndarray,
    yty: float,
    n: int,
    sigma2_full: float,
    col_indices: list[int],
) -> dict[str, float]:
    """Evalúa rápidamente un subconjunto (incluyendo intercepto en índice 0) desde X^T X."""
    idx = [0, *[i + 1 for i in col_indices]]
    sub_xtx = xtx[np.ix_(idx, idx)]
    sub_xty = xty[idx]
    beta, *_ = np.linalg.lstsq(sub_xtx, sub_xty, rcond=None)
    rss = float(max(yty - float(beta @ sub_xty), 1e-12))
    d = len(col_indices)  # predictores sin intercepto
    p_tot = d + 1
    tss = float(max(yty - float((xty[0] ** 2) / n), 1e-12))
    r2 = 1.0 - rss / tss
    adj_r2 = 1.0 - (rss / max(n - p_tot, 1)) / (tss / max(n - 1, 1))
    cp = rss / sigma2_full - (n - 2.0 * p_tot)
    ll_const = float(n) * (float(np.log(2.0 * np.pi)) + 1.0)
    aic = n * float(np.log(rss / n)) + ll_const + 2.0 * p_tot
    bic = n * float(np.log(rss / n)) + ll_const + float(np.log(n)) * p_tot
    return {
        "RSS": rss,
        "R2": r2,
        "Adj_R2": adj_r2,
        "Mallows_Cp": cp,
        "AIC": aic,
        "BIC": bic,
        "d_cols": d,
        "p_tot": p_tot,
    }


def _prepare_gram_cache(train_df: pd.DataFrame, all_cols: list[str], target_col: str) -> dict[str, Any]:
    X = _to_design_matrix(train_df, all_cols)
    y = train_df[target_col].astype(float).to_numpy()
    n = len(y)
    X_aug = np.column_stack([np.ones(n, dtype=float), X])
    xtx = X_aug.T @ X_aug
    xty = X_aug.T @ y
    yty = float(y @ y)
    full_stats = _score_subset_gram(xtx, xty, yty, n, 1.0, list(range(len(all_cols))))
    sigma2_full = full_stats["RSS"] / max(n - (len(all_cols) + 1), 1)
    return {
        "X": X,
        "y": y,
        "n": n,
        "xtx": xtx,
        "xty": xty,
        "yty": yty,
        "sigma2_full": sigma2_full,
        "col_to_idx": {c: i for i, c in enumerate(all_cols)},
    }


def _cv_rmse_cols(
    train_df: pd.DataFrame, cols: list[str], target_col: str = LOG_TARGET, cv_splits: int = 10, seed: int = SEED
) -> tuple[float, float]:
    y = train_df[target_col].astype(float).to_numpy()
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    if not cols:
        mses = []
        for tr_i, va_i in kf.split(y):
            pred = np.full(len(va_i), y[tr_i].mean())
            mses.append(mean_squared_error(y[va_i], pred))
        rmses = np.sqrt(mses)
    else:
        X = _to_design_matrix(train_df, cols)
        rmses = np.sqrt(
            -cross_val_score(LinearRegression(), X, y, cv=kf, scoring="neg_mean_squared_error")
        )
    return float(np.mean(rmses)), float(np.std(rmses, ddof=1) / np.sqrt(cv_splits))


def _compute_gram_bootstrap_variance(
    train_df: pd.DataFrame,
    all_cols: list[str],
    subsets_cols: list[list[str]],
    target_col: str = LOG_TARGET,
    n_boot: int = 100,
    eval_size: int = 2000,
    seed: int = SEED,
) -> list[tuple[float, float]]:
    """Calcula (std_pred, var_pred) de Bootstrap sobre subconjuntos usando caché de matrices de Gram."""
    n = len(train_df)
    X_all = np.column_stack([np.ones(n, dtype=float), _to_design_matrix(train_df, all_cols)])
    y = train_df[target_col].astype(float).to_numpy()
    col_idx = {c: i + 1 for i, c in enumerate(all_cols)}
    rng = np.random.default_rng(seed)
    eval_idx = rng.choice(n, size=min(eval_size, n), replace=False)
    X_eval = X_all[eval_idx]

    grams: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_boot):
        bi = rng.integers(0, n, size=n)
        Xb = X_all[bi]
        grams.append((Xb.T @ Xb, Xb.T @ y[bi]))

    out: list[tuple[float, float]] = []
    for sub in subsets_cols:
        idxs = [0, *(col_idx[c] for c in sub)]
        preds = np.empty((n_boot, len(eval_idx)), dtype=float)
        Xe = X_eval[:, idxs]
        ridge_eps = 1e-10 * np.eye(len(idxs))
        for b, (xtx_b, xty_b) in enumerate(grams):
            beta = np.linalg.solve(xtx_b[np.ix_(idxs, idxs)] + ridge_eps, xty_b[idxs])
            preds[b] = Xe @ beta
        var_b = float(np.mean(np.var(preds, axis=0, ddof=1)))
        out.append((float(np.sqrt(max(var_b, 0.0))), var_b))
    return out


def run_best_subset_blocks(
    train_df: pd.DataFrame,
    cols_core: list[str],
    target_col: str = LOG_TARGET,
    cv_splits: int = 10,
    seed: int = SEED,
    n_boot_var: int = 100,
) -> dict[str, Any]:
    """Evalúa exhaustivamente los 2^B subconjuntos sobre bloques e incluye métricas Sesgo-Varianza."""
    blocks = build_feature_blocks(cols_core)
    block_names = list(blocks.keys())
    all_cols = [c for b in block_names for c in blocks[b]]
    cache = _prepare_gram_cache(train_df, all_cols, target_col)

    best_by_k: dict[int, dict[str, Any]] = {}
    total_subsets = 1 << len(block_names)

    for k in range(0, len(block_names) + 1):
        best_rec: dict[str, Any] | None = None
        for combo in combinations(block_names, k):
            sel_cols = [c for b in combo for c in blocks[b]]
            idxs = [cache["col_to_idx"][c] for c in sel_cols]
            st = _score_subset_gram(
                cache["xtx"], cache["xty"], cache["yty"], cache["n"], cache["sigma2_full"], idxs
            )
            if best_rec is None or st["RSS"] < best_rec["RSS"]:
                best_rec = {
                    **st,
                    "k_bloques": k,
                    "bloques": ", ".join(combo) if combo else "(solo intercepto)",
                    "cols": sel_cols,
                }
        assert best_rec is not None
        cv_mean, cv_se = _cv_rmse_cols(train_df, best_rec["cols"], target_col, cv_splits, seed)
        tr_rmse = float(np.sqrt(best_rec["RSS"] / cache["n"]))
        best_rec["train_RMSE"] = tr_rmse
        best_rec["CV_RMSE"] = cv_mean
        best_rec["CV_SE"] = cv_se
        best_rec["gap_CV_train"] = float(cv_mean - tr_rmse)
        best_by_k[k] = best_rec

    boot_vars = _compute_gram_bootstrap_variance(
        train_df,
        all_cols,
        [best_by_k[k]["cols"] for k in range(0, len(block_names) + 1)],
        target_col=target_col,
        n_boot=n_boot_var,
        seed=seed,
    )
    for k, (sd_b, var_b) in enumerate(boot_vars):
        best_by_k[k]["boot_pred_std"] = sd_b
        best_by_k[k]["boot_pred_var"] = var_b

    path_df = pd.DataFrame(
        [
            {k: v for k, v in rec.items() if k != "cols"}
            for rec in best_by_k.values()
        ]
    )
    idx_min = int(path_df["CV_RMSE"].idxmin())
    thr_1se = float(path_df.loc[idx_min, "CV_RMSE"] + path_df.loc[idx_min, "CV_SE"])
    cands_1se = path_df[path_df["CV_RMSE"] <= thr_1se]
    k_1se = int(cands_1se["k_bloques"].min())

    return {
        "n_blocks": len(block_names),
        "blocks": blocks,
        "total_subsets": total_subsets,
        "path_df": path_df,
        "best_by_k": best_by_k,
        "winners": {
            "k_min_AIC": int(path_df.loc[path_df["AIC"].idxmin(), "k_bloques"]),
            "k_min_BIC": int(path_df.loc[path_df["BIC"].idxmin(), "k_bloques"]),
            "k_max_AdjR2": int(path_df.loc[path_df["Adj_R2"].idxmax(), "k_bloques"]),
            "k_min_Cp": int(path_df.loc[path_df["Mallows_Cp"].idxmin(), "k_bloques"]),
            "k_min_CV": int(path_df.loc[idx_min, "k_bloques"]),
            "k_1se_CV": k_1se,
            "cols_bic": best_by_k[int(path_df.loc[path_df["BIC"].idxmin(), "k_bloques"])]["cols"],
            "cols_1se": best_by_k[k_1se]["cols"],
        },
    }


def _stepwise_core(
    cache: dict[str, Any],
    blocks: dict[str, list[str]],
    mode: str,
    criterion: str,
) -> dict[str, Any]:
    """Ejecuta Forward, Backward o Híbrido (bidireccional) sobre bloques por BIC/AIC."""
    block_names = list(blocks.keys())
    block_idxs = {b: [cache["col_to_idx"][c] for c in cols] for b, cols in blocks.items()}

    def eval_blocks(active: list[str]) -> dict[str, float]:
        idxs = [i for b in active for i in block_idxs[b]]
        return _score_subset_gram(
            cache["xtx"], cache["xty"], cache["yty"], cache["n"], cache["sigma2_full"], idxs
        )

    if mode == "forward":
        current: list[str] = []
    elif mode == "backward":
        current = list(block_names)
    elif mode == "hybrid":
        current = []
    else:
        raise ValueError(f"Modo stepwise inválido: {mode}")

    cur_stats = eval_blocks(current)
    trace: list[dict[str, Any]] = [
        {"paso": 0, "accion": "inicio", "bloque": "-", **cur_stats, "k_bloques": len(current)}
    ]
    step = 0

    while True:
        improved = False
        if mode in ("forward", "hybrid"):
            remaining = [b for b in block_names if b not in current]
            if remaining:
                cands = []
                for b in remaining:
                    st = eval_blocks([*current, b])
                    cands.append((st[criterion], b, st))
                cands.sort(key=lambda t: t[0])
                best_val, best_b, best_st = cands[0]
                if best_val < cur_stats[criterion] - 1e-6:
                    current.append(best_b)
                    cur_stats = best_st
                    step += 1
                    trace.append(
                        {"paso": step, "accion": "agregar", "bloque": best_b, **cur_stats, "k_bloques": len(current)}
                    )
                    improved = True

        if mode in ("backward", "hybrid") and len(current) > 0:
            while len(current) > 0:
                cands_b = []
                for b in current:
                    rem = [x for x in current if x != b]
                    st = eval_blocks(rem)
                    cands_b.append((st[criterion], b, st))
                cands_b.sort(key=lambda t: t[0])
                best_val_b, worst_b, best_st_b = cands_b[0]
                if best_val_b < cur_stats[criterion] - 1e-6:
                    current.remove(worst_b)
                    cur_stats = best_st_b
                    step += 1
                    trace.append(
                        {"paso": step, "accion": "quitar", "bloque": worst_b, **cur_stats, "k_bloques": len(current)}
                    )
                    improved = True
                    if mode == "hybrid":
                        continue
                break

        if not improved:
            break

    selected_cols = [c for b in current for c in blocks[b]]
    return {
        "metodo": mode,
        "criterio": criterion,
        "k_bloques": len(current),
        "p_cols": len(selected_cols),
        "bloques": list(current),
        "cols": selected_cols,
        "final_stats": cur_stats,
        "trace_df": pd.DataFrame(trace),
    }


def run_stepwise_comparison(
    train_df: pd.DataFrame,
    cols_supervised: list[str],
    target_col: str = LOG_TARGET,
    cv_splits: int = 10,
    seed: int = SEED,
    group_blocks: bool = True,
) -> dict[str, Any]:
    """Compara Forward, Backward y Híbrido (AIC/BIC) por bloques conceptuales o por columnas."""
    blocks = build_feature_blocks(cols_supervised) if group_blocks else {c: [c] for c in cols_supervised}
    all_cols = [c for cols in blocks.values() for c in cols]
    cache = _prepare_gram_cache(train_df, all_cols, target_col)

    runs: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    for mode in ("forward", "backward", "hybrid"):
        for crit in ("BIC", "AIC"):
            res = _stepwise_core(cache, blocks, mode=mode, criterion=crit)
            cv_rmse, cv_se = _cv_rmse_cols(train_df, res["cols"], target_col, cv_splits, seed)
            res["CV_RMSE"] = cv_rmse
            res["CV_SE"] = cv_se
            key = f"{mode}_{crit}"
            runs[key] = res
            summary_rows.append(
                {
                    "estrategia": key,
                    "metodo": mode,
                    "criterio": crit,
                    "k_bloques": res["k_bloques"],
                    "p_cols": res["p_cols"],
                    "R2_train": round(res["final_stats"]["R2"], 5),
                    "Adj_R2": round(res["final_stats"]["Adj_R2"], 5),
                    "BIC": round(res["final_stats"]["BIC"], 1),
                    "AIC": round(res["final_stats"]["AIC"], 1),
                    "CV10_RMSE": round(cv_rmse, 5),
                    "CV10_SE": round(cv_se, 5),
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(["CV10_RMSE", "p_cols"]).reset_index(drop=True)
    return {
        "n_blocks": len(blocks),
        "group_blocks": group_blocks,
        "blocks": blocks,
        "runs": runs,
        "summary_df": summary_df,
    }


def evaluate_bias_variance_feature_path(
    train_df: pd.DataFrame,
    cols_supervised: list[str],
    target_col: str = LOG_TARGET,
    cv_splits: int = 10,
    n_boot_var: int = 100,
    seed: int = SEED,
) -> dict[str, Any]:
    """Traza la curva completa Sesgo-Varianza feature a feature (p = 1..P) con CV y varianza Bootstrap."""
    all_cols = list(cols_supervised)
    cache = _prepare_gram_cache(train_df, all_cols, target_col)
    col_to_idx = cache["col_to_idx"]

    current: list[str] = []
    remaining = list(all_cols)
    subsets: list[list[str]] = []
    rows: list[dict[str, Any]] = []

    for p in range(1, len(all_cols) + 1):
        best_tuple: tuple[dict[str, float], str] | None = None
        for c in remaining:
            idxs = [col_to_idx[x] for x in (*current, c)]
            st = _score_subset_gram(
                cache["xtx"], cache["xty"], cache["yty"], cache["n"], cache["sigma2_full"], idxs
            )
            if best_tuple is None or st["RSS"] < best_tuple[0]["RSS"]:
                best_tuple = (st, c)
        assert best_tuple is not None
        st, best_c = best_tuple
        current.append(best_c)
        remaining.remove(best_c)
        subsets.append(list(current))
        cv_rmse, cv_se = _cv_rmse_cols(train_df, current, target_col, cv_splits, seed)
        tr_rmse = float(np.sqrt(st["RSS"] / cache["n"]))
        rows.append(
            {
                "p": p,
                "added_feature": best_c,
                **st,
                "train_RMSE": tr_rmse,
                "CV_RMSE": cv_rmse,
                "CV_SE": cv_se,
                "gap_CV_train": float(cv_rmse - tr_rmse),
            }
        )

    boot_vars = _compute_gram_bootstrap_variance(
        train_df, all_cols, subsets, target_col=target_col, n_boot=n_boot_var, seed=seed
    )
    for row, (sd_b, var_b) in zip(rows, boot_vars):
        row["boot_pred_std"] = sd_b
        row["boot_pred_var"] = var_b

    path_df = pd.DataFrame(rows)
    idx_min = int(path_df["CV_RMSE"].idxmin())
    thr_1se = float(path_df.loc[idx_min, "CV_RMSE"] + path_df.loc[idx_min, "CV_SE"])
    p_1se = int(path_df.loc[path_df["CV_RMSE"] <= thr_1se, "p"].min())
    p_bic = int(path_df.loc[path_df["BIC"].idxmin(), "p"])
    p_aic = int(path_df.loc[path_df["AIC"].idxmin(), "p"])
    p_min_cv = int(path_df.loc[idx_min, "p"])
    cols_by_p = {p: cols for p, cols in enumerate(subsets, start=1)}

    return {
        "target_col": target_col,
        "path_df": path_df,
        "cols_by_p": cols_by_p,
        "p_min_cv": p_min_cv,
        "p_1se_cv": p_1se,
        "p_min_bic": p_bic,
        "p_min_aic": p_aic,
        "cols_1se": cols_by_p[p_1se],
        "cols_bic": cols_by_p[p_bic],
    }


def evaluate_resampling_methods(
    train_df: pd.DataFrame,
    cols: list[str],
    target_col: str = LOG_TARGET,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compara Conjunto de Validación (50/50, 70/30, 80/20), K-Fold (K=5,10) y LOOCV."""
    X = _to_design_matrix(train_df, cols)
    y = train_df[target_col].astype(float).to_numpy()
    rows: list[dict[str, Any]] = []
    split_records: list[dict[str, Any]] = []

    for label, test_size in [("Validación 50/50", 0.50), ("Validación 70/30", 0.30), ("Validación 80/20", 0.20)]:
        ss = ShuffleSplit(n_splits=10, test_size=test_size, random_state=seed)
        rmses = np.sqrt(-cross_val_score(LinearRegression(), X, y, cv=ss, scoring="neg_mean_squared_error"))
        for r_idx, val in enumerate(rmses):
            split_records.append({"metodo": label, "iteracion": r_idx, "RMSE": float(val)})
        rows.append(
            {
                "esquema": label,
                "repeticiones": 10,
                "RMSE_medio": round(float(np.mean(rmses)), 5),
                "RMSE_std": round(float(np.std(rmses, ddof=1)), 5),
                "RMSE_min": round(float(np.min(rmses)), 5),
                "RMSE_max": round(float(np.max(rmses)), 5),
            }
        )

    for k in (5, 10):
        kf = KFold(n_splits=k, shuffle=True, random_state=seed)
        rmses = np.sqrt(-cross_val_score(LinearRegression(), X, y, cv=kf, scoring="neg_mean_squared_error"))
        for f_idx, val in enumerate(rmses):
            split_records.append({"metodo": f"K-Fold (K={k})", "iteracion": f_idx, "RMSE": float(val)})
        rows.append(
            {
                "esquema": f"K-Fold (K={k})",
                "repeticiones": k,
                "RMSE_medio": round(float(np.mean(rmses)), 5),
                "RMSE_std": round(float(np.std(rmses, ddof=1)), 5),
                "RMSE_min": round(float(np.min(rmses)), 5),
                "RMSE_max": round(float(np.max(rmses)), 5),
            }
        )

    # LOOCV exacto mediante matriz Hat: e_i / (1 - h_ii)
    X_c = np.column_stack([np.ones(len(y), dtype=float), X])
    q, _ = np.linalg.qr(X_c, mode="reduced")
    h = np.sum(q**2, axis=1)
    beta, *_ = np.linalg.lstsq(X_c, y, rcond=None)
    resid = y - X_c @ beta
    loocv_errs = resid / np.clip(1.0 - h, 1e-6, None)
    loocv_rmse = float(np.sqrt(np.mean(loocv_errs**2)))
    rows.append(
        {
            "esquema": "LOOCV (exacto)",
            "repeticiones": len(y),
            "RMSE_medio": round(loocv_rmse, 5),
            "RMSE_std": 0.0,
            "RMSE_min": round(loocv_rmse, 5),
            "RMSE_max": round(loocv_rmse, 5),
        }
    )

    return {
        "summary_df": pd.DataFrame(rows),
        "split_records_df": pd.DataFrame(split_records),
        "loocv_rmse": loocv_rmse,
    }


def bootstrap_ols_coefficients(
    train_df: pd.DataFrame,
    cols: list[str],
    target_col: str = LOG_TARGET,
    n_boot: int = 400,
    seed: int = SEED,
) -> pd.DataFrame:
    """Estima SE bootstrap e IC 95% de coeficientes OLS comparando contra SE teórico."""
    X_df = train_df[cols].astype(float)
    X_const = sm.add_constant(X_df, has_constant="add")
    y = train_df[target_col].astype(float).to_numpy()
    ols = sm.OLS(y, X_const).fit()

    X_mat = X_const.to_numpy()
    n = len(y)
    rng = np.random.default_rng(seed)
    boot_betas = np.empty((n_boot, X_mat.shape[1]), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = X_mat[idx]
        yb = y[idx]
        boot_betas[b], *_ = np.linalg.lstsq(xb, yb, rcond=None)

    se_boot = boot_betas.std(axis=0, ddof=1)
    ci_inf = np.percentile(boot_betas, 2.5, axis=0)
    ci_sup = np.percentile(boot_betas, 97.5, axis=0)
    same_sign_pct = np.mean(np.sign(boot_betas) == np.sign(ols.params.to_numpy()), axis=0) * 100.0

    df = pd.DataFrame(
        {
            "variable": ols.params.index,
            "coef_OLS": np.round(ols.params.to_numpy(), 5),
            "SE_OLS": np.round(ols.bse.to_numpy(), 5),
            "SE_boot": np.round(se_boot, 5),
            "ratio_SE_boot_OLS": np.round(se_boot / np.clip(ols.bse.to_numpy(), 1e-8, None), 3),
            "IC95_boot_inf": np.round(ci_inf, 5),
            "IC95_boot_sup": np.round(ci_sup, 5),
            "estabilidad_signo_pct": np.round(same_sign_pct, 1),
        }
    )
    df["abs_coef"] = df["coef_OLS"].abs()
    return df


def evaluate_shrinkage_models(
    train_df: pd.DataFrame,
    cols: list[str],
    target_col: str = LOG_TARGET,
    cv_splits: int = 10,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evalúa Ridge (L2), Lasso (L1) y ElasticNet en CV 10-fold con regla 1-SE y paths."""
    X = _to_design_matrix(train_df, cols)
    y = train_df[target_col].astype(float).to_numpy()
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    # Estandarización ajustada en train para comparar coeficientes estandarizados (path gráfico)
    scaler = StandardScaler().fit(X)
    X_s = scaler.transform(X)

    # OLS referencia estandarizada para razón ||beta||2 / ||beta_OLS||2
    ols_beta_s = LinearRegression().fit(X_s, y).coef_
    ols_l2 = float(np.linalg.norm(ols_beta_s))

    # --- Ridge path + CV (sin fuga con Pipeline) ---
    ridge_alphas = np.logspace(-2, 4, 60)
    ridge_cv_means, ridge_cv_ses = [], []
    for a in ridge_alphas:
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=float(a)))
        mses = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_squared_error")
        ridge_cv_means.append(float(np.mean(mses)))
        ridge_cv_ses.append(float(np.std(mses, ddof=1) / np.sqrt(cv_splits)))

    r_means = np.asarray(ridge_cv_means)
    r_ses = np.asarray(ridge_cv_ses)
    r_min_i = int(np.argmin(r_means))
    r_1se_i = int(np.where(r_means <= r_means[r_min_i] + r_ses[r_min_i])[0][-1])  # alphas ascendentes -> mayor alpha

    ridge_paths = np.asarray([Ridge(alpha=float(a)).fit(X_s, y).coef_ for a in ridge_alphas])
    ridge_l2_ratio = np.linalg.norm(ridge_paths, axis=1) / ols_l2

    # --- Lasso path + CV (malla escalada dinámicamente a std(y) para log_rent o RUB crudo) ---
    alpha_max = max(float(np.max(np.abs(X_s.T @ (y - y.mean()))) / len(y)), 1e-3)
    lasso_alphas = np.geomspace(alpha_max * 2.5e-5, alpha_max * 0.75, 65)
    lasso_cv_pipe = make_pipeline(
        StandardScaler(),
        LassoCV(alphas=lasso_alphas, cv=kf, max_iter=20000, random_state=seed),
    ).fit(X, y)
    lcv = lasso_cv_pipe.named_steps["lassocv"]
    l_alphas = lcv.alphas_  # descendentes en sklearn
    l_means = lcv.mse_path_.mean(axis=1)
    l_ses = lcv.mse_path_.std(axis=1, ddof=1) / np.sqrt(cv_splits)
    l_min_i = int(np.argmin(l_means))
    l_1se_i = int(np.where(l_means <= l_means[l_min_i] + l_ses[l_min_i])[0][0])  # mayor alpha = índice menor

    lasso_paths = np.asarray([Lasso(alpha=float(a), max_iter=20000).fit(X_s, y).coef_ for a in l_alphas])
    lasso_nz = np.sum(np.abs(lasso_paths) > 1e-7, axis=1)
    lasso_l2_ratio = np.linalg.norm(lasso_paths, axis=1) / ols_l2

    # --- Elastic Net CV ---
    enet_pipe = make_pipeline(
        StandardScaler(),
        ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95],
            alphas=np.geomspace(alpha_max * 2.5e-5, alpha_max * 0.75, 40),
            cv=kf,
            max_iter=20000,
            random_state=seed,
        ),
    ).fit(X, y)
    ecv = enet_pipe.named_steps["elasticnetcv"]
    # CV directo con alpha y l1_ratio fijos en KFold para comparativa homogénea
    enet_fixed_mses = -cross_val_score(
        make_pipeline(StandardScaler(), ElasticNet(alpha=float(ecv.alpha_), l1_ratio=float(ecv.l1_ratio_), max_iter=20000)),
        X,
        y,
        cv=kf,
        scoring="neg_mean_squared_error",
    )

    lasso_1se_model = make_pipeline(
        StandardScaler(), Lasso(alpha=float(l_alphas[l_1se_i]), max_iter=20000)
    ).fit(X, y)
    lasso_1se_coefs = lasso_1se_model.named_steps["lasso"].coef_
    kept_cols_1se = [c for c, b in zip(cols, lasso_1se_coefs) if abs(b) > 1e-7]
    dropped_cols_1se = [c for c, b in zip(cols, lasso_1se_coefs) if abs(b) <= 1e-7]

    summary_df = pd.DataFrame(
        [
            {
                "modelo": "Ridge (alpha_min)",
                "alpha": round(float(ridge_alphas[r_min_i]), 6),
                "l1_ratio": 0.0,
                "vars_activas": len(cols),
                "CV10_RMSE": round(float(np.sqrt(r_means[r_min_i])), 5),
                "CV10_SE": round(float(r_ses[r_min_i] / (2.0 * np.sqrt(r_means[r_min_i]))), 5),
            },
            {
                "modelo": "Ridge (alpha_1SE)",
                "alpha": round(float(ridge_alphas[r_1se_i]), 6),
                "l1_ratio": 0.0,
                "vars_activas": len(cols),
                "CV10_RMSE": round(float(np.sqrt(r_means[r_1se_i])), 5),
                "CV10_SE": round(float(r_ses[r_1se_i] / (2.0 * np.sqrt(r_means[r_1se_i]))), 5),
            },
            {
                "modelo": "Lasso (alpha_min)",
                "alpha": round(float(l_alphas[l_min_i]), 6),
                "l1_ratio": 1.0,
                "vars_activas": int(lasso_nz[l_min_i]),
                "CV10_RMSE": round(float(np.sqrt(l_means[l_min_i])), 5),
                "CV10_SE": round(float(l_ses[l_min_i] / (2.0 * np.sqrt(l_means[l_min_i]))), 5),
            },
            {
                "modelo": "Lasso (alpha_1SE)",
                "alpha": round(float(l_alphas[l_1se_i]), 6),
                "l1_ratio": 1.0,
                "vars_activas": len(kept_cols_1se),
                "CV10_RMSE": round(float(np.sqrt(l_means[l_1se_i])), 5),
                "CV10_SE": round(float(l_ses[l_1se_i] / (2.0 * np.sqrt(l_means[l_1se_i]))), 5),
            },
            {
                "modelo": f"ElasticNet (l1={ecv.l1_ratio_:.2f})",
                "alpha": round(float(ecv.alpha_), 6),
                "l1_ratio": float(ecv.l1_ratio_),
                "vars_activas": int(np.sum(np.abs(ecv.coef_) > 1e-7)),
                "CV10_RMSE": round(float(np.sqrt(np.mean(enet_fixed_mses))), 5),
                "CV10_SE": round(float(np.std(np.sqrt(enet_fixed_mses), ddof=1) / np.sqrt(cv_splits)), 5),
            },
        ]
    )

    return {
        "cols": list(cols),
        "summary_df": summary_df,
        "ridge": {
            "alphas": ridge_alphas,
            "cv_mse": r_means,
            "cv_rmse": np.sqrt(r_means),
            "cv_se_mse": r_ses,
            "idx_min": r_min_i,
            "idx_1se": r_1se_i,
            "alpha_min": float(ridge_alphas[r_min_i]),
            "alpha_1se": float(ridge_alphas[r_1se_i]),
            "paths": ridge_paths,
            "l2_ratio": ridge_l2_ratio,
        },
        "lasso": {
            "alphas": l_alphas,
            "cv_mse": l_means,
            "cv_rmse": np.sqrt(l_means),
            "cv_se_mse": l_ses,
            "idx_min": l_min_i,
            "idx_1se": l_1se_i,
            "alpha_min": float(l_alphas[l_min_i]),
            "alpha_1se": float(l_alphas[l_1se_i]),
            "paths": lasso_paths,
            "l2_ratio": lasso_l2_ratio,
            "n_nonzero": lasso_nz,
            "kept_cols_1se": kept_cols_1se,
            "dropped_cols_1se": dropped_cols_1se,
        },
        "elastic_net": {
            "alpha": float(ecv.alpha_),
            "l1_ratio": float(ecv.l1_ratio_),
        },
    }


def evaluate_pcr_and_pls(
    train_df: pd.DataFrame,
    cols: list[str],
    target_col: str = LOG_TARGET,
    cv_splits: int = 10,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evalúa PCR y PLS desde M=1..p dentro de 10-fold CV sin fuga."""
    X = _to_design_matrix(train_df, cols)
    y = train_df[target_col].astype(float).to_numpy()
    p = X.shape[1]
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    m_grid = list(range(1, p + 1))

    # Varianza acumulada en train
    X_s_full = StandardScaler().fit_transform(X)
    pca_full = PCA().fit(X_s_full)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100.0

    # Precalcular transformaciones por fold para velocidad sin fuga
    pcr_rmses = np.zeros((cv_splits, len(m_grid)), dtype=float)
    pls_rmses = np.zeros((cv_splits, len(m_grid)), dtype=float)

    for f_i, (tr_i, va_i) in enumerate(kf.split(X)):
        sc = StandardScaler().fit(X[tr_i])
        X_tr_s = sc.transform(X[tr_i])
        X_va_s = sc.transform(X[va_i])
        y_tr, y_va = y[tr_i], y[va_i]

        # PCR usando PCA completo del fold y truncando las primeras M columnas
        pca_f = PCA(n_components=p).fit(X_tr_s)
        Z_tr_pca = pca_f.transform(X_tr_s)
        Z_va_pca = pca_f.transform(X_va_s)
        for m_i, m in enumerate(m_grid):
            lr = LinearRegression().fit(Z_tr_pca[:, :m], y_tr)
            pcr_rmses[f_i, m_i] = float(np.sqrt(mean_squared_error(y_va, lr.predict(Z_va_pca[:, :m]))))

        # PLS: ajustar hasta min(p-1, 30) componentes (evita degenerar y_ss≈0 en NIPALS al agotar señal)
        pls_fit_m = max(1, min(p - 1, 30))
        pls_f = PLSRegression(n_components=pls_fit_m, scale=False).fit(X_tr_s, y_tr)
        T_tr_pls = pls_f.transform(X_tr_s)
        T_va_pls = pls_f.transform(X_va_s)
        for m_i, m in enumerate(m_grid):
            if m <= pls_fit_m:
                lr_pls = LinearRegression().fit(T_tr_pls[:, :m], y_tr)
                pred = lr_pls.predict(T_va_pls[:, :m])
            else:
                pred = LinearRegression().fit(X_tr_s, y_tr).predict(X_va_s)
            pls_rmses[f_i, m_i] = float(np.sqrt(mean_squared_error(y_va, pred)))

    pcr_mean = pcr_rmses.mean(axis=0)
    pcr_se = pcr_rmses.std(axis=0, ddof=1) / np.sqrt(cv_splits)
    pls_mean = pls_rmses.mean(axis=0)
    pls_se = pls_rmses.std(axis=0, ddof=1) / np.sqrt(cv_splits)

    pcr_min_m = int(m_grid[int(np.argmin(pcr_mean))])
    pcr_thr = float(pcr_mean.min() + pcr_se[int(np.argmin(pcr_mean))])
    pcr_1se_m = int(m_grid[int(np.where(pcr_mean <= pcr_thr)[0][0])])

    pls_min_m = int(m_grid[int(np.argmin(pls_mean))])
    pls_thr = float(pls_mean.min() + pls_se[int(np.argmin(pls_mean))])
    pls_1se_m = int(m_grid[int(np.where(pls_mean <= pls_thr)[0][0])])

    curve_df = pd.DataFrame(
        {
            "M_componentes": m_grid,
            "var_acum_X_pct": np.round(cum_var, 2),
            "PCR_CV_RMSE": pcr_mean,
            "PCR_CV_SE": pcr_se,
            "PLS_CV_RMSE": pls_mean,
            "PLS_CV_SE": pls_se,
        }
    )

    return {
        "curve_df": curve_df,
        "pcr_min_m": pcr_min_m,
        "pcr_1se_m": pcr_1se_m,
        "pls_min_m": pls_min_m,
        "pls_1se_m": pls_1se_m,
    }


def _interaction_design(df: pd.DataFrame, cols: list[str], cluster_ids: list[int]) -> tuple[np.ndarray, list[str]]:
    """Construye matriz global + dummies de clúster + interacciones con área y centro."""
    X_base = df[cols].astype(float)
    ref_cid = min(cluster_ids)
    cl_dummies = pd.DataFrame(index=df.index)
    inter_df = pd.DataFrame(index=df.index)
    for cid in sorted(cluster_ids):
        if cid == ref_cid:
            continue
        ind = (df["cluster_market_id"].to_numpy() == cid).astype(float)
        cl_dummies[f"cluster_{cid}"] = ind
        inter_df[f"cluster_{cid}_x_area"] = ind * df["log_area_z"].astype(float).to_numpy()
        inter_df[f"cluster_{cid}_x_center"] = ind * df["log_center_z"].astype(float).to_numpy()
        inter_df[f"cluster_{cid}_x_metro"] = ind * df["log_metro_z"].astype(float).to_numpy()
    comb = pd.concat([X_base, cl_dummies, inter_df], axis=1)
    return comb.to_numpy(dtype=float), list(comb.columns)


def evaluate_segmented_regression(
    train_df: pd.DataFrame,
    cols: list[str],
    ridge_alpha: float = 0.5,
    target_col: str = LOG_TARGET,
    cv_splits: int = 10,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compara en CV 10-fold: Global vs Global+Interacciones Clúster vs RidgeCV por segmento."""
    is_log = target_col == LOG_TARGET
    target_label = "log_rent" if is_log else "RUB crudo"
    X_base = _to_design_matrix(train_df, cols)
    y = train_df[target_col].astype(float).to_numpy()
    y_rub = train_df[TARGET].astype(float).to_numpy()
    clusters = train_df["cluster_market_id"].astype(int).to_numpy()
    cluster_ids = sorted(int(c) for c in np.unique(clusters))
    X_int, int_cols = _interaction_design(train_df, cols, cluster_ids)

    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    n = len(train_df)
    oof_global = np.zeros(n, dtype=float)
    oof_inter = np.zeros(n, dtype=float)
    oof_seg_ols = np.zeros(n, dtype=float)
    oof_seg_ridge = np.zeros(n, dtype=float)

    for tr_i, va_i in kf.split(X_base):
        m_glob = make_pipeline(StandardScaler(), Ridge(alpha=float(ridge_alpha))).fit(X_base[tr_i], y[tr_i])
        oof_global[va_i] = m_glob.predict(X_base[va_i])

        m_int = make_pipeline(StandardScaler(), Ridge(alpha=float(ridge_alpha))).fit(X_int[tr_i], y[tr_i])
        oof_inter[va_i] = m_int.predict(X_int[va_i])

        cl_tr = clusters[tr_i]
        cl_va = clusters[va_i]
        for cid in cluster_ids:
            mtr = cl_tr == cid
            mva = cl_va == cid
            if not mva.any():
                continue
            m_ols_c = LinearRegression().fit(X_base[tr_i][mtr], y[tr_i][mtr])
            oof_seg_ols[va_i[mva]] = m_ols_c.predict(X_base[va_i][mva])

            m_rdg_c = make_pipeline(
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-2, 3, 25)),
            ).fit(X_base[tr_i][mtr], y[tr_i][mtr])
            oof_seg_ridge[va_i[mva]] = m_rdg_c.predict(X_base[va_i][mva])

    def _strat_row(label: str, oof_pred: np.ndarray) -> dict[str, Any]:
        resid = y - oof_pred
        pred_rub = _to_rub_scale(oof_pred, is_log=is_log)
        row: dict[str, Any] = {
            "estrategia": label,
            "target_scale": target_label,
            "R2_objetivo": round(float(r2_score(y, oof_pred)), 5),
            "RMSE_log": round(float(np.sqrt(mean_squared_error(y, oof_pred))), 5) if is_log else np.nan,
            "MAE_log": round(float(mean_absolute_error(y, oof_pred)), 5) if is_log else np.nan,
            **_rub_metrics(y_rub, pred_rub),
            "resid_skew": round(float(_scipy_skew(resid)), 3),
            "resid_kurt": round(float(_scipy_kurtosis(resid, fisher=False)), 2),
        }
        return row

    comp_df = pd.DataFrame(
        [
            _strat_row("Global Ridge (45)", oof_global),
            _strat_row("Global + Interacciones Clúster", oof_inter),
            _strat_row("Segmentado OLS (5 rectas)", oof_seg_ols),
            _strat_row("Segmentado RidgeCV (5 rectas)", oof_seg_ridge),
        ]
    )

    # Perfil y elasticidades ajustadas en todo train por segmento
    id_to_label = train_df.groupby("cluster_market_id")["cluster_market_label"].first().to_dict()
    seg_rows: list[dict[str, Any]] = []
    for cid in cluster_ids:
        mask = clusters == cid
        m_c = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 3, 25)),
        ).fit(X_base[mask], y[mask])
        betas_raw = Ridge(alpha=float(m_c.named_steps["ridgecv"].alpha_)).fit(X_base[mask], y[mask]).coef_
        beta_map = dict(zip(cols, betas_raw))
        seg_rows.append(
            {
                "cluster_id": cid,
                "segmento": id_to_label[cid],
                "n_train": int(mask.sum()),
                "alpha_ridge": round(float(m_c.named_steps["ridgecv"].alpha_), 3),
                "RMSE_OOF_Global": round(float(np.sqrt(mean_squared_error(y[mask], oof_global[mask]))), 5),
                "RMSE_OOF_Segmentado": round(float(np.sqrt(mean_squared_error(y[mask], oof_seg_ridge[mask]))), 5),
                "R2_OOF_Global": round(float(r2_score(y[mask], oof_global[mask])), 5),
                "R2_OOF_Segmentado": round(float(r2_score(y[mask], oof_seg_ridge[mask])), 5),
                "resid_skew_seg": round(float(_scipy_skew(y[mask] - oof_seg_ridge[mask])), 3),
                "beta_log_area_z": round(float(beta_map["log_area_z"]), 4),
                "beta_log_center_z": round(float(beta_map["log_center_z"]), 4),
                "beta_log_metro_z": round(float(beta_map["log_metro_z"]), 4),
                "beta_renovation_designer": round(float(beta_map["renovation_designer"]), 4),
            }
        )

    return {
        "target_col": target_col,
        "target_label": target_label,
        "comparison_cv_df": comp_df,
        "segment_profiles_df": pd.DataFrame(seg_rows),
        "interaction_cols": int_cols,
        "oof_preds": {
            "global": oof_global,
            "interacciones": oof_inter,
            "seg_ols": oof_seg_ols,
            "seg_ridge": oof_seg_ridge,
        },
        "oof_resid_seg": y - oof_seg_ridge,
        "oof_resid_global": y - oof_global,
        "oof_resid_seg_std": (y - oof_seg_ridge) / max(float(np.std(y - oof_seg_ridge)), 1e-8),
        "oof_resid_global_std": (y - oof_global) / max(float(np.std(y - oof_global)), 1e-8),
    }


def compare_raw_vs_log_segmented(
    train_df: pd.DataFrame,
    cols: list[str],
    ridge_alpha_raw: float = 1.0,
    ridge_alpha_log: float = 1.0,
    cv_splits: int = 10,
    seed: int = SEED,
) -> dict[str, Any]:
    """Ejecuta evaluación CV segmentada en RUB crudo vs log_rent para contraste directo."""
    raw_res = evaluate_segmented_regression(
        train_df, cols, ridge_alpha=ridge_alpha_raw, target_col=TARGET, cv_splits=cv_splits, seed=seed
    )
    log_res = evaluate_segmented_regression(
        train_df, cols, ridge_alpha=ridge_alpha_log, target_col=LOG_TARGET, cv_splits=cv_splits, seed=seed
    )
    combined_df = pd.concat([raw_res["comparison_cv_df"], log_res["comparison_cv_df"]], ignore_index=True)
    return {
        "raw": raw_res,
        "log": log_res,
        "combined_cv_df": combined_df,
    }


def _evaluate_track_candidates(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols_core_38: list[str],
    cols_supervised_45: list[str],
    cols_stepwise_bic: list[str],
    shrinkage_res: dict[str, Any],
    pcr_pls_res: dict[str, Any],
    target_col: str,
    cols_parsimonious: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Entrena todos los modelos de una pista (RUB crudo o log_rent) en train y evalúa en test."""
    is_log = target_col == LOG_TARGET
    tag = "log_rent" if is_log else "RUB crudo"
    y_tr = train_df[target_col].astype(float).to_numpy()
    y_te = test_df[target_col].astype(float).to_numpy()
    y_rub_tr = train_df[TARGET].astype(float).to_numpy()
    y_rub_te = test_df[TARGET].astype(float).to_numpy()

    X38_tr, X38_te = _to_design_matrix(train_df, cols_core_38), _to_design_matrix(test_df, cols_core_38)
    X45_tr, X45_te = _to_design_matrix(train_df, cols_supervised_45), _to_design_matrix(test_df, cols_supervised_45)
    Xsw_tr, Xsw_te = _to_design_matrix(train_df, cols_stepwise_bic), _to_design_matrix(test_df, cols_stepwise_bic)

    cluster_ids = sorted(int(c) for c in train_df["cluster_market_id"].unique())
    Xint_tr, _ = _interaction_design(train_df, cols_supervised_45, cluster_ids)
    Xint_te, _ = _interaction_design(test_df, cols_supervised_45, cluster_ids)

    candidates: list[tuple[str, str, int, np.ndarray, np.ndarray]] = []

    def add_model(base_name: str, family: str, p_eff: int, est: Any, xtr: np.ndarray, xte: np.ndarray) -> None:
        est.fit(xtr, y_tr)
        p_tr = np.asarray(est.predict(xtr), dtype=float).ravel()
        p_te = np.asarray(est.predict(xte), dtype=float).ravel()
        candidates.append((f"{base_name} [{tag}]", family, p_eff, p_tr, p_te))

    add_model("OLS Core (38)", "OLS", len(cols_core_38), LinearRegression(), X38_tr, X38_te)
    if cols_parsimonious is not None:
        Xp_tr, Xp_te = _to_design_matrix(train_df, cols_parsimonious), _to_design_matrix(test_df, cols_parsimonious)
        add_model(
            f"OLS Parsimonioso 1-SE ({len(cols_parsimonious)})",
            "Selección",
            len(cols_parsimonious),
            LinearRegression(),
            Xp_tr,
            Xp_te,
        )
    add_model("OLS Stepwise BIC", "Selección", len(cols_stepwise_bic), LinearRegression(), Xsw_tr, Xsw_te)
    add_model("OLS Completo (45)", "OLS", len(cols_supervised_45), LinearRegression(), X45_tr, X45_te)
    add_model(
        "Ridge (alpha_1SE)",
        "Contracción",
        len(cols_supervised_45),
        make_pipeline(StandardScaler(), Ridge(alpha=shrinkage_res["ridge"]["alpha_1se"])),
        X45_tr,
        X45_te,
    )
    add_model(
        "Lasso (alpha_1SE)",
        "Contracción",
        len(shrinkage_res["lasso"]["kept_cols_1se"]),
        make_pipeline(StandardScaler(), Lasso(alpha=shrinkage_res["lasso"]["alpha_1se"], max_iter=20000)),
        X45_tr,
        X45_te,
    )
    enet_pipe_fit = make_pipeline(
        StandardScaler(),
        ElasticNet(
            alpha=shrinkage_res["elastic_net"]["alpha"],
            l1_ratio=shrinkage_res["elastic_net"]["l1_ratio"],
            max_iter=20000,
        ),
    ).fit(X45_tr, y_tr)
    enet_nz = int(np.sum(np.abs(enet_pipe_fit.named_steps["elasticnet"].coef_) > 1e-7))
    candidates.append(
        (
            f"ElasticNet (CV) [{tag}]",
            "Contracción",
            enet_nz,
            np.asarray(enet_pipe_fit.predict(X45_tr), dtype=float).ravel(),
            np.asarray(enet_pipe_fit.predict(X45_te), dtype=float).ravel(),
        )
    )
    add_model(
        f"PCR (M={pcr_pls_res['pcr_1se_m']})",
        "Reducción Dim.",
        pcr_pls_res["pcr_1se_m"],
        make_pipeline(StandardScaler(), PCA(n_components=pcr_pls_res["pcr_1se_m"]), LinearRegression()),
        X45_tr,
        X45_te,
    )
    add_model(
        f"PLS (M={pcr_pls_res['pls_1se_m']})",
        "Reducción Dim.",
        pcr_pls_res["pls_1se_m"],
        make_pipeline(StandardScaler(), PLSRegression(n_components=pcr_pls_res["pls_1se_m"], scale=False)),
        X45_tr,
        X45_te,
    )
    add_model(
        "Global Ridge + Interacciones Clúster",
        "Segmentación",
        Xint_tr.shape[1],
        make_pipeline(StandardScaler(), Ridge(alpha=shrinkage_res["ridge"]["alpha_min"])),
        Xint_tr,
        Xint_te,
    )

    cl_tr = train_df["cluster_market_id"].astype(int).to_numpy()
    cl_te = test_df["cluster_market_id"].astype(int).to_numpy()
    seg_tr = np.zeros(len(train_df), dtype=float)
    seg_te = np.zeros(len(test_df), dtype=float)
    for cid in cluster_ids:
        mtr = cl_tr == cid
        mte = cl_te == cid
        m_c = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 25))).fit(X45_tr[mtr], y_tr[mtr])
        seg_tr[mtr] = m_c.predict(X45_tr[mtr])
        if mte.any():
            seg_te[mte] = m_c.predict(X45_te[mte])
    candidates.append((f"Segmentado RidgeCV (5 clústeres) [{tag}]", "Segmentación", len(cols_supervised_45) * 5, seg_tr, seg_te))

    rows: list[dict[str, Any]] = []
    pred_dict_rub: dict[str, np.ndarray] = {}
    for name, family, p_eff, p_tr, p_te in candidates:
        p_tr_rub = _to_rub_scale(p_tr, is_log=is_log)
        p_te_rub = _to_rub_scale(p_te, is_log=is_log)
        tr_rub_m = _rub_metrics(y_rub_tr, p_tr_rub)
        te_rub_m = _rub_metrics(y_rub_te, p_te_rub)
        resid_tr = y_tr - p_tr
        log_m = _regression_metrics_log(y_te, p_te) if is_log else {"R2": np.nan, "RMSE_log": np.nan, "MAE_log": np.nan}
        rows.append(
            {
                "modelo": name,
                "target_scale": tag,
                "familia": family,
                "param_efectivos": p_eff,
                "R2_RUB_train": tr_rub_m["R2_RUB"],
                "R2_RUB_test": te_rub_m["R2_RUB"],
                "MAE_RUB_test": te_rub_m["MAE_RUB"],
                "RMSE_RUB_test": te_rub_m["RMSE_RUB"],
                "R2_log_test": log_m["R2"],
                "RMSE_log_test": log_m["RMSE_log"],
                "MAE_log_test": log_m["MAE_log"],
                "resid_skew_train": round(float(_scipy_skew(resid_tr)), 3),
                "resid_kurt_train": round(float(_scipy_kurtosis(resid_tr, fisher=False)), 2),
                "preds_neg_test": te_rub_m["preds_neg"],
            }
        )
        pred_dict_rub[name] = p_te_rub
    return rows, pred_dict_rub


def evaluate_models_on_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols_core_38: list[str],
    cols_supervised_45: list[str],
    cols_stepwise_bic_log: list[str],
    shrinkage_log: dict[str, Any],
    pcr_pls_log: dict[str, Any],
    raw_track: dict[str, Any] | None = None,
    cols_parsimonious_log: list[str] | None = None,
) -> dict[str, Any]:
    """Entrena todos los finalistas (RUB crudo y log_rent) en train y evalúa UNA vez en test."""
    rows_log, preds_rub_log = _evaluate_track_candidates(
        train_df,
        test_df,
        cols_core_38,
        cols_supervised_45,
        cols_stepwise_bic_log,
        shrinkage_log,
        pcr_pls_log,
        target_col=LOG_TARGET,
        cols_parsimonious=cols_parsimonious_log,
    )

    all_rows = list(rows_log)
    all_preds_rub = dict(preds_rub_log)
    if raw_track is not None:
        rows_raw, preds_rub_raw = _evaluate_track_candidates(
            train_df,
            test_df,
            cols_core_38,
            cols_supervised_45,
            raw_track["stepwise_cols"],
            raw_track["shrinkage_res"],
            raw_track["pcr_pls_res"],
            target_col=TARGET,
            cols_parsimonious=raw_track.get("parsimonious_cols"),
        )
        all_rows.extend(rows_raw)
        all_preds_rub.update(preds_rub_raw)

    bench_df = pd.DataFrame(all_rows).sort_values("MAE_RUB_test").reset_index(drop=True)

    # Desglose en test por segmento entre las opciones principales (Global vs Segmentado, Crudo vs log_rent)
    cluster_ids = sorted(int(c) for c in train_df["cluster_market_id"].unique())
    id_to_label = train_df.groupby("cluster_market_id")["cluster_market_label"].first().to_dict()
    cl_te = test_df["cluster_market_id"].astype(int).to_numpy()
    y_rub_te = test_df[TARGET].astype(float).to_numpy()

    p_ols_log = all_preds_rub["OLS Completo (45) [log_rent]"]
    p_seg_log = all_preds_rub["Segmentado RidgeCV (5 clústeres) [log_rent]"]
    p_seg_raw = all_preds_rub.get("Segmentado RidgeCV (5 clústeres) [RUB crudo]")

    seg_test_rows = []
    for cid in cluster_ids:
        mask = cl_te == cid
        yt = y_rub_te[mask]
        row = {
            "cluster_id": cid,
            "segmento": id_to_label[cid],
            "n_test": int(mask.sum()),
            "MAE_RUB_OLS_Global_log": _rub_metrics(yt, p_ols_log[mask])["MAE_RUB"],
            "MAE_RUB_Segmentado_log": _rub_metrics(yt, p_seg_log[mask])["MAE_RUB"],
            "RMSE_RUB_OLS_Global_log": _rub_metrics(yt, p_ols_log[mask])["RMSE_RUB"],
            "RMSE_RUB_Segmentado_log": _rub_metrics(yt, p_seg_log[mask])["RMSE_RUB"],
        }
        if p_seg_raw is not None:
            row["MAE_RUB_Segmentado_crudo"] = _rub_metrics(yt, p_seg_raw[mask])["MAE_RUB"]
            row["RMSE_RUB_Segmentado_crudo"] = _rub_metrics(yt, p_seg_raw[mask])["RMSE_RUB"]
        seg_test_rows.append(row)

    return {
        "benchmark_test_df": bench_df,
        "segment_test_df": pd.DataFrame(seg_test_rows),
        "predictions_test_rub": all_preds_rub,
    }


def save_regression_artifacts(
    test_df: pd.DataFrame,
    ols_45_raw_summary: dict[str, Any],
    ols_45_log_summary: dict[str, Any],
    stepwise_log_res: dict[str, Any],
    shrinkage_log_res: dict[str, Any],
    pcr_pls_log_res: dict[str, Any],
    seg_comp_res: dict[str, Any],
    test_eval_res: dict[str, Any],
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Exporta tabla de predicciones en test y manifiesto JSON comparativo (RUB crudo vs log_rent)."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    pred_out = test_df[["id", TARGET, LOG_TARGET, "cluster_market_id", "cluster_market_label"]].copy()
    preds = test_eval_res["predictions_test_rub"]
    pred_out["pred_rub_ols_45_log"] = np.round(preds["OLS Completo (45) [log_rent]"], 1)
    pred_out["pred_rub_lasso_1se_log"] = np.round(preds["Lasso (alpha_1SE) [log_rent]"], 1)
    pred_out["pred_rub_pls_1se_log"] = np.round(preds[f"PLS (M={pcr_pls_log_res['pls_1se_m']}) [log_rent]"], 1)
    pred_out["pred_rub_segmentado_log"] = np.round(preds["Segmentado RidgeCV (5 clústeres) [log_rent]"], 1)
    if "Segmentado RidgeCV (5 clústeres) [RUB crudo]" in preds:
        pred_out["pred_rub_ols_45_crudo"] = np.round(preds["OLS Completo (45) [RUB crudo]"], 1)
        pred_out["pred_rub_segmentado_crudo"] = np.round(preds["Segmentado RidgeCV (5 clústeres) [RUB crudo]"], 1)

    preds_path = processed_dir / "rentals_test_reg_predictions.csv"
    pred_out.to_csv(preds_path, index=False)

    bench = test_eval_res["benchmark_test_df"]
    best_row = bench.iloc[0].to_dict()
    manifest = {
        "ols_45_raw_diagnostics": ols_45_raw_summary,
        "ols_45_log_diagnostics": ols_45_log_summary,
        "stepwise_hybrid_bic_log": {
            "k_bloques": stepwise_log_res["runs"]["hybrid_BIC"]["k_bloques"],
            "p_cols": stepwise_log_res["runs"]["hybrid_BIC"]["p_cols"],
            "bloques": stepwise_log_res["runs"]["hybrid_BIC"]["bloques"],
            "cv10_rmse_log": round(float(stepwise_log_res["runs"]["hybrid_BIC"]["CV_RMSE"]), 5),
        },
        "lasso_1se_log": {
            "alpha": round(float(shrinkage_log_res["lasso"]["alpha_1se"]), 6),
            "n_vars_kept": len(shrinkage_log_res["lasso"]["kept_cols_1se"]),
            "dropped_cols": shrinkage_log_res["lasso"]["dropped_cols_1se"],
        },
        "pcr_vs_pls_log": {
            "pcr_min_m": pcr_pls_log_res["pcr_min_m"],
            "pcr_1se_m": pcr_pls_log_res["pcr_1se_m"],
            "pls_min_m": pcr_pls_log_res["pls_min_m"],
            "pls_1se_m": pcr_pls_log_res["pls_1se_m"],
        },
        "segmented_cv_raw_vs_log": seg_comp_res["combined_cv_df"].replace({np.nan: None}).to_dict(orient="records"),
        "best_test_model": {k: (None if pd.isna(v) else float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in best_row.items()},
        "test_benchmark": bench.replace({np.nan: None}).to_dict(orient="records"),
    }
    manifest_path = processed_dir / "regression_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"predictions_test": preds_path, "manifest": manifest_path}
