"""Pipeline de Clasificación (binaria desbalanceada y multiclase) anti-fuga."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import LOG_TARGET, PROCESSED_DIR, SEED, TARGET

SEGMENT_ORDER = ["Bajo", "Medio", "Alto"]
SEGMENT_TO_ID = {lbl: i for i, lbl in enumerate(SEGMENT_ORDER)}


def load_classification_inputs(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Carga matrices segmentadas, predicciones de regresión 05 y define targets sin fuga."""
    train = pd.read_csv(processed_dir / "rentals_train_clustered.csv")
    test = pd.read_csv(processed_dir / "rentals_test_clustered.csv")
    reg_preds = pd.read_csv(processed_dir / "rentals_test_reg_predictions.csv")
    feat_manifest = json.loads((processed_dir / "features_manifest.json").read_text(encoding="utf-8"))
    clust_manifest = json.loads((processed_dir / "clustering_manifest.json").read_text(encoding="utf-8"))

    cols = list(feat_manifest["features_supervised"])
    forbidden = {TARGET, LOG_TARGET, "rent_segment", "rent_per_sqm", "id", *feat_manifest["excluded_target_or_proxies"]}
    leaked = forbidden.intersection(cols)
    if leaked:
        raise ValueError(f"Se detectaron columnas con fuga en FEATURES_SUPERVISED: {sorted(leaked)}")
    if not set(train["id"]).isdisjoint(test["id"]):
        raise ValueError("Fuga detectada: IDs compartidos entre train y test.")

    # Alinear predicciones de 05 con el orden exacto de test
    reg_preds = test[["id"]].merge(reg_preds, on="id", how="left", validate="one_to_one")
    if reg_preds["pred_rub_segmentado_log"].isna().any():
        raise ValueError("Faltan predicciones de regresión 05 para filas de test.")

    # Umbral Top 10% Premium calculado ESTRICTAMENTE sobre train
    p90_cutoff = float(train[TARGET].quantile(0.90))
    y_bin_train = (train[TARGET].astype(float) >= p90_cutoff).astype(int).to_numpy()
    y_bin_test = (test[TARGET].astype(float) >= p90_cutoff).astype(int).to_numpy()

    tertile_cutoffs = [float(x) for x in feat_manifest["rent_tercile_cutoffs_train"]]
    y_seg_train = train["rent_segment"].map(SEGMENT_TO_ID).astype(int).to_numpy()
    y_seg_test = test["rent_segment"].map(SEGMENT_TO_ID).astype(int).to_numpy()

    return {
        "train": train,
        "test": test,
        "reg_preds_test": reg_preds,
        "features_supervised": cols,
        "features_manifest": feat_manifest,
        "clustering_manifest": clust_manifest,
        "p90_cutoff_train": p90_cutoff,
        "tertile_cutoffs_train": tertile_cutoffs,
        "y_bin_train": y_bin_train,
        "y_bin_test": y_bin_test,
        "y_seg_train": y_seg_train,
        "y_seg_test": y_seg_test,
    }


def _X(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].astype(float).to_numpy()


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Calcula Accuracy, Precision, Recall, Specificity, F1, ROC-AUC y conteos TN/FP/FN/TP."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    auc = float(roc_auc_score(y_true, y_proba)) if y_proba is not None else np.nan
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "Specificity": round(specificity, 5),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "AUC": round(auc, 5) if np.isfinite(auc) else np.nan,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Calcula métricas macro y Accuracy sobre las 3 clases (Bajo, Medio, Alto)."""
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "Precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "Recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "F1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 5),
    }


def tune_knn_and_tree(
    train_df: pd.DataFrame,
    cols: list[str],
    y_bin_train: np.ndarray,
    k_grid: list[int] | None = None,
    depth_grid: list[int] | None = None,
    cv_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Barrido CV estratificado para elegir K (KNN) y max_depth (Árbol) mostrando sesgo-varianza."""
    X = _X(train_df, cols)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    ks = k_grid or [1, 3, 5, 9, 15, 25, 35, 51, 75]
    depths = depth_grid or [2, 3, 4, 5, 6, 8, 10, 12, 16, 22]

    knn_rows: list[dict[str, Any]] = []
    for k in ks:
        tr_f1s, va_f1s, va_aucs, va_recs = [], [], [], []
        for tr_i, va_i in skf.split(X, y_bin_train):
            pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
            pipe.fit(X[tr_i], y_bin_train[tr_i])
            p_tr = pipe.predict(X[tr_i])
            p_va = pipe.predict(X[va_i])
            pr_va = pipe.predict_proba(X[va_i])[:, 1]
            tr_f1s.append(f1_score(y_bin_train[tr_i], p_tr, zero_division=0))
            va_f1s.append(f1_score(y_bin_train[va_i], p_va, zero_division=0))
            va_aucs.append(roc_auc_score(y_bin_train[va_i], pr_va))
            va_recs.append(recall_score(y_bin_train[va_i], p_va, zero_division=0))
        knn_rows.append(
            {
                "K": int(k),
                "F1_train": round(float(np.mean(tr_f1s)), 5),
                "F1_cv": round(float(np.mean(va_f1s)), 5),
                "AUC_cv": round(float(np.mean(va_aucs)), 5),
                "Recall_cv": round(float(np.mean(va_recs)), 5),
            }
        )

    tree_rows: list[dict[str, Any]] = []
    for d in depths:
        tr_f1s, va_f1s, va_aucs, va_recs = [], [], [], []
        for tr_i, va_i in skf.split(X, y_bin_train):
            clf = DecisionTreeClassifier(max_depth=d, min_samples_leaf=10, random_state=seed)
            clf.fit(X[tr_i], y_bin_train[tr_i])
            p_tr = clf.predict(X[tr_i])
            p_va = clf.predict(X[va_i])
            pr_va = clf.predict_proba(X[va_i])[:, 1]
            tr_f1s.append(f1_score(y_bin_train[tr_i], p_tr, zero_division=0))
            va_f1s.append(f1_score(y_bin_train[va_i], p_va, zero_division=0))
            va_aucs.append(roc_auc_score(y_bin_train[va_i], pr_va))
            va_recs.append(recall_score(y_bin_train[va_i], p_va, zero_division=0))
        tree_rows.append(
            {
                "max_depth": int(d),
                "F1_train": round(float(np.mean(tr_f1s)), 5),
                "F1_cv": round(float(np.mean(va_f1s)), 5),
                "AUC_cv": round(float(np.mean(va_aucs)), 5),
                "Recall_cv": round(float(np.mean(va_recs)), 5),
            }
        )

    knn_df = pd.DataFrame(knn_rows)
    tree_df = pd.DataFrame(tree_rows)
    best_k = int(knn_df.loc[knn_df["F1_cv"].idxmax(), "K"])
    best_depth = int(tree_df.loc[tree_df["F1_cv"].idxmax(), "max_depth"])

    # Árbol compacto interpretable (depth=3) ajustado en train para visualizar reglas
    tree_viz = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=seed).fit(X, y_bin_train)

    return {
        "knn_curve_df": knn_df,
        "tree_curve_df": tree_df,
        "best_k": best_k,
        "best_depth": best_depth,
        "tree_viz": tree_viz,
    }


def _make_xgb_binary(
    learning_rate: float = 0.05,
    n_estimators: int = 350,
    max_depth: int = 5,
    scale_pos_weight: float = 1.0,
    seed: int = SEED,
    early_stopping_rounds: int | None = None,
) -> XGBClassifier:
    kwargs: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_child_weight": 5,
        "gamma": 0.1,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.05,
        "reg_lambda": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": seed,
    }
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = early_stopping_rounds
    return XGBClassifier(**kwargs)


def study_xgboost_learning_rate_and_early_stopping(
    train_df: pd.DataFrame,
    cols: list[str],
    y_bin_train: np.ndarray,
    learning_rates: tuple[float, ...] = (0.3, 0.1, 0.03),
    max_estimators: int = 1000,
    patience: int = 40,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compara tasas de aprendizaje y early stopping en una partición interna dentro de train."""
    X = _X(train_df, cols)
    X_sub, X_val, y_sub, y_val = train_test_split(
        X, y_bin_train, test_size=0.2, stratify=y_bin_train, random_state=seed
    )
    curves: dict[float, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for lr in learning_rates:
        clf = _make_xgb_binary(
            learning_rate=lr,
            n_estimators=max_estimators,
            max_depth=5,
            scale_pos_weight=1.0,
            seed=seed,
            early_stopping_rounds=patience,
        )
        clf.fit(X_sub, y_sub, eval_set=[(X_sub, y_sub), (X_val, y_val)], verbose=False)
        res = clf.evals_result()
        val_loss = np.asarray(res["validation_1"]["logloss"], dtype=float)
        tr_loss = np.asarray(res["validation_0"]["logloss"], dtype=float)
        best_iter = int(clf.best_iteration) + 1
        best_val_loss = float(val_loss[clf.best_iteration])
        curves[lr] = {
            "train_logloss": tr_loss,
            "val_logloss": val_loss,
            "best_iteration": best_iter,
            "best_val_logloss": best_val_loss,
        }
        summary_rows.append(
            {
                "learning_rate": lr,
                "best_n_trees": best_iter,
                "stopped_at": len(val_loss),
                "best_val_logloss": round(best_val_loss, 5),
                "final_train_logloss": round(float(tr_loss[clf.best_iteration]), 5),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("best_val_logloss").reset_index(drop=True)
    best_lr = float(summary_df.iloc[0]["learning_rate"])
    best_n_trees = int(summary_df.iloc[0]["best_n_trees"])
    return {
        "curves": curves,
        "summary_df": summary_df,
        "best_learning_rate": best_lr,
        "best_n_trees": best_n_trees,
    }


def _sweep_thresholds(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[pd.DataFrame, float]:
    rows: list[dict[str, Any]] = []
    for t in np.round(np.arange(0.10, 0.91, 0.02), 2):
        m = compute_binary_metrics(y_true, (y_proba >= t).astype(int), y_proba=y_proba)
        rows.append({"umbral": float(t), **{k: m[k] for k in ("Accuracy", "Precision", "Recall", "Specificity", "F1")}})
    df = pd.DataFrame(rows)
    best_t = float(df.loc[df["F1"].idxmax(), "umbral"])
    return df, best_t


def evaluate_binary_classifiers_cv(
    train_df: pd.DataFrame,
    cols: list[str],
    y_bin_train: np.ndarray,
    best_k: int,
    best_depth: int,
    xgb_lr: float = 0.05,
    xgb_n_trees: int = 350,
    cv_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evalúa en CV estratificado 5-fold todos los clasificadores vistos y entrena finales en train."""
    X = _X(train_df, cols)
    n_neg = int((y_bin_train == 0).sum())
    n_pos = int((y_bin_train == 1).sum())
    pos_weight = n_neg / max(n_pos, 1)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    def build_models() -> dict[str, tuple[str, Any]]:
        return {
            "Dummy (Siempre No)": ("Baseline", DummyClassifier(strategy="most_frequent")),
            f"KNN (K={best_k})": ("Instancias", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1))),
            "Regresión Logística": ("Lineal", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, alpha=1.0, random_state=seed))),
            "Regresión Logística (bal.)": ("Lineal", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, alpha=1.0, class_weight="balanced", random_state=seed))),
            f"Árbol Decisión (prof={best_depth})": ("Árbol", DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=10, random_state=seed)),
            "Bagging (Árboles)": ("Ensamble", BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=seed), n_estimators=80, random_state=seed, n_jobs=-1)),
            "Random Forest": ("Ensamble", RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=3, random_state=seed, n_jobs=-1)),
            "AdaBoost": ("Boosting", AdaBoostClassifier(n_estimators=150, learning_rate=0.5, random_state=seed)),
            "Gradient Boosting": ("Boosting", GradientBoostingClassifier(n_estimators=200, learning_rate=0.08, max_depth=4, random_state=seed)),
            "XGBoost (estándar)": ("Boosting", _make_xgb_binary(learning_rate=xgb_lr, n_estimators=xgb_n_trees, max_depth=5, scale_pos_weight=1.0, seed=seed)),
            "XGBoost (balanceado)": ("Boosting", _make_xgb_binary(learning_rate=xgb_lr, n_estimators=xgb_n_trees, max_depth=5, scale_pos_weight=pos_weight, seed=seed)),
        }

    model_names = list(build_models().keys())
    families = {name: fam for name, (fam, _) in build_models().items()}
    oof_probas: dict[str, np.ndarray] = {name: np.zeros(len(y_bin_train), dtype=float) for name in model_names}
    oof_preds: dict[str, np.ndarray] = {name: np.zeros(len(y_bin_train), dtype=int) for name in model_names}

    for tr_i, va_i in skf.split(X, y_bin_train):
        fold_models = build_models()
        for name, (_, clf) in fold_models.items():
            clf.fit(X[tr_i], y_bin_train[tr_i])
            oof_preds[name][va_i] = clf.predict(X[va_i])
            if hasattr(clf, "predict_proba"):
                oof_probas[name][va_i] = clf.predict_proba(X[va_i])[:, 1]

    cv_rows: list[dict[str, Any]] = []
    for name in model_names:
        proba = None if name.startswith("Dummy") else oof_probas[name]
        m = compute_binary_metrics(y_bin_train, oof_preds[name], y_proba=proba)
        cv_rows.append({"modelo": name, "familia": families[name], **m})
    cv_summary_df = pd.DataFrame(cv_rows).sort_values(["F1", "AUC"], ascending=False, na_position="last").reset_index(drop=True)

    # Ajustar modelos finales sobre TODO train
    fitted_models: dict[str, Any] = {}
    for name, (_, clf) in build_models().items():
        clf.fit(X, y_bin_train)
        fitted_models[name] = clf

    # Elegir mejor modelo por AUC (desempate F1) entre los probabilísticos para análisis de umbral
    prob_df = cv_summary_df[~cv_summary_df["modelo"].str.startswith("Dummy")].sort_values(["AUC", "F1"], ascending=False)
    best_prob_model = str(prob_df.iloc[0]["modelo"])
    threshold_df, best_threshold_oof = _sweep_thresholds(y_bin_train, oof_probas[best_prob_model])

    rf_imp = pd.DataFrame(
        {"variable": cols, "importancia_RF": fitted_models["Random Forest"].feature_importances_}
    ).sort_values("importancia_RF", ascending=False).reset_index(drop=True)
    xgb_imp = pd.DataFrame(
        {"variable": cols, "importancia_XGB": fitted_models["XGBoost (estándar)"].feature_importances_}
    ).sort_values("importancia_XGB", ascending=False).reset_index(drop=True)
    imp_df = rf_imp.merge(xgb_imp, on="variable").sort_values("importancia_XGB", ascending=False).reset_index(drop=True)

    return {
        "scale_pos_weight": round(float(pos_weight), 3),
        "cv_summary_df": cv_summary_df,
        "oof_probas": oof_probas,
        "oof_preds": oof_preds,
        "fitted_models": fitted_models,
        "families": families,
        "best_prob_model": best_prob_model,
        "threshold_df": threshold_df,
        "best_threshold_oof": best_threshold_oof,
        "importance_df": imp_df,
    }


def evaluate_binary_on_test(
    test_df: pd.DataFrame,
    cols: list[str],
    y_bin_test: np.ndarray,
    binary_cv_res: dict[str, Any],
    reg_preds_test: pd.DataFrame,
    p90_cutoff: float,
) -> dict[str, Any]:
    """Evalúa UNA vez en test todos los clasificadores binarios + umbral OOF + Regresor 05."""
    X_te = _X(test_df, cols)
    rows: list[dict[str, Any]] = []
    test_probas: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, clf in binary_cv_res["fitted_models"].items():
        pred = clf.predict(X_te)
        proba = None if name.startswith("Dummy") else clf.predict_proba(X_te)[:, 1]
        m = compute_binary_metrics(y_bin_test, pred, y_proba=proba)
        rows.append({"modelo": name, "familia": binary_cv_res["families"][name], "umbral": 0.50, **m})
        test_preds[name] = pred
        if proba is not None:
            test_probas[name] = proba
            fpr, tpr, _ = roc_curve(y_bin_test, proba)
            roc_data[name] = (fpr, tpr, float(m["AUC"]))

    # Mejor modelo con umbral óptimo calibrado SOLO en OOF de train
    best_m = binary_cv_res["best_prob_model"]
    t_opt = binary_cv_res["best_threshold_oof"]
    pr_best = test_probas[best_m]
    pred_opt = (pr_best >= t_opt).astype(int)
    m_opt = compute_binary_metrics(y_bin_test, pred_opt, y_proba=pr_best)
    opt_label = f"{best_m} (umbral={t_opt:.2f})"
    rows.append({"modelo": opt_label, "familia": binary_cv_res["families"][best_m], "umbral": t_opt, **m_opt})
    test_preds[opt_label] = pred_opt

    # Baseline honesto: Regresor campeón de 05 + corte p90 de train
    pred_rub_05 = reg_preds_test["pred_rub_segmentado_log"].astype(float).to_numpy()
    pred_reg05_bin = (pred_rub_05 >= p90_cutoff).astype(int)
    m_reg = compute_binary_metrics(y_bin_test, pred_reg05_bin, y_proba=pred_rub_05)
    rows.append({"modelo": "Regresor 05 + corte p90", "familia": "Ref. Regresión", "umbral": round(p90_cutoff, 1), **m_reg})
    test_preds["Regresor 05 + corte p90"] = pred_reg05_bin
    fpr_r, tpr_r, _ = roc_curve(y_bin_test, pred_rub_05)
    roc_data["Regresor 05 + corte p90"] = (fpr_r, tpr_r, float(m_reg["AUC"]))

    bench_df = pd.DataFrame(rows).sort_values(["F1", "AUC"], ascending=False, na_position="last").reset_index(drop=True)
    return {
        "benchmark_test_df": bench_df,
        "test_probas": test_probas,
        "test_preds": test_preds,
        "roc_data": roc_data,
        "opt_threshold_label": opt_label,
    }


def evaluate_multiclass_rent_segment(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    y_seg_train: np.ndarray,
    y_seg_test: np.ndarray,
    reg_preds_test: pd.DataFrame,
    tertile_cutoffs: list[float],
    cv_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evalúa clasificación multiclase (Bajo/Medio/Alto) vs Regresor 05 + cortes de terciles."""
    X_tr = _X(train_df, cols)
    X_te = _X(test_df, cols)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    def build_mc() -> dict[str, tuple[str, Any]]:
        return {
            "Regresión Logística (multi)": ("Lineal", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))),
            "Árbol Decisión (prof=8)": ("Árbol", DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=seed)),
            "Random Forest (multi)": ("Ensamble", RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=3, random_state=seed, n_jobs=-1)),
            "XGBoost (multi)": ("Boosting", XGBClassifier(n_estimators=250, learning_rate=0.06, max_depth=5, subsample=0.85, colsample_bytree=0.85, objective="multi:softprob", num_class=3, eval_metric="mlogloss", tree_method="hist", random_state=seed, n_jobs=-1)),
        }

    names = list(build_mc().keys())
    families = {n: f for n, (f, _) in build_mc().items()}
    oof_preds = {n: np.zeros(len(y_seg_train), dtype=int) for n in names}

    for tr_i, va_i in skf.split(X_tr, y_seg_train):
        fmodels = build_mc()
        for name, (_, clf) in fmodels.items():
            clf.fit(X_tr[tr_i], y_seg_train[tr_i])
            oof_preds[name][va_i] = clf.predict(X_tr[va_i])

    cv_rows = []
    for name in names:
        m = compute_multiclass_metrics(y_seg_train, oof_preds[name])
        cv_rows.append({"modelo": name, "familia": families[name], **m})
    cv_df = pd.DataFrame(cv_rows).sort_values("F1_macro", ascending=False).reset_index(drop=True)

    # Evaluar UNA vez en test
    test_rows = []
    test_preds: dict[str, np.ndarray] = {}
    cms: dict[str, np.ndarray] = {}
    for name, (_, clf) in build_mc().items():
        clf.fit(X_tr, y_seg_train)
        pred_te = clf.predict(X_te)
        test_preds[name] = pred_te
        cms[name] = confusion_matrix(y_seg_test, pred_te, labels=[0, 1, 2])
        m = compute_multiclass_metrics(y_seg_test, pred_te)
        test_rows.append({"modelo": name, "familia": families[name], **m})

    # Referencia honesta: Regresor 05 + cortes de terciles de train
    lo, hi = tertile_cutoffs
    p_rub_05 = reg_preds_test["pred_rub_segmentado_log"].astype(float).to_numpy()
    pred_reg05_mc = np.where(p_rub_05 < lo, 0, np.where(p_rub_05 <= hi, 1, 2)).astype(int)
    test_preds["Regresor 05 + cortes"] = pred_reg05_mc
    cms["Regresor 05 + cortes"] = confusion_matrix(y_seg_test, pred_reg05_mc, labels=[0, 1, 2])
    m_reg = compute_multiclass_metrics(y_seg_test, pred_reg05_mc)
    test_rows.append({"modelo": "Regresor 05 + cortes", "familia": "Ref. Regresión", **m_reg})

    test_df_res = pd.DataFrame(test_rows).sort_values("F1_macro", ascending=False).reset_index(drop=True)
    best_direct = str(test_df_res.loc[test_df_res["familia"] != "Ref. Regresión", "modelo"].iloc[0])
    return {
        "cv_summary_df": cv_df,
        "benchmark_test_df": test_df_res,
        "test_preds": test_preds,
        "confusion_matrices": cms,
        "best_direct_model": best_direct,
    }


def save_classification_artifacts(
    test_df: pd.DataFrame,
    y_bin_test: np.ndarray,
    y_seg_test: np.ndarray,
    p90_cutoff: float,
    tertile_cutoffs: list[float],
    tuning_res: dict[str, Any],
    xgb_es_res: dict[str, Any],
    binary_cv_res: dict[str, Any],
    binary_test_res: dict[str, Any],
    mc_res: dict[str, Any],
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Exporta predicciones en test y manifiesto JSON de clasificación."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    best_prob = binary_cv_res["best_prob_model"]
    opt_lbl = binary_test_res["opt_threshold_label"]
    best_mc = mc_res["best_direct_model"]

    pred_out = test_df[["id", TARGET, "rent_segment", "cluster_market_id"]].copy()
    pred_out["is_premium_p90_real"] = y_bin_test
    pred_out["proba_premium_best"] = np.round(binary_test_res["test_probas"][best_prob], 5)
    pred_out["pred_premium_best_opt"] = binary_test_res["test_preds"][opt_lbl]
    pred_out["pred_premium_reg05"] = binary_test_res["test_preds"]["Regresor 05 + corte p90"]
    pred_out["segment_id_real"] = y_seg_test
    pred_out["pred_segment_direct"] = [SEGMENT_ORDER[i] for i in mc_res["test_preds"][best_mc]]
    pred_out["pred_segment_reg05"] = [SEGMENT_ORDER[i] for i in mc_res["test_preds"]["Regresor 05 + cortes"]]

    preds_path = processed_dir / "rentals_test_clf_predictions.csv"
    pred_out.to_csv(preds_path, index=False)

    bin_bench = binary_test_res["benchmark_test_df"]
    best_bin_row = bin_bench.iloc[0].to_dict()
    mc_bench = mc_res["benchmark_test_df"]
    manifest = {
        "p90_cutoff_train_rub": round(float(p90_cutoff), 2),
        "tertile_cutoffs_train_rub": [round(float(x), 2) for x in tertile_cutoffs],
        "positive_rate_train_test": {
            "test_pct": round(100.0 * float(y_bin_test.mean()), 2),
            "scale_pos_weight_train": binary_cv_res["scale_pos_weight"],
        },
        "tuning": {
            "knn_best_k": tuning_res["best_k"],
            "tree_best_depth": tuning_res["best_depth"],
            "xgb_best_learning_rate": xgb_es_res["best_learning_rate"],
            "xgb_best_n_trees": xgb_es_res["best_n_trees"],
        },
        "binary_best_prob_model_oof": best_prob,
        "binary_best_threshold_oof": binary_cv_res["best_threshold_oof"],
        "binary_best_test": {k: (None if pd.isna(v) else float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in best_bin_row.items()},
        "binary_test_benchmark": bin_bench.replace({np.nan: None}).to_dict(orient="records"),
        "multiclass_best_direct": best_mc,
        "multiclass_test_benchmark": mc_bench.to_dict(orient="records"),
    }
    manifest_path = processed_dir / "classification_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"predictions_test": preds_path, "manifest": manifest_path}
