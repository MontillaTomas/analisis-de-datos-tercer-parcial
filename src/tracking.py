"""Registro modular e idempotente de experimentos en MLflow (DagsHub o local)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, PROCESSED_DIR, ROOT_DIR


def _is_git_ignored_and_untracked(env_path: Path, root_dir: Path) -> None:
    if not (root_dir / ".git").exists():
        return
    ign = subprocess.run(["git", "check-ignore", "-q", str(env_path)], cwd=root_dir, capture_output=True)
    if ign.returncode != 0:
        raise RuntimeError(".env debe estar ignorado por Git antes de cargar credenciales.")
    trk = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(env_path)],
        cwd=root_dir,
        capture_output=True,
    )
    if trk.returncode == 0:
        raise RuntimeError(".env está versionado en Git; retíralo del índice antes de continuar.")


def configure_mlflow_tracking(
    tracking_uri: str | None = None,
    experiment_name: str = "Alquiler",
    root_dir: Path = ROOT_DIR,
) -> dict[str, Any]:
    """Configura el backend de MLflow desde argumento o desde .env sin exponer credenciales."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    if mlflow.active_run() is not None:
        mlflow.end_run()

    if tracking_uri is None:
        env_path = root_dir / ".env"
        if env_path.is_file():
            _is_git_ignored_and_untracked(env_path, root_dir)
            load_dotenv(dotenv_path=env_path, override=True)
        uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
        if uri:
            tok = os.environ.get("DAGSHUB_USER_TOKEN", "").strip()
            m = re.search(r"dagshub\.com/([^/]+)/", uri)
            if m and not os.environ.get("MLFLOW_TRACKING_USERNAME", "").strip():
                os.environ["MLFLOW_TRACKING_USERNAME"] = m.group(1)
            if tok and not os.environ.get("MLFLOW_TRACKING_PASSWORD", "").strip():
                os.environ["MLFLOW_TRACKING_PASSWORD"] = tok
        else:
            uri = f"sqlite:///{(root_dir / 'mlflow.db').as_posix()}"
    else:
        uri = tracking_uri

    mlflow.set_tracking_uri(uri)
    exp = mlflow.set_experiment(experiment_name)
    return {
        "tracking_uri": uri,
        "experiment_name": exp.name,
        "experiment_id": exp.experiment_id,
        "is_remote": uri.startswith("http"),
    }


def _compute_run_hash(params: dict[str, Any], metrics: dict[str, float]) -> str:
    payload = json.dumps({"params": params, "metrics": metrics}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _log_single_run(
    client: Any,
    experiment_id: str,
    run_key: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    texts: dict[str, str] | None = None,
    dicts: dict[str, Any] | None = None,
    artifact_paths: list[Path] | None = None,
) -> dict[str, Any]:
    import mlflow

    clean_params = {k: str(v) for k, v in params.items()}
    clean_metrics = {
        k: round(float(v), 6)
        for k, v in metrics.items()
        if v is not None and not pd.isna(v) and np.isfinite(float(v))
    }
    r_hash = _compute_run_hash(clean_params, clean_metrics)

    existing = client.search_runs(
        [experiment_id],
        filter_string=f"tags.run_key = '{run_key}' and attributes.status = 'FINISHED'",
        max_results=5,
    )
    for r in existing:
        if r.data.tags.get("pipeline_hash") == r_hash:
            return {
                "run_name": run_name,
                "run_id": r.info.run_id,
                "estado": r.info.status,
                "accion": "reutilizado",
                "n_metricas": len(clean_metrics),
                "n_artefactos": len(client.list_artifacts(r.info.run_id)),
            }

    for r in existing:
        client.set_tag(r.info.run_id, "superseded", "true")

    all_tags = {**tags, "run_key": run_key, "pipeline_hash": r_hash}
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name, tags=all_tags) as run:
        mlflow.log_params(clean_params)
        mlflow.log_metrics(clean_metrics)
        for rel_name, txt in (texts or {}).items():
            mlflow.log_text(txt, rel_name)
        for rel_name, obj in (dicts or {}).items():
            mlflow.log_dict(obj, rel_name)
        for p in artifact_paths or []:
            if p.is_file():
                mlflow.log_artifact(str(p), artifact_path="figuras" if p.suffix == ".png" else "artefactos")
        run_id = run.info.run_id

    remoto = client.get_run(run_id)
    assert remoto.info.status == "FINISHED", f"Run incompleto: {run_name}"
    return {
        "run_name": run_name,
        "run_id": run_id,
        "estado": remoto.info.status,
        "accion": "registrado",
        "n_metricas": len(clean_metrics),
        "n_artefactos": len(client.list_artifacts(run_id)),
    }


def log_pipeline_runs_to_mlflow(
    ols_38_log: dict[str, Any],
    ols_45_log: dict[str, Any],
    ols_45_raw: dict[str, Any] | None,
    stepwise_log: dict[str, Any],
    shrinkage_log: dict[str, Any],
    pcr_pls_log: dict[str, Any],
    seg_comp_res: dict[str, Any],
    test_eval_res: dict[str, Any],
    feat_manifest: dict[str, Any],
    clust_manifest: dict[str, Any],
    raw_track: dict[str, Any] | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = "Alquiler",
    figures_dir: Path = FIGURES_DIR,
    processed_dir: Path = PROCESSED_DIR,
    root_dir: Path = ROOT_DIR,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Registra de manera idempotente el baseline (EDA/FE + Clustering) y modelos Crudo vs log_rent en MLflow."""
    from mlflow.tracking import MlflowClient

    cfg = configure_mlflow_tracking(tracking_uri=tracking_uri, experiment_name=experiment_name, root_dir=root_dir)
    client = MlflowClient()
    exp_id = cfg["experiment_id"]
    records: list[dict[str, Any]] = []

    # 1. Baseline EDA + FE
    fe_metrics = {
        "n_train": float(feat_manifest["n_train"]),
        "n_test": float(feat_manifest["n_test"]),
        "p_core_38": float(len(feat_manifest["features_core_38"])),
        "p_supervised_45": float(len(feat_manifest["features_supervised"])),
        "cv_r2_pool_train": float(feat_manifest["supervised_cv_r2"]),
        "cv_rmse_pool_train": float(feat_manifest["supervised_cv_rmse"]),
        "max_vif_train": float(feat_manifest["max_vif_train"]),
    }
    records.append(
        _log_single_run(
            client,
            exp_id,
            run_key="01_03_EDA_FE_Baseline",
            run_name="01_03_EDA_FE_Baseline",
            params={
                "etapa": "01_EDA + 02_Limpieza + 03_FE",
                "split": "80/20 estratificado por okrug",
                "exclusiones_fuga": ", ".join(feat_manifest["excluded_target_or_proxies"]),
            },
            metrics=fe_metrics,
            tags={"etapa": "baseline_fe", "pipeline": "alquiler"},
            dicts={"features_manifest.json": feat_manifest},
            artifact_paths=[figures_dir / "15_fe_transformaciones_y_saltos.png", figures_dir / "16_fe_vif_y_proxies.png"],
        )
    )

    # 2. Baseline Clustering (K-Means++ Mkt_3D K=5 + DBSCAN GIS)
    records.append(
        _log_single_run(
            client,
            exp_id,
            run_key="04_Clustering_Mkt3D_K5",
            run_name="04_Clustering_Mkt3D_K5",
            params={
                "etapa": "04_Clustering",
                "espacio": clust_manifest["primary_space"],
                "algoritmo": clust_manifest["primary_algorithm"],
                "k_clusters": clust_manifest["k_clusters"],
                "gis_algoritmo": clust_manifest["gis_algorithm"],
                "gis_eps_km": clust_manifest["gis_eps_km"],
            },
            metrics={
                "train_silhouette": float(clust_manifest["train_silhouette"]),
                "test_silhouette": float(clust_manifest["test_silhouette"]),
                "train_fom_std_log_rent": float(clust_manifest["train_fom_std_log_rent"]),
                "test_fom_std_log_rent": float(clust_manifest["test_fom_std_log_rent"]),
                "gis_noise_pct_train": float(clust_manifest["gis_noise_pct_train"]),
            },
            tags={"etapa": "clustering", "pipeline": "alquiler"},
            dicts={"clustering_manifest.json": clust_manifest},
            artifact_paths=[
                figures_dir / "17_clustering_criterios_k.png",
                figures_dir / "18a_clustering_comparativa_visual_k_tsne.png",
                figures_dir / "18b_clustering_comparativa_visual_k_pca.png",
                figures_dir / "19_clustering_silueta_y_ejes.png",
                figures_dir / "20_clustering_gis_y_algoritmos.png",
                figures_dir / "21_clustering_perfiles_y_test.png",
            ],
        )
    )

    # 3. Candidatos y campeón de Regresión (ambas escalas: RUB crudo vs log_rent)
    bench = test_eval_res["benchmark_test_df"]
    best_model_name = str(bench.iloc[0]["modelo"])
    key_map = {
        "OLS Core (38) [log_rent]": "05_OLS_Core_38",
        "OLS Stepwise BIC [log_rent]": "05_OLS_Stepwise_Hibrido_BIC_39",
        "OLS Completo (45) [log_rent]": "05_OLS_Completo_45",
        "Ridge (alpha_1SE) [log_rent]": "05_Ridge_alpha_1SE_45",
        "Lasso (alpha_1SE) [log_rent]": "05_Lasso_alpha_1SE_34",
        "ElasticNet (CV) [log_rent]": "05_ElasticNet_CV",
        f"PCR (M={pcr_pls_log['pcr_1se_m']}) [log_rent]": "05_PCR_M45",
        f"PLS (M={pcr_pls_log['pls_1se_m']}) [log_rent]": "05_PLS_1SE_M7",
        "Global Ridge + Interacciones Clúster [log_rent]": "05_Global_Ridge_Interacciones_Cluster",
        "Segmentado RidgeCV (5 clústeres) [log_rent]": "05_Segmentado_RidgeCV_5_Clusters",
    }

    ols_38_sum = ols_38_log["summary"]
    ols_45_log_sum = ols_45_log["summary"]
    ols_45_raw_sum = ols_45_raw["summary"] if ols_45_raw is not None else None
    sw_bic_log = stepwise_log["runs"]["hybrid_BIC"]
    log_seg_res = seg_comp_res["log"]

    for _, row in bench.iterrows():
        m_name = str(row["modelo"])
        t_scale = str(row["target_scale"])
        r_key = key_map.get(m_name, f"05_{re.sub(r'[^A-Za-z0-9_]+', '_', m_name).strip('_')}")
        is_best = m_name == best_model_name

        metrics: dict[str, Any] = {
            "r2_rub_train": row["R2_RUB_train"],
            "r2_rub_test": row["R2_RUB_test"],
            "mae_rub_test": row["MAE_RUB_test"],
            "rmse_rub_test": row["RMSE_RUB_test"],
            "r2_log_test": row["R2_log_test"],
            "rmse_log_test": row["RMSE_log_test"],
            "mae_log_test": row["MAE_log_test"],
            "resid_skew_train": row["resid_skew_train"],
            "resid_kurt_train": row["resid_kurt_train"],
            "preds_neg_test": row["preds_neg_test"],
        }
        texts: dict[str, str] = {}
        dicts: dict[str, Any] = {}
        figs: list[Path] = []
        extra_params: dict[str, Any] = {"target_scale": t_scale}

        if m_name == "OLS Core (38) [log_rent]":
            metrics.update({"aic_train": ols_38_sum["AIC"], "bic_train": ols_38_sum["BIC"], "loocv_rmse_train": ols_38_sum["LOOCV_RMSE"], "vif_max": ols_38_sum["vif_max"]})
            texts["resumen_ols_38.txt"] = ols_38_log["model"].summary().as_text()
            texts["coeficientes_38.csv"] = ols_38_log["coef_df"].to_csv(index=False)
        elif m_name == "OLS Completo (45) [log_rent]":
            metrics.update({"aic_train": ols_45_log_sum["AIC"], "bic_train": ols_45_log_sum["BIC"], "loocv_rmse_train": ols_45_log_sum["LOOCV_RMSE"], "durbin_watson": ols_45_log_sum["Durbin_Watson"], "vif_max": ols_45_log_sum["vif_max"]})
            texts["resumen_ols_45_log.txt"] = ols_45_log["model"].summary().as_text()
            texts["coeficientes_45_log.csv"] = ols_45_log["coef_df"].to_csv(index=False)
            figs = [figures_dir / "22_regresion_diagnostico_residuales.png"]
        elif m_name == "OLS Completo (45) [RUB crudo]" and ols_45_raw is not None and ols_45_raw_sum is not None:
            metrics.update({"aic_train": ols_45_raw_sum["AIC"], "bic_train": ols_45_raw_sum["BIC"], "loocv_rmse_train": ols_45_raw_sum["LOOCV_RMSE"], "durbin_watson": ols_45_raw_sum["Durbin_Watson"], "vif_max": ols_45_raw_sum["vif_max"]})
            texts["resumen_ols_45_crudo.txt"] = ols_45_raw["model"].summary().as_text()
            texts["coeficientes_45_crudo.csv"] = ols_45_raw["coef_df"].to_csv(index=False)
            figs = [figures_dir / "22_regresion_diagnostico_residuales.png"]
        elif m_name == "OLS Stepwise BIC [log_rent]":
            metrics.update({"bic_train": float(sw_bic_log["final_stats"]["BIC"]), "cv10_rmse_train": float(sw_bic_log["CV_RMSE"])})
            extra_params["bloques_seleccionados"] = ", ".join(sw_bic_log["bloques"])
            texts["stepwise_comparativa.csv"] = stepwise_log["summary_df"].to_csv(index=False)
            figs = [
                figures_dir / "23a_regresion_seleccion_evolucion.png",
                figures_dir / "23b_regresion_bias_variance_remuestreo.png",
            ]
        elif m_name.startswith("OLS Parsimonioso") and t_scale == "log_rent":
            figs = [
                figures_dir / "23a_regresion_seleccion_evolucion.png",
                figures_dir / "23b_regresion_bias_variance_remuestreo.png",
            ]
        elif "Ridge (" in m_name:
            src_sh = raw_track["shrinkage_res"] if (raw_track and t_scale == "RUB crudo") else shrinkage_log
            extra_params["alpha_1se"] = round(src_sh["ridge"]["alpha_1se"], 6)
            if t_scale == "log_rent":
                figs = [figures_dir / "24_regresion_ridge_lasso_paths.png"]
        elif "Lasso (" in m_name:
            src_sh = raw_track["shrinkage_res"] if (raw_track and t_scale == "RUB crudo") else shrinkage_log
            extra_params["alpha_1se"] = round(src_sh["lasso"]["alpha_1se"], 6)
            dicts["lasso_1se_seleccion.json"] = {
                "kept_cols_1se": src_sh["lasso"]["kept_cols_1se"],
                "dropped_cols_1se": src_sh["lasso"]["dropped_cols_1se"],
            }
            if t_scale == "log_rent":
                figs = [figures_dir / "24_regresion_ridge_lasso_paths.png"]
        elif "ElasticNet" in m_name:
            src_sh = raw_track["shrinkage_res"] if (raw_track and t_scale == "RUB crudo") else shrinkage_log
            extra_params["alpha"] = round(src_sh["elastic_net"]["alpha"], 6)
            extra_params["l1_ratio"] = src_sh["elastic_net"]["l1_ratio"]
        elif m_name.startswith(("PCR", "PLS")) and t_scale == "log_rent":
            texts["pcr_vs_pls_curvas.csv"] = pcr_pls_log["curve_df"].to_csv(index=False)
            figs = [figures_dir / "25_regresion_pcr_vs_pls.png"]
        elif m_name == "Segmentado RidgeCV (5 clústeres) [RUB crudo]":
            texts["cv_crudo_vs_log_segmentado.csv"] = seg_comp_res["combined_cv_df"].to_csv(index=False)
            figs = [figures_dir / "26_regresion_segmentada_clustering.png"]
        elif is_best:
            texts["benchmark_test_crudo_vs_log.csv"] = bench.to_csv(index=False)
            texts["perfiles_segmento_train.csv"] = log_seg_res["segment_profiles_df"].to_csv(index=False)
            texts["error_por_segmento_test.csv"] = test_eval_res["segment_test_df"].to_csv(index=False)
            manifest_file = processed_dir / "regression_manifest.json"
            figs = [
                figures_dir / "26_regresion_segmentada_clustering.png",
                figures_dir / "27_regresion_evaluacion_test.png",
                *( [manifest_file] if manifest_file.is_file() else [] ),
            ]

        run_tags = {
            "etapa": "regresion",
            "familia": str(row["familia"]),
            "target_scale": t_scale,
            "pipeline": "alquiler",
            "modelo_final": "true" if is_best else "false",
        }
        records.append(
            _log_single_run(
                client,
                exp_id,
                run_key=r_key,
                run_name=r_key,
                params={
                    "etapa": "05_Regresion_y_Regularizacion",
                    "modelo": m_name,
                    "familia": str(row["familia"]),
                    "param_efectivos": int(row["param_efectivos"]),
                    **extra_params,
                },
                metrics=metrics,
                tags=run_tags,
                texts=texts,
                dicts=dicts,
                artifact_paths=figs,
            )
        )

    return cfg, pd.DataFrame(records)


def log_classification_runs_to_mlflow(
    tuning_res: dict[str, Any],
    xgb_es_res: dict[str, Any],
    binary_cv_res: dict[str, Any],
    binary_test_res: dict[str, Any],
    mc_res: dict[str, Any],
    p90_cutoff: float,
    tertile_cutoffs: list[float],
    tracking_uri: str | None = None,
    experiment_name: str = "Alquiler",
    figures_dir: Path = FIGURES_DIR,
    processed_dir: Path = PROCESSED_DIR,
    root_dir: Path = ROOT_DIR,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Registra de manera idempotente los clasificadores binarios y multiclase en MLflow."""
    from mlflow.tracking import MlflowClient

    cfg = configure_mlflow_tracking(tracking_uri=tracking_uri, experiment_name=experiment_name, root_dir=root_dir)
    client = MlflowClient()
    exp_id = cfg["experiment_id"]
    records: list[dict[str, Any]] = []

    bin_bench = binary_test_res["benchmark_test_df"]
    best_bin_name = str(bin_bench.iloc[0]["modelo"])
    for _, row in bin_bench.iterrows():
        m_name = str(row["modelo"])
        r_key = f"06_BIN_{re.sub(r'[^A-Za-z0-9_]+', '_', m_name).strip('_')}"
        is_best = m_name == best_bin_name
        metrics = {
            "accuracy_test": row["Accuracy"],
            "precision_test": row["Precision"],
            "recall_test": row["Recall"],
            "specificity_test": row["Specificity"],
            "f1_test": row["F1"],
            "roc_auc_test": row["AUC"],
        }
        figs: list[Path] = []
        if "KNN" in m_name or "Árbol Decisión" in m_name:
            figs = [figures_dir / "28_clasif_tuning_y_reglas.png"]
        elif m_name == "XGBoost (estándar)":
            figs = [figures_dir / "29_clasif_xgboost_lr_y_umbral.png"]
        elif is_best:
            manifest_file = processed_dir / "classification_manifest.json"
            figs = [
                figures_dir / "29_clasif_xgboost_lr_y_umbral.png",
                figures_dir / "30_clasif_binario_test_comparativa.png",
                *([manifest_file] if manifest_file.is_file() else []),
            ]
        records.append(
            _log_single_run(
                client,
                exp_id,
                run_key=r_key,
                run_name=r_key,
                params={
                    "etapa": "06_Clasificacion",
                    "tarea": "is_premium_p90",
                    "modelo": m_name,
                    "familia": str(row["familia"]),
                    "umbral": row["umbral"],
                    "p90_cutoff_rub": round(float(p90_cutoff), 2),
                },
                metrics=metrics,
                tags={
                    "etapa": "clasificacion",
                    "tarea": "binaria_desbalanceada",
                    "familia": str(row["familia"]),
                    "pipeline": "alquiler",
                    "modelo_final": "true" if is_best else "false",
                },
                artifact_paths=figs,
            )
        )

    mc_bench = mc_res["benchmark_test_df"]
    best_mc_name = str(mc_bench.iloc[0]["modelo"])
    for _, row in mc_bench.iterrows():
        m_name = str(row["modelo"])
        r_key = f"06_MC_{re.sub(r'[^A-Za-z0-9_]+', '_', m_name).strip('_')}"
        is_best_mc = m_name == best_mc_name
        metrics = {
            "accuracy_test": row["Accuracy"],
            "precision_macro_test": row["Precision_macro"],
            "recall_macro_test": row["Recall_macro"],
            "f1_macro_test": row["F1_macro"],
        }
        figs = [figures_dir / "31_clasif_multiclase_y_oportunidad.png"] if is_best_mc else []
        records.append(
            _log_single_run(
                client,
                exp_id,
                run_key=r_key,
                run_name=r_key,
                params={
                    "etapa": "06_Clasificacion",
                    "tarea": "rent_segment_3clases",
                    "modelo": m_name,
                    "familia": str(row["familia"]),
                    "terciles_rub": f"{tertile_cutoffs[0]:.1f},{tertile_cutoffs[1]:.1f}",
                },
                metrics=metrics,
                tags={
                    "etapa": "clasificacion",
                    "tarea": "multiclase",
                    "familia": str(row["familia"]),
                    "pipeline": "alquiler",
                    "modelo_final": "true" if is_best_mc else "false",
                },
                artifact_paths=figs,
            )
        )

    return cfg, pd.DataFrame(records)


def log_refinement_runs_to_mlflow(
    reg_res: dict[str, Any],
    clf_res: dict[str, Any],
    tracking_uri: str | None = None,
    experiment_name: str = "Alquiler",
    figures_dir: Path = FIGURES_DIR,
    processed_dir: Path = PROCESSED_DIR,
    root_dir: Path = ROOT_DIR,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Registra de manera idempotente los especialistas por clúster y el impacto global de 07 en MLflow."""
    from mlflow.tracking import MlflowClient

    cfg = configure_mlflow_tracking(tracking_uri=tracking_uri, experiment_name=experiment_name, root_dir=root_dir)
    client = MlflowClient()
    exp_id = cfg["experiment_id"]
    records: list[dict[str, Any]] = []

    # 1. Regresión ganadora por clúster (C0..C4)
    for _, row in reg_res["cluster_winners_df"].iterrows():
        cid = int(row["cluster_id"])
        r_key = f"07_REG_C{cid}_{re.sub(r'[^A-Za-z0-9_]+', '_', str(row['mejor_modelo'])).strip('_')}"
        figs = [
            figures_dir / "32_refin_c0_diagnostico_residuales.png",
            figures_dir / "33_refin_c0_ablaciones_y_modelos.png",
        ] if cid == 0 else []
        records.append(
            _log_single_run(
                client,
                exp_id,
                run_key=r_key,
                run_name=r_key,
                params={
                    "etapa": "07_Refinamiento_Por_Cluster",
                    "cluster_id": cid,
                    "features": str(row["mejor_features"]),
                    "modelo": str(row["mejor_modelo"]),
                    "hiperparam": str(row["hiperparam"]),
                    "p_cols": int(row["p_cols"]),
                },
                metrics={
                    "rmse_log_cv_07": row["RMSE_log_CV_07"],
                    "mae_rub_test_05": row["MAE_RUB_test_05"],
                    "mae_rub_test_07": row["MAE_RUB_test_07"],
                    "mejora_mae_pct": row["Mejora_MAE_pct"],
                    "rmse_log_test_07": row["RMSE_log_test_07"],
                    "r2_rub_test_07": row["R2_RUB_test_07"],
                },
                tags={"etapa": "refinamiento_cluster", "tarea": "regresion_cluster", "pipeline": "alquiler", "modelo_final": "false"},
                artifact_paths=figs,
            )
        )

    # 2. Ensamble global de especialistas de regresión (07)
    g_row = reg_res["global_comparison_test_df"].iloc[1]
    manifest_file = processed_dir / "refinement_manifest.json"
    records.append(
        _log_single_run(
            client,
            exp_id,
            run_key="07_REG_Global_Especialistas_C0_C4",
            run_name="07_REG_Global_Especialistas_C0_C4",
            params={"etapa": "07_Refinamiento_Por_Cluster", "modelo": str(g_row["pipeline"])},
            metrics={
                "r2_log_test": g_row["R2_log"],
                "rmse_log_test": g_row["RMSE_log"],
                "r2_rub_test": g_row["R2_RUB"],
                "mae_rub_test": g_row["MAE_RUB"],
                "rmse_rub_test": g_row["RMSE_RUB"],
            },
            tags={"etapa": "refinamiento_cluster", "tarea": "regresion_global", "pipeline": "alquiler", "modelo_final": "true"},
            artifact_paths=[
                figures_dir / "34_refin_tuning_por_cluster.png",
                *([manifest_file] if manifest_file.is_file() else []),
            ],
        )
    )

    # 3. Clasificación global (07 Router vs 07 Regresor + p90)
    for _, row in clf_res["global_clf_test_df"].iterrows():
        est = str(row["estrategia"])
        if est.startswith("06:"):
            continue
        r_key = f"07_CLF_{re.sub(r'[^A-Za-z0-9_]+', '_', est).strip('_')}"
        records.append(
            _log_single_run(
                client,
                exp_id,
                run_key=r_key,
                run_name=r_key,
                params={"etapa": "07_Refinamiento_Por_Cluster", "estrategia": est},
                metrics={
                    "accuracy_test": row["Accuracy"],
                    "precision_test": row["Precision"],
                    "recall_test": row["Recall"],
                    "specificity_test": row["Specificity"],
                    "f1_test": row["F1"],
                    "roc_auc_test": row["AUC"],
                },
                tags={"etapa": "refinamiento_cluster", "tarea": "clasificacion_global", "pipeline": "alquiler", "modelo_final": "false"},
                artifact_paths=[figures_dir / "35_refin_clasificacion_por_cluster.png"],
            )
        )

    return cfg, pd.DataFrame(records)
