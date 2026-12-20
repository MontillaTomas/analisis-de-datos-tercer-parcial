# Tercer Parcial — Introducción al Análisis de Datos

Análisis integral del mercado inmobiliario de Moscú siguiendo el ciclo de vida **TDSP** (análisis exploratorio de datos, limpieza en 3 pasos, ingeniería de características, **clustering y segmentación**, **regresión lineal con selección y regularización**, **clasificación**, **métodos de remuestreo** y seguimiento con **MLflow**).

## Datos institucionales

- **Universidad:** Universidad Tecnológica Nacional — Facultad Regional Tucumán (UTN-FRT).
- **Carrera:** Ingeniería en Sistemas de Información.
- **Asignatura:** Introducción al Análisis de Datos.
- **Integrantes:**
  - Longhino, Matías.
  - Montilla, Tomas.

## Alcance actual

El repositorio conserva los 5 archivos CSV crudos del mercado inmobiliario de Moscú en `data/` (`rentals.csv`, `district_prices_monthly.csv`, `metro_stations.csv`, `secondary_market.csv`, `new_builds.csv`) para permitir análisis futuros de otros segmentos si hiciera falta. **El flujo implementado y activo está enfocado en `alquiler/`** (`rentals.csv` + tablas de contexto `district_prices_monthly.csv` y `metro_stations.csv`).

## Estructura del repositorio

```text
analisis-de-datos-tercer-parcial/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── data/                         # CSVs crudos (sin processed copiados)
│   ├── rentals.csv
│   ├── district_prices_monthly.csv
│   ├── metro_stations.csv
│   ├── secondary_market.csv
│   ├── new_builds.csv
│   └── processed/                # Artefactos derivados regenerables
├── src/                          # Módulos Python reutilizables y testeables
│   ├── cleaning.py
│   ├── clustering.py
│   ├── config.py
│   ├── data.py
│   ├── eda.py
│   ├── features.py
│   ├── plots.py
│   ├── regression.py
│   └── tracking.py
├── alquiler/                     # Notebooks del flujo de Alquiler
│   ├── 01_EDA.ipynb              # Análisis exploratorio de datos (EDA) y proyecciones 2D
│   ├── 02_Limpieza.ipynb         # Limpieza en 3 pasos y exportación anti-fuga (train/test)
│   ├── 03_Feature_Engineering.ipynb  # Extraction, Transformation y Selection anti-fuga
│   ├── 04_Clustering.ipynb       # Segmentación con K-Means++, K-Medoids y DBSCAN (Haversine)
│   ├── 05_Regresion_y_Regularizacion.ipynb  # OLS, Selección, Remuestreo, Ridge/Lasso, PCR/PLS y Segmentación
│   └── 06_Clasificacion.ipynb    # KNN, Logística, Árbol, Bagging/RF, AdaBoost, GB, XGBoost y desbalanceo
├── reports/figures/              # Figuras generadas por los notebooks
└── tests/                        # Pruebas automatizadas sobre src/
```

## Estado actual (`alquiler/`)

- **Implementado — [alquiler/01_EDA.ipynb](alquiler/01_EDA.ipynb):** diccionario de datos, auditoría de calidad y consistencia histórica de `building_type`, análisis univariado, análisis bivariado con Pearson y Spearman, análisis multivariado (VIF, panel geoespacial de 4 vistas por valor/régimen/metro/`okrug` e interacción multifactorial) y proyecciones 2D (`PCA` y `t-SNE`) para diagnosticar espacios candidatos a clustering.
- **Implementado — [alquiler/02_Limpieza.ipynb](alquiler/02_Limpieza.ipynb):** pipeline automatizado en [src/cleaning.py](src/cleaning.py) en 3 pasos (Encontrar, Refregar, Enjuagar y repetir): remoción de fuga (`rent_per_sqm`), conservación sin flag de las 339 unidades pre-entrega, tipado estricto + `log_rent`, joins de contexto verificados (`20.000 -> 20.000`), diagnóstico de extremos por régimen sin recorte, split `80/20` estratificado por `okrug` (`16.000 train / 4.000 test`) con preprocesadores ajustados solo en `train`, y exportación en `data/processed/`.
- **Implementado — [alquiler/03_Feature_Engineering.ipynb](alquiler/03_Feature_Engineering.ipynb):** pipeline en [src/features.py](src/features.py) (`Extraction -> Transformation -> Selection`): extracción determinista (`log_area`, `log_center`, `log_metro`, `floor_ratio`, `building_age_at_post`, `year_posted`, `month_sin`/`month_cos`, `station_age`), auditoría de proxies distritales ($r = 1{,}0000$ en `secondary_price_per_sqm`), codificación `One-Hot k−1`, estandarización y discretización (`rent_segment`) ajustadas solo en `train`, diagnóstico por bloques con `CV RMSE ± 1 SE`, `BIC` y `VIF` (`max VIF = 4,99`) y exportación del *pool* candidato depurado (`rentals_train_fe.csv`, `rentals_test_fe.csv`, `features_manifest.json` con `FEATURES_SUPERVISED` `p = 45`, `FEATURES_CORE_38` y `CLUSTER_FEATURES_A/B`), dejando la selección parsimoniosa y regularización para el modelado supervisado.
- **Implementado — [alquiler/04_Clustering.ipynb](alquiler/04_Clustering.ipynb):** pipeline en [src/clustering.py](src/clustering.py) sin fuga ni target/dummies: auditoría de espacios (`Hopkins`, `PCA` ~`88%`, `B_completo_7D` vs `Mkt_3D`), selección convergente de `K = 5` mediante 7 criterios combinados (`↑`/`↓`), comparativa visual por *scatter* (`t-SNE 2D` para `K = 2..5`) y contraste `K = 4` vs `K = 5` sobre los ejes reales `(log_center_z, log_metro_z, log_area_z)` (`s<0` baja de `5,97%` a `2,80%` al separar `Centro Histórico` de `Anillo Interior / Metro`), comparación entre `K-Means++` y `K-Medoids` (`Euclídea L2`, `Manhattan L1`, `Chebyshev L∞`, `Mahalanobis`), diagnóstico GIS con `DBSCAN` (`Haversine`, `eps = 1,10 km`, proyección a `test` sobre puntos núcleo), validación externa (`RI`/`ARI`/`Jaccard`), generalización en `test` (`Silueta 0,3121`, `FOM 0,3710`) y exportación de `rentals_train_clustered.csv`, `rentals_test_clustered.csv` y `clustering_manifest.json`.
- **Implementado — [alquiler/05_Regresion_y_Regularizacion.ipynb](alquiler/05_Regresion_y_Regularizacion.ipynb):** pipeline en [src/regression.py](src/regression.py) y tracking en [src/tracking.py](src/tracking.py) comparando en paralelo **`monthly_rent_rub` crudo vs `log_rent`** (`22` modelos en total): OLS Base (`38`/`45` con `DW`, `Skew`, `Kurtosis`, grilla diagnóstica `2x4` Crudo vs Log y `VIF < 5`), `Best Subset Selection` (`11` bloques = `2.048` en núcleo y `17` bloques = `131.072` en `FEATURES_SUPERVISED`) + `Forward`/`Backward`/`Stepwise Híbrido BIC/AIC` (bloques y columnas), análisis explícito de ***Bias–Variance Tradeoff*** (`Varianza Bootstrap` vs `Train/CV RMSE`) con selección de complejidad media (`OLS Parsimonioso 1-SE p = 26`, `-39,9%` varianza vs `45` cols), `Remuestreo` (`Validación`, `K-Fold`, `LOOCV`, `Bootstrap B=400`), regularización `Ridge`/`Lasso`/`Elastic Net` (`1-SE`), reducción dimensional (`PCR` vs `PLS`), contraste directo `Global` vs `Segmentado RidgeCV` (`MAE_test = 6.069,3 RUB/mes` en `RUB crudo` vs campeón final **`Segmentado RidgeCV (5 clústeres) [log_rent]`** con `R²_RUB_test = 0,92763`, `R²_log_test = 0,95163`, `MAE_test = 5.243,5 RUB/mes` y `0` predicciones negativas), exportación en `rentals_test_reg_predictions.csv` / `regression_manifest.json` y registro trazable de `24` corridas en **MLflow** (`Alquiler`).
- **Implementado — [alquiler/06_Clasificacion.ipynb](alquiler/06_Clasificacion.ipynb):** pipeline en [src/classification.py](src/classification.py) con dos tracks anti-fuga sobre `FEATURES_SUPERVISED (45)`: (1) **binario desbalanceado `is_premium_p90`** (`≥ 89.410 RUB/mes`, `~10%` positivos) evaluando `Dummy`, `KNN (K=5)`, `Regresión Logística` (estándar/balanceada), `Árbol (prof=16)`, `Bagging`, `Random Forest`, `AdaBoost`, `Gradient Boosting` y `XGBoost` (`η ∈ {0,3; 0,1; 0,03}`, *early stopping*, `scale_pos_weight = 9,0` y calibración de umbral OOF `0,30`), logrando **`XGBoost (estándar, umbral=0,30)`** `F1_test = 0,85945`, `AUC = 0,99213`, `Recall = 0,91646`, `Specificity = 0,97551` (superando a `Regresor 05 + corte p90`: `F1 = 0,84635`); y (2) **multiclase `rent_segment` (`Bajo/Medio/Alto`)**, donde `Regresor 05 + cortes` (`F1 Macro = 0,85744`) supera levemente a `XGBoost (multi)` (`0,85421`). Exporta `rentals_test_clf_predictions.csv` / `classification_manifest.json` y registra **`18` corridas en MLflow (`Alquiler`)**.
- **Estado del proyecto:** pipeline completo (`01`–`06`) implementado, probado y trazado en **MLflow**.

## Configuración del entorno Python

Requiere `uv` (o Python 3.12+):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m ipykernel install --user --name ad-tercer-parcial --display-name "Python (.venv ad-tercer-parcial)"
```

Para ejecutar las pruebas y re-ejecutar los notebooks desde terminal:

```bash
.venv/bin/pytest -v
.venv/bin/jupyter nbconvert --to notebook --execute --inplace alquiler/01_EDA.ipynb alquiler/02_Limpieza.ipynb alquiler/03_Feature_Engineering.ipynb alquiler/04_Clustering.ipynb alquiler/05_Regresion_y_Regularizacion.ipynb alquiler/06_Clasificacion.ipynb
```

Para habilitar tracking remoto en DagsHub (opcional; por defecto MLflow guarda en `./mlruns` local):

```bash
cp .env.example .env
# Completar MLFLOW_TRACKING_URI y DAGSHUB_USER_TOKEN
```
