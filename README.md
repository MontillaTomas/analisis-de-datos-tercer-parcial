# Tercer Parcial — Introducción al Análisis de Datos

Análisis integral del mercado inmobiliario de Moscú siguiendo el ciclo de vida **TDSP** (análisis exploratorio de datos, limpieza en 3 pasos, ingeniería de características, **clustering y segmentación**, **regresión lineal con selección y regularización**, **refinamiento por clúster**, **métodos de remuestreo** y seguimiento con **MLflow**).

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
│   └── 06_Refinamiento_Por_Cluster.ipynb    # Diagnóstico C0, ablaciones, fine-tuning de regresión C0..C4 y bandas ±15%
├── reports/figures/              # Figuras generadas por los notebooks
└── tests/                        # Pruebas automatizadas sobre src/
```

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
.venv/bin/jupyter nbconvert --to notebook --execute --inplace alquiler/01_EDA.ipynb alquiler/02_Limpieza.ipynb alquiler/03_Feature_Engineering.ipynb alquiler/04_Clustering.ipynb alquiler/05_Regresion_y_Regularizacion.ipynb alquiler/06_Refinamiento_Por_Cluster.ipynb
```

## Resultados de experimentos (MLflow)

Los resultados de los experimentos y sus corridas (*runs*) del flujo de alquileres (`Alquiler`) están disponibles en:

- **DagsHub / MLflow:** https://dagshub.com/MontillaTomas/analisis-de-datos-tercer-parcial.mlflow/

Para habilitar tracking remoto desde una copia local (opcional; si no se define `.env`, MLflow guarda en `./mlflow.db` local):

```bash
cp .env.example .env
# Completar MLFLOW_TRACKING_URI y DAGSHUB_USER_TOKEN
```
