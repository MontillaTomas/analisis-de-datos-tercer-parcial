# Mercado inmobiliario de Moscú — Análisis de Datos

**Tercer Parcial — Introducción al Análisis de Datos | UTN-FRT**

Análisis del mercado inmobiliario de Moscú mediante técnicas de análisis exploratorio de datos (EDA), preprocesamiento, ingeniería de características y clustering. El proyecto adopta el enfoque de trabajo TDSP (*Team Data Science Process*) y comprende dos líneas de investigación: **alquileres**, con segmentación y modelado predictivo, y **ventas de propiedades usadas**, centrada en el clustering espacial.

## Datos institucionales

- **Universidad:** Universidad Tecnológica Nacional — Facultad Regional Tucumán.
- **Carrera:** Ingeniería en Sistemas de Información.
- **Asignatura:** Introducción al Análisis de Datos.
- **Integrantes:** Matías Longhino y Tomas Montilla.

## Objetivos y alcance

- Identificar patrones en las características físicas, geográficas y temporales de las propiedades.
- Segmentar el mercado inmobiliario mediante técnicas de aprendizaje no supervisado.
- Evaluar la calidad y estabilidad de los clústeres.
- Estudiar la relación entre las características de las propiedades, su ubicación y su precio.
- Desarrollar y evaluar modelos de regresión para el segmento de alquileres, evitando la fuga de información.

| Línea de investigación | Variable económica de interés | Alcance |
|---|---|---|
| [Alquileres](alquiler/) | Alquiler mensual (RUB/mes), modelado mediante `log_rent` | EDA, limpieza, ingeniería de características, clustering, regresión y refinamiento por clúster |
| [Ventas usadas](VentasUsadas/) | Precio por metro cuadrado (RUB/m²) | EDA, preprocesamiento, tres segmentaciones espaciales y caracterización de los clústeres |

## Fuentes de datos

Los archivos originales se encuentran en el directorio [`data/`](data/):

| Archivo | Contenido |
|---|---|
| `rentals.csv` | Anuncios de alquiler de viviendas |
| `secondary_market.csv` | Anuncios de venta de propiedades usadas |
| `new_builds.csv` | Anuncios del mercado de obra nueva |
| `district_prices_monthly.csv` | Indicadores inmobiliarios mensuales por distrito |
| `metro_stations.csv` | Información y coordenadas de estaciones de metro |

La obra nueva se conserva como fuente de datos, pero no cuenta con un flujo analítico independiente en el estado actual del repositorio.

## 1. Alquileres

El análisis de alquileres estudia la formación del precio mensual y la utilidad de segmentar el mercado antes de ajustar modelos predictivos.

### Flujo de trabajo

| Notebook | Contenido |
|---|---|
| [01_EDA](alquiler/01_EDA.ipynb) | Distribuciones, relaciones entre variables y análisis exploratorio |
| [02_Limpieza](alquiler/02_Limpieza.ipynb) | Diagnóstico, limpieza, auditoría y partición estratificada 80/20 por `okrug` |
| [03_Feature_Engineering](alquiler/03_Feature_Engineering.ipynb) | Extracción, transformación y selección; control de colinealidad y variables con fuga |
| [04_Clustering](alquiler/04_Clustering.ipynb) | Comparación de K-Means++, K-Medoids y DBSCAN; perfiles de mercado |
| [05_Regresion_y_Regularizacion](alquiler/05_Regresion_y_Regularizacion.ipynb) | OLS, selección de variables, remuestreo, regularización, PCR, PLS y regresión segmentada |
| [06_Refinamiento_Por_Cluster](alquiler/06_Refinamiento_Por_Cluster.ipynb) | Diagnóstico de residuos, ablaciones, ajuste por segmento y análisis de errores |

### Segmentación del mercado

Se seleccionó **K-Means++ con K = 5** sobre el espacio `Mkt_3D`, compuesto por superficie, distancia al centro y tiempo al metro, transformados y estandarizados. El alquiler no interviene en la formación de los grupos.

| Métrica de clustering (Train) | Resultado |
|---|---:|
| WCSS/TSS ↓ | 0,3413 |
| Silhouette ↑ | 0,3148 |
| ARI bootstrap ↑ | 0,9610 |

| Clúster | Perfil | Alquiler mensual mediano (RUB) |
|---|---|---:|
| C0 | Centro Histórico Premium | 78.900 |
| C1 | Anillo Interior / Metro Inmediato | 63.600 |
| C2 | Anillo Amplio Familiar | 53.300 |
| C3 | Anillo Compacto Estándar | 35.800 |
| C4 | Periferia Extendida | 21.700 |

### Modelado predictivo

El notebook 05 compara modelos globales y segmentados, tanto sobre el alquiler original como sobre su transformación logarítmica. La regresión RidgeCV segmentada sobre `log_rent` es el modelo seleccionado en esa etapa.

El notebook 06 refina los modelos incorporando, según cada clúster, información del distrito, año de publicación y términos no lineales. Los modelos finales son ElasticNetCV (C0), LassoCV (C2) y OLS (C1, C3 y C4).

**Resultados reportados sobre Test:**

| Métrica | RidgeCV segmentado (05) | Modelos refinados (06) |
|---|---:|---:|
| R² (alquiler logarítmico) ↑ | 0,95163 | 0,97301 |
| R² (RUB) ↑ | 0,92763 | 0,96398 |
| MAE (RUB/mes) ↓ | 5.243,5 | 3.873,0 |
| RMSE (RUB/mes) ↓ | 8.109,8 | 5.721,6 |
| Predicciones dentro de ±15 % de desvío respecto de la estimación | 79,6 % | 90,9 % |

El refinamiento reduce el MAE un **26,1 %** respecto de la solución segmentada anterior. Estos resultados corresponden a las evaluaciones reportadas en los notebooks sobre el mismo conjunto Test; no constituyen una validación prospectiva independiente ni demuestran que las estimaciones sean tasaciones verificadas.

## 2. Ventas de propiedades usadas

El objetivo es identificar, evaluar y caracterizar **segmentaciones espaciales del mercado de propiedades usadas**, estudiando las diferencias entre los clústeres a partir del precio por metro cuadrado, la accesibilidad al metro y las características físicas y edilicias.

El análisis exploratorio construye `price_rub_sqr`, calcula la distancia geográfica a la estación de metro más cercana mediante Haversine, estudia la tendencia temporal y analiza correlaciones y multicolinealidad. El preprocesamiento conserva la trazabilidad por `id`, aplica una división cronológica y ajusta las transformaciones del precio en entrenamiento:

- `price_rub_sqr`: precio observado por m².
- `price_rub_sqr_detrended`: precio por m² ajustado por la tendencia temporal.
- `price_rub_sqr_detrended_boxcox`: precio por m² sin tendencia, transformado mediante Box-Cox (λ ≈ 0,1155).

### Flujo de trabajo

| Notebook | Contenido |
|---|---|
| [1_EDA](VentasUsadas/1_EDA.ipynb) | Integración, análisis exploratorio, variables geográficas y estudio del precio |
| [2_Preprocesamiento](VentasUsadas/2_Preprocesamiento.ipynb) | Limpieza, selección, codificación, corte temporal y transformación del precio |
| [3_Clustering_Espacial](VentasUsadas/3_Clustering_Espacial.ipynb) | Identificación de la periferia y del núcleo urbano; segmentación territorial integrada |
| [Clustering de periferia](VentasUsadas/Periferia/3_Clustering_Espacial_Periferia_DBSCAN_Haversine.ipynb) | Refinamiento local de los clústeres periféricos con DBSCAN Haversine |
| [Clustering urbano](VentasUsadas/Urbano/3_Clustering_Espacial_Urbano.ipynb) | Comparación de algoritmos para subdividir el núcleo urbano |
| [Clustering radial K-Means](VentasUsadas/3_Clustering_Espacial_Radial_KMeans.ipynb) | Construcción y caracterización de cinco anillos |
| [Clustering radial HDBSCAN](VentasUsadas/3_Clustering_Espacial_Radial_HDBSCAN.ipynb) | Identificación de cuatro anillos y zonas de transición por densidad radial |

### Segmentaciones espaciales

Se obtuvieron tres alternativas en las que el precio no interviene durante el ajuste del clustering; se utiliza posteriormente para caracterizar los grupos.

- **Territorial (DBSCAN Haversine + K-Means):** separa el núcleo urbano de la periferia, refina los agrupamientos periféricos y subdivide el núcleo en diez sectores. Resultado: **28 clústeres (18 periféricos y 10 urbanos)**, además de observaciones etiquetadas como ruido.
- **Radial K-Means (K = 5):** agrupa según la distancia al centro, en kilómetros. Los límites de los anillos son los puntos medios entre centroides radiales consecutivos. Clasifica todas las observaciones.
- **Radial HDBSCAN (H13):** identifica cuatro concentraciones sobre la distancia al centro, sin fijar el número de grupos. Utiliza distancia euclídea, `min_cluster_size = 661`, `min_samples = 10` y selección `eom`. Permite identificar zonas de baja densidad radial como ruido.

### Métricas de clustering — conjunto unificado

| Métrica | Territorial | Radial K-Means | Radial HDBSCAN |
|---|---:|---:|---:|
| Clústeres | 28 | 5 | 4 |
| Cobertura (%) ↑ | 96,97 | 100,00 | 97,43 |
| WCSS/TSS ↓ | 0,03603 | 0,05163 | 0,13576 |
| Silhouette original ↑ | 0,4068 | 0,5718 | 0,5748 |
| Silhouette por grupos ↑ | 0,5952 | 0,5959 | 0,6789 |
| Dunn ↑ | — | 0,000536 | 0,000456 |
| Calinski-Harabasz ↑ | 46.801,35 | 223.764,06 | 100.736,06 |
| Davies-Bouldin ↓ | 0,5710 | 0,4826 | 0,4020 |
| DBCV ↑ | −0,5640 | — | −0,4718 |
| ARI medio ↑ | 0,9541 | 0,9947 | 0,8745 |
| Jaccard medio ↑ | — | — | 0,9717 |
| Persistencia media ↑ | — | — | 0,2095 |

Fuente: [documentación de VentasUsadas](VentasUsadas/README.md) y notebooks radiales. «—» indica que no se reporta el indicador global o no corresponde al método.

Las métricas territoriales (geometría bidimensional) y radiales (distancia unidimensional al centro) no son directamente comparables. La evaluación unificada es descriptiva e incluye observaciones empleadas durante el ajuste. Las métricas geométricas excluyen el ruido cuando corresponde.

### Los cinco anillos de Moscú

La solución radial **K-Means** identifica una disminución progresiva del precio por metro cuadrado y un aumento de la distancia a la estación de metro más cercana:

| Anillo | Distancia al centro (km) | Precio mediano (RUB/m²) | Distancia mediana al metro (km) |
|---|---:|---:|---:|
| R1 | Hasta 10,48 | 253.400 | 0,97 |
| R2 | 10,48–19,73 | 163.900 | 2,42 |
| R3 | 19,73–33,37 | 109.100 | 9,94 |
| R4 | 33,37–51,52 | 63.400 | 24,55 |
| R5 | Desde 51,52 | 52.300 | 47,06 |

Límites redondeados. Entre los extremos, el precio mediano disminuye un **79,4 %**. La superficie y las características edilicias presentan diferencias mucho menores.

**Selección:** K-Means con cinco anillos ofrece el mejor equilibrio operativo entre las alternativas radiales por su cobertura completa, WCSS/TSS inferior a 0,10 y elevada estabilidad (ARI = 0,9947). HDBSCAN aporta una lectura complementaria de las concentraciones y transiciones de densidad radial, aunque concentra gran parte de las observaciones en el primer anillo. La solución territorial permite distinguir mercados geográficos locales que los anillos no representan.

La elección de la segmentación depende del propósito del análisis: K-Means radial para representar los anillos, HDBSCAN radial para estudiar concentraciones y transiciones, y el enfoque territorial para distinguir mercados geográficos locales.

**Documentación complementaria:**

- [README detallado de ventas usadas](VentasUsadas/README.md)
- [Métricas de los clústeres periféricos](VentasUsadas/Metricas_Clusters_Perifericos.md)
- [Presentación: Los anillos de Moscú](VentasUsadas/Los_anillos_de_Moscu.html) — abrir el archivo HTML localmente para visualizarla.

## Estructura del repositorio

```text
analisis-de-datos-tercer-parcial/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── data/                         # Datos originales
│   └── processed/                # Artefactos regenerables del flujo de alquileres
├── alquiler/                     # Notebooks 01 a 06
├── VentasUsadas/
│   ├── 1_EDA.ipynb
│   ├── 2_Preprocesamiento.ipynb
│   ├── 3_Clustering_Espacial.ipynb
│   ├── 3_Clustering_Espacial_Radial_KMeans.ipynb
│   ├── 3_Clustering_Espacial_Radial_HDBSCAN.ipynb
│   ├── Periferia/
│   ├── Urbano/
│   ├── data/                     # CSV procesados y parámetros de ventas
│   ├── estabilidad_espacial.py
│   ├── Metricas_Clusters_Perifericos.md
│   ├── Los_anillos_de_Moscu.html
│   └── README.md
├── src/                          # Funciones reutilizables
├── reports/
│   └── figures/                  # Figuras generadas
└── tests/                        # Pruebas automatizadas
```

Los módulos de `src/` cubren carga de datos, EDA, limpieza, ingeniería de características, clustering, gráficos, regresión, refinamiento y seguimiento de experimentos.

## Instalación y ejecución

Se requiere **Python 3.12**. Las dependencias están declaradas en `requirements.txt` y `pyproject.toml`.

```bash
git clone https://github.com/MontillaTomas/analisis-de-datos-tercer-parcial.git
cd analisis-de-datos-tercer-parcial
python -m venv .venv
```

Activar el entorno virtual:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ad-tercer-parcial --display-name "Python (AD tercer parcial)"
python -m jupyter lab
```

Seleccionar el kernel instalado y ejecutar los notebooks en orden:

- **Alquileres:** notebooks 01 a 06, consecutivamente.
- **Ventas usadas:** EDA → preprocesamiento → estudios de clustering. Los notebooks de periferia y urbano documentan los experimentos que fundamentan la segmentación territorial. El notebook territorial usa artefactos de `resultados/` por defecto; si no están disponibles, consultar la opción `RECALCULAR = True` documentada en el [README de ventas](VentasUsadas/README.md). Recalcular puede requerir tiempo y recursos considerables.

### Pruebas automatizadas

Desde la raíz del repositorio:

```bash
python -m pytest -v
```

Las pruebas comprueban los módulos de EDA, limpieza, ingeniería de características, clustering, regresión y refinamiento.

## Seguimiento de experimentos

El flujo de alquileres registra parámetros, métricas y artefactos con **MLflow**.

- [DagsHub / MLflow — experimento Alquiler](https://dagshub.com/MontillaTomas/analisis-de-datos-tercer-parcial.mlflow/)

Para habilitar el seguimiento remoto, copiar `.env.example` a `.env` y completar las variables `MLFLOW_TRACKING_URI` y `DAGSHUB_USER_TOKEN`. No versionar credenciales. Sin configuración remota, el módulo de tracking utiliza una base SQLite local (`mlflow.db`).

## Conclusiones

La ubicación y la accesibilidad al metro son factores relevantes para diferenciar los submercados de Moscú.

- **Alquileres:** los modelos de regresión especializados por clúster mejoran las métricas de predicción frente al modelo segmentado de referencia.
- **Ventas usadas:** las alternativas territoriales y radiales muestran representaciones complementarias de la estructura espacial. K-Means con cinco anillos ofrece el mejor equilibrio operativo entre las alternativas radiales, mientras que HDBSCAN identifica concentraciones y transiciones, y la segmentación territorial distingue zonas urbanas y periféricas. Los perfiles de los clústeres evidencian diferencias en precio por m² y accesibilidad al metro.
