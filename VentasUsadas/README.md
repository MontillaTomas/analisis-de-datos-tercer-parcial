# Mercado inmobiliario de Moscú — Ventas de propiedades usadas

## Objetivo del proyecto

Analizar el mercado de viviendas de segunda mano de Moscú e identificar una segmentación espacial que permita explicar las diferencias en el **precio por metro cuadrado (RUB/m²)**.

El proyecto comprende una etapa de análisis exploratorio, una de preprocesamiento y tres investigaciones de clustering espacial:

1. **Segmentación territorial:** identificación de clústeres periféricos mediante DBSCAN y división del núcleo urbano mediante K-Means.
2. **Segmentación radial con K-Means:** construcción de cinco anillos concéntricos a partir de la distancia al centro.
3. **Segmentación radial con HDBSCAN:** identificación de cuatro anillos atendiendo a las concentraciones de observaciones a distintas distancias del centro.

El precio no interviene en la formación de los clústeres finales. Se utiliza posteriormente para caracterizarlos y estudiar si su pertenencia puede aportar información a un futuro modelo predictivo.

## Estructura del directorio

```text
VentasUsadas/
├── data/
├── Periferia/
│   └── 3_Clustering_Espacial_Periferia_DBSCAN_Haversine.ipynb
├── Urbano/
│   └── 3_Clustering_Espacial_Urbano.ipynb
├── 1_EDA.ipynb
├── 2_Preprocesamiento.ipynb
├── 3_Clustering_Espacial.ipynb
├── 3_Clustering_Espacial_Radial_KMeans.ipynb
├── 3_Clustering_Espacial_Radial_HDBSCAN.ipynb
├── estabilidad_espacial.py
├── Metricas_Clusters_Perifericos.md
└── README.md
```

Las carpetas `Periferia/` y `Urbano/` conservan los estudios específicos que fundamentaron las decisiones integradas en `3_Clustering_Espacial.ipynb`. No constituyen dos segmentaciones finales independientes.

---

## 1. Análisis exploratorio de datos (EDA)

**Notebook:** [1_EDA.ipynb](1_EDA.ipynb)

Se construyó un dataset integrado a partir de las siguientes fuentes:

- `secondary_market.csv`: anuncios de venta de propiedades usadas.
- `district_prices_monthly.csv`: indicadores mensuales del mercado inmobiliario por distrito.
- `metro_stations.csv`: información y coordenadas de las estaciones de metro.

El análisis abarca anuncios publicados entre enero de 2020 y abril de 2026.

### Principales tareas

- Integración de las fuentes y verificación de los identificadores.
- Análisis de distribuciones, valores faltantes y características físicas, espaciales, administrativas y temporales.
- Construcción de `price_rub_sqr` a partir del precio y la superficie total de la propiedad.
- Identificación de la estación de metro geográficamente más cercana mediante la distancia de Haversine.
- Análisis de la asociación entre las variables y el precio mediante correlación de Pearson.
- Evaluación de la multicolinealidad mediante el factor de inflación de la varianza (VIF).
- Estudio de la evolución temporal del precio y eliminación multiplicativa de su tendencia.
- Análisis de categorías de ambientes y antigüedad de los edificios.
- Comparación de las distribuciones del precio original, sin tendencia, logarítmico y transformado mediante Box-Cox.

### Hallazgos

- La distancia al centro presentó la asociación lineal más fuerte con el precio por metro cuadrado (Pearson ≈ −0,601).
- La distancia a la estación de metro más cercana también presentó una asociación negativa (Pearson ≈ −0,481).
- Se detectó dependencia lineal entre las tasas de financiación.
- Una tendencia cuadrática describió mejor la evolución mensual del precio en la comparación realizada.
- Box-Cox redujo considerablemente la asimetría del precio, aunque no garantizó la normalidad de los residuos de un futuro modelo.

**Salida:** `data/usadasEDA.csv`, con las variables originales y las características derivadas.

## 2. Preprocesamiento

**Notebook:** [2_Preprocesamiento.ipynb](2_Preprocesamiento.ipynb)

Se prepararon los datos para los estudios posteriores y el futuro modelado del precio, conservando la trazabilidad mediante `id`.

### Principales transformaciones

- Codificación One-Hot de distritos, divisiones administrativas, tipologías de construcción, renovación, balcón y tipo de vendedor.
- Eliminación de variables redundantes, indicadores macroeconómicos y variables de precio que no deben emplearse como predictores.
- Conservación de características físicas, antigüedad, número original de ambientes y distancias geográficas relevantes.
- Exclusión de registros con antigüedad no válida; se mantienen los edificios con antigüedad cero.
- División cronológica: desarrollo hasta enero de 2025 y Test desde febrero de 2025.
- Ajuste definitivo de la tendencia temporal y transformación Box-Cox utilizando únicamente el conjunto de entrenamiento de esta etapa.
- Codificación de estación de metro más cercana y tipo de acceso en Train. La aplicación de esta última codificación a Test queda pendiente para el modelado supervisado.

### Variable objetivo

| Variable | Interpretación |
|---|---|
| `price_rub_sqr` | Precio observado por metro cuadrado |
| `price_rub_sqr_detrended` | Precio por metro cuadrado ajustado por la tendencia temporal |
| `price_rub_sqr_detrended_boxcox` | Objetivo experimental para el posterior modelado predictivo |

El parámetro Box-Cox definitivo del preprocesamiento es λ ≈ 0,1155. Para evaluar futuras predicciones en RUB/m² se deberá invertir la transformación y restituir el factor temporal.

**Salidas:** `data/usadasTrain.csv`, `data/usadasTest.csv` y los parámetros de las transformaciones.

Las coordenadas originales se recuperan por identificador desde el EDA para el clustering espacial, sin incorporarlas artificialmente al dataset de preprocesamiento.

---

## 3. Clustering espacial: núcleo urbano y periferia

**Notebook:** [3_Clustering_Espacial.ipynb](3_Clustering_Espacial.ipynb)

### 3.1. Identificación de la estructura espacial

El estudio inicial comparó 67 configuraciones de cuatro enfoques:

- DBSCAN espacial con distancia de Haversine.
- HDBSCAN espacial con distancia de Haversine.
- DBSCAN físico-espacial con distancia euclídea.
- K-Means físico-espacial con distancia euclídea.

Los experimentos basados en densidad y coordenadas mostraron una estructura compuesta por **un gran núcleo urbano continuo y varias concentraciones periféricas**. Tres configuraciones de densidad coincidieron en la asignación a región del 94,85 % de las observaciones en Validation.

Se seleccionó DBSCAN Haversine con `min_samples = 20` y un radio de vecindad de 813,96 m para distinguir inicialmente ambas estructuras.

### 3.2. Análisis de la periferia

**Notebook auxiliar:** [3_Clustering_Espacial_Periferia_DBSCAN_Haversine.ipynb](Periferia/3_Clustering_Espacial_Periferia_DBSCAN_Haversine.ipynb)

Se analizaron los 16 clústeres periféricos iniciales. C1 y C4 contenían concentraciones conectadas por el radio global, por lo que fueron estudiados individualmente.

Al aplicar nuevamente DBSCAN Haversine con 20 observaciones como mínimo y un radio reducido a 750 m:

- C1 se subdividió en C17 y C18.
- C4 se subdividió en C19 y C20.
- Los otros 14 clústeres conservaron sus identificadores.

**Resultado: 18 clústeres periféricos.**

Las métricas individuales se documentan también en [Metricas_Clusters_Perifericos.md](Metricas_Clusters_Perifericos.md).

### 3.3. Análisis del núcleo urbano

**Notebook auxiliar:** [3_Clustering_Espacial_Urbano.ipynb](Urbano/3_Clustering_Espacial_Urbano.ipynb)

Una vez aislado el núcleo urbano C0, se compararon K-Means, K-Medoids, DBSCAN y HDBSCAN para subdividirlo.

Se seleccionó **K-Means con K = 10**, utilizando coordenadas proyectadas en metros y distancia euclídea.

La elección se fundamenta en que:

- Es el primer K con WCSS/TSS inferior a 0,10 en Validation.
- A partir de ese punto, las reducciones adicionales de inercia son menores.
- Entre K = 10 y K = 20, presenta las mayores Silhouettes por observación y por grupo, y el menor Davies-Bouldin.
- Mantiene alta estabilidad frente al remuestreo.

**Resultado: 10 sectores urbanos (U0–U9).**

### 3.4. Segmentación territorial definitiva

La integración por identificador de ambos estudios produce **28 clústeres: 18 periféricos y 10 urbanos**.

Se preservan las asignaciones de ruido con etiqueta `-1`. Los grupos se caracterizan posteriormente considerando precio por m², superficie, antigüedad, tipo de edificio, renovación y accesibilidad al metro, entre otras variables.

La solución territorial distingue mercados locales que una segmentación puramente radial no necesariamente identifica. Por ejemplo, C3 tiene un precio mediano de 191.908 RUB/m², superior al de algunos sectores urbanos como U6 (111.827 RUB/m²).

---

## 4. Clustering espacial radial con K-Means

**Notebook:** [3_Clustering_Espacial_Radial_KMeans.ipynb](3_Clustering_Espacial_Radial_KMeans.ipynb)

### Metodología

A diferencia del enfoque territorial, se utiliza una única variable: `to_center_km`, en kilómetros y sin escalado.

K-Means unidimensional distribuye las observaciones en K grupos minimizando la suma de las distancias cuadráticas respecto de sus centroides radiales. Cada propiedad se asigna al centroide más próximo, independientemente de su dirección geográfica respecto al centro de Moscú.

Se evaluaron valores de K entre 2 y 10 y se seleccionó **K = 5** por su equilibrio entre cohesión, separación y estabilidad.

Los límites entre anillos corresponden a los puntos medios entre centroides radiales consecutivos. El último anillo permanece abierto hacia el exterior.

### Cinco anillos resultantes

| Anillo | Intervalo radial (km) | Centroide (km) | Precio mediano (RUB/m²) | Distancia mediana al metro (km) |
|---|---:|---:|---:|---:|
| R1 | 0–10,48 | 6,65 | 253.400 | 0,97 |
| R2 | 10,48–19,73 | 14,32 | 163.900 | 2,42 |
| R3 | 19,73–33,37 | 25,14 | 109.100 | 9,94 |
| R4 | 33,37–51,52 | 41,61 | 63.400 | 24,55 |
| R5 | Desde 51,52 | 61,44 | 52.300 | 47,06 |

Los límites se muestran redondeados. Todas las observaciones reciben una asignación.

El precio mediano disminuye un 79,4 % entre el primer y el último anillo. La distancia al metro aumenta sostenidamente, mientras que las características físicas y edilicias muestran diferencias mucho menores.

K-Means divide la distribución incluso cuando no existen discontinuidades reales: los cinco anillos representan una segmentación radial operativa y no necesariamente cinco regiones naturales.

---

## 5. Clustering espacial radial con HDBSCAN

**Notebook:** [3_Clustering_Espacial_Radial_HDBSCAN.ipynb](3_Clustering_Espacial_Radial_HDBSCAN.ipynb)

### Metodología

Se estudia la misma variable unidimensional, `to_center_km`, pero mediante un algoritmo jerárquico basado en densidad.

HDBSCAN identifica concentraciones a diferentes niveles de densidad, selecciona ramas estables de su jerarquía y puede conservar observaciones como ruido. No necesita fijar previamente la cantidad de anillos.

Se analizaron 24 configuraciones y se seleccionó H13:

| Parámetro | Valor |
|---|---|
| Distancia | Euclídea unidimensional |
| `min_cluster_size` | 661 |
| `min_samples` | 10 |
| `cluster_selection_method` | `eom` |

La selección priorizó cobertura, estabilidad mediante ARI y Jaccard, y separación mediante Silhouette.

### Cuatro anillos resultantes

| Anillo | Alcance radial observado (km) | Precio mediano (RUB/m²) | Distancia mediana al metro (km) |
|---|---:|---:|---:|
| R1 | 0,51–22,43 | 190.100 | 1,62 |
| R2 | 22,41–28,65 | 105.500 | 10,10 |
| R3 | 34,34–49,06 | 62.900 | 24,69 |
| R4 | 51,89–70,55 | 52.300 | 47,06 |

Los extremos son rangos observados de las propiedades asignadas, no reglas rígidas de clasificación.

El algoritmo conserva el 97,43 % de las observaciones; el resto queda como ruido. La frecuencia radial del primer anillo es casi 18 veces mayor que la del último en Train. Entre 29 y 34 km aparece una zona de baja concentración que HDBSCAN identifica como ruido.

La densidad analizada corresponde a la frecuencia de observaciones por kilómetro de distancia al centro, **no a la densidad de viviendas por kilómetro cuadrado de superficie**.

La solución permite detectar concentraciones de distinta densidad y zonas de transición. Sin embargo, concentra el 81,96 % de los anuncios en R1, presenta DBCV negativo y baja persistencia en los anillos exteriores; por ello no demuestra que existan cuatro regiones naturales claramente separadas.

---

## 6. Comparación de resultados

### Métricas globales del conjunto unificado

| Métrica | Territorial (DBSCAN + K-Means) | Radial K-Means | Radial HDBSCAN |
|---|---:|---:|---:|
| Cantidad de clústeres | 28 | 5 | 4 |
| Cobertura (%) | 96,97 | 100,00 | 97,43 |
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

*Fuente: métricas guardadas en los tres notebooks finales; «—» indica que no se reporta ese indicador global en su tabla o no corresponde al método. El ARI territorial incluye el ruido; al considerar únicamente las observaciones agrupadas en ambas soluciones alcanza 0,9707.*

### Interpretación de las métricas

- **WCSS/TSS:** proporción de la dispersión total que permanece dentro de los grupos; menor indica mayor cohesión relativa.
- **Silhouette original:** promedio por observación que evalúa la cohesión interna y separación respecto a otros grupos.
- **Silhouette por grupos:** promedio de las medias de cada clúster con el mismo peso, independientemente de su tamaño.
- **Calinski-Harabasz, Davies-Bouldin y Dunn:** indicadores complementarios de separación y compactación. Dunn es especialmente sensible al contacto entre grupos.
- **DBCV:** validez de los grupos según su separación por densidad; un valor negativo revela limitaciones en esa separación.
- **ARI medio y Jaccard:** estabilidad de las asignaciones ante el remuestreo.
- **Persistencia:** estabilidad de las ramas de HDBSCAN al variar el nivel de densidad.

Las métricas territoriales y radiales no son estrictamente comparables: unas se calculan sobre una geometría espacial bidimensional y otras sobre distancias unidimensionales al centro. El ruido se excluye de las métricas geométricas cuando corresponde. La evaluación unificada es descriptiva, ya que incorpora observaciones utilizadas durante el ajuste.

### Selección según el objetivo

| Enfoque | Principal aporte | Limitación |
|---|---|---|
| DBSCAN + K-Means territorial | Diferenciación de zonas locales, periferia y sectores urbanos | Mayor complejidad y fronteras contiguas dentro del núcleo |
| K-Means radial | Cobertura completa, baja inercia relativa y alta estabilidad | Requiere elegir K e impone cortes incluso en regiones continuas |
| HDBSCAN radial | Identificación de concentraciones de distinta densidad y zonas de transición | Menor cohesión radial y estabilidad global; permite ruido |

Entre las dos alternativas radiales, **K-Means con cinco anillos** ofrece el mejor equilibrio operativo para representar la distancia al centro como una variable categórica, atendiendo a la cobertura del 100 %, WCSS/TSS inferior a 0,10 y ARI cercano a 1. HDBSCAN complementa este análisis al identificar cambios de densidad radial sin imponer un número de grupos.

La segmentación territorial responde a una pregunta diferente: identificar zonas geográficas locales. Por ello no se descarta frente a la radial sobre la base de una única métrica.

---

## 7. Reproducibilidad y próximos pasos

Para reproducir el análisis:

1. Instalar las dependencias del proyecto declaradas en `requirements.txt` y `pyproject.toml`.
2. Ejecutar `1_EDA.ipynb` y luego `2_Preprocesamiento.ipynb`.
3. Ejecutar el notebook de clustering territorial y los dos notebooks radiales. Los notebooks de `Periferia/` y `Urbano/` documentan los experimentos que dieron lugar a la solución territorial.
4. Revisar perfiles, mapas, métricas globales y métricas individuales de los clústeres.

El notebook territorial recupera resultados, etiquetas y modelos guardados en `resultados/` por defecto; necesita que estos artefactos estén disponibles. La opción `RECALCULAR = True` repite los ajustes originales y sus evaluaciones, con mayor coste computacional. Para los mapas utiliza GeoPandas y Shapely. HDBSCAN requiere el paquete externo `hdbscan`.

Los tres estudios utilizan un corte temporal común para clustering (Train anterior al 1 de mayo de 2024, Validation posterior hasta enero de 2025 y Test desde febrero de 2025). Los hiperparámetros se seleccionan en Validation y Test se reserva para evaluar la configuración elegida.

Antes del futuro modelado, se deberá armonizar la codificación de Train y Test y reajustar todas las transformaciones únicamente dentro del conjunto de ajuste correspondiente.

## Registro de clustering en DagsHub

El [índice de los 185 runs verificados](registro_verificado.csv) reúne los enlaces a DagsHub, las etiquetas de selección, los recuentos de parámetros y métricas y las huellas SHA-256.

La última celda de cada notebook publica en MLflow y comprueba lo publicado. Para trabajar sin red, ejecutar hasta la celda anterior. Guardar primero las salidas gráficas del notebook, ya que el registro lee esas imágenes del archivo. Para reproducir todo el inventario, ejecutar los cinco notebooks, incluidos los de `Periferia/` y `Urbano/`.

| Experimento de MLflow | Configuraciones | Selección definitiva |
|---|---:|---|
| [secondary_market/segmentacion_espacial](https://dagshub.com/MontillaTomas/analisis-de-datos-tercer-parcial.mlflow/#/experiments/1) | 128 | 18 grupos periféricos y 10 urbanos |
| [secondary_market/radial_kmeans](https://dagshub.com/MontillaTomas/analisis-de-datos-tercer-parcial.mlflow/#/experiments/2) | 9 | K = 5 |
| [secondary_market/radial_hdbscan](https://dagshub.com/MontillaTomas/analisis-de-datos-tercer-parcial.mlflow/#/experiments/3) | 48 | H13, cuatro anillos |

- El notebook territorial aporta 67 ajustes globales y la integración definitiva. El periférico agrega los escenarios de 16 y 18 grupos y 9 subdivisiones por cada padre (C1 y C4). El urbano aporta 12 DBSCAN, 6 HDBSCAN, 19 K-Means y 3 K-Medoids.
- El estudio radial HDBSCAN incluye 24 configuraciones HDBSCAN y 24 controles DBSCAN. El control de 0,15 km con 10 vecinos conserva su evaluación adicional en el mismo run. Las réplicas de estabilidad se asocian al ajuste de origen.
- Usar el filtro de etiquetas `definitiva = true` para las tres selecciones. La etiqueta `estado` distingue `definitiva`, `componente` y `alternativa`. La combinación del experimento y `config_id` identifica cada run. Evitar ejecutar dos publicaciones del mismo notebook a la vez.
- Los prefijos `train.`, `validation.`, `test.` y `total.` separan las evaluaciones. La cobertura y el ruido porcentual se expresan de 0 a 100. Los índices no definidos se omiten. En los ensayos mixtos se distinguen el espacio propio y el común. En los controles radiales, `ari_h13` mide acuerdo con H13 y se distingue del ARI de estabilidad.
- Abrir **Artifacts → resultados.zip** para consultar el archivo de configuración, las métricas, las asignaciones por ID y los demás materiales del ajuste. La etiqueta `sha256` identifica el archivo comprobado mediante descarga. Para K-Means radial el modelo conserva centros ordenados y límites. Para DBSCAN físico-espacial se guardan puntos núcleo, etiquetas, dimensiones activas y radio, sin el grafo de entrenamiento completo.

[registro_mlflow.py](registro_mlflow.py) lee `MLFLOW_TRACKING_URI` y `DAGSHUB_USER_TOKEN` del `.env` local ignorado por Git. Solo admite el servidor HTTPS de DagsHub. Para recuperar las entradas de `resultados/` se necesita el historial de Git que incluye la revisión `a0eb537`. La preparación omite los paquetes binarios históricos y conserva los archivos locales existentes.

## Conclusión general

Los tres estudios muestran que la ubicación aporta información relevante sobre el mercado de propiedades usadas de Moscú. Tanto los anillos radiales como los sectores territoriales permiten identificar diferencias en el precio y en el acceso al metro que no se reflejan con la misma intensidad en las características físicas de las viviendas.

El proyecto deja disponibles tres formas de representar espacialmente las propiedades. El próximo paso será evaluar su aporte predictivo al precio por metro cuadrado mediante modelos comparables con y sin etiquetas de clustering, respetando los cortes cronológicos y evitando la fuga de información.

La selección definitiva de la variable espacial para el modelado se realizará en función de su capacidad predictiva fuera de muestra, no exclusivamente de las métricas internas de clustering.
