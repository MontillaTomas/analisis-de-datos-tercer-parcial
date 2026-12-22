# Ventas · Segmentación de propiedades usadas en Moscú

La fase 3 estudia si la proximidad entre viviendas permite identificar segmentos estables y si las características físicas añaden información. La unidad de observación es el anuncio, identificado por `id`. Se conservan nueve estudios en seis notebooks de clustering que entrenan con `lat` y `lon` o con coordenadas derivadas de ambas.

## Datos y orden de ejecución

1. [EDA](1_EDA.ipynb) integra `secondary_market.csv`, `district_prices_monthly.csv` y `metro_stations.csv` de [Data](../../Data/). Produce `data/usadasEDA.csv`, con las coordenadas originales y el precio por m² sin tendencia.
2. [Preprocesamiento](2_Preprocesamiento.ipynb) genera `usadasTrain.csv`, `usadasTest.csv`, `onehotTrain.joblib`, `parametrosTrain.json` y `transformacionesSet6.joblib` en [data](data/). Se reserva Test. Los estudios de clustering dividen las 39.028 filas de usadasTrain en 33.042 de Train hasta abril de 2024 y 5.986 de Validation entre mayo de 2024 y enero de 2025.
3. La [segmentación espacial](3_Clustering_Segmentacion_Espacial.ipynb) reúne los cuatro estudios globales y selecciona DBSCAN Haversine como referencia. Su SET 5 proporciona los archivos comunes [k20_Train.csv](resultados/espacial_dbscan/k20_Train.csv), [k20_Validation.csv](resultados/espacial_dbscan/k20_Validation.csv) y [configuracion.json](resultados/espacial_dbscan/configuracion.json). Los estudios físico-espaciales parten de los datos preparados.

## Organización por población

La raíz contiene el EDA, el preprocesamiento y los cuatro estudios de mercado completo. Las carpetas [Urbano](Urbano/) y [Periferia](Periferia/) leen las mismas asignaciones por ID y partición. Se puede abrir cada notebook desde su carpeta. Los datos y resultados permanecen en la raíz de la fase y no se copian por región.

| Población de la etapa inicial | Etiqueta DBSCAN | Train | Validation |
|---|---|---:|---:|
| Urbano | 0 | 26.418 | 4.784 |
| Periferia | 1 a 16 | 5.686 | 1.044 |
| Ruido inicial excluido de ambas líneas | −1 | 938 | 158 |
| Total | | 33.042 | 5.986 |

El estudio urbano puede ejecutarse sin los resultados de la periferia. El notebook periférico filtra las etiquetas 1 a 16 antes de construir sus matrices. Las subdivisiones locales operan únicamente en C1 y C4. El ruido de la subdivisión posterior se conserva en su evaluación.

La estimación histórica de estabilidad de 16 y 18 grupos necesita remuestrear el mercado completo. Sus dos rutinas se conservan en [estabilidad_espacial.py](estabilidad_espacial.py), junto a la segmentación global. El notebook periférico reutiliza los CSV de réplicas, ARI y Jaccard de ambas etapas y comprueba la pertenencia de cada ID. El módulo no se ejecuta durante la lectura. Su función `reproducir_estabilidad()` requiere las asignaciones definitivas de 18 grupos y sobrescribe los resultados de remuestreo si se invoca explícitamente.

## Inventario según las entradas de entrenamiento

Los nombres de los notebooks regionales siguen el patrón `3_Clustering_<ámbito>_<algoritmo>_<distancia>.ipynb`. La distancia corresponde al modelo principal. Algunas evaluaciones utilizan otras distancias para contrastar los resultados.

| Ámbito y notebook | Entradas y método | Dependencia relevante |
|---|---|---|
| Espacial · [DBSCAN Haversine](3_Clustering_Segmentacion_Espacial.ipynb) | Latitud y longitud en radianes. Evalúa 4, 10 y 20 vecinos. | Une los CSV de Train y EDA por ID y verifica el orden de las particiones. |
| Espacial · [HDBSCAN Haversine](3_Clustering_Segmentacion_Espacial.ipynb) | Las mismas dos coordenadas en radianes. | Preparación espacial y referencia DBSCAN de 20 vecinos. |
| Periferia · [DBSCAN Haversine](Periferia/3_Clustering_Espacial_Periferia_DBSCAN_Haversine.ipynb) | Coordenadas en radianes. Refina las agrupaciones periféricas. | Asignaciones, configuración y modelo DBSCAN de 20 vecinos. |
| Urbano · [K-Means euclídeo](Urbano/3_Clustering_Espacial_Urbano_KMeans_Euclidea.ipynb) | Este y norte en metros mediante proyección equirectangular local. | C0 y control de exclusión mediante las etiquetas globales. |
| Urbano · [K-Medoids Manhattan](Urbano/3_Clustering_Espacial_Urbano_KMedoids_Manhattan.ipynb) | Las mismas coordenadas proyectadas, con distancia L1. | C0 y métricas publicadas de K-Means urbano incluidas en el notebook. |
| Urbano · [DBSCAN Haversine](Urbano/3_Clustering_Espacial_Urbano_DBSCAN_Haversine.ipynb) | Latitud y longitud en radianes. Las referencias K-Means usan metros. | C0 y configuración de DBSCAN global. |
| Urbano · [HDBSCAN Haversine](Urbano/3_Clustering_Espacial_Urbano_HDBSCAN_Haversine.ipynb) | Latitud y longitud en radianes. Las referencias K-Means usan metros. | C0 y configuración de DBSCAN global. |
| Físico-espacial · [K-Means euclídeo](3_Clustering_Segmentacion_Espacial.ipynb) | Coordenadas ortográficas locales y diez atributos físicos. Seis ponderaciones y K de 2 a 5. | CSV de Train y EDA y contraste de coordenadas con el mercado secundario original. |
| Físico-espacial · [DBSCAN euclídeo](3_Clustering_Segmentacion_Espacial.ipynb) | Distancias euclídeas precalculadas en los mismos bloques. Seis ponderaciones, dos mínimos de vecinos y tres radios. | Los mismos datos y el archivo de etiquetas de K-Means para la comparación pareada. |

## Reproducción de la segmentación global

Las secciones 3 y 4 estudian DBSCAN y HDBSCAN con Haversine. Las secciones 5 y 6 estudian DBSCAN y K-Means euclídeos. Las secciones 7 a 9 comparan los resultados y justifican la referencia regional. La ejecución predeterminada lee las asignaciones y las métricas guardadas, comprueba las particiones y reconstruye los mapas y las tablas. Para repetir los 67 ajustes y sus remuestreos, activar `RECALCULAR = True` y ejecutar desde el principio. Conservar los resultados originales para las comprobaciones.

## Resultados locales

| Directorio dentro de [resultados](resultados/) | Contenido y uso |
|---|---|
| [segmentacion_espacial](resultados/segmentacion_espacial/) | Conservar `metricas_kmeans.csv` como referencia de los 24 ajustes publicados. Las demás tablas reúnen métricas, regiones por ID, contingencias y concordancia entre métodos. |
| [espacial_preparacion](resultados/espacial_preparacion/) | Coordenadas, particiones y controles de calidad. |
| [espacial_dbscan](resultados/espacial_dbscan/) | Modelos, mapas, métricas y asignaciones globales. El prefijo `k20_` significa 20 vecinos mínimos. |
| [espacial_hdbscan](resultados/espacial_hdbscan/) | Comparaciones por configuración y copia local de la biblioteca de densidad. |
| [espacial_periferia](resultados/espacial_periferia/) | Resultados iniciales y subdivisiones de C1 y C4. |
| [espacial_periferia_18](resultados/espacial_periferia_18/) | Modelos y asignaciones de los 18 grupos periféricos, con los casos de ruido. |
| [fisico_espacial_dbscan](resultados/fisico_espacial_dbscan/) | Métricas, asignaciones, perfiles y comparación sobre filas idénticas. Conservar `referencia_kmeans.npz`, que contiene los ID y las etiquetas de los 24 ajustes de K-Means y sus 20 réplicas. La ejecución del notebook consolidado conserva este archivo. |

Las tablas y figuras urbanas también están dentro de los notebooks. Los identificadores de grupo son locales a cada modelo. El C0 urbano de esta línea procede del SET 5 de DBSCAN **Haversine**, con 20 vecinos, 26.418 observaciones de Train y 4.784 de Validation. El SET 5 de los estudios físico-espaciales designa el peso espacial del 100 % y emplea otra geometría.

## Lectura de los resultados

- **Mercado completo.** DBSCAN Haversine con 20 vecinos cubre el 97,36 % de Validation, con ARI completo de 0,9298. Su Silhouette de 0,1113 y su Dunn de 0,0074 muestran las limitaciones de separación. Se mantiene como referencia para distinguir el núcleo y la periferia. Las tres soluciones de densidad seleccionadas basadas en coordenadas coinciden en el 94,85 % de las asignaciones regionales de Validation. K-Means divide el núcleo y solo separa parte de la periferia.
- **Periferia.** La [división en 18 grupos](Metricas_Clusters_Perifericos.md) alcanza un ARI completo de 0,90223 y una cobertura del 98,75 % sobre la periferia de Validation.
- **Núcleo urbano.** K-Means con K = 2 logra la mayor Silhouette de Validation (0,4371) y un ARI de 0,9947. K = 8 es una alternativa exploratoria más detallada. Los ensayos urbanos con densidad y K-Medoids no desplazaron la referencia K-Means.
- **Aporte de los atributos físicos.** En K-Means con K = 3, los pesos espaciales del 50 %, 75 % y 100 % empataron en el criterio combinado. El ARI de Validation de 0,99863 favoreció al modelo espacial puro. Las etiquetas de los dos últimos coinciden en Validation. En el estudio físico-espacial de DBSCAN, 18 de 36 ajustes produjeron un único grupo y el mejor ajuste según su criterio reprodujo la presencia de balcón. Sobre las mismas filas, K-Means conservó mejor cohesión y mejores valores de Silhouette, CH y DB.

Las métricas de distintas geometrías y poblaciones no son directamente comparables. Los estudios mixtos incluyen un espacio común 50/50 y controles de cobertura. La utilidad para predecir precios requiere una evaluación posterior fuera de muestra.

## Alcance de la depuración

Se revisaron 17 notebooks de clustering según la matriz entregada al estimador. Se retiraron ocho. Después se consolidaron los cuatro estudios globales en un único notebook. Los siete estudios espaciales y los dos físico-espaciales mantienen sus resultados, incluidos los controles de peso espacial cero dentro de los estudios mixtos.

| Línea retirada | Cantidad | Motivo |
|---|---:|---|
| Física en el mercado completo | 4 | Dos estudios de K-Means, uno de K-Medoids y uno de DBSCAN entrenaban con atributos físicos. Los resultados no justificaron continuar esta línea. |
| Física dentro del núcleo urbano | 1 | K-Means usaba la ubicación solo para seleccionar viviendas y elaborar mapas. En K = 5, el filtro elevó la varianza de precio entre grupos de 1,326 % a 1,348 % en Validation. |
| Distrito y accesibilidad | 3 | K-Means, K-Medoids y DBSCAN empleaban distrito, acceso al metro y tres distancias al centro o al metro. Esos predictores no forman un par de coordenadas de la vivienda. |

La comprobación de los ID que dependía de dos exportaciones retiradas ahora contrasta la tabla de origen y las huellas SHA-256 de las secuencias originales. Se verificó que ambas exportaciones tenían el mismo orden antes de retirarlas.

## Entorno

Usar el kernel del entorno del proyecto e instalar las [dependencias](../../requirements.txt) para un entorno nuevo. La comprobación local se hizo con Python 3.13, scikit-learn 1.9.1, Matplotlib 3.11.2 y hdbscan 0.8.44. Los notebooks de densidad utilizan la biblioteca externa `hdbscan` para HDBSCAN o DBCV. La copia de `espacial_hdbscan/paquetes/` corresponde a Windows x64 y Python 3.13. El DBSCAN físico-espacial usa la rutina interna `sklearn.cluster._dbscan_inner`, por lo que conviene mantener la versión comprobada de scikit-learn.
