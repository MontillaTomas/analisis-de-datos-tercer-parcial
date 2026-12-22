# Métricas de los clusters periféricos de Moscú

**Los 18 clusters periféricos son la referencia definitiva para la futura integración con el clustering urbano.** La segmentación cumple cuatro de los cinco criterios en Train y Validation. En Validation, el ARI completo sube de 0,79736 a 0,90223 y la cobertura final alcanza el 98,75 %. La principal limitación sigue siendo la separación mínima entre grupos, medida por Dunn.

El documento recoge los resultados de las secciones 12 a 17 del [notebook de periferia](Periferia/3_Clustering_Espacial_Periferia_DBSCAN_Haversine.ipynb). Todas las cifras proceden de los archivos definitivos. Se muestran redondeadas y se conservan los criterios evaluados con la precisión original.

## 1. Configuración y alcance

DBSCAN utiliza exclusivamente `lat` y `lon`, en ese orden y en radianes. La distancia de Haversine se convierte a metros con un radio terrestre de 6.371.000 m. Los modelos se ajustaron en Train. En cada etapa, Validation recibió la etiqueta del núcleo de Train más próximo dentro de `eps`, o la etiqueta de ruido −1 si no había ninguno dentro del radio.

| Etapa | Ámbito | min_samples | eps (m) | eps (rad) |
|---|---|---:|---:|---:|
| DBSCAN espacial original · SET 5 | Train espacial completo | 20 | 813,9646 | 0,00012776088207385852 |
| DBSCAN local · SET 4 de cada región | Clusters 1 y 4 por separado | 20 | 750 | 0,00011772092293203579 |

### Correspondencia de etiquetas

| Etiqueta original | Etiqueta local | Etiqueta definitiva |
|---|---|---|
| 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 y 16 | Sin subdivisión | Se conserva cada ID |
| 1 | 0 / 1 | 17 / 18, respectivamente |
| 4 | 0 / 1 | 19 / 20, respectivamente |
| 1 o 4 | −1 | −1, ruido local sin reasignación |

La población de referencia comprende solo las propiedades de los 16 clusters periféricos originales. El cluster urbano 0 y el ruido del primer DBSCAN quedan fuera de esta población. Por eso la cobertura periférica original es del 100 %. El identificador 0 de un modelo local pertenece únicamente a esa subdivisión.

### Cobertura definitiva

| Partición | Periferia original | Agrupadas | Ruido local | Ruido (%) | Cobertura (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5.686 | 5.621 | 65 | 1,14 | 98,86 |
| Validation | 1.044 | 1.031 | 13 | 1,25 | 98,75 |

Las 6.730 propiedades conservan su identificador y partición. Los 65 casos de ruido de Train y los 13 de Validation permanecen en las asignaciones. Véanse la [auditoría](resultados/espacial_periferia_18/auditoria.csv) y la [configuración](resultados/espacial_periferia_18/configuracion.json).

## 2. Comparación global

Se exige cumplir al menos cuatro de las cinco metas y mantener una cobertura final ≥ 95 % en cada partición. La meta de estabilidad se aplica al ARI completo. Calinski-Harabasz y DBCV son complementarios.

| Métrica | Meta | Train · 16 | Train · 18 | Validation · 16 | Validation · 18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WCSS/TSS | ≤ 0,60 | 0,01511 | 0,00828 | 0,01603 | 0,00823 |
| Silhouette | ≥ 0,50 | 0,63561 | 0,64251 | 0,62702 | 0,64815 |
| Dunn | ≥ 0,50 | 0,01543 | 0,02269 | 0,04635 | 0,06623 |
| Davies-Bouldin | ≤ 1,50 | 0,37025 | 0,37649 | 0,38446 | 0,38033 |
| ARI completo medio | ≥ 0,80 | 0,80603 | 0,91420 | 0,79736 | 0,90223 |
| Desv. estándar del ARI completo | — | 0,01886 | 0,00438 | 0,02001 | 0,01024 |
| ARI común medio | — | 0,85640 | 0,99951 | 0,85501 | 1,00000 |
| Cobertura común media (%) | — | 95,22 | 93,11 | 94,79 | 92,42 |
| Calinski-Harabasz | — | 24.636,11 | 39.490,34 | 4.251,85 | 7.264,67 |
| DBCV de las agrupadas | — | 0,21507 | 0,27873 | 0,44265 | 0,49566 |
| DBCV con ruido en la población | — | 0,21507 | 0,27554 | 0,44265 | 0,48949 |
| Cobertura final (%) | ≥ 95 | 100,00 | 98,86 | 100,00 | 98,75 |
| **Criterios cumplidos** | ≥ 4/5 | 4/5 | 4/5 | 3/5 | 4/5 |

**Cálculo.** Silhouette, Dunn y DBCV usan Haversine. WCSS/TSS, Calinski-Harabasz y Davies-Bouldin usan el plano equirectangular en metros centrado en Train. El WCSS emplea los centroides de Train en ambas particiones. Las métricas internas excluyen el ruido local. La segunda versión de DBCV incluye esas filas en el denominador de la población original, sin formar un cluster de ruido.

**Estabilidad.** Se repitieron las dos etapas diez veces con muestras del 80 % de Train completo, sin reemplazo y con semilla 42. Las ramas correspondientes a las regiones 1 y 4 se identificaron por coincidencia mayoritaria con Train, permitiendo varias ramas por región. El ARI completo incluye el ruido y la desviación estándar es poblacional. El ARI común compara solo las filas agrupadas en ambas soluciones. En Validation la coincidencia fue perfecta en esa intersección, que cubrió en promedio el 92,42 % de las filas evaluadas. El requisito del 95 % corresponde a la cobertura final.

Los valores se pueden consultar en la [comparación de Train](resultados/espacial_periferia_18/comparacion_Train.csv), la [comparación de Validation](resultados/espacial_periferia_18/comparacion_Validation.csv) y la [estabilidad por réplica](resultados/espacial_periferia_18/estabilidad.csv).

## 3. Métricas individuales de los 18 clusters

- **Participación** usa como denominador toda la periferia original de cada partición, incluido el ruido local. La suma de las participaciones corresponde a la cobertura final, salvo redondeo.
- **Sil. media y Sil. negativa** indican la media de Silhouette y el porcentaje de valores inferiores a cero dentro del grupo. El WCSS está en m². El diámetro es la mayor distancia interna y el vecino es el grupo que contiene el punto externo más cercano.
- **Jaccard** mide la intersección sobre la unión con el grupo periférico de mejor coincidencia en cada réplica. Se informan la media y el mínimo de las diez repeticiones.
- **Ruido y urbano** son porcentajes medios de miembros del grupo que pasaron a ruido o fueron absorbidos por el cluster urbano durante el remuestreo. Son distintos del ruido local definitivo. No hubo absorciones urbanas.

### Train · [datos completos](resultados/espacial_periferia_18/clusters_Train.csv)

| ID | Propiedades | Participación (%) | Sil. media | Sil. negativa (%) | WCSS (m²) | Diámetro (m) | Vecino | Dist. mín. (m) | DBCV | Jaccard medio | Jaccard mín. | Ruido (%) | Urbano (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 226 | 3,97 | 0,8493 | 0,00 | 489.387.282,08 | 5.137,67 | 7 | 7.160,65 | 0,8455 | 0,9410 | 0,9080 | 5,90 | 0,00 |
| 3 | 234 | 4,12 | 0,6534 | 0,00 | 486.948.242,86 | 5.219,19 | 13 | 573,37 | 0,0000 | 0,9208 | 0,8652 | 7,92 | 0,00 |
| 5 | 223 | 3,92 | 0,7398 | 0,00 | 479.247.708,89 | 5.193,36 | 13 | 2.591,76 | 0,5970 | 0,9609 | 0,9182 | 3,91 | 0,00 |
| 6 | 456 | 8,02 | 0,5890 | 0,22 | 2.913.135.308,26 | 8.889,66 | 9 | 1.903,30 | 0,5919 | 0,9574 | 0,9438 | 4,26 | 0,00 |
| 7 | 246 | 4,33 | 0,8474 | 0,00 | 549.667.994,01 | 5.505,17 | 2 | 7.160,65 | 0,8423 | 0,9489 | 0,8756 | 5,11 | 0,00 |
| 8 | 217 | 3,82 | 0,8150 | 0,00 | 465.001.760,89 | 4.912,98 | 9 | 5.612,84 | 0,7676 | 0,9417 | 0,9074 | 5,83 | 0,00 |
| 9 | 248 | 4,36 | 0,7628 | 0,00 | 533.186.186,14 | 5.069,19 | 6 | 1.903,30 | 0,6952 | 0,9447 | 0,9175 | 5,53 | 0,00 |
| 10 | 217 | 3,82 | 0,8099 | 0,00 | 422.680.905,99 | 4.961,56 | 14 | 5.058,69 | 0,7521 | 0,9407 | 0,8966 | 5,93 | 0,00 |
| 11 | 216 | 3,80 | 0,7765 | 0,00 | 419.382.045,62 | 5.024,47 | 19 | 2.210,08 | 0,6996 | 0,9278 | 0,8834 | 7,22 | 0,00 |
| 12 | 241 | 4,24 | 0,8450 | 0,00 | 433.183.892,07 | 4.909,61 | 14 | 7.054,00 | 0,8603 | 0,9687 | 0,9381 | 3,13 | 0,00 |
| 13 | 211 | 3,71 | 0,6591 | 0,00 | 403.681.106,56 | 4.766,81 | 3 | 573,37 | 0,0657 | 0,9498 | 0,9125 | 5,02 | 0,00 |
| 14 | 167 | 2,94 | 0,8099 | 0,00 | 315.076.976,71 | 4.905,03 | 10 | 5.058,69 | 0,7879 | 0,9221 | 0,8769 | 7,79 | 0,00 |
| 15 | 224 | 3,94 | 0,8619 | 0,00 | 444.223.768,67 | 5.337,05 | 10 | 8.641,14 | 0,8839 | 0,9368 | 0,9059 | 6,32 | 0,00 |
| 16 | 205 | 3,61 | 0,8678 | 0,00 | 454.884.569,21 | 5.089,76 | 5 | 9.970,73 | 0,8970 | 0,8977 | 0,8418 | 10,23 | 0,00 |
| 17 | 919 | 16,16 | 0,3848 | 9,36 | 8.025.400.370,10 | 11.427,04 | 18 | 377,81 | -0,2974 | 0,9486 | 0,9366 | 5,09 | 0,00 |
| 18 | 247 | 4,34 | 0,7365 | 0,00 | 566.447.440,32 | 5.146,05 | 17 | 377,81 | 0,1487 | 0,9017 | 0,8832 | 9,66 | 0,00 |
| 19 | 934 | 16,43 | 0,4088 | 12,10 | 9.736.874.986,61 | 11.700,73 | 20 | 265,47 | -0,4308 | 0,9501 | 0,9369 | 4,85 | 0,00 |
| 20 | 190 | 3,34 | 0,7835 | 0,00 | 315.929.641,45 | 4.560,88 | 19 | 265,47 | 0,0868 | 0,8959 | 0,8500 | 10,17 | 0,00 |

### Validation · [datos completos](resultados/espacial_periferia_18/clusters_Validation.csv)

| ID | Propiedades | Participación (%) | Sil. media | Sil. negativa (%) | WCSS (m²) | Diámetro (m) | Vecino | Dist. mín. (m) | DBCV | Jaccard medio | Jaccard mín. | Ruido (%) | Urbano (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 48 | 4,60 | 0,8548 | 0,00 | 96.793.394,63 | 4.732,07 | 7 | 8.464,51 | 0,8788 | 0,9792 | 0,9583 | 2,08 | 0,00 |
| 3 | 38 | 3,64 | 0,6647 | 0,00 | 69.970.526,93 | 4.626,43 | 13 | 1.492,69 | 0,5803 | 0,9237 | 0,8947 | 7,63 | 0,00 |
| 5 | 41 | 3,93 | 0,7148 | 0,00 | 108.745.875,65 | 5.067,84 | 13 | 2.528,45 | 0,6870 | 0,8927 | 0,8049 | 10,73 | 0,00 |
| 6 | 86 | 8,24 | 0,5820 | 0,00 | 591.999.859,40 | 8.614,90 | 9 | 1.777,40 | 0,6029 | 0,9512 | 0,9302 | 4,88 | 0,00 |
| 7 | 36 | 3,45 | 0,8465 | 0,00 | 82.908.851,28 | 4.258,60 | 2 | 8.464,51 | 0,8501 | 0,9611 | 0,9167 | 3,89 | 0,00 |
| 8 | 30 | 2,87 | 0,8289 | 0,00 | 59.291.084,21 | 4.267,76 | 9 | 6.236,15 | 0,8181 | 0,9600 | 0,9000 | 4,00 | 0,00 |
| 9 | 49 | 4,69 | 0,7425 | 0,00 | 127.575.201,64 | 4.821,72 | 6 | 1.777,40 | 0,6573 | 0,9000 | 0,8571 | 10,00 | 0,00 |
| 10 | 39 | 3,74 | 0,8069 | 0,00 | 74.800.462,66 | 4.110,44 | 14 | 5.882,79 | 0,8126 | 0,9744 | 0,9487 | 2,56 | 0,00 |
| 11 | 45 | 4,31 | 0,7751 | 0,00 | 85.657.412,82 | 4.153,34 | 19 | 3.271,29 | 0,7376 | 0,9644 | 0,9333 | 3,56 | 0,00 |
| 12 | 47 | 4,50 | 0,8228 | 0,00 | 108.893.304,69 | 4.500,70 | 14 | 7.300,93 | 0,8802 | 0,9596 | 0,9149 | 4,04 | 0,00 |
| 13 | 44 | 4,21 | 0,5837 | 0,00 | 104.885.768,31 | 4.639,38 | 3 | 1.492,69 | 0,4421 | 0,9500 | 0,8864 | 5,00 | 0,00 |
| 14 | 47 | 4,50 | 0,8074 | 0,00 | 90.935.544,16 | 4.159,92 | 10 | 5.882,79 | 0,7347 | 0,9340 | 0,8936 | 6,60 | 0,00 |
| 15 | 39 | 3,74 | 0,8558 | 0,00 | 81.811.121,70 | 4.493,75 | 10 | 8.994,11 | 0,8487 | 0,9154 | 0,8718 | 8,46 | 0,00 |
| 16 | 29 | 2,78 | 0,8665 | 0,00 | 72.864.127,31 | 4.582,92 | 5 | 10.348,24 | 0,8807 | 0,8448 | 0,6552 | 15,52 | 0,00 |
| 17 | 179 | 17,15 | 0,4132 | 8,38 | 1.581.343.517,92 | 10.772,12 | 19 | 744,42 | 0,2472 | 0,9391 | 0,9274 | 6,09 | 0,00 |
| 18 | 41 | 3,93 | 0,7440 | 0,00 | 103.250.917,01 | 4.598,81 | 17 | 976,47 | 0,5224 | 0,8585 | 0,8049 | 14,15 | 0,00 |
| 19 | 150 | 14,37 | 0,4348 | 10,00 | 1.450.047.888,81 | 11.239,74 | 17 | 744,42 | -0,1308 | 0,9533 | 0,9267 | 4,67 | 0,00 |
| 20 | 43 | 4,12 | 0,7914 | 0,00 | 68.105.534,05 | 3.809,03 | 19 | 842,84 | 0,3368 | 0,8884 | 0,8372 | 11,16 | 0,00 |

## 4. Interpretación por cluster

Las cifras de esta sección corresponden a Validation salvo indicación expresa. Los cambios de Silhouette de los nuevos grupos comparan las mismas propiedades bajo las dos segmentaciones.

### Subgrupos de la región 1

- **17.** Es el grupo más grande de Validation, con 179 propiedades. Su Jaccard medio de 0,9391 muestra estabilidad, aunque su Silhouette cae 0,0965 y queda en 0,4132. El 8,38 % de las propiedades tiene Silhouette negativa. La zona de contacto con el 19 requiere seguimiento.
- **18.** El subgrupo de 41 propiedades gana 0,2703 de Silhouette y alcanza 0,7440, sin valores negativos. Su principal debilidad es la pérdida a ruido en las réplicas, que alcanza el 14,15 % en promedio. Conviene vigilar los bordes próximos al 17.

### Subgrupos de la región 4

- **19.** Su Jaccard medio es 0,9533, pero el DBCV es negativo en Train y Validation. La Silhouette media queda en 0,4348 y el 10,00 % de las propiedades presenta valores negativos. Es prioritario revisar la separación respecto del 17, a 744,42 m, y del 20, su vecino más próximo en Train.
- **20.** Presenta el mayor aumento de Silhouette de los cuatro subgrupos, con una ganancia de 0,6532 hasta 0,7914. Ninguna propiedad tiene Silhouette negativa. La distancia mínima al 19 en Train es de 265,47 m y el 11,16 % pasa a ruido en las réplicas de Validation. Conviene seguir esa frontera.

### Grupos con etiqueta conservada

- **2.** Combina una Silhouette de 0,8548 con el mayor Jaccard medio de Validation (0,9792). El vecino 7 queda a más de 8 km. La pérdida media a ruido baja del 5,90 % en Train al 2,08 % en Validation.
- **3.** Mantiene una Silhouette de 0,6647 y un Jaccard medio de 0,9237. El DBCV de Train es 0,0000 y la distancia mínima al 13 en esa partición es de 573,37 m. Conviene seguir la separación de este par.
- **5.** Su Silhouette de 0,7148 y la ausencia de valores negativos respaldan su cohesión. El ruido medio aumenta del 3,91 % en Train al 10,73 % en Validation, con una caída del Jaccard medio a 0,8927.
- **6.** Sus 86 propiedades mantienen un Jaccard mínimo de 0,9302. La Silhouette media de 0,5820 es relativamente baja entre los grupos conservados. El 9 es su vecino más próximo en ambas particiones.
- **7.** La Silhouette de 0,8465 y el DBCV de 0,8501 respaldan su separación respecto del 2. Con 36 propiedades, el Jaccard mínimo de 0,9167 indica que la pertenencia se mantiene incluso en la réplica menos favorable.
- **8.** Está a más de 6 km de su vecino 9 y tiene una Silhouette de 0,8289. Aunque Validation solo contiene 30 propiedades, el Jaccard mínimo se mantiene en 0,9000.
- **9.** La Silhouette de 0,7425 indica buena separación media. La pérdida a ruido aumenta del 5,53 % en Train al 10,00 % en Validation. Conviene revisar la estabilidad cerca del 6.
- **10.** Su Jaccard mínimo de 0,9487 y el 2,56 % de ruido medio reflejan una pertenencia consistente. La distancia al 14 supera los 5 km en ambas particiones.
- **11.** Es el grupo conservado cuya Silhouette más disminuye al subdividir sobre filas comunes (−0,0389). Aun así, mantiene una media de 0,7751 y ningún valor negativo. El nuevo vecino 19 es la referencia para seguir ese cambio.
- **12.** Presenta DBCV alto en ambas particiones y una Silhouette de 0,8228 en Validation. Su vecino 14 se encuentra a 7.300,93 m. El Jaccard medio de 0,9596 confirma una pertenencia estable.
- **13.** El Jaccard medio de 0,9500 contrasta con una Silhouette que baja de 0,6591 en Train a 0,5837 en Validation. El DBCV de Train es 0,0657. Conviene seguir el límite compartido con el 3.
- **14.** El grupo más pequeño de Train conserva una Silhouette superior a 0,80 en ambas particiones. Su Jaccard mínimo en Validation es 0,8936. El vecino más cercano sigue siendo el 10.
- **15.** El vecino 10 se encuentra a casi 9 km y la Silhouette alcanza 0,8558. Pese a esa separación, el 8,46 % pasa a ruido en promedio durante el remuestreo de Validation.
- **16.** Registra la mayor Silhouette de Validation (0,8665) y también la mayor pérdida media a ruido (15,52 %). Con 29 propiedades y un Jaccard mínimo de 0,6552, merece seguimiento específico de la estabilidad de sus bordes.

## 5. Conclusión y referencia para la integración urbana

**Se conserva la segmentación de 18 clusters.** La mejora decisiva es la estabilidad de Validation. El ARI completo supera 0,80 en las diez réplicas y su desviación estándar baja de 0,02001 a 0,01024. Se mantienen las tres metas previamente satisfechas en Validation y las cuatro de Train. Ninguna réplica registró absorciones por el cluster urbano.

La comparación sobre las mismas 1.031 propiedades agrupadas de Validation permite separar el efecto de la subdivisión del efecto de retirar ruido. Con esas filas, WCSS/TSS baja de 0,01533 a 0,00823, Silhouette sube de 0,63320 a 0,64815 y DBCV pasa de 0,44815 a 0,49566. En las 5.621 filas comunes de Train también mejora la cohesión, aunque Silhouette baja de 0,64285 a 0,64251 y Dunn de 0,02603 a 0,02269. Los [resultados de Train](resultados/espacial_periferia_18/comunes_Train.csv) y los [de Validation](resultados/espacial_periferia_18/comunes_Validation.csv) detallan ambos efectos.

**Dunn sigue por debajo de 0,50.** En Validation la distancia mínima entre grupos permanece en 744,42 m. La mejora del índice procede de reducir el diámetro máximo de 16,06 a 11,24 km. Al integrar el área urbana conviene vigilar especialmente la frontera entre 17 y 19, el efecto sobre el 11 y las pérdidas a ruido del 16. Validation intervino en la selección del radio local, por lo que la evidencia disponible no constituye una evaluación externa independiente.

Para la futura unificación se tomará la columna `grupo18` de las asignaciones de [Train](resultados/espacial_periferia_18/asignaciones_Train.csv) y [Validation](resultados/espacial_periferia_18/asignaciones_Validation.csv), vinculadas por `id`. La columna `cluster` conserva la etiqueta de origen. Se mantienen las 14 etiquetas sin cambios, los identificadores 17 a 20 y el ruido −1. El área urbana queda fuera de esta referencia periférica.
