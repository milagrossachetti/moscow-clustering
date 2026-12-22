# Segmentación del mercado de reventa de Moscú — Clustering

3er parcial — Introducción al Análisis de Datos (UTN FRT, 2026).

## Objetivo
Segmentar la oferta de departamentos en reventa de Moscú (2020–2026) en **mercados de ubicación
homogéneos**, para que una inmobiliaria pueda fijar precios de referencia por segmento, orientar
campañas y detectar anuncios caros o baratos para su mercado. Se usa *clustering* (K-means) y todas
las ejecuciones se comparan en MLflow.

**Dataset:** [Moscow Real Estate: Sales & Rentals (2020–2026)](https://www.kaggle.com/datasets/sergionefedov/moscow-real-estate-sales-and-rentals-20202026)
— archivo base: `secondary_market.csv`.

## Resultado
K-means con **K = 4** sobre tres variables: precio por m² **relativo a la mediana del mes**,
distancia al centro y minutos al metro (en log y estandarizadas).

| Segmento | % anuncios | Precio por m² (mediana) | Km al centro | Min. al metro |
|---|---|---|---|---|
| S1 · Centro premium | 11% | 394.550 rub | 3,6 | 21 |
| S2 · Ciudad consolidada bien conectada | 32% | 226.700 rub | 10,1 | 20 |
| S3 · Ciudad media dependiente de transporte | 43% | 145.800 rub | 14,8 | 56 |
| S4 · Nueva Moscú / periferia | 14% | 67.200 rub | 39,7 | 155 |

Métricas del modelo final: silueta 0,376 · Calinski-Harabasz 50.700 · Davies-Bouldin 0,898 ·
varianza explicada 75,7% · estabilidad por remuestreo (ARI) 0,967 · Hopkins 0,963.

![Mapa de los distritos según su segmento dominante](reports/figures/01_mapa_distritos.png)

## Estructura
```
data/raw/          datos originales (no se modifican nunca)
data/processed/    datos limpios y segmentados, generados por el notebook 01
data/geo/          límites de los distritos (GIS-Lab / © OpenStreetMap, ODbL) para el mapa
notebooks/         00 (verificación del entorno) y 01 (clustering completo)
src/config.py      rutas, semilla, variables de agrupamiento y configuración de MLflow
src/preparar_geo.py adapta los límites de los distritos a los nombres del dataset
reports/figures/   gráficos exportados
mlflow.db          registro de todas las ejecuciones (MLflow)
mlartifacts/       artefactos de cada ejecución (modelo final, perfiles, gráficos)
```

## Notebooks
| # | Notebook | Contenido |
|---|---|---|
| 00 | `00_setup.ipynb` | Verificación del entorno |
| 01 | `01_clustering.ipynb` | **Módulo A** (§1–§3): objetivo del modelo, carga y limpieza<br>**Módulo B** (§4–§5): selección y transformación de variables, estadístico de Hopkins<br>**Módulo C** (§6–§9): MLflow, comparación de conjuntos de variables, elección de K (codo, silueta, Calinski-Harabasz, Davies-Bouldin, gap, estabilidad, BIC/AIC) y comparación de algoritmos (K-means, GMM, Ward, DBSCAN)<br>**Módulo D** (§10–§12): modelo final, gráfico de silueta, caracterización de los clusters, fichas de los segmentos y conclusiones |

## Cómo reproducir (en tu computadora)
Probado con Python 3.13.

```bash
git clone https://github.com/milagrossachetti/moscow-clustering.git
cd moscow-clustering
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                   # abrir notebooks/ y correr 00 y después 01
```

En Jupyter: abrir el notebook → **Kernel → Restart Kernel and Run All Cells**.
`01_clustering.ipynb` tarda unos 2–3 minutos (el estadístico gap y la estabilidad ajustan cientos
de K-means) y regenera `data/processed/`, `reports/figures/` y los runs de MLflow. Los notebooks ya
están guardados **con sus salidas**, así que también se pueden leer sin ejecutarlos.

## Ejecutar en Google Colab
[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/milagrossachetti/moscow-clustering/blob/main/notebooks/01_clustering.ipynb)

1. Abrir el notebook con el botón de arriba.
2. Ejecutar la **primera celda de código** ("Ejecutar en Google Colab"): clona el repositorio, instala
   las versiones de `requirements.txt` y se ubica en `notebooks/`.
3. Menú **Entorno de ejecución → Reiniciar sesión** (Colab trae otras versiones de pandas y numpy ya cargadas).
4. **Entorno de ejecución → Ejecutar todas.** La primera celda detecta que el repo ya está clonado y no reinstala.

Limitaciones: lo que genera el notebook en Colab (runs de MLflow, figuras) se borra al cerrar la
sesión, y `mlflow ui` no se puede abrir desde Colab. Para ver MLflow, usar la sección siguiente en
una computadora local (el repositorio ya trae todos los runs).

## Ver las ejecuciones en MLflow

### Online (DagsHub), sin instalar nada
**https://dagshub.com/milagrossachetti/moscow-clustering.mlflow**

Es el mismo experimento `moscow-secondary-clustering`, con las 20 corridas, alojado en el servidor MLflow de DagsHub y abierto a cualquiera con el link.

**Cómo se cargó:** con [`notebooks/02_subir_mlflow_dagshub.ipynb`](notebooks/02_subir_mlflow_dagshub.ipynb) (se abre en Colab), que ejecuta `src/subir_a_dagshub.py`: copia las corridas de `mlflow.db` (parámetros, métricas, etiquetas, artefactos y el modelo final) sin volver a entrenar. Pide el token de DagsHub con un recuadro oculto, así que el token nunca queda en el repo. En DagsHub el modelo final se carga con `mlflow.sklearn.load_model("runs:/<run_id>/modelo")`.

### En local
El repositorio incluye `mlflow.db` y `mlartifacts/`, así que **no hace falta ejecutar el notebook**.

Con el entorno virtual activado y desde la **raíz del repositorio** (la carpeta que contiene `mlflow.db`):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Abrir **http://127.0.0.1:5001**. (Se usa el puerto 5001 porque en macOS el 5000 suele estar ocupado.)

| Dónde | Qué se ve |
|---|---|
| Experimento `moscow-secondary-clustering` | Los 20 runs del notebook |
| Botón **Columns** | Agregar `tags.etapa`, `params.k`, `params.algoritmo`, `params.conjunto`, `metrics.silueta`, `metrics.calinski_harabasz`, `metrics.davies_bouldin` |
| Buscador de runs | `tags.etapa = 'comparacion_conjuntos'` (6), `'seleccion_k'` (K = 2 a 10), `'comparacion_algoritmos'` (4), `'final'` |
| Tildar varios runs → **Compare** | Por ejemplo, los 9 runs de `seleccion_k` para ver las métricas en función de K |
| Run **`modelo_final`** | Parámetros, métricas finales (incluye estabilidad, gap, Hopkins y silueta por segmento). En **Artifacts**: el pipeline entrenado (`modelo/`), `perfil_segmentos.csv`, `centroides.csv`, `asociacion_variables_descriptivas.csv`, `nombres_segmentos.txt` y las figuras |

**Asignar el segmento a un anuncio nuevo** (copiar el *Run ID* de `modelo_final`):

```python
import mlflow, numpy as np, pandas as pd
mlflow.set_tracking_uri("sqlite:///mlflow.db")      # ejecutar desde la raíz del repo
modelo = mlflow.sklearn.load_model("runs:/<run_id>/modelo")
nuevo = pd.DataFrame({"log_precio_rel": [np.log(1.3)],          # precio / mediana del mes = 1,3
                      "log1p_to_center_km": [np.log1p(9.0)],
                      "log1p_metro_distance_min": [np.log1p(15)]})
modelo.predict(nuevo) + 1                           # -> 2 (S2)
```

Las rutas de los artefactos se guardan **relativas** a la raíz del repo, así que funcionan en
cualquier computadora; por eso `mlflow ui` y el código de arriba se ejecutan desde la raíz.
