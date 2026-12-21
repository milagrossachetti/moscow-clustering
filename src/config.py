"""Configuración central del proyecto.

Todo lo que se repite entre notebooks (rutas, semilla, nombres de MLflow)
vive acá. Si algo cambia, se cambia en un solo lugar.
"""
from pathlib import Path

# --- Rutas -------------------------------------------------------------
# ROOT es la raíz del repo, sin importar desde qué carpeta se ejecute.
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

SECONDARY_CSV = DATA_RAW / "secondary_market.csv"
DISTRICT_MONTHLY_CSV = DATA_RAW / "district_prices_monthly.csv"
METRO_CSV = DATA_RAW / "metro_stations.csv"

# Generados por el notebook 01
CLEAN_CSV = DATA_PROCESSED / "secondary_clean.csv"
SEGMENTS_CSV = DATA_PROCESSED / "secondary_segmentos.csv"

# --- Problema ----------------------------------------------------------
# Variables con las que se agrupa (ver notebook 01, §4).
CLUSTER_FEATURES = ["log_precio_rel", "log1p_to_center_km", "log1p_metro_distance_min"]
# Columnas que no se usan: identificador y precio total (= price_per_sqm * total_area).
EXCLUDED_COLS = ["id", "price_rub"]

# --- Reproducibilidad --------------------------------------------------
RANDOM_STATE = 42
# La silueta cuesta O(n²): se estima sobre una muestra fija de este tamaño.
SILHOUETTE_SAMPLE = 10_000

# --- MLflow ------------------------------------------------------------
# Backend SQLite: un único archivo (mlflow.db) que se sube a GitHub,
# así el profesor puede abrir `mlflow ui` y ver todas las ejecuciones.
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "moscow-secondary-clustering"
MLFLOW_ARTIFACTS = ROOT / "mlartifacts"


def _rutas_mlflow_relativas():
    """Reescribe en mlflow.db las rutas de artefactos como relativas a la raíz del repo.

    MLflow guarda rutas absolutas (file:///Users/.../mlartifacts/...), que no existen
    en otra computadora. Con rutas relativas ("mlartifacts/..."), MLflow las resuelve
    desde la carpeta en la que se ejecuta, así que `mlflow ui` lanzado desde la raíz
    del repo encuentra los artefactos en cualquier máquina. Es idempotente.
    """
    import re
    import sqlite3

    db = ROOT / "mlflow.db"
    if not db.exists():
        return 0
    absoluta = re.compile(r"^(?:file://)?/.*?/(mlartifacts(?:/.*)?)$")
    columnas = [("experiments", "artifact_location", "experiment_id"),
                ("runs", "artifact_uri", "run_uuid"),
                ("logged_models", "artifact_location", "model_id")]
    cambios = 0
    with sqlite3.connect(db) as con:
        tablas = {t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for tabla, col, clave in columnas:
            if tabla not in tablas:
                continue
            for id_, ruta in con.execute(f"SELECT {clave}, {col} FROM {tabla}").fetchall():
                m = absoluta.match(ruta or "")
                if m:
                    con.execute(f"UPDATE {tabla} SET {col} = ? WHERE {clave} = ?", (m.group(1), id_))
                    cambios += 1
    return cambios


def setup_mlflow():
    """Conecta MLflow al backend del proyecto y activa el experimento.

    Trabaja desde la raíz del repo (os.chdir) y deja las rutas de artefactos
    relativas, para que mlflow.db y mlartifacts/ funcionen en cualquier computadora.
    """
    import os
    import mlflow

    os.chdir(ROOT)  # las rutas relativas de los artefactos se resuelven desde acá
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    _rutas_mlflow_relativas()
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    return mlflow
