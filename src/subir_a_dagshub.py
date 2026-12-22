"""Copia las corridas de MLflow del repo (mlflow.db + mlartifacts/) a un servidor MLflow remoto,
por ejemplo DagsHub, sin volver a entrenar nada.

Copia de cada corrida: nombre, etiquetas, parámetros, todas las métricas (con su historia),
artefactos y, en el modelo final, el pipeline entrenado (en la carpeta de artefactos `modelo`,
así que se carga con mlflow.sklearn.load_model("runs:/<run_id>/modelo")).

Uso, desde la raíz del repo y con las variables de entorno del servidor de destino:

    MLFLOW_TRACKING_URI=https://dagshub.com/<usuario>/moscow-clustering.mlflow
    MLFLOW_TRACKING_USERNAME=<usuario>
    MLFLOW_TRACKING_PASSWORD=<token de DagsHub>
    python src/subir_a_dagshub.py

Si se vuelve a ejecutar, primero borra las corridas que haya subido antes (etiqueta
`origen = notebook_01`), así el experimento remoto queda siempre con una sola copia.
"""
import os
import sys
import tempfile
from pathlib import Path

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402

# Etiquetas internas de MLflow que no tiene sentido copiar (el servidor de destino pone las suyas).
ETIQUETAS_OMITIDAS = ("mlflow.log-model.history", "mlflow.loggedArtifacts")
LOTE = 900  # MLflow acepta hasta 1000 elementos por log_batch


def main():
    destino = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not destino or destino.startswith("sqlite:"):
        sys.exit("Definí MLFLOW_TRACKING_URI con la dirección del servidor de destino (por ejemplo DagsHub).")

    os.chdir(ROOT)  # las rutas de artefactos de mlflow.db son relativas a la raíz del repo
    origen = MlflowClient(tracking_uri=f"sqlite:///{ROOT / 'mlflow.db'}")
    remoto = MlflowClient(tracking_uri=destino)

    exp_origen = origen.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    corridas = origen.search_runs([exp_origen.experiment_id], "tags.origen = 'notebook_01'",
                                  max_results=1000, order_by=["attributes.start_time ASC"])
    print(f"Corridas para copiar: {len(corridas)}")

    exp = remoto.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    exp_id = exp.experiment_id if exp else remoto.create_experiment(config.MLFLOW_EXPERIMENT)
    if exp and exp.lifecycle_stage == "deleted":
        remoto.restore_experiment(exp_id)
    anteriores = remoto.search_runs([exp_id], "tags.origen = 'notebook_01'", max_results=1000)
    for r in anteriores:
        remoto.delete_run(r.info.run_id)
    if anteriores:
        print(f"Borradas {len(anteriores)} corridas de una carga anterior")

    modelos = {m.source_run_id: m for m in origen.search_logged_models([exp_origen.experiment_id])}

    for r in corridas:
        nombre = r.info.run_name
        tags = {k: v for k, v in r.data.tags.items() if k not in ETIQUETAS_OMITIDAS}
        nueva = remoto.create_run(exp_id, start_time=r.info.start_time, tags=tags, run_name=nombre)
        rid = nueva.info.run_id

        params = [Param(k, v) for k, v in r.data.params.items()]
        metricas = [Metric(m.key, m.value, m.timestamp, m.step)
                    for clave in r.data.metrics for m in origen.get_metric_history(r.info.run_id, clave)]
        for i in range(0, max(len(params), 1), 100):  # hasta 100 parámetros por lote
            remoto.log_batch(rid, params=params[i:i + 100])
        for i in range(0, len(metricas), LOTE):
            remoto.log_batch(rid, metrics=metricas[i:i + LOTE])

        with tempfile.TemporaryDirectory() as tmp:
            if origen.list_artifacts(r.info.run_id):
                carpeta = origen.download_artifacts(r.info.run_id, "", tmp)
                remoto.log_artifacts(rid, carpeta)
            modelo = modelos.get(r.info.run_id)
            if modelo is not None:
                carpeta_modelo = Path(modelo.artifact_location)
                if not carpeta_modelo.is_absolute():
                    carpeta_modelo = ROOT / carpeta_modelo
                remoto.log_artifacts(rid, str(carpeta_modelo), modelo.name)
                remoto.set_tag(rid, "modelo", f"runs:/{rid}/{modelo.name}")

        remoto.set_terminated(rid, status=r.info.status, end_time=r.info.end_time)
        print(f"  {nombre:28s} {len(params):3d} parámetros · {len(metricas):3d} métricas"
              + (" · modelo" if r.info.run_id in modelos else ""))

    print(f"Listo: {len(corridas)} corridas en {destino}")


if __name__ == "__main__":
    main()
