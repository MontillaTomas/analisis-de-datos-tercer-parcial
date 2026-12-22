"""Pruebas de registro sin conexión ni credenciales."""
from contextlib import nullcontext
from types import SimpleNamespace as Obj
from unittest.mock import Mock
from zipfile import ZipFile
from io import BytesIO

import pytest
import requests

from VentasUsadas import registro_mlflow as reg


def test_metricas_y_paquete(tmp_path):
    run = reg.ficha("prueba", "global", "DBSCAN",
                    {"Validation": {"Sil. original": 0.4, "Dunn": float("nan"),
                                    "Cobertura (%)": 92.5}},
                    {"mapa.png": b"png"}, min_samples=20)
    assert run["metrics"] == {
        "validation.silhouette": 0.4, "validation.cobertura_pct": 92.5}
    reg.paquete(run, tmp_path / "a.zip")
    reg.paquete(run, tmp_path / "b.zip")
    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()
    with ZipFile(tmp_path / "a.zip") as z:
        assert set(z.namelist()) == {"configuracion_run.json", "metricas_run.csv", "mapa.png"}


def test_reanudar_sin_duplicar(monkeypatch):
    # El mismo cliente simulado representa dos ejecuciones consecutivas.
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "test")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "test")
    data = Obj(tags={}, params={}, metrics={})
    run = Obj(info=Obj(run_id="r1", status="RUNNING", artifact_uri="mlflow-artifacts:/r1"),
              data=data)
    cliente = Mock(tracking_uri="https://dagshub.com/test/test.mlflow")
    cliente.get_experiment_by_name.return_value = Obj(experiment_id="1")
    cliente.get_run.return_value = run

    class Pagina(list):
        token = None

    cliente.search_runs.side_effect = [Pagina(), Pagina([run]), Pagina([run])]

    def crear(eid, tags):
        data.tags.update(tags)
        return run

    def agregar(rid, metrics, params, tags):
        for destino, entradas in [(data.metrics, metrics), (data.params, params), (data.tags, tags)]:
            destino.update({x.key: x.value for x in entradas})

    cliente.create_run.side_effect = crear
    cliente.log_batch.side_effect = agregar
    monkeypatch.setattr(reg, "cliente", lambda: cliente)
    session = Mock()

    def subir(url, data, **kwargs):
        session.get.return_value.content = data
        return Mock()

    def terminar(*args, **kwargs):
        run.info.status = "FINISHED"
        return Mock()

    session.put.side_effect = subir
    session.post.side_effect = terminar
    monkeypatch.setattr(requests, "Session", lambda: nullcontext(session))
    ficha = reg.ficha("ejemplo", "global", "DBSCAN", {"Train": {"clusters": 4}}, {})
    a = reg.publicar(reg.ESP, [ficha])
    b = reg.publicar(reg.ESP, [ficha])
    assert a.equals(b)
    assert cliente.create_run.call_count == cliente.log_batch.call_count == session.put.call_count == 1
    assert ZipFile(BytesIO(session.get.return_value.content)).testzip() is None
    ficha["metrics"]["train.clusters"] = 5
    with pytest.raises(ValueError, match="incompatible"):
        reg.publicar(reg.ESP, [ficha])
