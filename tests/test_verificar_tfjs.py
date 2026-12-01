"""Tests de la generacion de casos de paridad Keras / TensorFlow.js."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import config

CODIGOS = ["est_4", "est_8", "est_11"]
VENTANAS, VARIABLES_PASADO, VARIABLES_FUTURO, HORIZONTE = 8, 4 + 3, 5, 6


class ModeloFalso:
    """Sustituye al modelo de Keras: predice siempre 10 microgramos."""

    def predict(self, entradas: list[np.ndarray], verbose: int = 0) -> np.ndarray:
        return np.full((len(entradas[0]), HORIZONTE), 10.0)


@pytest.fixture
def tensores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Crea un ``.npz`` y un escalador falsos; las ventanas 0, 1 y 5 son de la estacion 4."""
    pytest.importorskip("keras")
    estacion_por_ventana = [0, 0, 1, 2, 1, 0, 2, 1]
    pasado = np.zeros((VENTANAS, 24, VARIABLES_PASADO), dtype=np.float32)
    for ventana, estacion in enumerate(estacion_por_ventana):
        pasado[ventana, :, 4 + estacion] = 1.0  # las 3 ultimas columnas son el one-hot
    ruta = tmp_path / "tensores.npz"
    np.savez(
        ruta,
        Xp_test=pasado,
        Xf_test=np.zeros((VENTANAS, HORIZONTE, VARIABLES_FUTURO), dtype=np.float32),
        y_test=np.arange(VENTANAS * HORIZONTE, dtype=np.float32).reshape(VENTANAS, HORIZONTE),
    )
    escalador = tmp_path / "escalador.json"
    escalador.write_text(json.dumps({"cols_estacion": CODIGOS}), encoding="utf-8")
    monkeypatch.setattr(config, "RUTA_TENSORES", ruta)
    monkeypatch.setattr(config, "RUTA_ESCALADOR", escalador)
    monkeypatch.setattr(config, "RUTA_MODELO", tmp_path / "modelo.keras")
    return ruta


@pytest.mark.parametrize(("codigo", "esperada"), [("4", 5), ("8", 7), ("11", 6)])
def test_ultima_ventana_estacion(tensores: Path, codigo: str, esperada: int) -> None:
    from src.modelos.verificar_tfjs import ultima_ventana_estacion

    datos = np.load(tensores)

    assert ultima_ventana_estacion(datos, codigo, CODIGOS) == esperada


def test_ultima_ventana_estacion_desconocida(tensores: Path) -> None:
    from src.modelos.verificar_tfjs import ultima_ventana_estacion

    datos = {"Xp_test": np.zeros((3, 24, VARIABLES_PASADO), dtype=np.float32)}

    with pytest.raises(ValueError, match="no tiene ventanas"):
        ultima_ventana_estacion(datos, "4", CODIGOS)


def test_generar_casos(tensores: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import keras

    from src.modelos import verificar_tfjs

    monkeypatch.setattr(keras.models, "load_model", lambda *args, **kwargs: ModeloFalso())

    resultado = verificar_tfjs.generar_casos(num_casos=3, estacion_web="8")

    assert resultado["ultima_ventana"]["estacion"] == "8"
    assert resultado["ultima_ventana"]["indice_test"] == 7
    assert resultado["ultima_ventana"]["keras"] == [10.0] * HORIZONTE
    assert len(resultado["casos"]) == 3
    assert len(resultado["casos"][0]["pasado"]) == 24
    json.dumps(resultado, allow_nan=False)  # debe poder escribirse como JSON
