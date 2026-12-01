"""Tests de datos, metricas, graficas y modelo.

Los tests que necesitan Keras se omiten si no esta instalado. Los valores son
aleatorios o artificiales y solo sirven para probar el codigo.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src import config
from src.evaluacion import graficas, metricas
from src.modelos.datos import Subconjunto, cargar_tensores, reducir

VENTANA, HORIZONTE, VARS_PASADO, VARS_FUTURO = 24, 6, 5, 3


def _subconjunto(muestras: int = 32, semilla: int = config.SEMILLA) -> Subconjunto:
    """Tensores aleatorios deterministas."""
    azar = np.random.default_rng(semilla)
    return Subconjunto(
        azar.standard_normal((muestras, VENTANA, VARS_PASADO)).astype(np.float32),
        azar.standard_normal((muestras, HORIZONTE, VARS_FUTURO)).astype(np.float32),
        azar.uniform(5, 80, (muestras, HORIZONTE)).astype(np.float32),
    )


@pytest.fixture(scope="session")
def carpeta_tensores(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Archivo de tensores y escalador compartidos por la sesion."""
    carpeta = tmp_path_factory.mktemp("tensores")
    tensores = {}
    for semilla, nombre in enumerate(("train", "val", "test")):
        datos = _subconjunto(semilla=semilla)
        tensores[f"Xp_{nombre}"] = datos.pasado
        tensores[f"Xf_{nombre}"] = datos.futuro
        tensores[f"y_{nombre}"] = datos.objetivo
    np.savez(carpeta / "t.npz", **tensores)  # type: ignore[arg-type]
    (carpeta / "escalador.json").write_text(
        json.dumps({"cols_continuas": ["no2"], "mean": [20.0], "scale": [10.0]}),
        encoding="utf-8",
    )
    return carpeta


# ----------------------------------------------------------------------- Datos


def test_cargar_tensores_formas(carpeta_tensores: Path) -> None:
    datos = cargar_tensores(carpeta_tensores / "t.npz")

    assert datos["train"].pasado.shape == (32, VENTANA, VARS_PASADO)
    assert datos["val"].futuro.shape == (32, HORIZONTE, VARS_FUTURO)
    assert datos["test"].objetivo.shape == (32, HORIZONTE)


@pytest.mark.parametrize(("limite", "esperado"), [(None, 32), (1, 1), (10, 10), (500, 32)])
def test_reducir(limite: int | None, esperado: int) -> None:
    assert len(reducir(_subconjunto(), limite)) == esperado


def test_reducir_rechaza_cero() -> None:
    with pytest.raises(ValueError):
        reducir(_subconjunto(), 0)


@pytest.mark.parametrize("defecto", ["nan", "inf", "muestras", "dimensiones", "horizonte", "vacio"])
def test_subconjunto_rechaza_datos_invalidos(defecto: str) -> None:
    base = _subconjunto(4)
    pasado, futuro, objetivo = base.pasado.copy(), base.futuro, base.objetivo
    if defecto in ("nan", "inf"):
        pasado[0, 0, 0] = float(defecto)
    elif defecto == "muestras":
        pasado = pasado[:3]
    elif defecto == "dimensiones":
        objetivo = objetivo[:, 0]
    elif defecto == "horizonte":
        futuro = futuro[:, :2]
    else:
        pasado, futuro, objetivo = pasado[:0], futuro[:0], objetivo[:0]

    with pytest.raises(ValueError):
        Subconjunto(pasado, futuro, objetivo)


# -------------------------------------------------------------------- Metricas


def test_errores_calcula_mae_y_rmse() -> None:
    real = np.array([[1.0, 2.0], [3.0, 4.0]])
    prediccion = np.array([[2.0, 2.0], [0.0, 4.0]])

    resultado = metricas.errores(real, prediccion)

    assert resultado["mae"] == pytest.approx(1.0)
    assert resultado["rmse"] == pytest.approx(np.sqrt(2.5))
    assert resultado["mae_por_horizonte"] == [2.0, 0.0]


@pytest.mark.parametrize(
    ("real", "prediccion"),
    [
        (np.empty((0, 2)), np.empty((0, 2))),
        (np.ones((2, 2)), np.ones((2, 3))),
        (np.ones(3), np.ones(3)),
        (np.ones((1, 1)), np.array([[np.nan]])),
    ],
)
def test_errores_rechaza_entradas(real: np.ndarray, prediccion: np.ndarray) -> None:
    with pytest.raises(ValueError):
        metricas.errores(real, prediccion)


def test_persistencia_desescala_el_ultimo_valor() -> None:
    pasado = np.zeros((2, 3, 2), dtype=np.float32)
    pasado[:, -1, 0] = [1.0, -1.0]

    resultado = metricas.persistencia(pasado, media=20, escala=10, horizonte=3)

    assert resultado.tolist() == [[30, 30, 30], [10, 10, 10]]


def test_leer_escala_exige_no2_primero(tmp_path: Path) -> None:
    ruta = tmp_path / "e.json"
    ruta.write_text('{"cols_continuas": ["otra"], "mean": [0], "scale": [1]}', encoding="utf-8")

    with pytest.raises(ValueError):
        metricas.leer_escala_no2(ruta)


@pytest.mark.parametrize(("val_loss", "aviso"), [(1.0, False), (2.0, True)])
def test_diagnostico_de_sobreajuste(val_loss: float, aviso: bool) -> None:
    historial = {"loss": [3.0, 1.0], "val_loss": [3.0, val_loss], "val_mae": [9.0, 5.0]}

    resultado = metricas.diagnosticar_sobreajuste(historial)

    assert resultado["mejor_epoca"] == 2
    assert resultado["posible_sobreajuste"] is aviso


def test_diagnostico_rechaza_historial_vacio() -> None:
    with pytest.raises(ValueError):
        metricas.diagnosticar_sobreajuste({})


def test_graficas_crean_imagenes(tmp_path: Path) -> None:
    datos = _subconjunto()
    historial = {k: [2.0, 1.0] for k in ("loss", "val_loss", "mae", "val_mae")}
    errores = metricas.errores(datos.objetivo, datos.objetivo)

    graficas.guardar_curvas(historial, tmp_path / "a.png")
    graficas.guardar_mae_por_horizonte(
        {"modelo": errores, "persistencia": errores}, tmp_path / "b.png"
    )
    graficas.guardar_serie(datos.objetivo, datos.objetivo, tmp_path / "c.png")

    assert all((tmp_path / f"{n}.png").stat().st_size > 0 for n in "abc")


# ---------------------------------------------------------------------- Modelo


@pytest.fixture
def keras_instalado() -> Any:
    """Omite el test si Keras no esta disponible."""
    return pytest.importorskip("keras")


def _modelo_pequeno() -> Any:
    from src.modelos.arquitectura import Hiperparametros, construir_modelo

    return construir_modelo(
        (VENTANA, VARS_PASADO), (HORIZONTE, VARS_FUTURO), Hiperparametros(4, 4, 0.2)
    )


@pytest.mark.parametrize("lote", [1, 7])
def test_salida_tiene_forma_correcta_y_finita(keras_instalado: Any, lote: int) -> None:
    datos = _subconjunto(lote)

    salida = _modelo_pequeno().predict(datos.entradas, verbose=0)

    assert salida.shape == (lote, HORIZONTE)
    assert np.isfinite(salida).all()


def test_modelo_incluye_regularizacion(keras_instalado: Any) -> None:
    capas = {type(capa).__name__ for capa in _modelo_pequeno().layers}

    assert {"GRU", "Dropout", "BatchNormalization", "LayerNormalization"} <= capas


def test_misma_semilla_mismas_predicciones(keras_instalado: Any) -> None:
    datos = _subconjunto(4)
    salidas = []
    for _ in range(2):
        keras_instalado.utils.set_random_seed(config.SEMILLA)
        salidas.append(_modelo_pequeno().predict(datos.entradas, verbose=0))

    np.testing.assert_allclose(salidas[0], salidas[1], atol=1e-6)


def test_callbacks_exigidos(keras_instalado: Any, tmp_path: Path) -> None:
    from src.modelos.entrenamiento import crear_callbacks

    nombres = {type(c).__name__ for c in crear_callbacks(tmp_path / "m.keras")}

    assert nombres == {"ModelCheckpoint", "ReduceLROnPlateau", "EarlyStopping"}


def test_entrenamiento_completo_y_modelo_recargable(
    keras_instalado: Any, carpeta_tensores: Path, tmp_path: Path
) -> None:
    from src.modelos.arquitectura import Hiperparametros
    from src.modelos.entrenamiento import Rutas, ejecutar_entrenamiento

    rutas = Rutas(
        carpeta_tensores / "t.npz",
        carpeta_tensores / "escalador.json",
        tmp_path / "m.keras",
        tmp_path / "informes",
    )

    informe = ejecutar_entrenamiento(rutas, epocas=1, lote=8, hiper=Hiperparametros(4, 4, 0.2))

    assert informe["muestras"] == {"train": 32, "val": 32, "test": 32}
    assert np.isfinite(informe["metricas"]["test"]["modelo"]["mae"])
    assert (rutas.informes / "historial.json").exists()
    assert (rutas.informes / "figuras" / "01_curvas.png").exists()
    recargado = keras_instalado.models.load_model(rutas.modelo)
    assert recargado.output_shape == (None, HORIZONTE)


@pytest.mark.parametrize(("argumentos", "limite"), [([], None), (["--limite", "50"], 50)])
def test_main_separa_las_pruebas(
    keras_instalado: Any,
    monkeypatch: pytest.MonkeyPatch,
    argumentos: list[str],
    limite: int | None,
) -> None:
    from src.modelos import entrenamiento

    falso = MagicMock(return_value={})
    monkeypatch.setattr(entrenamiento, "ejecutar_entrenamiento", falso)

    entrenamiento.main(argumentos)

    rutas, _, _, limite_usado = falso.call_args.args
    assert limite_usado == limite
    assert (rutas.modelo == config.RUTA_MODELO) is (limite is None)
