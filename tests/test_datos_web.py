"""Tests del generador de datos de la web y de la paridad de features con JavaScript."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.procesamiento import datos_web
from src.procesamiento import features_ventanas as fv

RAIZ_WEB = Path(__file__).resolve().parent.parent / "web"


def _dataset(horas: int = 100, estaciones: tuple[int, ...] = (4, 8), inicio: str = "2024-12-27 01:00") -> pd.DataFrame:
    """Dataset artificial con meteorologia que varia hora a hora."""
    partes = []
    azar = np.random.default_rng(7)
    fechas = pd.date_range(inicio, periods=horas, freq="1h")
    meteo = {
        "temperature_2m": azar.uniform(-2, 15, horas),
        "relative_humidity_2m": azar.uniform(30, 95, horas),
        "precipitation": azar.uniform(0, 2, horas),
        "surface_pressure": azar.uniform(930, 950, horas),
        "wind_speed_10m": azar.uniform(0, 20, horas),
        "wind_direction_10m": azar.uniform(0, 360, horas),
        "shortwave_radiation": azar.uniform(0, 400, horas),
    }
    for codigo in estaciones:
        parte = pd.DataFrame({"ESTACION": codigo, "fecha_hora": fechas, **meteo})
        parte["no2"] = azar.uniform(5, 90, horas)
        partes.append(parte)
    return pd.concat(partes, ignore_index=True)


def test_construir_datos_web_forma_y_huecos() -> None:
    df = _dataset(60)
    df.loc[(df["ESTACION"] == 8) & (df["fecha_hora"] == df["fecha_hora"].max()), "no2"] = np.nan

    datos = datos_web.construir_datos_web(df, dias=1, metricas={"mae_modelo": 9.0})

    assert len(datos["horas"]) == 24
    assert set(datos["estaciones"]) == {"4", "8"}
    assert datos["estaciones"]["4"]["nombre"] == "Plaza de España"
    assert datos["estaciones"]["8"]["no2"][-1] is None
    assert len(datos["meteo"]["wind_direction_10m"]) == 24
    assert datos["meta"]["mae_modelo"] == 9.0


@pytest.mark.parametrize("dias", [0, -3])
def test_construir_datos_web_rechaza_dias_invalidos(dias: int) -> None:
    with pytest.raises(ValueError):
        datos_web.construir_datos_web(_dataset(10), dias=dias)


def test_leer_metricas(tmp_path: Path) -> None:
    ruta = tmp_path / "m.json"
    assert datos_web.leer_metricas(ruta) == {}
    bloque = {"modelo": {"mae": 8.987}, "persistencia": {"mae": 11.186}}
    ruta.write_text(json.dumps({"metricas": {"test": bloque}}), encoding="utf-8")

    assert datos_web.leer_metricas(ruta) == {"mae_modelo": 8.99, "mae_persistencia": 11.19}


def test_generar_datos_web_escribe_json_valido(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pd, "read_parquet", MagicMock(return_value=_dataset(60)))
    salida = tmp_path / "web" / "datos.json"

    datos = datos_web.generar_datos_web(tmp_path / "x.parquet", salida, tmp_path / "no.json", dias=1)

    assert json.loads(salida.read_text(encoding="utf-8")) == datos


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js no esta instalado")
@pytest.mark.parametrize("indice", [23, 50, 93])
def test_features_js_coinciden_con_python(indice: int, tmp_path: Path) -> None:
    """Las entradas que construye la web deben ser identicas a las del entrenamiento."""
    # La web recibe los datos redondeados del JSON: Python debe partir de los mismos valores
    df = _dataset(100, estaciones=(8,))
    columnas = ["no2", *datos_web.VARIABLES_METEO_WEB]
    df[columnas] = df[columnas].round(datos_web.DECIMALES)
    features = fv.crear_features(df)
    features[fv.OBJETIVO] = features["no2"]
    (escalada,), escalador = fv.escalar((features,))
    cols_estacion = ["est_8"]
    cols_pasado = [*fv.COLUMNAS_CONTINUAS, *fv.COLUMNAS_CICLICAS, *cols_estacion]
    cols_futuro = [*fv.COLUMNAS_METEO, *fv.COLUMNAS_CICLICAS]
    ventanas = fv.generar_ventanas(escalada, cols_pasado, cols_futuro, cols_estacion)
    parametros = fv.parametros_escalador(escalador, cols_estacion, 24, 6)

    datos = datos_web.construir_datos_web(df, dias=10)
    inicio = pd.Timestamp(datos["horas"][0])
    desfase = int((df["fecha_hora"].min() - inicio) / pd.Timedelta(hours=1))
    (tmp_path / "d.json").write_text(json.dumps(datos), encoding="utf-8")
    (tmp_path / "p.json").write_text(json.dumps(parametros), encoding="utf-8")
    guion = (
        "const f=require(process.argv[1]),fs=require('fs');"
        "const d=JSON.parse(fs.readFileSync(process.argv[2])),p=JSON.parse(fs.readFileSync(process.argv[3]));"
        "console.log(JSON.stringify(f.construirEntradas(d,'8',+process.argv[4],p)));"
    )

    salida = subprocess.run(
        ["node", "-e", guion, str(RAIZ_WEB / "features.js"), str(tmp_path / "d.json"),
         str(tmp_path / "p.json"), str(indice - desfase)],
        capture_output=True, text=True, check=True,
    ).stdout
    resultado = json.loads(salida)

    posicion = indice - 23
    np.testing.assert_allclose(resultado["pasado"], ventanas.pasado[posicion], atol=1e-4)
    np.testing.assert_allclose(resultado["futuro"], ventanas.futuro[posicion], atol=1e-4)
    # Las variables de calendario no dependen del redondeo: deben coincidir casi exactamente
    columnas_calendario = slice(9, 16)
    np.testing.assert_allclose(
        np.array(resultado["pasado"])[:, columnas_calendario],
        ventanas.pasado[posicion][:, columnas_calendario],
        atol=1e-6,
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js no esta instalado")
def test_resumen_de_errores_js() -> None:
    """MAE de modelo y persistencia calculado en JavaScript con un caso hecho a mano."""
    guion = (
        "const f=require(process.argv[1]);"
        "const a=f.crearAcumulador(2);"
        "const no2=[10,20,30,null,50];"
        # t0=0: reales [20,30]; predicciones [22,27]; persistencia 10 -> errores 2,3 y 10,20
        # t0=1: reales [30,null]; predicciones [25,99]; persistencia 20 -> error 5 y 10
        "f.acumularErrores(a,[0,1],[[22,27],[25,99]],no2);"
        "console.log(JSON.stringify(f.resumirErrores(a)));"
    )
    salida = subprocess.run(
        ["node", "-e", guion, str(RAIZ_WEB / "features.js")], capture_output=True, text=True, check=True
    ).stdout
    resumen = json.loads(salida)

    assert resumen["ventanas"] == 2
    assert resumen["maeModelo"] == pytest.approx((2 + 3 + 5) / 3)
    assert resumen["maePersistencia"] == pytest.approx((10 + 20 + 10) / 3)
    assert resumen["porHorizonte"][1] == {"modelo": 3.0, "persistencia": 20.0}
