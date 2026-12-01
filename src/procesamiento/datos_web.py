"""Genera el JSON con datos reales de los ultimos dias que consume la web.

La web no inventa ninguna medicion: solo muestra periodos reales del conjunto
de test (el modelo no los vio al entrenar) y compara lo predicho con lo ocurrido.

Uso:
    python -m src.procesamiento.datos_web
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.procesamiento.estaciones import catalogo_estaciones

DIAS_WEB: int = 14
DECIMALES: int = 2
VARIABLES_METEO_WEB: list[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
]
FORMATO_HORA: str = "%Y-%m-%dT%H:%M"


def _lista(serie: pd.Series) -> list[float | None]:
    """Convierte una serie en lista JSON: los nulos pasan a ``None``."""
    return [None if pd.isna(v) else round(float(v), DECIMALES) for v in serie]


def leer_metricas(ruta: Path) -> dict[str, float]:
    """Lee el MAE de test del modelo y de la persistencia, si existe el informe.

    Args:
        ruta: Archivo ``metricas.json`` generado al entrenar.

    Returns:
        Diccionario con ``mae_modelo`` y ``mae_persistencia``, o vacio.
    """
    if not ruta.exists():
        return {}
    test = json.loads(ruta.read_text(encoding="utf-8"))["metricas"]["test"]
    return {
        "mae_modelo": round(test["modelo"]["mae"], DECIMALES),
        "mae_persistencia": round(test["persistencia"]["mae"], DECIMALES),
    }


def construir_datos_web(
    df: pd.DataFrame, dias: int = DIAS_WEB, metricas: dict[str, float] | None = None
) -> dict[str, Any]:
    """Prepara los ultimos ``dias`` dias reales en una rejilla horaria continua.

    La meteorologia es comun a todas las estaciones, asi que se guarda una sola vez.

    Args:
        df: Dataset con ``ESTACION``, ``fecha_hora``, ``no2`` y meteorologia.
        dias: Dias que se conservan, contados desde la ultima fecha.
        metricas: Metricas de test que se muestran en el pie de la web.

    Returns:
        Estructura serializable en JSON.

    Raises:
        ValueError: Si no hay datos en el periodo pedido.
    """
    if dias < 1:
        raise ValueError("Se necesita al menos un dia")
    desde = df["fecha_hora"].max() - pd.Timedelta(days=dias)
    reciente = df.loc[df["fecha_hora"] > desde]
    if reciente.empty:
        raise ValueError("No hay datos en el periodo pedido")

    rejilla = pd.date_range(reciente["fecha_hora"].min(), reciente["fecha_hora"].max(), freq="1h")
    meteo = (
        reciente.drop_duplicates("fecha_hora")
        .set_index("fecha_hora")
        .reindex(rejilla)
        .loc[:, VARIABLES_METEO_WEB]
    )
    no2 = reciente.pivot(index="fecha_hora", columns="ESTACION", values="no2").reindex(rejilla)

    nombres = catalogo_estaciones().set_index("ESTACION")["nombre"].astype(str)
    return {
        "meta": {
            "inicio": rejilla[0].strftime(FORMATO_HORA),
            "fin": rejilla[-1].strftime(FORMATO_HORA),
            "origen": "Ayuntamiento de Madrid (NO2) y Open-Meteo (meteorologia)",
            **(metricas or {}),
        },
        "horas": [momento.strftime(FORMATO_HORA) for momento in rejilla],
        "meteo": {variable: _lista(meteo[variable]) for variable in VARIABLES_METEO_WEB},
        "estaciones": {
            str(int(codigo)): {
                "nombre": nombres.get(int(codigo), f"Estacion {int(codigo)}"),
                "no2": _lista(no2[codigo]),
            }
            for codigo in no2.columns
        },
    }


def generar_datos_web(
    ruta_dataset: Path = config.RUTA_DATASET_COMPLETO,
    ruta_salida: Path = config.RUTA_DATOS_WEB,
    ruta_metricas: Path = config.DIR_INFORMES / "metricas.json",
    dias: int = DIAS_WEB,
) -> dict[str, Any]:
    """Lee el dataset y escribe el JSON de la web.

    Args:
        ruta_dataset: Parquet con NO2 y meteorologia.
        ruta_salida: JSON de salida.
        ruta_metricas: Informe de metricas del entrenamiento (opcional).
        dias: Dias que se conservan.

    Returns:
        El contenido escrito.
    """
    datos = construir_datos_web(pd.read_parquet(ruta_dataset), dias, leer_metricas(ruta_metricas))
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(json.dumps(datos, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return datos


if __name__ == "__main__":
    resultado = generar_datos_web()
    print(f"{config.RUTA_DATOS_WEB}: {len(resultado['horas'])} horas, "
          f"{len(resultado['estaciones'])} estaciones")
