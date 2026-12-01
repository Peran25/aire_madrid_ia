"""Descarga de variables meteorológicas horarias desde Open-Meteo."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


def descargar_meteo_madrid(
    fecha_inicio: str,
    fecha_fin: str,
    latitud: float = 40.4168,
    longitud: float = -3.7038,
) -> pd.DataFrame:
    """
    Descarga el histórico horario de meteorología de Madrid desde Open-Meteo.
    Usa solo librería estándar (urllib) para evitar dependencias extra.
    """
    params = {
        "latitude": latitud,
        "longitude": longitud,
        "start_date": fecha_inicio,
        "end_date": fecha_fin,
        "hourly": ",".join(
            [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "surface_pressure",
                "wind_speed_10m",
                "wind_direction_10m",
                "shortwave_radiation",
            ]
        ),
    }

    url = (
        "https://archive-api.open-meteo.com/v1/archive?"
        + urllib.parse.urlencode(params)
    )

    with urllib.request.urlopen(url, timeout=30) as respuesta:
        datos = json.loads(respuesta.read().decode("utf-8"))

    df_meteo = pd.DataFrame(datos["hourly"])
    df_meteo["fecha_hora"] = pd.to_datetime(df_meteo["time"])
    df_meteo = df_meteo.drop(columns=["time"]).sort_values("fecha_hora")

    return df_meteo


def enriquecer_con_meteo(
    ruta_no2: str = "data/processed/no2_madrid_horario.parquet",
    ruta_salida: str = "data/processed/dataset_madrid_completo.parquet",
) -> pd.DataFrame:
    """Cruza la serie horaria de NO2 con la meteorología de Madrid."""
    df_no2 = pd.read_parquet(ruta_no2)

    fecha_inicio = df_no2["fecha_hora"].min().strftime("%Y-%m-%d")
    fecha_fin = df_no2["fecha_hora"].max().strftime("%Y-%m-%d")

    df_meteo = descargar_meteo_madrid(fecha_inicio, fecha_fin)

    df_completo = pd.merge(
        df_no2,
        df_meteo,
        on="fecha_hora",
        how="left",
    )

    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    df_completo.to_parquet(ruta_salida, index=False)
    return df_completo