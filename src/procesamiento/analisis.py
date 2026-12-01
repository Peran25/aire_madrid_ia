"""Analisis exploratorio: agregaciones, PCA de la meteorologia y muestra de datos.

Uso:
    python -m src.procesamiento.analisis
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src import config
from src.procesamiento.estaciones import catalogo_estaciones

VARIABLES_PCA: list[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "shortwave_radiation",
]
HORAS_MEDIA_MOVIL: int = 24
DIAS_MUESTRA: int = 7
ESTACIONES_MUESTRA: tuple[int, ...] = (8, 56)
RUTA_ANALISIS: Path = config.DIR_INFORMES / "analisis.json"


def resumen_por_estacion_y_hora(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula el NO2 medio y maximo por estacion y hora del dia.

    Args:
        df: Tabla con ``ESTACION``, ``fecha_hora`` y ``no2``.

    Returns:
        Una fila por estacion y hora, con el nombre de la estacion.
    """
    datos = df.assign(hora=df["fecha_hora"].dt.hour)
    agregado = (
        datos.groupby(["ESTACION", "hora"], as_index=False)
        .agg(no2_medio=("no2", "mean"), no2_maximo=("no2", "max"), mediciones=("no2", "count"))
    )
    return agregado.merge(catalogo_estaciones(), on="ESTACION", how="left")


def pca(matriz: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Analisis de componentes principales mediante SVD.

    Cada columna se estandariza para que las unidades no dominen el resultado.

    Args:
        matriz: Observaciones con forma ``(N, variables)``, sin nulos.

    Returns:
        Proporcion de varianza explicada, forma ``(K,)``, y componentes, forma
        ``(K, variables)``, con ``K = min(N, variables)``.

    Raises:
        ValueError: Si hay menos de dos filas, valores no finitos o todas las
            columnas son constantes.
    """
    if matriz.ndim != 2 or matriz.shape[0] < 2 or not np.isfinite(matriz).all():
        raise ValueError("Se necesita una matriz 2D finita con al menos dos filas")
    desviacion = matriz.std(axis=0)
    normalizada = (matriz - matriz.mean(axis=0)) / np.where(desviacion == 0, 1, desviacion)
    _, singulares, componentes = np.linalg.svd(normalizada, full_matrices=False)
    varianza = singulares**2
    if varianza.sum() == 0:
        raise ValueError("Todas las columnas son constantes")
    return varianza / varianza.sum(), componentes


def media_movil(valores: Iterable[float], ventana: int) -> Iterator[float]:
    """Calcula en flujo la media de los ultimos ``ventana`` valores.

    Args:
        valores: Secuencia de entrada.
        ventana: Numero de valores que se promedian.

    Yields:
        Una media por cada posicion con la ventana completa.

    Raises:
        ValueError: Si ``ventana`` no es positiva.
    """
    if ventana < 1:
        raise ValueError("La ventana debe ser positiva")
    cola: deque[float] = deque(maxlen=ventana)
    for valor in valores:
        cola.append(valor)
        if len(cola) == ventana:
            yield sum(cola) / ventana


def crear_muestra(
    df: pd.DataFrame,
    estaciones: tuple[int, ...] = ESTACIONES_MUESTRA,
    dias: int = DIAS_MUESTRA,
) -> pd.DataFrame:
    """Extrae los ultimos dias reales de algunas estaciones para el repositorio.

    Args:
        df: Dataset completo.
        estaciones: Estaciones incluidas.
        dias: Dias que se conservan, contados desde la ultima fecha.

    Returns:
        Copia reducida.
    """
    desde = df["fecha_hora"].max() - pd.Timedelta(days=dias)
    seleccion = df["ESTACION"].isin(estaciones) & (df["fecha_hora"] > desde)
    return df.loc[seleccion].reset_index(drop=True)


def ejecutar_analisis(
    ruta_dataset: Path = config.RUTA_DATASET_COMPLETO,
    ruta_informe: Path = RUTA_ANALISIS,
    ruta_muestra: Path = config.RUTA_MUESTRA,
) -> None:
    """Genera el informe de analisis y la muestra de datos.

    Args:
        ruta_dataset: Dataset de NO2 con meteorologia.
        ruta_informe: JSON de salida.
        ruta_muestra: Parquet pequeno de salida.
    """
    df = pd.read_parquet(ruta_dataset)
    meteo = df.loc[:, ["fecha_hora", *VARIABLES_PCA]].drop_duplicates("fecha_hora").dropna()
    varianza, componentes = pca(meteo.loc[:, VARIABLES_PCA].to_numpy(dtype=np.float64))

    # Media de NO2 de toda la red en cada hora, suavizada a 24 horas
    por_hora = df.groupby("fecha_hora")["no2"].mean().dropna()
    maxima_24h = max(media_movil(por_hora.tolist(), HORAS_MEDIA_MOVIL), default=None)

    informe = {
        "pca_meteorologia": {
            "variables": VARIABLES_PCA,
            "varianza_explicada": varianza.round(4).tolist(),
            "primeras_componentes": componentes[:2].round(4).tolist(),
        },
        "maxima_media_24h_red": maxima_24h,
        "por_estacion_y_hora": resumen_por_estacion_y_hora(df)
        .astype({"nombre": "object"})
        .round(2)
        .to_dict(orient="records"),
    }
    ruta_informe.parent.mkdir(parents=True, exist_ok=True)
    ruta_informe.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    ruta_muestra.parent.mkdir(parents=True, exist_ok=True)
    crear_muestra(df).to_parquet(ruta_muestra, index=False)


if __name__ == "__main__":
    ejecutar_analisis()
    print(f"Informe en {RUTA_ANALISIS} y muestra en {config.RUTA_MUESTRA}")
