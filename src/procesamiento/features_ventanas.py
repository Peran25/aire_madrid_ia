"""Caracteristicas, escalado y ventanas (pasado y futuro conocido) para el modelo.

Uso:
    python -m src.procesamiento.features_ventanas
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from src import config
from src.procesamiento.estaciones import catalogo_estaciones

HORAS_DIA: float = 24.0
DIAS_SEMANA: float = 7.0
DIAS_ANIO: float = 365.25
PRIMER_DIA_FIN_DE_SEMANA: int = 5

COLUMNAS_METEO: list[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "shortwave_radiation",
    "viento_u",
    "viento_v",
]
COLUMNAS_CICLICAS: list[str] = [
    "hora_sin",
    "hora_cos",
    "dia_sem_sin",
    "dia_sem_cos",
    "anio_sin",
    "anio_cos",
    "es_finde",
]
COLUMNAS_CONTINUAS: list[str] = ["no2", *COLUMNAS_METEO]
OBJETIVO: str = "no2_target"

Matriz = NDArray[np.float32]


@dataclass(frozen=True)
class Ventanas:
    """Tensores de un subconjunto.

    Attributes:
        pasado: Forma ``(N, ventana, variables_pasado)``.
        futuro: Forma ``(N, horizonte, variables_futuro)``.
        objetivo: Forma ``(N, horizonte)``, en microgramos por metro cubico.
    """

    pasado: Matriz
    futuro: Matriz
    objetivo: Matriz


def crear_features(df: pd.DataFrame) -> pd.DataFrame:
    """Anade calendario ciclico, viento vectorial y codificacion de estacion.

    Args:
        df: Dataset con ``ESTACION``, ``fecha_hora``, ``no2`` y meteorologia.

    Returns:
        Tabla nueva ordenada por estacion y fecha.
    """
    tabla = df.sort_values(["ESTACION", "fecha_hora"]).reset_index(drop=True)
    fechas = tabla["fecha_hora"].dt

    ciclos = (
        ("hora", fechas.hour, HORAS_DIA),
        ("dia_sem", fechas.day_of_week, DIAS_SEMANA),
        ("anio", fechas.day_of_year, DIAS_ANIO),
    )
    for nombre, valores, periodo in ciclos:
        angulo = 2 * np.pi * valores / periodo
        tabla[f"{nombre}_sin"] = np.sin(angulo)
        tabla[f"{nombre}_cos"] = np.cos(angulo)
    tabla["es_finde"] = (fechas.day_of_week >= PRIMER_DIA_FIN_DE_SEMANA).astype("float32")

    radianes = np.deg2rad(tabla["wind_direction_10m"])
    tabla["viento_u"] = tabla["wind_speed_10m"] * np.cos(radianes)
    tabla["viento_v"] = tabla["wind_speed_10m"] * np.sin(radianes)

    tabla = pd.get_dummies(tabla, columns=["ESTACION"], prefix="est", dtype="float32")
    return tabla.drop(columns=["wind_direction_10m"])


def dividir_por_fecha(
    df: pd.DataFrame,
    inicio_validacion: str = config.INICIO_VALIDACION,
    inicio_test: str = config.INICIO_TEST,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reparte los datos en entrenamiento, validacion y test sin mezclar fechas.

    Args:
        df: Tabla con ``fecha_hora``.
        inicio_validacion: Primera marca temporal de validacion.
        inicio_test: Primera marca temporal de test.

    Returns:
        Copias ``(entrenamiento, validacion, test)``.

    Raises:
        ValueError: Si algun subconjunto queda vacio.
    """
    validacion_desde = pd.Timestamp(inicio_validacion)
    test_desde = pd.Timestamp(inicio_test)
    fechas = df["fecha_hora"]
    partes = (
        df.loc[fechas < validacion_desde].copy(),
        df.loc[(fechas >= validacion_desde) & (fechas < test_desde)].copy(),
        df.loc[fechas >= test_desde].copy(),
    )
    if any(parte.empty for parte in partes):
        raise ValueError("Algun subconjunto temporal esta vacio: revisa las fechas")
    return partes


def escalar(partes: tuple[pd.DataFrame, ...]) -> tuple[list[pd.DataFrame], StandardScaler]:
    """Normaliza las variables continuas ajustando solo con el primer subconjunto.

    Ademas guarda el NO2 sin escalar en la columna objetivo.

    Args:
        partes: Subconjuntos; el primero es el de entrenamiento.

    Returns:
        Tablas nuevas escaladas y el escalador ajustado.
    """
    escalador = StandardScaler().fit(partes[0].loc[:, COLUMNAS_CONTINUAS])
    escaladas = []
    for parte in partes:
        nueva = parte.drop(columns=COLUMNAS_CONTINUAS)
        nueva[COLUMNAS_CONTINUAS] = escalador.transform(parte.loc[:, COLUMNAS_CONTINUAS])
        nueva[OBJETIVO] = parte["no2"]
        escaladas.append(nueva)
    return escaladas, escalador


def _inicios_validos(
    pasado: Matriz,
    futuro: Matriz,
    objetivo: Matriz,
    fechas: NDArray[np.datetime64],
    ventana: int,
    horizonte: int,
) -> NDArray[np.intp]:
    """Posiciones donde empieza una ventana continua y sin nulos."""
    total = ventana + horizonte
    if len(fechas) < total:
        return np.empty(0, dtype=np.intp)
    nulo_pasado = np.isnan(pasado).any(axis=1)
    nulo_despues = np.isnan(futuro).any(axis=1) | np.isnan(objetivo)
    salto = np.concatenate([[False], np.diff(fechas) != np.timedelta64(1, "h")])

    sin_nulo_pasado = ~sliding_window_view(nulo_pasado, total)[:, :ventana].any(axis=1)
    sin_nulo_despues = ~sliding_window_view(nulo_despues, total)[:, ventana:].any(axis=1)
    sin_salto = ~sliding_window_view(salto, total)[:, 1:].any(axis=1)
    return np.flatnonzero(sin_nulo_pasado & sin_nulo_despues & sin_salto)


def generar_ventanas(
    df: pd.DataFrame,
    cols_pasado: list[str],
    cols_futuro: list[str],
    cols_estacion: list[str],
    ventana: int = config.VENTANA_PASADO_HORAS,
    horizonte: int = config.HORIZONTE_HORAS,
) -> Ventanas:
    """Construye las secuencias de cada estacion sin mezclar sensores.

    La memoria se reserva una sola vez, despues de contar las ventanas validas.

    Args:
        df: Subconjunto ya escalado, con la columna objetivo.
        cols_pasado: Variables de la ventana historica.
        cols_futuro: Variables conocidas del horizonte.
        cols_estacion: Columnas one-hot de estacion.
        ventana: Horas de historico.
        horizonte: Horas que se predicen.

    Returns:
        Tensores del subconjunto.
    """
    preparadas = []
    for columna in cols_estacion:
        serie = df.loc[df[columna] == 1.0].sort_values("fecha_hora")
        pasado = serie.loc[:, cols_pasado].to_numpy(dtype=np.float32)
        futuro = serie.loc[:, cols_futuro].to_numpy(dtype=np.float32)
        objetivo = serie[OBJETIVO].to_numpy(dtype=np.float32)
        inicios = _inicios_validos(
            pasado, futuro, objetivo, serie["fecha_hora"].to_numpy(), ventana, horizonte
        )
        if inicios.size:
            preparadas.append((pasado, futuro, objetivo, inicios))

    cantidad = sum(inicios.size for *_, inicios in preparadas)
    resultado = Ventanas(
        pasado=np.empty((cantidad, ventana, len(cols_pasado)), dtype=np.float32),
        futuro=np.empty((cantidad, horizonte, len(cols_futuro)), dtype=np.float32),
        objetivo=np.empty((cantidad, horizonte), dtype=np.float32),
    )
    desde = 0
    for pasado, futuro, objetivo, inicios in preparadas:
        hasta = desde + inicios.size
        # Indexado por broadcasting: (N, 1) + (pasos,) -> (N, pasos)
        indices_pasado = inicios[:, None] + np.arange(ventana)
        indices_futuro = inicios[:, None] + ventana + np.arange(horizonte)
        resultado.pasado[desde:hasta] = pasado[indices_pasado]
        resultado.futuro[desde:hasta] = futuro[indices_futuro]
        resultado.objetivo[desde:hasta] = objetivo[indices_futuro]
        desde = hasta
    return resultado


def parametros_escalador(
    escalador: StandardScaler, cols_estacion: list[str], ventana: int, horizonte: int
) -> dict[str, Any]:
    """Reune lo que la web necesita para preparar las entradas del modelo.

    Args:
        escalador: Escalador ajustado.
        cols_estacion: Columnas ``est_<codigo>`` en el orden del modelo.
        ventana: Horas de historico.
        horizonte: Horas que se predicen.

    Returns:
        Diccionario serializable en JSON.
    """
    codigos = pd.DataFrame(
        {"col": cols_estacion, "ESTACION": [int(c.removeprefix("est_")) for c in cols_estacion]}
    )
    info = codigos.merge(catalogo_estaciones(), on="ESTACION", how="left")
    estaciones = [
        {
            "col": col,
            "codigo": str(codigo),
            "nombre": str(nombre) if pd.notna(nombre) else f"Estacion {codigo}",
        }
        for col, codigo, nombre in info.itertuples(index=False, name=None)
    ]
    return {
        "cols_continuas": COLUMNAS_CONTINUAS,
        "mean": np.asarray(escalador.mean_).tolist(),
        "scale": np.asarray(escalador.scale_).tolist(),
        "cols_estacion": cols_estacion,
        "estaciones_info": estaciones,
        "ventana_pasado": ventana,
        "horizonte_futuro": horizonte,
    }


def preparar_datasets(
    ruta_parquet: Path = config.RUTA_DATASET_COMPLETO,
    ruta_salida: Path = config.RUTA_TENSORES,
    ruta_escalador: Path = config.RUTA_ESCALADOR,
    ventana: int = config.VENTANA_PASADO_HORAS,
    horizonte: int = config.HORIZONTE_HORAS,
) -> dict[str, Matriz]:
    """Genera los tensores de los tres subconjuntos y el archivo del escalador.

    Args:
        ruta_parquet: Dataset de NO2 con meteorologia.
        ruta_salida: Archivo ``.npz`` de salida.
        ruta_escalador: JSON de salida con los parametros de escalado.
        ventana: Horas de historico.
        horizonte: Horas que se predicen.

    Returns:
        Tensores con claves ``Xp_``, ``Xf_`` e ``y_`` seguidas del subconjunto.
    """
    features = crear_features(pd.read_parquet(ruta_parquet))
    cols_estacion = [c for c in features.columns if c.startswith("est_")]
    cols_pasado = [*COLUMNAS_CONTINUAS, *COLUMNAS_CICLICAS, *cols_estacion]
    cols_futuro = [*COLUMNAS_METEO, *COLUMNAS_CICLICAS]

    escaladas, escalador = escalar(dividir_por_fecha(features))

    tensores: dict[str, Matriz] = {}
    for nombre, parte in zip(("train", "val", "test"), escaladas):
        ventanas = generar_ventanas(
            parte, cols_pasado, cols_futuro, cols_estacion, ventana, horizonte
        )
        tensores[f"Xp_{nombre}"] = ventanas.pasado
        tensores[f"Xf_{nombre}"] = ventanas.futuro
        tensores[f"y_{nombre}"] = ventanas.objetivo

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta_salida, **tensores)  # type: ignore[arg-type]

    ruta_escalador.parent.mkdir(parents=True, exist_ok=True)
    parametros = parametros_escalador(escalador, cols_estacion, ventana, horizonte)
    ruta_escalador.write_text(
        json.dumps(parametros, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return tensores


if __name__ == "__main__":
    for clave, tensor in preparar_datasets().items():
        print(f"{clave}: {tensor.shape}")
