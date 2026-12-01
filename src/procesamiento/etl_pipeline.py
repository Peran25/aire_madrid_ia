"""ETL con Pandas y Pathlib."""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd


def cargar_datos(ruta: str = "data/raw/**/*.csv") -> pd.DataFrame:
    """
    Carga todos los CSV y los une en un único DataFrame.
    """
    archivos = glob.glob(ruta, recursive=True)

    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos CSV en {ruta}"
        )

    dataframes = [
        pd.read_csv(
            archivo,
            sep=None,
            engine="python",
            encoding="latin-1",
        )
        for archivo in archivos
    ]

    return pd.concat(dataframes, ignore_index=True)


def filtrar_no2(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtra únicamente las mediciones de NO2 (MAGNITUD = 8).
    """
    return df.loc[df["MAGNITUD"] == 8].copy()


def transformar_a_horario(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte el formato ancho (H01..H24) a series temporales horarias limpias,
    filtrando únicamente los datos marcados como válidos ('V').
    """
    horas = [f"H{i:02d}" for i in range(1, 25)]
    validaciones = [f"V{i:02d}" for i in range(1, 25)]
    id_vars = ["ESTACION", "ANO", "MES", "DIA"]

    # 1. Pasar mediciones (H01..H24) a filas
    df_valores = df.melt(
        id_vars=id_vars,
        value_vars=horas,
        var_name="hora_str",
        value_name="no2",
    )

    # 2. Pasar banderas de validación (V01..V24) a filas
    df_val = df.melt(
        id_vars=id_vars,
        value_vars=validaciones,
        var_name="val_str",
        value_name="valido",
    )

    # Unir ambos resultados (mismo orden garantizado) y filtrar solo válidos ('V')
    df_valores["valido"] = df_val["valido"]
    df_limpio = df_valores.loc[df_valores["valido"] == "V"].copy()

    # 3. Construir el timestamp exacto
    fechas_base = pd.to_datetime(
        df_limpio[["ANO", "MES", "DIA"]].rename(
            columns={"ANO": "year", "MES": "month", "DIA": "day"}
        )
    )
    horas_num = df_limpio["hora_str"].str.slice(1).astype(int)
    df_limpio["fecha_hora"] = fechas_base + pd.to_timedelta(horas_num, unit="h")

    # 4. Asegurar tipo numérico y ordenar cronológicamente por estación
    df_limpio["no2"] = pd.to_numeric(df_limpio["no2"], errors="coerce")
    df_limpio = (
        df_limpio[["ESTACION", "fecha_hora", "no2"]]
        .dropna(subset=["no2"])
        .sort_values(["ESTACION", "fecha_hora"])
        .reset_index(drop=True)
    )

    return df_limpio


def reindexar_e_imputar(
    df: pd.DataFrame, max_hueco_horas: int = 3
) -> pd.DataFrame:
    """
    Garantiza una rejilla horaria continua por estación e interpola
    huecos cortos para evitar saltos temporales en las secuencias.
    """
    series_estaciones = []

    for estacion, grupo in df.groupby("ESTACION"):
        grupo = grupo.sort_values("fecha_hora").drop_duplicates(subset=["fecha_hora"])
        rango_completo = pd.date_range(
            start=grupo["fecha_hora"].min(),
            end=grupo["fecha_hora"].max(),
            freq="1h",
        )
        grupo_reindexado = (
            grupo.set_index("fecha_hora")
            .reindex(rango_completo)
            .rename_axis("fecha_hora")
            .reset_index()
        )
        grupo_reindexado["ESTACION"] = estacion

        # Interpolar linealmente solo huecos cortos (p. ej. hasta 3 horas)
        grupo_reindexado["no2"] = grupo_reindexado["no2"].interpolate(
            method="linear", limit=max_hueco_horas
        )
        series_estaciones.append(grupo_reindexado)

    return pd.concat(series_estaciones, ignore_index=True)


def ejecutar_etl(
    ruta_raw: str = "data/raw/**/*.csv",
    ruta_salida: str = "data/processed/no2_madrid_horario.parquet",
) -> pd.DataFrame:
    """Ejecuta el pipeline completo y guarda el resultado en Parquet."""
    df = cargar_datos(ruta_raw)
    df_no2 = filtrar_no2(df)
    df_horario = transformar_a_horario(df_no2)
    df_continuo = reindexar_e_imputar(df_horario)

    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    df_continuo.to_parquet(ruta_salida, index=False)
    return df_continuo