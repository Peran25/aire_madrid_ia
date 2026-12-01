"""ETL de las mediciones horarias de NO2 del Ayuntamiento de Madrid.

Los CSV traen una fila por estacion y dia, con 24 columnas de valores
(``H01``..``H24``) y 24 de validacion (``V01``..``V24``). El pipeline los
convierte en una serie horaria continua por estacion.

Uso:
    python -m src.procesamiento.etl_pipeline
"""
from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

from src import config

COLUMNAS_FECHA: list[str] = ["ANO", "MES", "DIA"]
COLUMNAS_ID: list[str] = ["ESTACION", *COLUMNAS_FECHA]
COLUMNAS_HORA: list[str] = [f"H{hora:02d}" for hora in range(1, 25)]
COLUMNAS_VALIDACION: list[str] = [f"V{hora:02d}" for hora in range(1, 25)]
MARCA_VALIDA: str = "V"
RUTA_INFORME_CALIDAD: Path = config.DIR_INFORMES / "calidad_datos.json"


def iterar_csv(patron: str) -> Iterator[pd.DataFrame]:
    """Lee los CSV de uno en uno para no mantenerlos todos en memoria.

    Args:
        patron: Patron ``glob`` recursivo.

    Yields:
        El contenido de cada archivo, en orden alfabetico de ruta.

    Raises:
        FileNotFoundError: Si ningun archivo coincide.
        ValueError: Si a un archivo le faltan columnas.
    """
    archivos = sorted(glob.glob(patron, recursive=True))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos CSV en {patron}")

    requeridas = {*COLUMNAS_ID, "MAGNITUD", *COLUMNAS_HORA, *COLUMNAS_VALIDACION}
    for archivo in archivos:
        tabla = pd.read_csv(archivo, sep=None, engine="python", encoding="latin-1")
        faltan = requeridas - set(tabla.columns)
        if faltan:
            raise ValueError(f"Faltan columnas en {archivo}: {sorted(faltan)}")
        yield tabla


def filtrar_no2(
    df: pd.DataFrame, excluidas: Iterable[int] = config.ESTACIONES_EXCLUIDAS
) -> pd.DataFrame:
    """Conserva las filas de NO2 de las estaciones incluidas.

    Args:
        df: Datos crudos en formato ancho.
        excluidas: Codigos de estacion que se descartan.

    Returns:
        Copia independiente con las filas seleccionadas.
    """
    es_no2 = df["MAGNITUD"] == config.MAGNITUD_NO2
    incluida = ~df["ESTACION"].isin(list(excluidas))
    return df.loc[es_no2 & incluida].copy()


def contar_validaciones(
    df: pd.DataFrame, recuento: defaultdict[int, Counter[str]]
) -> None:
    """Acumula cuantas horas hay de cada marca de validacion por estacion.

    Args:
        df: Filas de NO2 en formato ancho.
        recuento: Acumulador que se actualiza (estacion -> marca -> horas).
    """
    for estacion, grupo in df.groupby("ESTACION"):
        marcas = grupo.loc[:, COLUMNAS_VALIDACION].to_numpy().ravel()
        recuento[int(str(estacion))].update(str(marca) for marca in marcas)


def transformar_a_horario(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte el formato ancho en una fila por hora valida.

    ``H01`` corresponde a las 01:00 y ``H24`` a las 00:00 del dia siguiente.

    Args:
        df: Filas de NO2 en formato ancho.

    Returns:
        Columnas ``ESTACION``, ``fecha_hora`` y ``no2``, ordenadas.
    """
    valores = df.melt(
        id_vars=COLUMNAS_ID, value_vars=COLUMNAS_HORA, var_name="hora", value_name="no2"
    )
    # melt conserva el orden de filas y columnas, asi que ambas tablas coinciden
    marcas = df.melt(
        id_vars=COLUMNAS_ID, value_vars=COLUMNAS_VALIDACION, value_name="marca"
    )
    validas = valores.loc[marcas["marca"] == MARCA_VALIDA].copy()

    dias = pd.to_datetime(
        validas.loc[:, COLUMNAS_FECHA].rename(
            columns={"ANO": "year", "MES": "month", "DIA": "day"}
        )
    )
    horas = validas["hora"].str.slice(1).astype("int64")
    validas["fecha_hora"] = dias + pd.to_timedelta(horas, unit="h")
    validas["no2"] = pd.to_numeric(validas["no2"], errors="coerce")

    return (
        validas.loc[:, ["ESTACION", "fecha_hora", "no2"]]
        .dropna(subset=["no2"])
        .sort_values(["ESTACION", "fecha_hora"])
        .reset_index(drop=True)
    )


def interpolar_huecos_cortos(serie: pd.Series, max_hueco: int) -> pd.Series:
    """Interpola solo los huecos completos de como mucho ``max_hueco`` valores.

    Los huecos mas largos se dejan enteros sin rellenar.

    Args:
        serie: Serie numerica con posibles nulos.
        max_hueco: Longitud maxima de un hueco que se rellena.

    Returns:
        Serie nueva.
    """
    nulos = serie.isna()
    bloque = (~nulos).cumsum()
    longitud = nulos.groupby(bloque).transform("sum")
    interpolada = serie.interpolate(method="linear", limit_area="inside")
    return interpolada.mask(nulos & (longitud > max_hueco))


def reindexar_e_imputar(
    df: pd.DataFrame, max_hueco_horas: int = config.MAX_HUECO_HORAS
) -> pd.DataFrame:
    """Crea una rejilla horaria continua por estacion e imputa huecos cortos.

    Args:
        df: Serie horaria con ``ESTACION``, ``fecha_hora`` y ``no2``.
        max_hueco_horas: Longitud maxima de hueco que se interpola.

    Returns:
        Serie continua entre la primera y la ultima medicion de cada estacion.
    """
    series = []
    for estacion, grupo in df.groupby("ESTACION"):
        unico = grupo.sort_values("fecha_hora").drop_duplicates(subset=["fecha_hora"])
        rejilla = pd.date_range(
            unico["fecha_hora"].min(),
            unico["fecha_hora"].max(),
            freq="1h",
            name="fecha_hora",
        )
        continua = unico.set_index("fecha_hora").reindex(rejilla).reset_index()
        continua["ESTACION"] = estacion
        continua["no2"] = interpolar_huecos_cortos(continua["no2"], max_hueco_horas)
        series.append(continua.loc[:, ["ESTACION", "fecha_hora", "no2"]])

    return pd.concat(series, ignore_index=True)


def ejecutar_etl(
    ruta_raw: str = config.PATRON_CSV_CRUDOS,
    ruta_salida: Path = config.RUTA_NO2_HORARIO,
    ruta_informe: Path = RUTA_INFORME_CALIDAD,
) -> pd.DataFrame:
    """Ejecuta el pipeline completo y guarda el Parquet y el informe de calidad.

    Args:
        ruta_raw: Patron de los CSV crudos.
        ruta_salida: Parquet de salida.
        ruta_informe: JSON con las marcas de validacion por estacion.

    Returns:
        Serie horaria limpia.
    """
    recuento: defaultdict[int, Counter[str]] = defaultdict(Counter)
    partes = []
    for crudo in iterar_csv(ruta_raw):
        no2 = filtrar_no2(crudo)
        contar_validaciones(no2, recuento)
        partes.append(transformar_a_horario(no2))

    limpio = reindexar_e_imputar(pd.concat(partes, ignore_index=True))

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    limpio.to_parquet(ruta_salida, index=False)
    ruta_informe.parent.mkdir(parents=True, exist_ok=True)
    ruta_informe.write_text(
        json.dumps({str(k): dict(v) for k, v in sorted(recuento.items())}, indent=2),
        encoding="utf-8",
    )
    return limpio


if __name__ == "__main__":
    resultado = ejecutar_etl()
    print(f"NO2 horario guardado en {config.RUTA_NO2_HORARIO}: {resultado.shape}")
