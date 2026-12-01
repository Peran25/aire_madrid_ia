"""Cliente asincrono y resiliente para el historico horario de Open-Meteo.

El periodo se divide en tramos que se descargan en paralelo con
``asyncio.gather``. Los errores transitorios (429, 5xx, tiempos de espera y
fallos de red) se reintentan con espera exponencial.

Los datos se piden en UTC (``timeformat=unixtime``) y se convierten despues a
hora de Madrid, porque la API aplica un desfase fijo e ignora los cambios de
hora cuando se le pide una zona horaria.

Uso:
    python -m src.ingesta.cliente_api
"""
from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from src import config
from src.ingesta.esquemas import (
    VARIABLES_METEO,
    ObservacionMeteo,
    PeticionMeteo,
    RespuestaMeteo,
    validar_mediciones,
)

HTTP_DEMASIADAS_PETICIONES: int = 429
HTTP_PRIMER_ERROR_SERVIDOR: int = 500


@dataclass(frozen=True)
class PoliticaReintentos:
    """Configuracion de los reintentos con espera exponencial.

    Attributes:
        intentos: Numero maximo de intentos, incluido el primero.
        espera_base: Segundos de espera tras el primer fallo.
        espera_maxima: Tope de segundos entre intentos.
    """

    intentos: int = config.HTTP_MAX_INTENTOS
    espera_base: float = config.HTTP_ESPERA_BASE_SEGUNDOS
    espera_maxima: float = config.HTTP_ESPERA_MAXIMA_SEGUNDOS


def es_error_transitorio(error: BaseException) -> bool:
    """Indica si merece la pena repetir una peticion fallida.

    Args:
        error: Excepcion producida por la peticion.

    Returns:
        ``True`` para 429, 5xx, tiempos de espera y fallos de transporte.
    """
    if isinstance(error, httpx.HTTPStatusError):
        codigo = error.response.status_code
        return codigo == HTTP_DEMASIADAS_PETICIONES or codigo >= HTTP_PRIMER_ERROR_SERVIDOR
    # TimeoutException es una subclase de TransportError
    return isinstance(error, httpx.TransportError)


def dividir_en_tramos(
    inicio: date, fin: date, dias: int = config.DIAS_POR_PETICION
) -> Iterator[tuple[date, date]]:
    """Divide un intervalo en tramos consecutivos sin solapes.

    Args:
        inicio: Primer dia incluido.
        fin: Ultimo dia incluido.
        dias: Tamano maximo de cada tramo.

    Yields:
        Pares ``(primer_dia, ultimo_dia)``.

    Raises:
        ValueError: Si ``dias`` no es positivo.
    """
    if dias < 1:
        raise ValueError("El tramo debe tener al menos un dia")
    actual = inicio
    while actual <= fin:
        ultimo = min(actual + timedelta(days=dias - 1), fin)
        yield actual, ultimo
        actual = ultimo + timedelta(days=1)


async def pedir_tramo(
    cliente: httpx.AsyncClient,
    peticion: PeticionMeteo,
    politica: PoliticaReintentos,
) -> RespuestaMeteo:
    """Descarga y valida un tramo, reintentando los errores transitorios.

    Args:
        cliente: Cliente HTTP asincrono ya abierto.
        peticion: Coordenadas y fechas del tramo.
        politica: Numero de intentos y tiempos de espera.

    Returns:
        Respuesta validada.

    Raises:
        httpx.HTTPStatusError: Error 4xx, o 429/5xx tras agotar los intentos.
        httpx.TransportError: Fallo de red tras agotar los intentos.
        pydantic.ValidationError: Respuesta que incumple el contrato.
    """
    parametros: dict[str, str | float] = {
        "latitude": peticion.latitud,
        "longitude": peticion.longitud,
        "start_date": peticion.fecha_inicio.isoformat(),
        "end_date": peticion.fecha_fin.isoformat(),
        "hourly": ",".join(VARIABLES_METEO),
        "timezone": "GMT",
        "timeformat": "unixtime",
    }
    reintentos = AsyncRetrying(
        retry=retry_if_exception(es_error_transitorio),
        stop=stop_after_attempt(politica.intentos),
        wait=wait_exponential(multiplier=politica.espera_base, max=politica.espera_maxima),
        reraise=True,
    )
    async for intento in reintentos:
        with intento:
            respuesta = await cliente.get(config.OPENMETEO_BASE_URL, params=parametros)
            respuesta.raise_for_status()
    return RespuestaMeteo.model_validate(respuesta.json())


def respuestas_a_dataframe(respuestas: list[RespuestaMeteo]) -> pd.DataFrame:
    """Valida cada observacion y une los tramos en una tabla ordenada.

    Args:
        respuestas: Respuestas de la API, una por tramo.

    Returns:
        Tabla con ``fecha_hora_utc`` y las variables meteorologicas.

    Raises:
        pydantic.ValidationError: Si un valor esta fuera de rango.
    """
    filas = []
    for respuesta in respuestas:
        serie = respuesta.hourly
        for posicion, instante in enumerate(serie.time):
            valores = {nombre: getattr(serie, nombre)[posicion] for nombre in VARIABLES_METEO}
            observacion = ObservacionMeteo.model_validate(
                {"fecha_hora_utc": pd.Timestamp(instante, unit="s", tz="UTC"), **valores}
            )
            filas.append(observacion.model_dump())

    tabla = pd.DataFrame(filas)
    tabla["fecha_hora_utc"] = pd.to_datetime(tabla["fecha_hora_utc"], utc=True)
    tabla = tabla.astype({nombre: "float64" for nombre in VARIABLES_METEO})
    return tabla.sort_values("fecha_hora_utc").reset_index(drop=True)


async def descargar_meteo(
    peticion: PeticionMeteo,
    cliente: httpx.AsyncClient,
    politica: PoliticaReintentos | None = None,
    dias_por_tramo: int = config.DIAS_POR_PETICION,
) -> pd.DataFrame:
    """Descarga un periodo completo con peticiones concurrentes limitadas.

    Args:
        peticion: Coordenadas y fechas (en dias UTC).
        cliente: Cliente HTTP asincrono ya abierto.
        politica: Reintentos; por defecto, los de la configuracion.
        dias_por_tramo: Dias que cubre cada peticion.

    Returns:
        Observaciones validadas en UTC.
    """
    politica_activa = politica or PoliticaReintentos()
    semaforo = asyncio.Semaphore(config.HTTP_MAX_PETICIONES_SIMULTANEAS)

    async def _con_limite(tramo: tuple[date, date]) -> RespuestaMeteo:
        parcial = peticion.model_copy(
            update={"fecha_inicio": tramo[0], "fecha_fin": tramo[1]}
        )
        async with semaforo:
            return await pedir_tramo(cliente, parcial, politica_activa)

    tramos = dividir_en_tramos(peticion.fecha_inicio, peticion.fecha_fin, dias_por_tramo)
    respuestas = await asyncio.gather(*(_con_limite(tramo) for tramo in tramos))
    return respuestas_a_dataframe(list(respuestas))


async def descargar_meteo_madrid(fecha_inicio: date, fecha_fin: date) -> pd.DataFrame:
    """Descarga la meteorologia que cubre un intervalo de dias locales de Madrid.

    Pide un dia de margen a cada lado porque las primeras horas locales de un dia
    pertenecen al dia anterior en UTC.

    Args:
        fecha_inicio: Primer dia local.
        fecha_fin: Ultimo dia local.

    Returns:
        Observaciones validadas en UTC.
    """
    margen = timedelta(days=1)
    peticion = PeticionMeteo(
        latitud=config.LATITUD_MADRID,
        longitud=config.LONGITUD_MADRID,
        fecha_inicio=fecha_inicio - margen,
        fecha_fin=fecha_fin + margen,
    )
    async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT_SEGUNDOS) as cliente:
        return await descargar_meteo(peticion, cliente)


def convertir_a_hora_local(
    meteo: pd.DataFrame, zona: str = config.ZONA_HORARIA_LOCAL
) -> pd.DataFrame:
    """Convierte la meteorologia de UTC a hora local sin zona horaria.

    En el cambio de octubre una hora local se repite y se conserva la primera.
    En el de marzo falta una hora local, que se rellena con la anterior.

    Args:
        meteo: Tabla con la columna ``fecha_hora_utc``.
        zona: Zona horaria de destino.

    Returns:
        Tabla con ``fecha_hora`` local, continua y sin duplicados.
    """
    local = meteo["fecha_hora_utc"].dt.tz_convert(zona).dt.tz_localize(None)
    tabla = (
        meteo.drop(columns=["fecha_hora_utc"])
        .assign(fecha_hora=local.dt.as_unit("ns"))
        .drop_duplicates(subset=["fecha_hora"], keep="first")
        .set_index("fecha_hora")
    )
    rejilla = pd.date_range(
        tabla.index.min(), tabla.index.max(), freq="1h", name="fecha_hora", unit="ns"
    )
    horas_inexistentes = rejilla.difference(tabla.index)
    completa = tabla.reindex(rejilla)
    completa.loc[horas_inexistentes] = completa.ffill(limit=1).loc[horas_inexistentes]
    return completa.reset_index()


def unir_no2_meteo(no2: pd.DataFrame, meteo_utc: pd.DataFrame) -> pd.DataFrame:
    """Cruza NO2 (hora local) con meteorologia (UTC) sin modificar las entradas.

    Args:
        no2: Tabla con ``ESTACION``, ``fecha_hora`` y ``no2``.
        meteo_utc: Tabla devuelta por :func:`descargar_meteo`.

    Returns:
        Una fila por medicion de NO2 con sus variables meteorologicas.
    """
    izquierda = no2.assign(fecha_hora=no2["fecha_hora"].dt.as_unit("ns"))
    return izquierda.merge(
        convertir_a_hora_local(meteo_utc),
        on="fecha_hora",
        how="left",
        validate="many_to_one",
    )


def enriquecer_con_meteo(
    ruta_no2: Path = config.RUTA_NO2_HORARIO,
    ruta_salida: Path = config.RUTA_DATASET_COMPLETO,
) -> pd.DataFrame:
    """Lee el NO2, lo valida, descarga la meteorologia y guarda el cruce.

    Args:
        ruta_no2: Parquet generado por el ETL.
        ruta_salida: Parquet de salida.

    Returns:
        Dataset combinado.
    """
    no2 = pd.read_parquet(ruta_no2)
    for _ in validar_mediciones(no2):
        pass  # Cualquier fila invalida detiene el proceso con ValidationError

    meteo = asyncio.run(
        descargar_meteo_madrid(
            no2["fecha_hora"].min().date(), no2["fecha_hora"].max().date()
        )
    )
    completo = unir_no2_meteo(no2, meteo)

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    completo.to_parquet(ruta_salida, index=False)
    return completo


if __name__ == "__main__":
    resultado = enriquecer_con_meteo()
    print(f"Dataset guardado en {config.RUTA_DATASET_COMPLETO}: {resultado.shape}")
