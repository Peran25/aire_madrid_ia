"""Tests de la ingesta: contratos Pydantic, reintentos y alineacion horaria.

Ningun test accede a la red: las respuestas se simulan. Los valores numericos
de este archivo solo sirven para probar el codigo, no se usan para entrenar.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pandas as pd
import pytest
from pydantic import ValidationError

from src.ingesta import cliente_api
from src.ingesta.esquemas import (
    VARIABLES_METEO,
    MedicionNO2,
    ObservacionMeteo,
    PeticionMeteo,
    RespuestaMeteo,
    validar_mediciones,
)

SIN_ESPERA = cliente_api.PoliticaReintentos(intentos=3, espera_base=0, espera_maxima=0)
VALORES_VALIDOS: dict[str, float] = {
    "temperature_2m": 12.0,
    "relative_humidity_2m": 60.0,
    "precipitation": 0.0,
    "surface_pressure": 940.0,
    "wind_speed_10m": 8.0,
    "wind_direction_10m": 220.0,
    "shortwave_radiation": 100.0,
}


def _instante(texto: str) -> int:
    """Convierte una fecha UTC en segundos desde 1970."""
    return int(datetime.fromisoformat(texto).replace(tzinfo=timezone.utc).timestamp())


def _cuerpo(instantes: list[int]) -> dict[str, Any]:
    """Construye una respuesta de la API para los instantes dados."""
    horario: dict[str, Any] = {"time": instantes}
    for nombre, valor in VALORES_VALIDOS.items():
        horario[nombre] = [valor] * len(instantes)
    return {"utc_offset_seconds": 0, "hourly": horario}


def _meteo_utc(inicio: str, horas: int) -> pd.DataFrame:
    """Tabla meteorologica en UTC cuya temperatura numera cada hora."""
    tabla = pd.DataFrame(
        {"fecha_hora_utc": pd.date_range(inicio, periods=horas, freq="1h", tz="UTC")}
    )
    for nombre, valor in VALORES_VALIDOS.items():
        tabla[nombre] = valor
    tabla["temperature_2m"] = [float(i) for i in range(horas)]
    return tabla


@pytest.fixture(scope="session")
def peticion() -> PeticionMeteo:
    """Peticion de un solo dia, compartida por la sesion."""
    return PeticionMeteo(
        latitud=40.4, longitud=-3.7, fecha_inicio=date(2024, 1, 1), fecha_fin=date(2024, 1, 1)
    )


def _ejecutar_con_transporte(
    manejador: Callable[[httpx.Request], httpx.Response],
    peticion: PeticionMeteo,
    dias_por_tramo: int = 90,
) -> pd.DataFrame:
    """Ejecuta la descarga contra un transporte HTTP simulado."""

    async def _descargar() -> pd.DataFrame:
        transporte = httpx.MockTransport(manejador)
        async with httpx.AsyncClient(transport=transporte) as cliente:
            return await cliente_api.descargar_meteo(
                peticion, cliente, SIN_ESPERA, dias_por_tramo
            )

    return asyncio.run(_descargar())


# --------------------------------------------------------------------- Esquemas


@pytest.mark.parametrize("no2", [0.0, 1000.0, None])
def test_medicion_acepta_valores_limite(no2: float | None) -> None:
    medicion = MedicionNO2(estacion=1, fecha_hora=datetime(2024, 1, 1, 5), no2=no2)

    assert medicion.no2 == no2


@pytest.mark.parametrize(
    "cambios",
    [
        {"estacion": 0},
        {"no2": -0.1},
        {"no2": 1000.1},
        {"no2": float("nan")},
        {"no2": float("inf")},
        {"fecha_hora": datetime(2024, 1, 1, 5, 30)},
        {"fecha_hora": None},
        {"campo_extra": 1},
    ],
)
def test_medicion_rechaza_valores_invalidos(cambios: dict[str, Any]) -> None:
    datos: dict[str, Any] = {"estacion": 8, "fecha_hora": datetime(2024, 1, 1, 5), "no2": 40}
    datos.update(cambios)

    with pytest.raises(ValidationError):
        MedicionNO2(**datos)


@pytest.mark.parametrize(
    "momento",
    [datetime(2024, 1, 1, 5), datetime(2024, 1, 1, 5, 1, tzinfo=timezone.utc)],
)
def test_observacion_exige_utc_en_punto(momento: datetime) -> None:
    with pytest.raises(ValidationError):
        ObservacionMeteo.model_validate({"fecha_hora_utc": momento, **VALORES_VALIDOS})


@pytest.mark.parametrize(
    ("variable", "valor"),
    [
        ("temperature_2m", 80.0),
        ("relative_humidity_2m", 101.0),
        ("precipitation", -1.0),
        ("surface_pressure", 800.0),
        ("wind_speed_10m", -1.0),
        ("wind_direction_10m", 361.0),
        ("shortwave_radiation", -5.0),
    ],
)
def test_observacion_rechaza_fuera_de_rango(variable: str, valor: float) -> None:
    datos: dict[str, Any] = {
        "fecha_hora_utc": datetime(2024, 1, 1, tzinfo=timezone.utc),
        **VALORES_VALIDOS,
        variable: valor,
    }

    with pytest.raises(ValidationError):
        ObservacionMeteo.model_validate(datos)


@pytest.mark.parametrize(
    "horario",
    [
        _cuerpo([])["hourly"],
        _cuerpo([3600, 3600])["hourly"],
        _cuerpo([7200, 3600])["hourly"],
        {**_cuerpo([3600, 7200])["hourly"], "precipitation": [0.0]},
        {"time": [3600]},
    ],
)
def test_respuesta_rechaza_series_incoherentes(horario: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RespuestaMeteo.model_validate({"hourly": horario})


def test_peticion_rechaza_intervalo_invertido() -> None:
    with pytest.raises(ValidationError):
        PeticionMeteo(
            latitud=40, longitud=-3, fecha_inicio=date(2024, 1, 2), fecha_fin=date(2024, 1, 1)
        )


def test_validar_mediciones_convierte_nan_en_hueco() -> None:
    tabla = pd.DataFrame(
        {
            "ESTACION": [8, 8],
            "fecha_hora": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00"]),
            "no2": [30.0, float("nan")],
        }
    )

    mediciones = list(validar_mediciones(tabla))

    assert [m.no2 for m in mediciones] == [30.0, None]


# ------------------------------------------------------------------- Reintentos


@pytest.mark.parametrize(
    ("inicio", "fin", "dias", "esperado"),
    [
        (date(2024, 1, 1), date(2024, 1, 1), 90, 1),
        (date(2024, 1, 1), date(2024, 1, 10), 5, 2),
        (date(2024, 1, 1), date(2024, 1, 11), 5, 3),
        (date(2024, 1, 2), date(2024, 1, 1), 5, 0),
    ],
)
def test_dividir_en_tramos(inicio: date, fin: date, dias: int, esperado: int) -> None:
    tramos = list(cliente_api.dividir_en_tramos(inicio, fin, dias))

    assert len(tramos) == esperado
    if tramos:
        assert (tramos[0][0], tramos[-1][1]) == (inicio, fin)


def test_dividir_en_tramos_rechaza_tamano_cero() -> None:
    with pytest.raises(ValueError):
        list(cliente_api.dividir_en_tramos(date(2024, 1, 1), date(2024, 1, 2), 0))


@pytest.mark.parametrize("codigo", [429, 500, 503])
def test_reintenta_errores_transitorios(codigo: int, peticion: PeticionMeteo) -> None:
    llamadas: list[httpx.Request] = []

    def manejador(solicitud: httpx.Request) -> httpx.Response:
        llamadas.append(solicitud)
        if len(llamadas) < 3:
            return httpx.Response(codigo)
        return httpx.Response(200, json=_cuerpo([_instante("2024-01-01T00:00")]))

    tabla = _ejecutar_con_transporte(manejador, peticion)

    assert len(llamadas) == 3
    assert len(tabla) == 1
    assert llamadas[0].url.params["timeformat"] == "unixtime"


@pytest.mark.parametrize(("codigo", "intentos"), [(400, 1), (404, 1), (500, 3)])
def test_propaga_error_http(codigo: int, intentos: int, peticion: PeticionMeteo) -> None:
    llamadas: list[httpx.Request] = []

    def manejador(solicitud: httpx.Request) -> httpx.Response:
        llamadas.append(solicitud)
        return httpx.Response(codigo)

    with pytest.raises(httpx.HTTPStatusError):
        _ejecutar_con_transporte(manejador, peticion)

    assert len(llamadas) == intentos


@pytest.mark.parametrize("error", [httpx.ReadTimeout("lento"), httpx.ConnectError("sin red")])
def test_reintenta_fallos_de_red(error: Exception, peticion: PeticionMeteo) -> None:
    correcta = MagicMock()
    correcta.json.return_value = _cuerpo([_instante("2024-01-01T00:00")])
    cliente = MagicMock()
    cliente.get = AsyncMock(side_effect=[error, correcta])

    respuesta = asyncio.run(cliente_api.pedir_tramo(cliente, peticion, SIN_ESPERA))

    assert cliente.get.await_count == 2
    assert len(respuesta.hourly.time) == 1


def test_descarga_varios_tramos_y_ordena() -> None:
    periodo = PeticionMeteo(
        latitud=40, longitud=-3, fecha_inicio=date(2024, 1, 1), fecha_fin=date(2024, 1, 3)
    )

    def manejador(solicitud: httpx.Request) -> httpx.Response:
        dia = solicitud.url.params["start_date"]
        return httpx.Response(200, json=_cuerpo([_instante(f"{dia}T00:00")]))

    tabla = _ejecutar_con_transporte(manejador, periodo, dias_por_tramo=1)

    assert list(tabla["fecha_hora_utc"].dt.day) == [1, 2, 3]
    assert set(VARIABLES_METEO) <= set(tabla.columns)


def test_descarga_madrid_pide_un_dia_de_margen(monkeypatch: pytest.MonkeyPatch) -> None:
    falsa = AsyncMock(return_value=pd.DataFrame())
    monkeypatch.setattr(cliente_api, "descargar_meteo", falsa)

    asyncio.run(cliente_api.descargar_meteo_madrid(date(2024, 1, 1), date(2024, 1, 31)))

    assert falsa.await_args is not None
    pedida = falsa.await_args.args[0]
    assert (pedida.fecha_inicio, pedida.fecha_fin) == (date(2023, 12, 31), date(2024, 2, 1))


# --------------------------------------------------------------- Zona horaria


@pytest.mark.parametrize(
    ("utc", "local"),
    [
        ("2024-01-15 08:00", "2024-01-15 09:00"),  # invierno: UTC+1
        ("2024-07-15 08:00", "2024-07-15 10:00"),  # verano: UTC+2
    ],
)
def test_conversion_a_hora_de_madrid(utc: str, local: str) -> None:
    resultado = cliente_api.convertir_a_hora_local(_meteo_utc(utc, 1))

    assert resultado.loc[0, "fecha_hora"] == pd.Timestamp(local)


@pytest.mark.parametrize(
    ("utc_inicial", "horas", "temperaturas"),
    [
        # Marzo: las 02:00 locales no existen y se rellenan con la hora anterior
        ("2024-03-31 00:00", 3, [0.0, 0.0, 1.0, 2.0]),
        # Octubre: las 02:00 locales se repiten y se conserva la primera
        ("2024-10-26 23:00", 4, [0.0, 1.0, 3.0]),
    ],
)
def test_conversion_en_cambios_de_hora(
    utc_inicial: str, horas: int, temperaturas: list[float]
) -> None:
    resultado = cliente_api.convertir_a_hora_local(_meteo_utc(utc_inicial, horas))

    assert resultado["fecha_hora"].is_unique
    assert list(resultado["temperature_2m"]) == temperaturas
    assert set(resultado["fecha_hora"].diff().dropna()) == {pd.Timedelta("1h")}


def test_union_alinea_y_no_modifica_la_entrada() -> None:
    no2 = pd.DataFrame(
        {
            "ESTACION": [4, 8],
            "fecha_hora": pd.to_datetime(["2024-07-15 10:00", "2024-07-15 10:00"]),
            "no2": [20.0, 30.0],
        }
    )
    original = no2.copy()

    resultado = cliente_api.unir_no2_meteo(no2, _meteo_utc("2024-07-15 06:00", 5))

    assert list(resultado["temperature_2m"]) == [2.0, 2.0]  # 10:00 local = 08:00 UTC
    pd.testing.assert_frame_equal(no2, original)


def test_enriquecer_valida_y_guarda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no2 = pd.DataFrame(
        {"ESTACION": [8], "fecha_hora": pd.to_datetime(["2024-01-01 01:00"]), "no2": [25.0]}
    )
    guardar = MagicMock()
    monkeypatch.setattr(pd, "read_parquet", MagicMock(return_value=no2))
    monkeypatch.setattr(pd.DataFrame, "to_parquet", guardar)
    monkeypatch.setattr(
        cliente_api,
        "descargar_meteo_madrid",
        AsyncMock(return_value=_meteo_utc("2024-01-01 00:00", 2)),
    )
    destino = tmp_path / "salida" / "completo.parquet"

    resultado = cliente_api.enriquecer_con_meteo(tmp_path / "no2.parquet", destino)

    assert resultado.loc[0, "temperature_2m"] == 0.0
    guardar.assert_called_once_with(destino, index=False)


def test_enriquecer_detiene_datos_invalidos(monkeypatch: pytest.MonkeyPatch) -> None:
    malo = pd.DataFrame(
        {"ESTACION": [8], "fecha_hora": pd.to_datetime(["2024-01-01 01:00"]), "no2": [-9.0]}
    )
    descarga = AsyncMock()
    monkeypatch.setattr(pd, "read_parquet", MagicMock(return_value=malo))
    monkeypatch.setattr(cliente_api, "descargar_meteo_madrid", descarga)

    with pytest.raises(ValidationError):
        cliente_api.enriquecer_con_meteo()

    descarga.assert_not_called()
