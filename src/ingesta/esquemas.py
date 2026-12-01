"""Contratos de datos con Pydantic v2 para NO2 y meteorologia horaria.

Los limites numericos son rangos de plausibilidad fisica para Madrid: un valor
fuera de ellos indica un error de origen o de lectura, no un episodio extremo.
"""
from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NO2_MAXIMO_UG_M3: float = 1000.0
TEMPERATURA_MINIMA_C: float = -30.0
TEMPERATURA_MAXIMA_C: float = 55.0
PRESION_MINIMA_HPA: float = 800.0
PRESION_MAXIMA_HPA: float = 1100.0
PRECIPITACION_MAXIMA_MM: float = 300.0
VIENTO_MAXIMO_KMH: float = 250.0
RADIACION_MAXIMA_W_M2: float = 1400.0


def _exigir_hora_en_punto(momento: datetime) -> datetime:
    """Comprueba que una marca temporal corresponde a una hora exacta.

    Args:
        momento: Marca temporal a comprobar.

    Returns:
        La misma marca temporal.

    Raises:
        ValueError: Si tiene minutos, segundos o microsegundos.
    """
    if momento.minute or momento.second or momento.microsecond:
        raise ValueError(f"La marca temporal debe ser una hora en punto: {momento}")
    return momento


class _Contrato(BaseModel):
    """Base comun: objetos inmutables, sin campos extra y sin NaN ni infinitos."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class MedicionNO2(_Contrato):
    """Medicion horaria de NO2 en una estacion, en hora local de Madrid.

    Attributes:
        estacion: Codigo numerico de la estacion.
        fecha_hora: Hora local sin zona horaria.
        no2: Concentracion en microgramos por metro cubico, o ``None`` si es un hueco.
    """

    estacion: int = Field(gt=0)
    fecha_hora: datetime
    no2: float | None = Field(default=None, ge=0, le=NO2_MAXIMO_UG_M3)

    @field_validator("fecha_hora")
    @classmethod
    def validar_hora(cls, valor: datetime) -> datetime:
        """Exige una hora en punto."""
        return _exigir_hora_en_punto(valor)


class ObservacionMeteo(_Contrato):
    """Observacion meteorologica horaria en UTC.

    Las variables admiten ``None`` porque la API devuelve nulos cuando aun no
    dispone del dato.
    """

    fecha_hora_utc: datetime
    temperature_2m: float | None = Field(ge=TEMPERATURA_MINIMA_C, le=TEMPERATURA_MAXIMA_C)
    relative_humidity_2m: float | None = Field(ge=0, le=100)
    precipitation: float | None = Field(ge=0, le=PRECIPITACION_MAXIMA_MM)
    surface_pressure: float | None = Field(gt=PRESION_MINIMA_HPA, le=PRESION_MAXIMA_HPA)
    wind_speed_10m: float | None = Field(ge=0, le=VIENTO_MAXIMO_KMH)
    wind_direction_10m: float | None = Field(ge=0, le=360)
    shortwave_radiation: float | None = Field(ge=0, le=RADIACION_MAXIMA_W_M2)

    @field_validator("fecha_hora_utc")
    @classmethod
    def validar_utc_en_punto(cls, valor: datetime) -> datetime:
        """Exige una marca temporal en UTC y en punto."""
        desfase = valor.utcoffset()
        if desfase is None or desfase.total_seconds() != 0:
            raise ValueError(f"La marca temporal debe estar en UTC: {valor}")
        return _exigir_hora_en_punto(valor)


VARIABLES_METEO: tuple[str, ...] = tuple(
    nombre for nombre in ObservacionMeteo.model_fields if nombre != "fecha_hora_utc"
)


class SerieHorariaMeteo(BaseModel):
    """Bloque ``hourly`` de Open-Meteo pedido con ``timeformat=unixtime``."""

    model_config = ConfigDict(frozen=True)

    time: list[int] = Field(min_length=1)
    temperature_2m: list[float | None] = Field(min_length=1)
    relative_humidity_2m: list[float | None] = Field(min_length=1)
    precipitation: list[float | None] = Field(min_length=1)
    surface_pressure: list[float | None] = Field(min_length=1)
    wind_speed_10m: list[float | None] = Field(min_length=1)
    wind_direction_10m: list[float | None] = Field(min_length=1)
    shortwave_radiation: list[float | None] = Field(min_length=1)

    @field_validator("time")
    @classmethod
    def validar_orden(cls, valores: list[int]) -> list[int]:
        """Exige instantes estrictamente crecientes (sin duplicados)."""
        if any(posterior <= anterior for anterior, posterior in zip(valores, valores[1:])):
            raise ValueError("Los instantes deben ser estrictamente crecientes")
        return valores

    @model_validator(mode="after")
    def validar_longitudes(self) -> SerieHorariaMeteo:
        """Exige que todas las variables tengan un valor por instante."""
        for variable in VARIABLES_METEO:
            if len(getattr(self, variable)) != len(self.time):
                raise ValueError(f"'{variable}' no tiene la misma longitud que 'time'")
        return self


class RespuestaMeteo(BaseModel):
    """Respuesta de Open-Meteo (los metadatos que no se usan se ignoran)."""

    model_config = ConfigDict(frozen=True)

    hourly: SerieHorariaMeteo


class PeticionMeteo(_Contrato):
    """Parametros de una descarga meteorologica."""

    latitud: float = Field(ge=-90, le=90)
    longitud: float = Field(ge=-180, le=180)
    fecha_inicio: date
    fecha_fin: date

    @model_validator(mode="after")
    def validar_intervalo(self) -> PeticionMeteo:
        """Exige que la fecha final no sea anterior a la inicial."""
        if self.fecha_fin < self.fecha_inicio:
            raise ValueError("fecha_fin no puede ser anterior a fecha_inicio")
        return self


def validar_mediciones(df: pd.DataFrame) -> Iterator[MedicionNO2]:
    """Valida fila a fila la serie de NO2 sin cargar una lista en memoria.

    Args:
        df: Tabla con las columnas ``ESTACION``, ``fecha_hora`` y ``no2``.

    Yields:
        Una medicion validada por cada fila.

    Raises:
        pydantic.ValidationError: Si una fila incumple el contrato.
    """
    columnas = df.loc[:, ["ESTACION", "fecha_hora", "no2"]]
    for estacion, fecha_hora, no2 in columnas.itertuples(index=False, name=None):
        valor: Any = None if pd.isna(no2) else no2
        yield MedicionNO2(estacion=estacion, fecha_hora=fecha_hora, no2=valor)
