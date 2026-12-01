"""Configuracion central: rutas, semillas y parametros globales.

Evita numeros magicos repartidos por el codigo (code smell).
Los valores configurables se leen del entorno o del archivo ``.env``.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ: Path = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

DIR_DATOS: Path = RAIZ / "data"
DIR_INFORMES: Path = RAIZ / "reports"
DIR_MODELOS: Path = RAIZ / "models"
DIR_WEB_MODELO: Path = RAIZ / "web" / "modelo_tfjs"

RUTA_NO2_HORARIO: Path = DIR_DATOS / "processed" / "no2_madrid_horario.parquet"
RUTA_DATASET_COMPLETO: Path = DIR_DATOS / "processed" / "dataset_madrid_completo.parquet"

SEMILLA: int = 42

OPENMETEO_BASE_URL: str = os.getenv(
    "OPENMETEO_BASE_URL", "https://archive-api.open-meteo.com/v1/archive"
)
HTTP_TIMEOUT_SEGUNDOS: float = float(os.getenv("HTTP_TIMEOUT_SEGUNDOS", "30"))

# Resiliencia de la ingesta
HTTP_MAX_INTENTOS: int = 5
HTTP_ESPERA_BASE_SEGUNDOS: float = 1.0
HTTP_ESPERA_MAXIMA_SEGUNDOS: float = 30.0
HTTP_MAX_PETICIONES_SIMULTANEAS: int = 4
DIAS_POR_PETICION: int = 90

# Los ficheros del Ayuntamiento se interpretan en hora oficial de Madrid
ZONA_HORARIA_LOCAL: str = "Europe/Madrid"

# Madrid centro (coordenadas para la API meteorologica)
LATITUD_MADRID: float = 40.4168
LONGITUD_MADRID: float = -3.7038
