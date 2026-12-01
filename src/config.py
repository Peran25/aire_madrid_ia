"""Configuracion central: rutas, semillas y parametros globales.

Evita numeros magicos repartidos por el codigo (code smell).
"""
from __future__ import annotations

import os
from pathlib import Path

RAIZ: Path = Path(__file__).resolve().parent.parent
DIR_DATOS: Path = RAIZ / "data"
DIR_INFORMES: Path = RAIZ / "reports"
DIR_MODELOS: Path = RAIZ / "models"
DIR_WEB_MODELO: Path = RAIZ / "web" / "modelo_tfjs"

SEMILLA: int = 42

OPENMETEO_BASE_URL: str = os.getenv(
    "OPENMETEO_BASE_URL", "https://archive-api.open-meteo.com/v1/archive"
)
HTTP_TIMEOUT_SEGUNDOS: float = float(os.getenv("HTTP_TIMEOUT_SEGUNDOS", "30"))

# Madrid centro (coordenadas para la API meteorologica)
LATITUD_MADRID: float = 40.4168
LONGITUD_MADRID: float = -3.7038
