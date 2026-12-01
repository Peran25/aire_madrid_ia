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

PATRON_CSV_CRUDOS: str = str(DIR_DATOS / "raw" / "**" / "*.csv")
RUTA_TENSORES: Path = DIR_DATOS / "processed" / "tensores_no2_v2.npz"
RUTA_ESCALADOR: Path = DIR_DATOS / "processed" / "scaler_params.json"
RUTA_MUESTRA: Path = DIR_DATOS / "sample_data.parquet"
RUTA_DATOS_WEB: Path = RAIZ / "web" / "data" / "ventanas_reales.json"

SEMILLA: int = 42

# ETL
MAGNITUD_NO2: int = 8
MAX_HUECO_HORAS: int = 3
# La estacion 55 no tiene datos desde 2025: no se puede validar ni probar
ESTACIONES_EXCLUIDAS: frozenset[int] = frozenset({55})

# Reparto temporal (las marcas indican el final de cada hora medida)
INICIO_VALIDACION: str = "2025-01-01 01:00"
INICIO_TEST: str = "2026-01-01 01:00"
VENTANA_PASADO_HORAS: int = 24
HORIZONTE_HORAS: int = 6

# Entrenamiento
RUTA_MODELO: Path = DIR_MODELOS / "mejor_gru_no2_v2.keras"
EPOCAS: int = 25
TAMANO_LOTE: int = 256
TAMANO_LOTE_PREDICCION: int = 512
TASA_APRENDIZAJE: float = 1e-3
DECAIMIENTO_PESOS: float = 1e-3
HUBER_DELTA: float = 15.0  # amplio para no aplanar los picos de NO2
PACIENCIA_PARADA: int = 5
PACIENCIA_TASA: int = 2
FACTOR_TASA: float = 0.5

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
