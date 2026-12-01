"""Catalogo de estaciones de calidad del aire de Madrid usadas en el proyecto."""
from __future__ import annotations

import pandas as pd

NOMBRES_ESTACIONES: dict[int, str] = {
    4: "Plaza de España",
    8: "Escuelas Aguirre",
    11: "Avda. Ramón y Cajal",
    16: "Arturo Soria",
    17: "Villaverde",
    18: "Farolillo",
    24: "Casa de Campo",
    27: "Barajas Pueblo",
    35: "Plaza del Carmen",
    36: "Moratalaz",
    38: "Cuatro Caminos",
    39: "Barrio del Pilar",
    40: "Vallecas",
    47: "Méndez Álvaro",
    48: "Castellana",
    49: "Parque del Retiro",
    50: "Plaza Castilla",
    54: "Ensanche de Vallecas",
    55: "Urb. Embajada",
    56: "Plaza Elíptica",
    57: "Sanchinarro",
    58: "El Pardo",
    59: "Juan Carlos I",
    60: "Tres Olivos",
}


def catalogo_estaciones() -> pd.DataFrame:
    """Devuelve el catalogo como tabla para cruzarlo con las mediciones.

    Returns:
        Tabla con las columnas ``ESTACION`` y ``nombre`` (categorica).
    """
    tabla = pd.DataFrame(
        {"ESTACION": list(NOMBRES_ESTACIONES), "nombre": list(NOMBRES_ESTACIONES.values())}
    )
    return tabla.astype({"ESTACION": "int64", "nombre": "category"})
