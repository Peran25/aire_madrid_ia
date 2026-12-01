"""Figuras de evaluacion del modelo (sin ventana grafica)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

HORAS_SERIE: int = 168
RESOLUCION: int = 150


def _guardar(figura: Figure, ruta: Path) -> None:
    """Guarda la figura creando la carpeta si falta."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.tight_layout()
    figura.savefig(ruta, dpi=RESOLUCION)


def guardar_curvas(historial: Mapping[str, Sequence[float]], ruta: Path) -> None:
    """Dibuja perdida y MAE de entrenamiento frente a validacion.

    Args:
        historial: Historial de Keras.
        ruta: Imagen de salida.
    """
    figura = Figure(figsize=(11, 4.5))
    ejes = figura.subplots(1, 2)
    for eje, clave, titulo in zip(ejes, ("loss", "mae"), ("Perdida Huber", "MAE (µg/m³)")):
        epocas = range(1, len(historial[clave]) + 1)
        eje.plot(epocas, historial[clave], marker="o", label="Entrenamiento")
        eje.plot(epocas, historial[f"val_{clave}"], marker="o", label="Validación")
        eje.set_title(titulo)
        eje.set_xlabel("Época")
        eje.legend()
    _guardar(figura, ruta)


def guardar_mae_por_horizonte(resultado: Mapping[str, Any], ruta: Path) -> None:
    """Compara el MAE del modelo y de la persistencia en cada horizonte.

    Args:
        resultado: Claves ``modelo`` y ``persistencia`` con ``mae_por_horizonte``.
        ruta: Imagen de salida.
    """
    figura = Figure(figsize=(9, 4.8))
    eje = figura.subplots()
    ancho = 0.36
    for desplazamiento, clave in ((-ancho / 2, "persistencia"), (ancho / 2, "modelo")):
        valores = resultado[clave]["mae_por_horizonte"]
        posiciones = np.arange(len(valores))
        barras = eje.bar(posiciones + desplazamiento, valores, ancho, label=clave.capitalize())
        eje.bar_label(barras, fmt="%.1f", fontsize=9)
        eje.set_xticks(posiciones, [f"t+{h + 1}h" for h in posiciones])
    eje.set_title("MAE en test por horizonte")
    eje.set_ylabel("MAE (µg/m³)")
    eje.legend()
    _guardar(figura, ruta)


def guardar_serie(
    real: NDArray[Any], prediccion: NDArray[Any], ruta: Path, horas: int = HORAS_SERIE
) -> None:
    """Dibuja las primeras horas de test: observado frente a predicho.

    Cada curva se desplaza segun su horizonte para comparar el mismo instante.

    Args:
        real: Forma ``(N, horizonte)``, ventanas consecutivas de una estacion.
        prediccion: Misma forma.
        ruta: Imagen de salida.
        horas: Numero de ventanas representadas.
    """
    figura = Figure(figsize=(13, 4.5))
    eje = figura.subplots()
    tramo = real[:horas, 0]
    eje.plot(np.arange(len(tramo)), tramo, color="black", label="Observado")
    for indice in (0, real.shape[1] - 1):
        valores = prediccion[:horas, indice]
        eje.plot(np.arange(len(valores)) + indice, valores, label=f"Predicho t+{indice + 1}h")
    eje.set_title("NO2 observado y predicho (inicio del periodo de test)")
    eje.set_xlabel("Horas")
    eje.set_ylabel("NO2 (µg/m³)")
    eje.legend()
    _guardar(figura, ruta)
