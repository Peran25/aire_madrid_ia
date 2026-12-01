"""Metricas de error, linea base de persistencia y diagnostico de sobreajuste."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Diferencia relativa a partir de la cual se avisa de posible sobreajuste
UMBRAL_BRECHA: float = 0.10


def errores(real: NDArray[Any], prediccion: NDArray[Any]) -> dict[str, Any]:
    """Calcula MAE y RMSE globales y por horizonte.

    Args:
        real: Valores observados, forma ``(N, horizonte)``.
        prediccion: Valores predichos con la misma forma.

    Returns:
        Claves ``mae``, ``rmse``, ``mae_por_horizonte`` y ``rmse_por_horizonte``.

    Raises:
        ValueError: Si las formas no coinciden, estan vacias o hay NaN o Inf.
    """
    if real.shape != prediccion.shape or real.ndim != 2 or real.size == 0:
        raise ValueError(f"Formas incompatibles: {real.shape} y {prediccion.shape}")
    diferencia = real.astype(np.float64) - prediccion.astype(np.float64)
    if not np.isfinite(diferencia).all():
        raise ValueError("Hay valores NaN o infinitos")
    return {
        "mae": float(np.abs(diferencia).mean()),
        "rmse": float(np.sqrt(np.square(diferencia).mean())),
        "mae_por_horizonte": np.abs(diferencia).mean(axis=0).tolist(),
        "rmse_por_horizonte": np.sqrt(np.square(diferencia).mean(axis=0)).tolist(),
    }


def persistencia(
    pasado: NDArray[np.float32], media: float, escala: float, horizonte: int
) -> NDArray[np.float32]:
    """Linea base: las proximas horas repiten el ultimo NO2 observado.

    Args:
        pasado: Forma ``(N, ventana, variables)``; la variable 0 es el NO2 escalado.
        media: Media del NO2 en entrenamiento.
        escala: Desviacion tipica del NO2 en entrenamiento.
        horizonte: Horas que se predicen.

    Returns:
        Predicciones con forma ``(N, horizonte)``.
    """
    ultimo = pasado[:, -1, 0] * escala + media
    return np.repeat(ultimo[:, None], horizonte, axis=1).astype(np.float32)


def leer_escala_no2(ruta: Path) -> tuple[float, float]:
    """Lee la media y la escala del NO2 del archivo del escalador.

    Args:
        ruta: JSON generado por ``features_ventanas``.

    Returns:
        Par ``(media, escala)``.

    Raises:
        ValueError: Si la primera variable continua no es ``no2``.
    """
    parametros = json.loads(ruta.read_text(encoding="utf-8"))
    if parametros["cols_continuas"][0] != "no2":
        raise ValueError("La primera variable continua debe ser 'no2'")
    return float(parametros["mean"][0]), float(parametros["scale"][0])


def diagnosticar_sobreajuste(historial: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Compara las perdidas en la mejor epoca y la evolucion posterior.

    La perdida de entrenamiento se mide con dropout activo, asi que puede ser
    mayor que la de validacion sin que exista ningun problema.

    Args:
        historial: Historial de Keras con ``loss``, ``val_loss`` y ``val_mae``.

    Returns:
        Mejor epoca, perdidas, brecha relativa y aviso de posible sobreajuste.

    Raises:
        ValueError: Si el historial esta vacio.
    """
    if not historial.get("val_mae"):
        raise ValueError("El historial esta vacio")
    mejor = int(np.argmin(historial["val_mae"]))
    perdida = float(historial["loss"][mejor])
    validacion = float(historial["val_loss"][mejor])
    brecha = (validacion - perdida) / perdida if perdida else 0.0
    return {
        "mejor_epoca": mejor + 1,
        "epocas_ejecutadas": len(historial["val_mae"]),
        "loss": perdida,
        "val_loss": validacion,
        "brecha_relativa": brecha,
        "posible_sobreajuste": brecha > UMBRAL_BRECHA,
    }
