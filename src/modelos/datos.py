"""Carga y comprobacion de los tensores generados por el ETL."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

NOMBRES_SUBCONJUNTOS: tuple[str, str, str] = ("train", "val", "test")
Matriz = NDArray[np.float32]


@dataclass(frozen=True)
class Subconjunto:
    """Entradas y objetivo de un subconjunto.

    Attributes:
        pasado: Forma ``(N, ventana, variables_pasado)``.
        futuro: Forma ``(N, horizonte, variables_futuro)``.
        objetivo: Forma ``(N, horizonte)``.
    """

    pasado: Matriz
    futuro: Matriz
    objetivo: Matriz

    def __post_init__(self) -> None:
        """Comprueba dimensiones, numero de muestras y valores finitos."""
        tensores = (self.pasado, self.futuro, self.objetivo)
        if [t.ndim for t in tensores] != [3, 3, 2]:
            raise ValueError("Se esperaban tensores de 3, 3 y 2 dimensiones")
        if len({len(t) for t in tensores}) != 1 or len(self.objetivo) == 0:
            raise ValueError("Los tensores deben tener el mismo numero de muestras (> 0)")
        if self.futuro.shape[1] != self.objetivo.shape[1]:
            raise ValueError("El horizonte de futuro y objetivo no coincide")
        if not all(np.isfinite(t).all() for t in tensores):
            raise ValueError("Hay valores NaN o infinitos en los tensores")

    def __len__(self) -> int:
        """Numero de muestras."""
        return len(self.objetivo)

    @property
    def entradas(self) -> list[Matriz]:
        """Entradas en el orden que espera el modelo."""
        return [self.pasado, self.futuro]


def reducir(datos: Subconjunto, limite: int | None) -> Subconjunto:
    """Toma como mucho ``limite`` muestras repartidas por todo el subconjunto.

    Args:
        datos: Subconjunto completo.
        limite: Maximo de muestras; ``None`` para no reducir.

    Returns:
        El mismo objeto o una copia reducida.

    Raises:
        ValueError: Si el limite no es positivo.
    """
    if limite is not None and limite < 1:
        raise ValueError("El limite debe ser positivo")
    if limite is None or limite >= len(datos):
        return datos
    indices = np.linspace(0, len(datos) - 1, limite).astype(np.int64)
    return Subconjunto(datos.pasado[indices], datos.futuro[indices], datos.objetivo[indices])


def cargar_tensores(ruta: Path, limite: int | None = None) -> Mapping[str, Subconjunto]:
    """Carga los tres subconjuntos desde el archivo ``.npz``.

    Args:
        ruta: Archivo generado por ``features_ventanas``.
        limite: Maximo de muestras por subconjunto (para pruebas rapidas).

    Returns:
        Diccionario con las claves ``train``, ``val`` y ``test``.
    """
    with np.load(ruta) as archivo:
        return {
            nombre: reducir(
                Subconjunto(
                    archivo[f"Xp_{nombre}"], archivo[f"Xf_{nombre}"], archivo[f"y_{nombre}"]
                ),
                limite,
            )
            for nombre in NOMBRES_SUBCONJUNTOS
        }
