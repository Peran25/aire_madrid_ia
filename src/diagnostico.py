"""Diagnostico del entorno: aceleracion por hardware y versiones de librerias.

Uso:
    python -m src.diagnostico
"""
from __future__ import annotations

import importlib.metadata as metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any

from src.config import DIR_INFORMES

PAQUETES_PRINCIPALES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic",
    "httpx",
    "tenacity",
    "tensorflow",
    "keras",
    "scikit-learn",
    "pytest",
    "pytest-cov",
    "mypy",
)


def obtener_versiones(
    paquetes: tuple[str, ...] = PAQUETES_PRINCIPALES,
) -> dict[str, str]:
    """Obtiene la version instalada de cada paquete.

    Args:
        paquetes: Nombres de distribucion de los paquetes a consultar.

    Returns:
        Diccionario nombre -> version, o "no instalado" si falta.
    """
    versiones: dict[str, str] = {}
    for nombre in paquetes:
        try:
            versiones[nombre] = metadata.version(nombre)
        except metadata.PackageNotFoundError:
            versiones[nombre] = "no instalado"
    return versiones


def _detectar_torch() -> dict[str, bool]:
    """Comprueba CUDA y MPS a traves de PyTorch, si esta instalado."""
    try:
        import torch
    except ImportError:
        return {"cuda": False, "mps": False}
    return {
        "cuda": bool(torch.cuda.is_available()),
        "mps": bool(torch.backends.mps.is_available()),
    }


def _detectar_gpus_tensorflow() -> list[str]:
    """Lista las GPUs que ve TensorFlow, si esta instalado."""
    try:
        import tensorflow as tf
    except ImportError:
        return []
    return [d.name for d in tf.config.list_physical_devices("GPU")]


def detectar_aceleracion() -> dict[str, Any]:
    """Detecta la aceleracion por hardware disponible.

    Returns:
        Diccionario con las claves ``cuda`` (bool), ``mps`` (bool) y
        ``gpus_tensorflow`` (lista de nombres de dispositivo).
    """
    info: dict[str, Any] = dict(_detectar_torch())
    info["gpus_tensorflow"] = _detectar_gpus_tensorflow()
    return info


def elegir_dispositivo(info: dict[str, Any]) -> str:
    """Decide el dispositivo de computo a partir del diagnostico.

    Args:
        info: Resultado de :func:`detectar_aceleracion`.

    Returns:
        Uno de ``"cuda"``, ``"mps"``, ``"gpu"`` o ``"cpu"``.
    """
    if info.get("cuda"):
        return "cuda"
    if info.get("mps"):
        return "mps"
    if info.get("gpus_tensorflow"):
        return "gpu"
    return "cpu"


def construir_informe() -> dict[str, Any]:
    """Reune sistema, aceleracion y versiones en un unico informe."""
    aceleracion = detectar_aceleracion()
    return {
        "python": sys.version.split()[0],
        "sistema": platform.platform(),
        "aceleracion": aceleracion,
        "dispositivo": elegir_dispositivo(aceleracion),
        "versiones": obtener_versiones(),
    }


def exportar_informe(informe: dict[str, Any], ruta: Path) -> None:
    """Escribe el informe en formato JSON.

    Args:
        informe: Informe generado por :func:`construir_informe`.
        ruta: Archivo de destino. Se crean los directorios que falten.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Punto de entrada: muestra el informe y lo guarda en reports/."""
    informe = construir_informe()
    print(json.dumps(informe, indent=2, ensure_ascii=False))
    destino = DIR_INFORMES / "entorno.json"
    exportar_informe(informe, destino)
    print(f"\nInforme guardado en {destino}")


if __name__ == "__main__":
    main()
