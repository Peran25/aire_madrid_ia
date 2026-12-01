"""Tests del diagnostico de entorno (patron Arrange-Act-Assert)."""
from __future__ import annotations

import importlib.metadata as metadata
import json
from pathlib import Path
from typing import Any

import pytest

from src import diagnostico


@pytest.mark.parametrize(
    ("info", "esperado"),
    [
        ({"cuda": True, "mps": False, "gpus_tensorflow": []}, "cuda"),
        ({"cuda": False, "mps": True, "gpus_tensorflow": []}, "mps"),
        ({"cuda": False, "mps": False, "gpus_tensorflow": ["GPU:0"]}, "gpu"),
        ({"cuda": False, "mps": False, "gpus_tensorflow": []}, "cpu"),
        ({}, "cpu"),
    ],
)
def test_elegir_dispositivo(info: dict[str, Any], esperado: str) -> None:
    # Act
    resultado = diagnostico.elegir_dispositivo(info)
    # Assert
    assert resultado == esperado


def test_obtener_versiones_paquete_ausente(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    def falso(_nombre: str) -> str:
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(diagnostico.metadata, "version", falso)
    # Act
    versiones = diagnostico.obtener_versiones(("paquete_inexistente",))
    # Assert
    assert versiones == {"paquete_inexistente": "no instalado"}


def test_obtener_versiones_paquete_presente() -> None:
    versiones = diagnostico.obtener_versiones(("pytest",))
    assert versiones["pytest"] != "no instalado"


def test_exportar_informe_crea_json(tmp_path: Path) -> None:
    # Arrange
    ruta = tmp_path / "sub" / "entorno.json"
    informe = {"python": "3.11", "dispositivo": "cpu"}
    # Act
    diagnostico.exportar_informe(informe, ruta)
    # Assert
    assert json.loads(ruta.read_text(encoding="utf-8")) == informe


def test_construir_informe_tiene_claves() -> None:
    informe = diagnostico.construir_informe()
    assert {"python", "sistema", "aceleracion", "dispositivo", "versiones"} <= informe.keys()
    assert informe["dispositivo"] in {"cuda", "mps", "gpu", "cpu"}


def test_main_escribe_informe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(diagnostico, "DIR_INFORMES", tmp_path)
    diagnostico.main()
    assert (tmp_path / "entorno.json").exists()
    assert "Informe guardado" in capsys.readouterr().out
