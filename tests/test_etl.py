"""Tests del ETL, las caracteristicas y el analisis.

Los valores de este archivo solo sirven para probar el codigo.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.procesamiento import analisis
from src.procesamiento import etl_pipeline as etl
from src.procesamiento import features_ventanas as fv
from src.procesamiento.estaciones import catalogo_estaciones


def _fila_cruda(estacion: int, magnitud: int = 8, dia: int = 1) -> dict[str, object]:
    """Fila en formato ancho: el valor de cada hora es su propio numero."""
    fila: dict[str, object] = {
        "ESTACION": estacion, "MAGNITUD": magnitud, "ANO": 2024, "MES": 1, "DIA": dia
    }
    for hora in range(1, 25):
        fila[f"H{hora:02d}"] = float(hora)
        fila[f"V{hora:02d}"] = "V"
    return fila


def _dataset(inicio: str, horas: int, estaciones: tuple[int, ...] = (4, 8)) -> pd.DataFrame:
    """Dataset combinado cuyo NO2 numera las horas."""
    partes = []
    for estacion in estaciones:
        fechas = pd.date_range(inicio, periods=horas, freq="1h")
        parte = pd.DataFrame({"ESTACION": estacion, "fecha_hora": fechas})
        parte["no2"] = np.arange(horas, dtype=float) + estacion
        parte["temperature_2m"] = np.linspace(0, 20, horas)
        parte["relative_humidity_2m"] = np.linspace(80, 40, horas)
        parte["precipitation"] = 0.0
        parte["surface_pressure"] = 940.0 + np.arange(horas) % 5
        parte["wind_speed_10m"] = 10.0
        parte["wind_direction_10m"] = 90.0
        parte["shortwave_radiation"] = np.arange(horas) % 24 * 10.0
        partes.append(parte)
    return pd.concat(partes, ignore_index=True)


@pytest.fixture(scope="session")
def dataset_tres_anios() -> pd.DataFrame:
    """Tres bloques de 80 horas, uno en cada periodo del reparto."""
    return pd.concat(
        [_dataset(inicio, 80) for inicio in ("2024-03-01", "2025-03-01", "2026-03-01")],
        ignore_index=True,
    )


@pytest.fixture(scope="session")
def carpeta_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Dos CSV crudos separados por punto y coma."""
    carpeta = tmp_path_factory.mktemp("raw")
    for dia in (1, 2):
        filas = [_fila_cruda(8, dia=dia), _fila_cruda(55, dia=dia), _fila_cruda(8, 1, dia)]
        pd.DataFrame(filas).to_csv(
            carpeta / f"dia{dia}.csv", sep=";", index=False, encoding="latin-1"
        )
    return carpeta


# ------------------------------------------------------------------------- ETL


def test_iterar_csv_sin_archivos(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(etl.iterar_csv(str(tmp_path / "*.csv")))


def test_iterar_csv_sin_columnas(tmp_path: Path) -> None:
    (tmp_path / "malo.csv").write_text("ESTACION;ANO\n8;2024\n", encoding="latin-1")

    with pytest.raises(ValueError, match="Faltan columnas"):
        list(etl.iterar_csv(str(tmp_path / "*.csv")))


def test_filtrar_no2_excluye_estacion_y_magnitud() -> None:
    crudo = pd.DataFrame([_fila_cruda(8), _fila_cruda(55), _fila_cruda(8, magnitud=1)])

    resultado = etl.filtrar_no2(crudo)

    assert resultado["ESTACION"].tolist() == [8]
    assert resultado["MAGNITUD"].tolist() == [8]


def test_contar_validaciones() -> None:
    fila = _fila_cruda(8)
    fila["V01"] = "N"
    recuento: defaultdict[int, Counter[str]] = defaultdict(Counter)

    etl.contar_validaciones(pd.DataFrame([fila]), recuento)

    assert recuento[8] == Counter({"V": 23, "N": 1})


def test_transformar_descarta_invalidos_y_situa_h24() -> None:
    fila = _fila_cruda(8)
    fila["V02"] = "N"
    fila["H03"] = "no numerico"

    resultado = etl.transformar_a_horario(pd.DataFrame([fila]))

    assert len(resultado) == 22
    assert resultado["fecha_hora"].iloc[0] == pd.Timestamp("2024-01-01 01:00")
    assert resultado["fecha_hora"].iloc[-1] == pd.Timestamp("2024-01-02 00:00")


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ([1, None, 3], [1, 2, 3]),
        ([1, None, None, None, 5], [1, 2, 3, 4, 5]),
        ([1, None, None, None, None, 6], [1, None, None, None, None, 6]),
        ([None, 2, None], [None, 2, None]),
        ([None, None], [None, None]),
        ([], []),
    ],
)
def test_interpolar_solo_huecos_cortos(
    entrada: list[float | None], esperado: list[float | None]
) -> None:
    serie = pd.Series(entrada, dtype="float64")

    resultado = etl.interpolar_huecos_cortos(serie, max_hueco=3)

    pd.testing.assert_series_equal(resultado, pd.Series(esperado, dtype="float64"))


def test_reindexar_crea_rejilla_por_estacion() -> None:
    datos = pd.DataFrame(
        {
            "ESTACION": [8, 8, 8, 4],
            "fecha_hora": pd.to_datetime(
                ["2024-01-01 01:00", "2024-01-01 03:00", "2024-01-01 03:00", "2024-01-01 01:00"]
            ),
            "no2": [10.0, 30.0, 99.0, 5.0],
        }
    )

    resultado = etl.reindexar_e_imputar(datos)

    assert resultado.loc[resultado["ESTACION"] == 8, "no2"].tolist() == [10.0, 20.0, 30.0]
    assert len(resultado) == 4


def test_ejecutar_etl_completo(
    carpeta_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    guardar = MagicMock()
    monkeypatch.setattr(pd.DataFrame, "to_parquet", guardar)
    informe = tmp_path / "calidad.json"

    resultado = etl.ejecutar_etl(
        str(carpeta_csv / "*.csv"), tmp_path / "salida.parquet", informe
    )

    assert resultado.shape == (48, 3)
    assert set(resultado["ESTACION"]) == {8}
    assert json.loads(informe.read_text(encoding="utf-8")) == {"8": {"V": 48}}
    guardar.assert_called_once()


# -------------------------------------------------------------- Caracteristicas


def test_crear_features_no_modifica_y_es_finito() -> None:
    datos = _dataset("2024-01-06", 30)
    original = datos.copy()

    resultado = fv.crear_features(datos)

    pd.testing.assert_frame_equal(datos, original)
    assert {"est_4", "est_8", "viento_u", "viento_v"} <= set(resultado.columns)
    assert "wind_direction_10m" not in resultado.columns
    assert np.isfinite(resultado.select_dtypes("number").to_numpy()).all()
    assert resultado["es_finde"].iloc[0] == 1.0  # 6 de enero de 2024: sabado
    np.testing.assert_allclose(resultado["viento_v"], 10.0)


def test_dividir_por_fecha_respeta_limites() -> None:
    datos = pd.DataFrame(
        {
            "fecha_hora": pd.to_datetime(
                ["2025-01-01 00:00", "2025-01-01 01:00", "2026-01-01 00:00", "2026-01-01 01:00"]
            )
        }
    )

    entrenamiento, validacion, test = fv.dividir_por_fecha(datos)

    assert (len(entrenamiento), len(validacion), len(test)) == (1, 2, 1)


def test_dividir_por_fecha_rechaza_subconjunto_vacio() -> None:
    with pytest.raises(ValueError):
        fv.dividir_por_fecha(_dataset("2024-01-01", 5))


def test_escalar_ajusta_solo_con_entrenamiento(dataset_tres_anios: pd.DataFrame) -> None:
    partes = fv.dividir_por_fecha(fv.crear_features(dataset_tres_anios))

    escaladas, escalador = fv.escalar(partes)

    np.testing.assert_allclose(escaladas[0]["no2"].mean(), 0, atol=1e-9)
    assert escalador.mean_[0] == pytest.approx(partes[0]["no2"].mean())
    np.testing.assert_allclose(escaladas[1][fv.OBJETIVO], partes[1]["no2"])


def _preparar_ventanas(datos: pd.DataFrame) -> pd.DataFrame:
    features = fv.crear_features(datos)
    features[fv.OBJETIVO] = features["no2"]
    return features


@pytest.mark.parametrize(
    ("horas", "esperadas"), [(0, 0), (5, 0), (6, 1), (10, 5)]
)
def test_numero_de_ventanas(horas: int, esperadas: int) -> None:
    datos = _preparar_ventanas(_dataset("2024-01-01", 10, estaciones=(8,))).head(horas)

    ventanas = fv.generar_ventanas(datos, ["no2"], ["no2"], ["est_8"], ventana=4, horizonte=2)

    assert ventanas.pasado.shape == (esperadas, 4, 1)
    assert ventanas.futuro.shape == (esperadas, 2, 1)
    assert ventanas.objetivo.shape == (esperadas, 2)


def test_ventanas_contienen_pasado_y_futuro_correctos() -> None:
    datos = _preparar_ventanas(_dataset("2024-01-01", 7))

    ventanas = fv.generar_ventanas(
        datos, ["no2"], ["temperature_2m"], ["est_4", "est_8"], ventana=4, horizonte=2
    )

    assert ventanas.pasado.shape == (4, 4, 1)
    assert ventanas.pasado[0, :, 0].tolist() == [4, 5, 6, 7]
    assert ventanas.objetivo[0].tolist() == [8, 9]
    assert ventanas.pasado[2, 0, 0] == 8  # primera ventana de la segunda estacion


@pytest.mark.parametrize("problema", ["nulo", "salto"])
def test_ventanas_descartan_nulos_y_saltos(problema: str) -> None:
    datos = _preparar_ventanas(_dataset("2024-01-01", 13, estaciones=(8,)))
    if problema == "nulo":
        datos.loc[6, ["no2", fv.OBJETIVO]] = np.nan
    else:
        datos = datos.drop(index=6)

    ventanas = fv.generar_ventanas(datos, ["no2"], ["no2"], ["est_8"], ventana=4, horizonte=2)

    # Solo caben ventanas enteras antes (1) o despues (1) de la fila problematica
    assert len(ventanas.pasado) == 2
    assert np.isfinite(ventanas.pasado).all()
    assert np.isfinite(ventanas.objetivo).all()


def test_preparar_datasets_genera_tensores_y_escalador(
    dataset_tres_anios: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pd, "read_parquet", MagicMock(return_value=dataset_tres_anios))
    salida, escalador = tmp_path / "t.npz", tmp_path / "escalador.json"

    tensores = fv.preparar_datasets(tmp_path / "x.parquet", salida, escalador)

    assert tensores["Xp_train"].shape == (102, 24, 18)  # 9 + 7 + 2 estaciones
    assert tensores["Xf_val"].shape == (102, 6, 15)
    assert tensores["y_test"].shape == (102, 6)
    with np.load(salida) as guardado:
        assert set(guardado.files) == set(tensores)
    parametros = json.loads(escalador.read_text(encoding="utf-8"))
    assert parametros["cols_estacion"] == ["est_4", "est_8"]
    assert parametros["estaciones_info"][1]["nombre"] == "Escuelas Aguirre"
    assert len(parametros["mean"]) == len(parametros["cols_continuas"]) == 9


def test_preparar_datasets_es_determinista(
    dataset_tres_anios: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pd, "read_parquet", MagicMock(return_value=dataset_tres_anios))
    rutas = (tmp_path / "x.parquet", tmp_path / "t.npz", tmp_path / "e.json")

    primero = fv.preparar_datasets(*rutas)
    segundo = fv.preparar_datasets(*rutas)

    for clave, tensor in primero.items():
        np.testing.assert_array_equal(tensor, segundo[clave])


# -------------------------------------------------------------------- Analisis


def test_catalogo_estaciones_unico_y_categorico() -> None:
    catalogo = catalogo_estaciones()

    assert catalogo["ESTACION"].is_unique
    assert catalogo["nombre"].dtype == "category"


def test_resumen_agrupa_por_estacion_y_hora() -> None:
    resumen = analisis.resumen_por_estacion_y_hora(_dataset("2024-01-01", 48))

    assert len(resumen) == 48
    assert resumen["mediciones"].eq(2).all()
    assert resumen["nombre"].notna().all()


def test_pca_varianza_suma_uno() -> None:
    base = np.arange(20, dtype=float)
    matriz = np.column_stack([base, 2 * base, np.ones(20)])

    varianza, componentes = analisis.pca(matriz)

    assert varianza.sum() == pytest.approx(1)
    assert varianza[0] == pytest.approx(1)
    assert componentes.shape == (3, 3)


@pytest.mark.parametrize(
    "matriz",
    [np.empty((0, 2)), np.ones((1, 2)), np.array([[1.0, np.nan], [2.0, 3.0]]),
     np.ones((4, 2)), np.arange(4.0)],
)
def test_pca_rechaza_entradas_invalidas(matriz: np.ndarray) -> None:
    with pytest.raises(ValueError):
        analisis.pca(matriz)


@pytest.mark.parametrize(
    ("valores", "esperado"),
    [([], []), ([1.0], []), ([1.0, 3.0], [2.0]), ([1.0, 3.0, 5.0], [2.0, 4.0])],
)
def test_media_movil(valores: list[float], esperado: list[float]) -> None:
    assert list(analisis.media_movil(valores, 2)) == esperado


def test_media_movil_rechaza_ventana_cero() -> None:
    with pytest.raises(ValueError):
        list(analisis.media_movil([1.0], 0))


def test_ejecutar_analisis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datos = _dataset("2024-01-01", 240)
    guardar = MagicMock()
    monkeypatch.setattr(pd, "read_parquet", MagicMock(return_value=datos))
    monkeypatch.setattr(pd.DataFrame, "to_parquet", guardar)
    informe = tmp_path / "analisis.json"

    analisis.ejecutar_analisis(tmp_path / "x.parquet", informe, tmp_path / "m.parquet")

    contenido = json.loads(informe.read_text(encoding="utf-8"))
    assert sum(contenido["pca_meteorologia"]["varianza_explicada"]) == pytest.approx(1, abs=1e-3)
    assert len(contenido["por_estacion_y_hora"]) == 48
    assert len(analisis.crear_muestra(datos)) == 168  # 7 dias de la estacion 8
    guardar.assert_called_once()
