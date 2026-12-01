"""Entrenamiento con callbacks y evaluacion frente a la persistencia.

Uso:
    python -m src.modelos.entrenamiento
    python -m src.modelos.entrenamiento --epocas 1 --limite 5000   (prueba rapida)
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import keras

from src import config
from src.evaluacion import graficas, metricas
from src.modelos.arquitectura import Hiperparametros, construir_modelo
from src.modelos.datos import Subconjunto, cargar_tensores

SUFIJO_PRUEBA: str = "prueba"


@dataclass(frozen=True)
class Rutas:
    """Archivos de entrada y salida del entrenamiento.

    Attributes:
        tensores: Archivo ``.npz`` del ETL.
        escalador: JSON con la media y la escala del NO2.
        modelo: Archivo ``.keras`` con el mejor modelo.
        informes: Carpeta de metricas, historial y figuras.
    """

    tensores: Path = config.RUTA_TENSORES
    escalador: Path = config.RUTA_ESCALADOR
    modelo: Path = config.RUTA_MODELO
    informes: Path = config.DIR_INFORMES


def compilar(modelo: keras.Model) -> keras.Model:
    """Configura optimizador AdamW, perdida Huber y metrica MAE.

    Args:
        modelo: Modelo sin compilar.

    Returns:
        El mismo modelo compilado.
    """
    modelo.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=config.TASA_APRENDIZAJE,
            weight_decay=config.DECAIMIENTO_PESOS,
        ),
        loss=keras.losses.Huber(delta=config.HUBER_DELTA),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return modelo


def crear_callbacks(ruta_modelo: Path) -> list[keras.callbacks.Callback]:
    """Guardado del mejor modelo, reduccion de la tasa y parada temprana.

    Args:
        ruta_modelo: Destino del mejor modelo.

    Returns:
        Lista de callbacks que vigilan ``val_mae``.
    """
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ruta_modelo), monitor="val_mae", mode="min", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_mae",
            mode="min",
            factor=config.FACTOR_TASA,
            patience=config.PACIENCIA_TASA,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_mae",
            mode="min",
            patience=config.PACIENCIA_PARADA,
            restore_best_weights=True,
        ),
    ]


def entrenar(
    modelo: keras.Model,
    entrenamiento: Subconjunto,
    validacion: Subconjunto,
    ruta_modelo: Path,
    epocas: int = config.EPOCAS,
    lote: int = config.TAMANO_LOTE,
) -> dict[str, list[float]]:
    """Ajusta el modelo barajando los datos en cada epoca.

    Args:
        modelo: Modelo compilado.
        entrenamiento: Datos de ajuste.
        validacion: Datos que deciden la parada y el mejor modelo.
        ruta_modelo: Destino del mejor modelo.
        epocas: Numero maximo de epocas.
        lote: Tamano de lote.

    Returns:
        Historial por epoca de perdidas y metricas.
    """
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    historia = modelo.fit(
        entrenamiento.entradas,
        entrenamiento.objetivo,
        validation_data=(validacion.entradas, validacion.objetivo),
        epochs=epocas,
        batch_size=lote,
        shuffle=True,
        callbacks=crear_callbacks(ruta_modelo),
    )
    return {clave: [float(v) for v in valores] for clave, valores in historia.history.items()}


def evaluar(
    modelo: keras.Model, datos: Mapping[str, Subconjunto], rutas: Rutas
) -> dict[str, Any]:
    """Compara el modelo con la persistencia en validacion y test.

    Args:
        modelo: Modelo entrenado.
        datos: Subconjuntos cargados.
        rutas: De aqui se leen el escalador y la carpeta de figuras.

    Returns:
        Metricas por subconjunto.
    """
    media, escala = metricas.leer_escala_no2(rutas.escalador)
    resultado: dict[str, Any] = {}
    for nombre in ("val", "test"):
        subconjunto = datos[nombre]
        prediccion = modelo.predict(
            subconjunto.entradas, batch_size=config.TAMANO_LOTE_PREDICCION, verbose=0
        )
        base = metricas.persistencia(
            subconjunto.pasado, media, escala, subconjunto.objetivo.shape[1]
        )
        resultado[nombre] = {
            "modelo": metricas.errores(subconjunto.objetivo, prediccion),
            "persistencia": metricas.errores(subconjunto.objetivo, base),
        }
        if nombre == "test":
            figuras = rutas.informes / "figuras"
            graficas.guardar_mae_por_horizonte(
                resultado[nombre], figuras / "02_mae_por_horizonte.png"
            )
            graficas.guardar_serie(
                subconjunto.objetivo, prediccion, figuras / "03_serie_temporal_test.png"
            )
    return resultado


def ejecutar_entrenamiento(
    rutas: Rutas = Rutas(),
    epocas: int = config.EPOCAS,
    lote: int = config.TAMANO_LOTE,
    limite: int | None = None,
    hiper: Hiperparametros = Hiperparametros(),
) -> dict[str, Any]:
    """Flujo completo: semilla, carga, ajuste, evaluacion e informes.

    Args:
        rutas: Archivos de entrada y salida.
        epocas: Numero maximo de epocas.
        lote: Tamano de lote.
        limite: Maximo de muestras por subconjunto (pruebas rapidas).
        hiper: Hiperparametros de la red.

    Returns:
        Informe con diagnostico de sobreajuste y metricas.
    """
    keras.utils.set_random_seed(config.SEMILLA)
    datos = cargar_tensores(rutas.tensores, limite)
    entrenamiento = datos["train"]
    modelo = compilar(
        construir_modelo(
            entrenamiento.pasado.shape[1:], entrenamiento.futuro.shape[1:], hiper
        )
    )

    historial = entrenar(modelo, entrenamiento, datos["val"], rutas.modelo, epocas, lote)
    informe = {
        "muestras": {nombre: len(parte) for nombre, parte in datos.items()},
        "sobreajuste": metricas.diagnosticar_sobreajuste(historial),
        "metricas": evaluar(modelo, datos, rutas),
    }

    rutas.informes.mkdir(parents=True, exist_ok=True)
    for nombre, contenido in (("historial", historial), ("metricas", informe)):
        (rutas.informes / f"{nombre}.json").write_text(
            json.dumps(contenido, indent=2), encoding="utf-8"
        )
    graficas.guardar_curvas(historial, rutas.informes / "figuras" / "01_curvas.png")
    return informe


def interpretar_argumentos(argumentos: Sequence[str] | None = None) -> argparse.Namespace:
    """Lee las opciones de la linea de comandos.

    Args:
        argumentos: Lista de opciones; ``None`` usa las del sistema.

    Returns:
        Opciones interpretadas.
    """
    analizador = argparse.ArgumentParser(description="Entrena el predictor de NO2")
    analizador.add_argument("--epocas", type=int, default=config.EPOCAS)
    analizador.add_argument("--lote", type=int, default=config.TAMANO_LOTE)
    analizador.add_argument(
        "--limite", type=int, default=None, help="muestras por subconjunto (prueba rapida)"
    )
    return analizador.parse_args(argumentos)


def main(argumentos: Sequence[str] | None = None) -> None:
    """Punto de entrada. Una prueba con ``--limite`` no toca los resultados reales.

    Args:
        argumentos: Lista de opciones; ``None`` usa las del sistema.
    """
    opciones = interpretar_argumentos(argumentos)
    rutas = Rutas()
    if opciones.limite is not None:
        rutas = Rutas(
            modelo=config.DIR_MODELOS / f"{SUFIJO_PRUEBA}.keras",
            informes=config.DIR_MODELOS / SUFIJO_PRUEBA,
        )
    informe = ejecutar_entrenamiento(rutas, opciones.epocas, opciones.lote, opciones.limite)
    print(json.dumps(informe, indent=2))
    print(f"\nModelo en {rutas.modelo} e informes en {rutas.informes}")


if __name__ == "__main__":
    main()
