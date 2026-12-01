"""Arquitectura GRU de doble entrada en Keras 3 (Functional API)."""
from __future__ import annotations

from dataclasses import dataclass

import keras
from keras import layers


@dataclass(frozen=True)
class Hiperparametros:
    """Tamano y regularizacion de la red.

    Attributes:
        unidades_gru: Neuronas de cada capa GRU.
        unidades_densas: Neuronas de la capa densa de la cabeza.
        dropout: Proporcion de desactivacion en la parte recurrente.
    """

    unidades_gru: int = 96
    unidades_densas: int = 96
    dropout: float = 0.35


def construir_modelo(
    forma_pasado: tuple[int, int],
    forma_futuro: tuple[int, int],
    hiper: Hiperparametros = Hiperparametros(),
) -> keras.Model:
    """Construye la red sin compilar.

    Dos capas GRU resumen el historico. Ese resumen se concatena con la
    meteorologia y el calendario del horizonte y una cabeza densa predice las
    horas futuras de una sola vez.

    Args:
        forma_pasado: ``(ventana, variables_pasado)``.
        forma_futuro: ``(horizonte, variables_futuro)``.
        hiper: Hiperparametros de la red.

    Returns:
        Modelo con entradas ``(N, ventana, Vp)`` y ``(N, horizonte, Vf)`` y
        salida ``(N, horizonte)`` en microgramos por metro cubico.
    """
    entrada_pasado = keras.Input(shape=forma_pasado, name="entrada_pasado")
    entrada_futuro = keras.Input(shape=forma_futuro, name="entrada_futuro")
    horizonte = forma_futuro[0]

    contexto = layers.GRU(hiper.unidades_gru, return_sequences=True, dropout=hiper.dropout)(
        entrada_pasado
    )
    contexto = layers.GRU(hiper.unidades_gru)(contexto)
    contexto = layers.LayerNormalization()(contexto)
    contexto = layers.Dropout(hiper.dropout)(contexto)

    futuro_plano = layers.Flatten()(entrada_futuro)
    combinado = layers.Concatenate()([contexto, futuro_plano])

    oculta = layers.Dense(hiper.unidades_densas, activation="relu")(combinado)
    oculta = layers.BatchNormalization()(oculta)
    oculta = layers.Dropout(hiper.dropout / 2)(oculta)
    salida = layers.Dense(horizonte, name="prediccion_no2")(oculta)

    return keras.Model(
        inputs=[entrada_pasado, entrada_futuro],
        outputs=salida,
        name="predictor_no2_gru_v2",
    )
