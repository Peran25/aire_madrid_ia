"""Entrenamiento y evaluación de red GRU v2 en Keras 3 (pasado + futuro conocido)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def construir_modelo_gru_v2(
    ventana_pasado: int,
    num_features_pasado: int,
    horizonte: int,
    num_features_futuro: int,
    hidden_size: int = 96,
    dropout: float = 0.35,
) -> keras.Model:
    """Arquitectura GRU v2 de doble entrada compatible con Keras 3 y TF.js."""
    entrada_pasado = keras.Input(
        shape=(ventana_pasado, num_features_pasado), name="entrada_pasado"
    )
    entrada_futuro = keras.Input(
        shape=(horizonte, num_features_futuro), name="entrada_futuro"
    )

    x = layers.GRU(hidden_size, return_sequences=True, dropout=dropout)(entrada_pasado)
    x = layers.GRU(hidden_size, return_sequences=False)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(dropout)(x)

    futuro_plano = layers.Flatten()(entrada_futuro)
    combinado = layers.Concatenate()([x, futuro_plano])

    h = layers.Dense(96, activation="relu")(combinado)
    h = layers.Dropout(dropout * 0.5)(h)
    salida = layers.Dense(horizonte, name="prediccion_no2")(h)

    modelo = keras.Model(
        inputs=[entrada_pasado, entrada_futuro],
        outputs=salida,
        name="predictor_no2_gru_v2",
    )
    modelo.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-3),
        loss=keras.losses.Huber(delta=15.0),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return modelo


def entrenar_keras_v2(
    ruta_tensores: str = "data/processed/tensores_no2_v2.npz",
    ruta_modelo: str = "models/mejor_gru_no2_v2.keras",
    epochs: int = 25,
    batch_size: int = 256,
) -> keras.Model:
    """Entrena el modelo v2 en Keras 3 y reporta métricas por horizonte en Test."""
    datos = np.load(ruta_tensores)
    Xp_tr, Xf_tr, y_tr = datos["Xp_train"], datos["Xf_train"], datos["y_train"]
    Xp_va, Xf_va, y_va = datos["Xp_val"], datos["Xf_val"], datos["y_val"]
    Xp_te, Xf_te, y_te = datos["Xp_test"], datos["Xf_test"], datos["y_test"]

    Path(ruta_modelo).parent.mkdir(parents=True, exist_ok=True)

    modelo = construir_modelo_gru_v2(
        ventana_pasado=Xp_tr.shape[1],
        num_features_pasado=Xp_tr.shape[2],
        horizonte=y_tr.shape[1],
        num_features_futuro=Xf_tr.shape[2],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=ruta_modelo,
            monitor="val_mae",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_mae",
            factor=0.5,
            patience=2,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_mae",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    modelo.fit(
        [Xp_tr, Xf_tr],
        y_tr,
        validation_data=([Xp_va, Xf_va], y_va),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    preds_test = modelo.predict([Xp_te, Xf_te], batch_size=512, verbose=0)
    mae_test = np.mean(np.abs(y_te - preds_test))
    rmse_test = np.sqrt(np.mean((y_te - preds_test) ** 2))
    print(f"\n[Modelo GRU v2 Keras] Test MAE global: {mae_test:.2f} µg/m³ | RMSE: {rmse_test:.2f} µg/m³")

    for h in range(y_te.shape[1]):
        mae_h = np.mean(np.abs(y_te[:, h] - preds_test[:, h]))
        print(f"  Horizonte t+{h+1}h -> MAE: {mae_h:.2f} µg/m³")

    return modelo


if __name__ == "__main__":
    entrenar_keras_v2()