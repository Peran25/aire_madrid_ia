"""Entrenamiento y evaluación de red GRU en Keras 3 para predicción de NO2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def construir_modelo_gru(
    ventana_pasado: int,
    num_features: int,
    horizonte: int = 6,
) -> keras.Model:
    """Construye una arquitectura GRU multicapa compatible con Keras 3 y TF.js."""
    entradas = keras.Input(shape=(ventana_pasado, num_features), name="secuencia_entrada")

    x = layers.GRU(128, return_sequences=True)(entradas)
    x = layers.Dropout(0.2)(x)
    x = layers.GRU(64, return_sequences=False)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(64, activation="relu")(x)
    salidas = layers.Dense(horizonte, name="prediccion_no2")(x)

    modelo = keras.Model(inputs=entradas, outputs=salidas, name="predictor_no2_gru")
    modelo.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=keras.losses.Huber(delta=5.0),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return modelo


def entrenar_keras(
    ruta_tensores: str = "data/processed/tensores_no2.npz",
    ruta_modelo: str = "models/mejor_gru_no2.keras",
    epochs: int = 25,
    batch_size: int = 256,
) -> keras.Model:
    """Entrena el modelo GRU en Keras 3, evalúa baseline y reporta MAE/RMSE."""
    datos = np.load(ruta_tensores)
    X_train, y_train = datos["X_train"], datos["y_train"]
    X_val, y_val = datos["X_val"], datos["y_val"]
    X_test, y_test = datos["X_test"], datos["y_test"]

    # Baseline de persistencia en test
    no2_std = float(np.std(y_train[:, 0]))
    no2_mean = float(np.mean(y_train[:, 0]))
    ultimo_no2 = X_test[:, -1, 0] * no2_std + no2_mean
    pred_pers = np.repeat(ultimo_no2[:, None], y_test.shape[1], axis=1)
    mae_pers = np.mean(np.abs(y_test - pred_pers))
    rmse_pers = np.sqrt(np.mean((y_test - pred_pers) ** 2))
    print(f"[Baseline Persistencia] Test MAE: {mae_pers:.2f} µg/m³ | RMSE: {rmse_pers:.2f} µg/m³")

    Path(ruta_modelo).parent.mkdir(parents=True, exist_ok=True)

    modelo = construir_modelo_gru(
        ventana_pasado=X_train.shape[1],
        num_features=X_train.shape[2],
        horizonte=y_train.shape[1],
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
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluación final sobre Test
    preds_test = modelo.predict(X_test, batch_size=512, verbose=0)
    mae_test = np.mean(np.abs(y_test - preds_test))
    rmse_test = np.sqrt(np.mean((y_test - preds_test) ** 2))
    print(f"\n[Modelo GRU Keras] Test MAE global: {mae_test:.2f} µg/m³ | RMSE: {rmse_test:.2f} µg/m³")

    for h in range(y_test.shape[1]):
        mae_h = np.mean(np.abs(y_test[:, h] - preds_test[:, h]))
        print(f"  Horizonte t+{h+1}h -> MAE: {mae_h:.2f} µg/m³")

    return modelo