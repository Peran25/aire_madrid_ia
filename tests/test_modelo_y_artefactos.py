import json
from pathlib import Path
import numpy as np
import pytest
import tensorflow as tf


def test_clonar_arquitectura_gru_v2() -> None:
    pytest.importorskip("tf_keras")
    from src.modelos.exportar_tfjs import clonar_arquitectura_a_tf_keras, transferir_pesos

    inp_pasado = tf.keras.Input(shape=(24, 40), name="input_pasado")
    inp_futuro = tf.keras.Input(shape=(6, 15), name="input_futuro")

    x1 = tf.keras.layers.GRU(16, return_sequences=True, name="gru_1")(inp_pasado)
    x1 = tf.keras.layers.LayerNormalization(name="ln_1")(x1)
    x1 = tf.keras.layers.Dropout(0.1, name="drop_1")(x1)
    x1 = tf.keras.layers.GRU(8, name="gru_2")(x1)

    x2 = tf.keras.layers.Flatten(name="flat_futuro")(inp_futuro)
    x2 = tf.keras.layers.Dense(8, activation="relu", name="dense_futuro")(x2)
    x2 = tf.keras.layers.BatchNormalization(name="bn_futuro")(x2)

    concat = tf.keras.layers.Concatenate(name="concat")([x1, x2])
    salida = tf.keras.layers.Dense(6, name="salida_no2")(concat)

    modelo_k3 = tf.keras.Model(inputs=[inp_pasado, inp_futuro], outputs=salida, name="test_gru")
    modelo_tf = clonar_arquitectura_a_tf_keras(modelo_k3)
    transferir_pesos(modelo_k3, modelo_tf)
    assert not modelo_tf.get_layer("ln_1")._fused  # evita NaN en TensorFlow.js

    rng = np.random.default_rng(123)
    xp = rng.standard_normal((2, 24, 40)).astype(np.float32)
    xf = rng.standard_normal((2, 6, 15)).astype(np.float32)

    diff = float(np.max(np.abs(
        modelo_k3.predict([xp, xf], verbose=0) - modelo_tf.predict([xp, xf], verbose=0)
    )))
    assert diff < 1e-5


def test_artefactos_web_tfjs_existen_y_son_validos() -> None:
    ruta_web = Path("web/modelo_tfjs")
    model_json = ruta_web / "model.json"
    scaler_json = ruta_web / "scaler_params.json"

    assert model_json.exists(), "Falta web/modelo_tfjs/model.json"
    assert scaler_json.exists(), "Falta web/modelo_tfjs/scaler_params.json"

    datos_modelo = json.loads(model_json.read_text(encoding="utf-8"))
    assert datos_modelo["format"] == "graph-model"

    # Cada fragmento de pesos que declara el model.json debe existir (su numero depende del exportador)
    fragmentos = [ruta for grupo in datos_modelo["weightsManifest"] for ruta in grupo["paths"]]
    assert fragmentos
    for fragmento in fragmentos:
        assert (ruta_web / fragmento).exists(), f"Falta web/modelo_tfjs/{fragmento}"

    datos_scaler = json.loads(scaler_json.read_text(encoding="utf-8"))
    estaciones = datos_scaler["cols_estacion"]
    assert [e["col"] for e in datos_scaler["estaciones_info"]] == estaciones
    assert len(datos_scaler["mean"]) == len(datos_scaler["cols_continuas"])

    # FusedBatchNormV3 sin media/varianza (LayerNormalization fusionada) da NaN en TensorFlow.js
    operaciones = {nodo["op"] for nodo in datos_modelo["modelTopology"]["node"]}
    assert "FusedBatchNormV3" not in operaciones, "Reexporta el modelo: la LayerNorm sigue fusionada"

    # El modelo publicado debe esperar las mismas variables que describe el escalador
    entradas = datos_modelo["signature"]["inputs"]
    variables_pasado = int(entradas["entrada_pasado"]["tensorShape"]["dim"][2]["size"])
    variables_futuro = int(entradas["entrada_futuro"]["tensorShape"]["dim"][2]["size"])
    # Pasado = futuro + NO2 + una columna por estacion
    assert variables_pasado == variables_futuro + 1 + len(estaciones)
