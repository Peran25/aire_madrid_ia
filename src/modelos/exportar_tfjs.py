"""Exporta el modelo entrenado a TensorFlow.js (GraphModel) para la web.

Uso:
    python -m src.modelos.exportar_tfjs
"""
import os

# oneDNN reescribe la LayerNorm en una operacion propia (_MklLayerNorm) que
# TensorFlow.js no soporta. Debe fijarse antes de importar tensorflow.
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import shutil  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

# Evitar errores de importación de paquetes opcionales de TFJS en Windows
for mod in ("tensorflow_decision_forests", "tensorflowjs.converters.jax_conversion"):
    sys.modules.setdefault(mod, types.ModuleType(mod))
setattr(sys.modules["tensorflowjs.converters.jax_conversion"], "convert_jax", None)

import tf_keras  # type: ignore[import-untyped]  # noqa: E402
from tensorflowjs.converters import converter  # type: ignore[import-untyped]  # noqa: E402

from src import config  # noqa: E402


def clonar_arquitectura_a_tf_keras(modelo_k3: Any) -> Any:
    """Reconstruye el grafo funcional exacto de Keras 3 en tf_keras (reset_after=True)."""
    config = modelo_k3.get_config()
    tensores: dict[str, Any] = {}

    for capa_cfg in config["layers"]:
        clase = capa_cfg["class_name"]
        cfg = capa_cfg["config"]
        nombre = cfg["name"]

        if clase == "InputLayer":
            shape = tuple(cfg["batch_shape"][1:])
            tensores[nombre] = tf_keras.Input(
                shape=shape, dtype=cfg.get("dtype", "float32"), name=nombre
            )
            continue

        inbound = capa_cfg["inbound_nodes"][0]["args"][0]
        if isinstance(inbound, list):
            x_in: Any = [tensores[item["config"]["keras_history"][0]] for item in inbound]
        else:
            x_in = tensores[inbound["config"]["keras_history"][0]]

        if clase == "GRU":
            capa = tf_keras.layers.GRU(
                units=cfg["units"],
                activation=cfg.get("activation", "tanh"),
                recurrent_activation=cfg.get("recurrent_activation", "sigmoid"),
                return_sequences=cfg.get("return_sequences", False),
                dropout=cfg.get("dropout", 0.0),
                recurrent_dropout=cfg.get("recurrent_dropout", 0.0),
                reset_after=cfg.get("reset_after", True),
                # Sin bucles en el grafo: TF.js puede usar execute() dentro de tf.tidy()
                unroll=True,
                name=nombre,
            )
        elif clase == "Dropout":
            capa = tf_keras.layers.Dropout(rate=cfg["rate"], name=nombre)
        elif clase == "Flatten":
            capa = tf_keras.layers.Flatten(name=nombre)
        elif clase == "Dense":
            capa = tf_keras.layers.Dense(
                units=cfg["units"],
                activation=cfg.get("activation", "linear"),
                name=nombre,
            )
        elif clase == "Concatenate":
            capa = tf_keras.layers.Concatenate(axis=cfg.get("axis", -1), name=nombre)
        elif clase == "LayerNormalization":
            capa = tf_keras.layers.LayerNormalization(
                axis=cfg.get("axis", -1),
                epsilon=cfg.get("epsilon", 1e-3),
                center=cfg.get("center", True),
                scale=cfg.get("scale", True),
                name=nombre,
            )
        elif clase == "BatchNormalization":
            capa = tf_keras.layers.BatchNormalization(
                axis=cfg.get("axis", -1),
                epsilon=cfg.get("epsilon", 1e-3),
                name=nombre,
            )
        else:
            raise ValueError(f"Capa no soportada automáticamente: {clase}")

        tensores[nombre] = capa(x_in)

    def _resolver_capas(lista_capas: list[Any]) -> list[Any]:
        if isinstance(lista_capas[0], str):
            return [tensores[lista_capas[0]]]
        return [tensores[item[0]] for item in lista_capas]

    entradas = _resolver_capas(config["input_layers"])
    salidas = _resolver_capas(config["output_layers"])
    modelo = tf_keras.Model(inputs=entradas, outputs=salidas, name=config["name"])
    desactivar_layernorm_fusionada(modelo)
    return modelo


def desactivar_layernorm_fusionada(modelo: Any) -> None:
    """Obliga a ``LayerNormalization`` a usar la version sin fusionar.

    Con epsilon >= 1.001e-5, tf_keras usa ``FusedBatchNormV3`` calculando media y
    varianza dentro de la operacion. TensorFlow.js necesita recibirlas ya
    calculadas, y con las constantes vacias del convertidor devuelve NaN. La
    version sin fusionar (``moments`` + ``rsqrt``) es matematicamente la misma.

    Args:
        modelo: Modelo de tf_keras que se va a exportar; se modifica en el sitio.
    """
    for capa in modelo.layers:
        if isinstance(capa, tf_keras.layers.LayerNormalization):
            capa._fused = False


def transferir_pesos(origen: Any, destino: Any) -> None:
    """Copia los pesos capa a capa.

    Keras 3 y tf_keras pueden ordenar de forma distinta la lista global de pesos
    cuando hay capas con pesos no entrenables, como BatchNormalization.

    Args:
        origen: Modelo de Keras 3.
        destino: Copia en tf_keras con los mismos nombres de capa.
    """
    for capa in origen.layers:
        copia = destino.get_layer(capa.name)
        if copia.weights:
            copia.set_weights(capa.get_weights())


def exportar() -> None:
    ruta_keras = Path("models/mejor_gru_no2_v2.keras")
    ruta_saved = Path("saved_model/gru_no2_v2_tf")
    ruta_salida = Path("web/modelo_tfjs")

    print("1. Cargando modelo entrenado desde Keras 3...")
    modelo_k3 = tf.keras.models.load_model(ruta_keras)

    print("2. Reconstruyendo arquitectura exacta en tf_keras y transfiriendo pesos...")
    modelo_tf = clonar_arquitectura_a_tf_keras(modelo_k3)
    transferir_pesos(modelo_k3, modelo_tf)

    rng = np.random.default_rng(42)
    x_p_test, x_f_test = (
        rng.standard_normal((4, *entrada.shape[1:])).astype(np.float32)
        for entrada in modelo_k3.inputs
    )
    diff_max = float(np.max(np.abs(
        modelo_k3.predict([x_p_test, x_f_test], verbose=0)
        - modelo_tf.predict([x_p_test, x_f_test], verbose=0)
    )))
    print(f"3. Diferencia máxima Keras 3 vs tf_keras: {diff_max:.2e}")
    assert diff_max < 1e-4, f"Discrepancia numérica tras transferir pesos: {diff_max}"

    if ruta_saved.exists():
        shutil.rmtree(ruta_saved)
    ruta_saved.mkdir(parents=True, exist_ok=True)
    tf.saved_model.save(modelo_tf, str(ruta_saved))

    for item in ruta_salida.glob("group1-shard*"):
        item.unlink()
    if (ruta_salida / "model.json").exists():
        (ruta_salida / "model.json").unlink()

    print(f"4. Convirtiendo SavedModel a TensorFlow.js GraphModel en {ruta_salida}/ ...")
    sys.argv = [
        "tensorflowjs_converter",
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        str(ruta_saved),
        str(ruta_salida),
    ]
    converter.pip_main()
    # El escalador debe publicarse junto al modelo entrenado con el
    shutil.copy(config.RUTA_ESCALADOR, ruta_salida / "scaler_params.json")
    print("Exportación GraphModel completada con éxito.")


if __name__ == "__main__":
    exportar()