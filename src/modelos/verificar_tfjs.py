"""Genera casos de paridad Keras / TensorFlow.js para comprobar el modelo de la web.

Toma ventanas del conjunto de test, calcula la prediccion de Keras y las guarda en
``web/data/paridad.json``. En el navegador se comparan con la prediccion de
TensorFlow.js para las mismas entradas (ver README).

Uso:
    python -m src.modelos.verificar_tfjs
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import keras
import numpy as np

from src import config

RUTA_PARIDAD: Path = config.RAIZ / "web" / "data" / "paridad.json"
NUM_CASOS: int = 5
ESTACION_WEB: str = "4"


def ultima_ventana_estacion(datos: Any, codigo: str, cols_estacion: list[str]) -> int:
    """Indice de la ultima ventana de test de una estacion.

    La estacion se identifica por su columna one-hot en el ultimo instante del pasado.

    Args:
        datos: Tensores cargados del ``.npz``.
        codigo: Codigo de la estacion (``"4"``).
        cols_estacion: Columnas ``est_<codigo>`` en el orden del modelo.

    Returns:
        Posicion dentro del conjunto de test.

    Raises:
        ValueError: Si la estacion no tiene ventanas de test.
    """
    onehot = datos["Xp_test"][:, -1, -len(cols_estacion):]
    coincide = np.flatnonzero(onehot[:, cols_estacion.index(f"est_{codigo}")] > 0.5)
    if coincide.size == 0:
        raise ValueError(f"La estacion {codigo} no tiene ventanas de test")
    return int(coincide[-1])


def generar_casos(
    num_casos: int = NUM_CASOS, estacion_web: str = ESTACION_WEB
) -> dict[str, Any]:
    """Calcula las predicciones de Keras para ventanas de test elegidas al azar.

    Args:
        num_casos: Numero de ventanas que se guardan.

    Returns:
        Diccionario con los casos: entradas, prediccion de Keras y valor real.
    """
    modelo = keras.models.load_model(config.RUTA_MODELO, compile=False)
    datos = np.load(config.RUTA_TENSORES)
    azar = np.random.default_rng(config.SEMILLA)
    indices = np.sort(azar.choice(len(datos["Xp_test"]), size=num_casos, replace=False))

    pasado, futuro = datos["Xp_test"][indices], datos["Xf_test"][indices]
    prediccion = modelo.predict([pasado, futuro], verbose=0)
    cols_estacion = json.loads(config.RUTA_ESCALADOR.read_text(encoding="utf-8"))["cols_estacion"]
    ultima = ultima_ventana_estacion(datos, estacion_web, cols_estacion)
    p_ult, f_ult = datos["Xp_test"][ultima : ultima + 1], datos["Xf_test"][ultima : ultima + 1]
    return {
        "ultima_ventana": {
            "estacion": estacion_web,
            "indice_test": ultima,
            "pasado": p_ult[0].tolist(),
            "futuro": f_ult[0].tolist(),
            "keras": np.round(modelo.predict([p_ult, f_ult], verbose=0)[0], 3).tolist(),
            "real": np.round(datos["y_test"][ultima], 3).tolist(),
        },
        "casos": [
            {
                "indice_test": int(i),
                "pasado": pasado[k].tolist(),
                "futuro": futuro[k].tolist(),
                "keras": np.round(prediccion[k], 3).tolist(),
                "real": np.round(datos["y_test"][i], 3).tolist(),
            }
            for k, i in enumerate(indices)
        ]
    }


if __name__ == "__main__":
    resultado = generar_casos()
    RUTA_PARIDAD.parent.mkdir(parents=True, exist_ok=True)
    RUTA_PARIDAD.write_text(json.dumps(resultado, allow_nan=False), encoding="utf-8")
    ultima = resultado["ultima_ventana"]
    print(f"Ultima ventana de la estacion {ultima['estacion']}: Keras {ultima['keras']}  real {ultima['real']}")
    for caso in resultado["casos"]:
        error = np.abs(np.array(caso["keras"]) - np.array(caso["real"])).mean()
        print(f"test[{caso['indice_test']}] Keras: {caso['keras']}  real: {caso['real']}  MAE={error:.1f}")
