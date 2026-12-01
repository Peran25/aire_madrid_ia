# Prediccion de NO2 en Madrid con Deep Learning

Proyecto integrador de *Programacion de Inteligencia Artificial* (Linea C: inteligencia
ambiental y ciudades inteligentes). Predice el NO2 de la hora siguiente en una estacion de
la red de calidad del aire de Madrid y ejecuta el modelo en el navegador con TensorFlow.js.

> Estado: esqueleto inicial. Las secciones marcadas con TODO se completan por modulos.

## Datos reales

| Fuente | Uso |
|---|---|
| Ayuntamiento de Madrid, *Calidad del aire. Datos horarios desde 2001* | NO2 horario (variable objetivo) |
| Open-Meteo (API historica) | Temperatura, viento y humedad horarias |

## Arquitectura

```mermaid
flowchart LR
    A[OpenData Madrid<br/>NO2 horario] --> C[ETL Pandas / NumPy]
    B[Open-Meteo<br/>httpx async + tenacity] --> V[Validacion Pydantic v2]
    V --> C
    C --> P[(Parquet)]
    P --> M[MLP Keras 3<br/>EarlyStopping / Checkpoint]
    M --> K[Modelo entrenado]
    K --> T[Conversion a TF.js]
    T --> W[Web client-side<br/>tf.tidy + dispose]
```

## Instalacion

```bash
conda env create -f environment.yml
conda activate ia_proyecto_final
python -m src.diagnostico      # comprueba hardware y versiones -> reports/entorno.json
```

Configuracion de variables de entorno:

```bash
cp .env.example .env           # Windows: Copy-Item .env.example .env
```

## Ejecucion

```bash
pytest --cov=src --cov-report=term-missing    # tests y cobertura (>= 85 %)
mypy src                                      # verificacion estatica de tipos
```

TODO: comandos de ingesta, ETL, entrenamiento y servidor web.

## Conversion a TensorFlow.js

`tensorflowjs` puede chocar con las dependencias de TensorFlow. Instalalo en un entorno
aparte y prueba la conversion con un modelo de juguete cuanto antes.

## Estructura

```text
aire_madrid_ia/
├── src/ingesta/          # cliente asincrono y esquemas Pydantic
├── src/procesamiento/    # ETL con Pandas y NumPy
├── src/modelos/          # arquitectura y entrenamiento (Keras 3)
├── web/                  # aplicacion client-side (TensorFlow.js)
├── tests/                # pytest
└── data/                 # instrucciones de descarga y muestra
```
