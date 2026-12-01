# Predicción horaria de NO₂ en Madrid con Deep Learning

Proyecto integrador final de *Programación de Inteligencia Artificial*. Una red neuronal recurrente (GRU) predice la concentración de dióxido de nitrógeno (NO₂, en µg/m³) de las **próximas 6 horas** en 23 estaciones de la red de calidad del aire del Ayuntamiento de Madrid. El mismo modelo entrenado en Keras se ejecuta en el navegador con TensorFlow.js.

Todos los datos son reales: mediciones del Ayuntamiento de Madrid y meteorología observada de Open-Meteo. No hay datos sintéticos.

> **Demo:** `https://peran25.github.io/aire_madrid_ia/` (se publica con GitHub Pages desde `main`; ver [Publicar la web](#publicar-la-web)).

## Resultados

Conjunto de **test: 1 de enero a 31 de octubre de 2026**, que el modelo no vio al entrenar ni al elegir la mejor época. Se compara con la *persistencia*, que repite el último valor medido.

| | MAE (µg/m³) | RMSE (µg/m³) |
|---|---|---|
| **Modelo GRU** | **8,99** | **11,46** |
| Persistencia | 11,19 | 18,07 |

Error medio (MAE) por horizonte:

| Horizonte | t+1 h | t+2 h | t+3 h | t+4 h | t+5 h | t+6 h |
|---|---|---|---|---|---|---|
| Modelo | 7,52 | 8,62 | 9,21 | 9,43 | 9,52 | 9,61 |
| Persistencia | **5,36** | 8,71 | 11,15 | 12,92 | 14,13 | 14,85 |

El modelo mejora a la persistencia desde t+2 h y sobre todo a medida que crece el horizonte, **pero a t+1 h la persistencia es mejor**. Era de esperar: la hora siguiente se parece mucho a la actual y el modelo suaviza.

Las figuras están en `reports/figuras/` y las métricas en `reports/metricas.json`.

## Datos

| Fuente | Uso |
|---|---|
| **Ayuntamiento de Madrid**, *Calidad del aire. Datos horarios* (años 2022 a 2026) | NO₂ horario (magnitud 8). Los CSV traen una fila por estación y día con 24 columnas de valores (`H01`..`H24`) y 24 de validación (`V01`..`V24`); solo se usan las horas con marca `V`. |
| **Open-Meteo**, API histórica (*archive*) | Temperatura, humedad, precipitación, presión, viento (velocidad y dirección) y radiación solar. Es meteorología **observada**, no una previsión. |

- Tras el ETL hay unas 998.000 filas horarias de 23 estaciones. La estación 55 se excluye porque deja de medir el 1 de enero de 2025.
- Los huecos de hasta 3 horas se interpolan linealmente; los más largos se dejan sin rellenar y esas ventanas se descartan.
- Open-Meteo se pide en UTC y se convierte después a la hora de Madrid, tratando los cambios de hora de octubre (hora repetida) y marzo (hora que falta).

**Partición temporal** (nunca aleatoria, para no filtrar el futuro):

| Conjunto | Periodo | Ventanas |
|---|---|---|
| Entrenamiento | 2022 a 2024 | 581.820 |
| Validación | 2025 | 191.392 |
| Test | 2026 | 160.816 |

El escalador (`StandardScaler`) se ajusta **solo con entrenamiento**.

## Arquitectura

```mermaid
flowchart LR
    A["CSV Ayuntamiento de Madrid<br/>NO2 horario 2022-2026"] --> B["ETL Pandas / NumPy<br/>melt, huecos, Parquet"]
    C["Open-Meteo archive"] --> D["httpx asyncio.gather<br/>+ tenacity"]
    D --> E["Validacion Pydantic v2"]
    E --> F["Union por estacion y hora local"]
    B --> F
    F --> G["Features y ventanas<br/>24 h pasado, 6 h futuro"]
    G --> H["GRU Keras 3<br/>callbacks + baseline"]
    H --> I["mejor_gru_no2_v2.keras"]
    I --> J["Exportar: tf_keras<br/>GraphModel TF.js"]
    J --> K["Web: TF.js + Chart.js"]
    L["datos_web.py<br/>ultimos 14 dias reales"] --> K
```

### El modelo

Dos entradas: el **pasado** (24 h × 39 variables: NO₂, meteorología, calendario cíclico y estación en *one-hot*) y el **futuro conocido** (6 h × 15 variables: meteorología y calendario de las 6 horas a predecir). Salida: 6 valores de NO₂.

- Dos capas `GRU(96)` con `LayerNormalization` y `Dropout`.
- El futuro se aplana, pasa por `Dense` y `BatchNormalization` y se concatena con la rama recurrente.
- `AdamW`, pérdida de Huber (δ = 15, menos sensible a los picos) y MAE como métrica.
- Callbacks: `EarlyStopping`, `ModelCheckpoint` y `ReduceLROnPlateau`.
- Semilla fija (42). Mejor época: 20 de 25.

Al terminar, la pérdida de validación es un 21,7 % mayor que la de entrenamiento. Se marca como posible sobreajuste, pero la métrica de validación se mantiene estable y la diferencia se explica en parte por el `Dropout` (activo solo al entrenar) y porque 2025 es un año más difícil que los de entrenamiento. El diagnóstico está en `reports/metricas.json`.

## Estructura del repositorio

```
src/
  config.py                    Constantes y rutas (lee .env)
  ingesta/                     Cliente asíncrono de Open-Meteo y esquemas Pydantic
  procesamiento/               ETL, features y ventanas, análisis (PCA), datos de la web
  modelos/                     Arquitectura, entrenamiento, exportación a TF.js, paridad
  evaluacion/                  Métricas y gráficas
tests/                         pytest
web/                           Aplicación de navegador (HTML, JS, TF.js)
  modelo_tfjs/                 Modelo exportado y parámetros del escalador
  data/                        Últimos días reales para la demo
reports/                       Métricas, historial y figuras
```

## Instalación

Requiere [Miniconda](https://docs.conda.io/en/latest/miniconda.html). Probado con Python 3.11 en Windows.

```powershell
conda env create -f environment.yml
conda activate ia_proyecto_final
copy .env.example .env
```

El archivo `.env` es opcional: permite cambiar la URL de Open-Meteo y el tiempo de espera HTTP.

### Exportar a TensorFlow.js (paso aparte)

`tensorflowjs` trae dependencias que chocan con TensorFlow (en Windows, `uvloop` ni compila). Para entrenar y ejecutar los tests no hace falta. Solo si quieres reexportar el modelo:

```powershell
pip install tensorflowjs==4.22.0 --no-deps
pip install importlib_resources
pip install tensorflow-hub --no-deps
pip install "setuptools<81"
```

No instales a mano paquetes `jax` ni `tensorflow_decision_forests`: el exportador ya los sustituye en memoria. Tampoco cambies `TF_ENABLE_ONEDNN_OPTS=0`, que el script fija solo, porque sin él el convertidor genera una operación (`_MklLayerNorm`) que TensorFlow.js no soporta.

## Uso paso a paso

1. **Datos.** Descarga los CSV anuales de NO₂ del [portal de datos abiertos del Ayuntamiento](https://datos.madrid.es) y guárdalos en `data/raw/` (ver `data/README.md`).
2. **ETL** → `data/processed/no2_madrid_horario.parquet`:
   ```powershell
   python -m src.procesamiento.etl_pipeline
   ```
3. **Meteorología** (descarga asíncrona de Open-Meteo y unión) → `data/processed/dataset_madrid_completo.parquet`:
   ```powershell
   python -m src.ingesta.cliente_api
   ```
4. **Ventanas y escalador** → `data/processed/tensores_no2_v2.npz` y `scaler_params.json`:
   ```powershell
   python -m src.procesamiento.features_ventanas
   ```
5. **Análisis** (agregaciones, PCA con `np.linalg.svd` y muestra de datos):
   ```powershell
   python -m src.procesamiento.analisis
   ```
6. **Entrenamiento** → `models/mejor_gru_no2_v2.keras`, `reports/`:
   ```powershell
   python -m src.modelos.entrenamiento
   python -m src.modelos.entrenamiento --epocas 1 --limite 5000   # prueba rápida
   ```
7. **Exportar a TF.js** → `web/modelo_tfjs/`:
   ```powershell
   python -m src.modelos.exportar_tfjs
   ```
8. **Datos de la web** → `web/data/ventanas_reales.json`:
   ```powershell
   python -m src.procesamiento.datos_web
   ```
9. **Web en local:**
   ```powershell
   cd web
   python -m http.server 8000
   ```
   y abre `http://localhost:8000`.

Los datos pesados y el modelo `.keras` no se suben al repositorio (ver `.gitignore`); se regeneran con los pasos anteriores. El modelo convertido para el navegador (`web/modelo_tfjs/`) y los datos de la demo sí están versionados.

## La web

Todo se calcula en el navegador, sin servidor. Eliges una estación y un momento de los últimos 14 días registrados. La web construye las mismas entradas que el entrenamiento (`web/features.js`), ejecuta el modelo con TensorFlow.js y dibuja la predicción junto con lo que realmente midió la estación.

- **Evaluar todo el periodo** calcula el MAE del modelo y de la persistencia sobre todas las ventanas de la estación elegida.
- La memoria de TensorFlow.js se libera con `tf.tidy()`; el estado muestra el número de tensores vivos.
- Si el backend WebGL falla, la web cambia automáticamente a CPU.

### Comprobar que el navegador da lo mismo que Keras

`python -m src.modelos.verificar_tfjs` guarda en `web/data/paridad.json` varias ventanas de test con la predicción de Keras. Con la web abierta, en la consola del navegador (F12):

```js
const v = await (await fetch("data/paridad.json")).json();
v.casos.forEach(c => console.log(c.keras.map(x => +x.toFixed(1)), predecir({pasado: c.pasado, futuro: c.futuro}).map(x => +x.toFixed(1))));
```

Los dos vectores de cada línea deben coincidir. También se puede comparar la ventana exacta que construye la web con la del entrenamiento (`ultima_ventana`), y las diferencias deben ser cero.

### Publicar la web

El workflow `.github/workflows/pages.yml` publica la carpeta `web/` al hacer *push* a `main`. Hay que activarlo una vez en el repositorio: **Settings → Pages → Source: GitHub Actions**.

## Tests y calidad

```powershell
pytest --cov=src --cov-report=term-missing
mypy src tests
```

- Más de 140 tests con patrones AAA, `parametrize`, *fixtures* y *mocks* (`httpx.MockTransport` para la API). Incluyen pruebas específicas de IA: formas de los tensores, ausencia de fuga temporal en la partición, escalador ajustado solo con entrenamiento, y que las entradas que construye JavaScript coinciden con las de Python.
- Cobertura mínima del 85 % exigida en `pyproject.toml`; la medida actual es del 91 %.
- Todo el código tiene tipos (`mypy` sin errores) y docstrings.
- Los tests de la web que usan Node.js se omiten si Node no está instalado.

## Limitaciones

- **A t+1 h la persistencia gana al modelo** (5,36 frente a 7,52 de MAE).
- **La web usa meteorología observada**, no una previsión. En un uso real las horas futuras vendrían de una previsión, con su propio error, y el modelo no se ha evaluado así.
- **El modelo falla en algunos episodios.** El MAE medio es 9 µg/m³, pero hay ventanas con errores mucho mayores (por ejemplo, la última del periodo de la demo para la estación de Plaza de España). El botón *Evaluar todo el periodo* permite ver el error real sobre las dos semanas.
- **La normalización está fuera del modelo.** El escalador se aplica en Python (`features_ventanas.py`) y se replica en JavaScript (`features.js`, comprobado con un test). Meterla como capa del modelo sería más robusto.
- La ingesta es estricta: una fila de NO₂ o meteorología fuera de rango detiene el proceso en lugar de descartarse en silencio.
- Los resultados corresponden al periodo hasta el 31 de octubre de 2026; la web muestra los 14 días más recientes de ese periodo.

## Licencia y fuentes

Datos de calidad del aire: Ayuntamiento de Madrid, portal de datos abiertos. Datos meteorológicos: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0). Consulta las condiciones de uso de cada fuente antes de redistribuir los datos.
