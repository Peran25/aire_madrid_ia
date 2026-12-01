# Predicción Horaria de $\text{NO}_2$ en Madrid con Deep Learning

Proyecto integrador de *Programación de Inteligencia Artificial* (Línea C: inteligencia ambiental y ciudades inteligentes). Predice la concentración de dióxido de nitrógeno ($\text{NO}_2$ en $\mu\text{g/m}^3$) para las **próximas 6 horas** ($t+1\text{h} \dots t+6\text{h}$) en las **24 estaciones** de la red de calidad del aire del Ayuntamiento de Madrid y ejecuta la inferencia 100 % en el navegador mediante **TensorFlow.js** y previsiones meteorológicas en tiempo real de **Open-Meteo**.

> **Demo interactiva:** [https://peran25.github.io/aire_madrid_ia/](https://peran25.github.io/aire_madrid_ia/) *(activar GitHub Pages en rama `main`, carpeta `/web`)*

---

## Fuentes de Datos y Características

| Fuente | Variables / Uso |
|---|---|
| **Ayuntamiento de Madrid** (*Calidad del aire. Datos horarios*) | Concentración horaria de $\text{NO}_2$ ($\mu\text{g/m}^3$) en las 24 estaciones de medición (210.816 registros horarios limpios tras interpolación lineal de huecos cortos). |
| **Open-Meteo** (API histórica y *forecast* en tiempo real) | Temperatura a 2 m, humedad relativa, precipitación, presión superficial, velocidad del viento, radiación solar de onda corta y componentes vectoriales del viento ($u, v$). |
| **Ingeniería Temporal y Espacial** | Codificación cíclica ($\sin/\cos$) de hora del día, día de la semana y día del año, indicador de fin de semana y codificación *one-hot* de las 24 estaciones. |

---

## Arquitectura del Sistema y del Modelo

```mermaid
flowchart LR
    A[OpenData Madrid<br/>NO2 horario 24 est.] --> C[ETL Pandas / NumPy<br/>+ Ventanas 24h/6h]
    B[Open-Meteo<br/>Historico y Forecast] --> V[Validacion Pydantic v2]
    V --> C
    C --> P[(Parquet + Tensores NPZ)]
    P --> M[Red Neuronal GRU v2<br/>Keras 3 / PyTorch]
    M --> K[mejor_gru_no2_v2.keras]
    K --> T[Puente tf_keras -> SavedModel<br/>TF.js GraphModel]
    T --> W[Web Client-Side<br/>TF.js + Chart.js + Open-Meteo]