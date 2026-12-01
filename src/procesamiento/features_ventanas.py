"""Ingeniería de características y generación de ventanas para Deep Learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def crear_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añade variables temporales cíclicas y componentes vectoriales del viento."""
    df = df.copy().sort_values(["ESTACION", "fecha_hora"]).reset_index(drop=True)

    # 1. Ciclos temporales (hora, día de semana, día del año)
    hora = df["fecha_hora"].dt.hour
    dia_semana = df["fecha_hora"].dt.dayofweek
    dia_anio = df["fecha_hora"].dt.dayofyear

    df["hora_sin"] = np.sin(2 * np.pi * hora / 24.0)
    df["hora_cos"] = np.cos(2 * np.pi * hora / 24.0)
    df["dia_sem_sin"] = np.sin(2 * np.pi * dia_semana / 7.0)
    df["dia_sem_cos"] = np.cos(2 * np.pi * dia_semana / 7.0)
    df["anio_sin"] = np.sin(2 * np.pi * dia_anio / 365.25)
    df["anio_cos"] = np.cos(2 * np.pi * dia_anio / 365.25)
    df["es_finde"] = (dia_semana >= 5).astype(np.float32)

    # 2. Vector viento (u, v) a partir de velocidad y dirección en grados
    rad = np.deg2rad(df["wind_direction_10m"])
    df["viento_u"] = df["wind_speed_10m"] * np.cos(rad)
    df["viento_v"] = df["wind_speed_10m"] * np.sin(rad)

    # 3. Codificación One-Hot de la estación (el modelo aprende el sesgo de cada zona)
    df = pd.get_dummies(df, columns=["ESTACION"], prefix="est", dtype=np.float32)

    return df.drop(columns=["wind_direction_10m"])


def generar_ventanas_por_estacion(
    df: pd.DataFrame,
    cols_features: list[str],
    cols_estacion: list[str],
    ventana_pasado: int = 24,
    horizonte_futuro: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construye secuencias (X, y) sin mezclar estaciones y descartando
    cualquier ventana que toque un valor nulo en NO2.
    """
    X_lista, y_lista = [], []
    total_pasos = ventana_pasado + horizonte_futuro

    for col_est in cols_estacion:
        sub = df.loc[df[col_est] == 1.0].sort_values("fecha_hora")
        matriz_X = sub[cols_features].to_numpy(dtype=np.float32)
        serie_y = sub["no2"].to_numpy(dtype=np.float32)

        for i in range(len(sub) - total_pasos + 1):
            ventana_x = matriz_X[i : i + ventana_pasado]
            ventana_y = serie_y[i + ventana_pasado : i + total_pasos]

            # Descartar si hay algún NaN en entrada o salida
            if np.isnan(ventana_x).any() or np.isnan(ventana_y).any():
                continue

            X_lista.append(ventana_x)
            y_lista.append(ventana_y)

    return np.array(X_lista, dtype=np.float32), np.array(y_lista, dtype=np.float32)


def preparar_datasets_dl(
    ruta_parquet: str = "data/processed/dataset_madrid_completo.parquet",
    ruta_salida: str = "data/processed/tensores_no2.npz",
    ventana_pasado: int = 24,
    horizonte_futuro: int = 6,
) -> dict[str, np.ndarray]:
    """
    Ejecuta el pipeline de features, división temporal (70/15/15),
    escalado sin data leakage y guardado comprimido en .npz.
    """
    df = pd.read_parquet(ruta_parquet)
    df_feat = crear_features(df)

    cols_estacion = [c for c in df_feat.columns if c.startswith("est_")]
    cols_continuas = [
        "no2",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "wind_speed_10m",
        "shortwave_radiation",
        "viento_u",
        "viento_v",
    ]
    cols_ciclicas = [
        "hora_sin",
        "hora_cos",
        "dia_sem_sin",
        "dia_sem_cos",
        "anio_sin",
        "anio_cos",
        "es_finde",
    ]
    cols_features = cols_continuas + cols_ciclicas + cols_estacion

    # 1. Corte cronológico estricto (70% train / 15% val / 15% test)
    fechas_unicas = np.sort(df_feat["fecha_hora"].unique())
    corte_val = fechas_unicas[int(len(fechas_unicas) * 0.70)]
    corte_test = fechas_unicas[int(len(fechas_unicas) * 0.85)]

    train_df = df_feat.loc[df_feat["fecha_hora"] < corte_val].copy()
    val_df = df_feat.loc[
        (df_feat["fecha_hora"] >= corte_val) & (df_feat["fecha_hora"] < corte_test)
    ].copy()
    test_df = df_feat.loc[df_feat["fecha_hora"] >= corte_test].copy()

    # 2. Escalar solo variables continuas ajustando únicamente en train
    scaler = StandardScaler()
    train_df[cols_continuas] = scaler.fit_transform(train_df[cols_continuas])
    val_df[cols_continuas] = scaler.transform(val_df[cols_continuas])
    test_df[cols_continuas] = scaler.transform(test_df[cols_continuas])

    # Nota: el target 'no2' se mantiene en unidades reales (µg/m³)
    # para que el error (MAE/RMSE) sea interpretable directamente.
    no2_mean = float(scaler.mean_[0])
    no2_std = float(scaler.scale_[0])
    for split in (train_df, val_df, test_df):
        split["no2_target"] = split["no2"] * no2_std + no2_mean

    # Reemplazar temporalmente 'no2' por el target sin escalar al extraer 'y'
    def _extraer(split_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        temp = split_df.copy()
        X, _ = generar_ventanas_por_estacion(
            temp, cols_features, cols_estacion, ventana_pasado, horizonte_futuro
        )
        temp["no2"] = temp["no2_target"]
        _, y = generar_ventanas_por_estacion(
            temp, cols_features, cols_estacion, ventana_pasado, horizonte_futuro
        )
        return X, y

    X_train, y_train = _extraer(train_df)
    X_val, y_val = _extraer(val_df)
    X_test, y_test = _extraer(test_df)

    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ruta_salida,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }