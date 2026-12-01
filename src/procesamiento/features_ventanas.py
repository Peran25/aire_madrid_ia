"""Ingeniería de características y ventanas (pasado + futuro conocido) para Deep Learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def crear_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añade variables temporales cíclicas y componentes vectoriales del viento."""
    df = df.copy().sort_values(["ESTACION", "fecha_hora"]).reset_index(drop=True)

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

    rad = np.deg2rad(df["wind_direction_10m"])
    df["viento_u"] = df["wind_speed_10m"] * np.cos(rad)
    df["viento_v"] = df["wind_speed_10m"] * np.sin(rad)

    df = pd.get_dummies(df, columns=["ESTACION"], prefix="est", dtype=np.float32)
    return df.drop(columns=["wind_direction_10m"])


def generar_ventanas_v2(
    df: pd.DataFrame,
    cols_pasado: list[str],
    cols_futuro: list[str],
    cols_estacion: list[str],
    ventana_pasado: int = 24,
    horizonte_futuro: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construye secuencias (X_pasado, X_futuro, y) por estación sin mezclar
    sensores ni incluir ventanas con valores nulos en NO2.
    """
    Xp_lista, Xf_lista, y_lista = [], [], []
    total_pasos = ventana_pasado + horizonte_futuro

    for col_est in cols_estacion:
        sub = df.loc[df[col_est] == 1.0].sort_values("fecha_hora")
        mat_pasado = sub[cols_pasado].to_numpy(dtype=np.float32)
        mat_futuro = sub[cols_futuro].to_numpy(dtype=np.float32)
        serie_y = sub["no2_target"].to_numpy(dtype=np.float32)

        for i in range(len(sub) - total_pasos + 1):
            xp = mat_pasado[i : i + ventana_pasado]
            xf = mat_futuro[i + ventana_pasado : i + total_pasos]
            vy = serie_y[i + ventana_pasado : i + total_pasos]

            if np.isnan(xp).any() or np.isnan(xf).any() or np.isnan(vy).any():
                continue

            Xp_lista.append(xp)
            Xf_lista.append(xf)
            y_lista.append(vy)

    return (
        np.array(Xp_lista, dtype=np.float32),
        np.array(Xf_lista, dtype=np.float32),
        np.array(y_lista, dtype=np.float32),
    )


def preparar_datasets_dl_v2(
    ruta_parquet: str = "data/processed/dataset_madrid_completo.parquet",
    ruta_salida: str = "data/processed/tensores_no2_v2.npz",
    ventana_pasado: int = 24,
    horizonte_futuro: int = 6,
) -> dict[str, np.ndarray]:
    """Prepara tensores con histórico (24h) y previsión meteo/calendario futura (6h)."""
    df = pd.read_parquet(ruta_parquet)
    df_feat = crear_features(df)

    cols_estacion = [c for c in df_feat.columns if c.startswith("est_")]
    cols_meteo = [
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

    cols_continuas = ["no2"] + cols_meteo
    cols_pasado = cols_continuas + cols_ciclicas + cols_estacion
    cols_futuro = cols_meteo + cols_ciclicas

    fechas_unicas = np.sort(df_feat["fecha_hora"].unique())
    corte_val = fechas_unicas[int(len(fechas_unicas) * 0.70)]
    corte_test = fechas_unicas[int(len(fechas_unicas) * 0.85)]

    train_df = df_feat.loc[df_feat["fecha_hora"] < corte_val].copy()
    val_df = df_feat.loc[
        (df_feat["fecha_hora"] >= corte_val) & (df_feat["fecha_hora"] < corte_test)
    ].copy()
    test_df = df_feat.loc[df_feat["fecha_hora"] >= corte_test].copy()

    scaler = StandardScaler()
    train_df[cols_continuas] = scaler.fit_transform(train_df[cols_continuas])
    val_df[cols_continuas] = scaler.transform(val_df[cols_continuas])
    test_df[cols_continuas] = scaler.transform(test_df[cols_continuas])

    no2_mean = float(scaler.mean_[0])
    no2_std = float(scaler.scale_[0])
    for split in (train_df, val_df, test_df):
        split["no2_target"] = split["no2"] * no2_std + no2_mean

    Xp_tr, Xf_tr, y_tr = generar_ventanas_v2(
        train_df, cols_pasado, cols_futuro, cols_estacion, ventana_pasado, horizonte_futuro
    )
    Xp_va, Xf_va, y_va = generar_ventanas_v2(
        val_df, cols_pasado, cols_futuro, cols_estacion, ventana_pasado, horizonte_futuro
    )
    Xp_te, Xf_te, y_te = generar_ventanas_v2(
        test_df, cols_pasado, cols_futuro, cols_estacion, ventana_pasado, horizonte_futuro
    )

    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ruta_salida,
        Xp_train=Xp_tr,
        Xf_train=Xf_tr,
        y_train=y_tr,
        Xp_val=Xp_va,
        Xf_val=Xf_va,
        y_val=y_va,
        Xp_test=Xp_te,
        Xf_test=Xf_te,
        y_test=y_te,
    )

    return {
        "Xp_train": Xp_tr,
        "Xf_train": Xf_tr,
        "y_train": y_tr,
        "Xp_val": Xp_va,
        "Xf_val": Xf_va,
        "y_val": y_va,
        "Xp_test": Xp_te,
        "Xf_test": Xf_te,
        "y_test": y_te,
    }


if __name__ == "__main__":
    datos = preparar_datasets_dl_v2()
    for k, v in datos.items():
        print(f"{k}: {v.shape}")