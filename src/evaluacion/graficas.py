"""Generación de gráficas de evaluación del modelo de predicción de NO2."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.modelos.entrenar_lstm import PredictorNO2GRU


def generar_graficas_evaluacion(
    ruta_tensores: str = "data/processed/tensores_no2.npz",
    ruta_modelo: str = "models/mejor_gru_no2.pt",
    dir_salida: str = "reports/figuras",
) -> None:
    """Evalúa el modelo en Test y guarda 3 figuras de diagnóstico en PNG."""
    salida = Path(dir_salida)
    salida.mkdir(parents=True, exist_ok=True)

    datos = np.load(ruta_tensores)
    X_train, y_train = datos["X_train"], datos["y_train"]
    X_test, y_test = datos["X_test"], datos["y_test"]

    modelo = PredictorNO2GRU(
        num_features=X_test.shape[2],
        horizonte=y_test.shape[1],
    )
    modelo.load_state_dict(torch.load(ruta_modelo, map_location="cpu"))
    modelo.eval()

    with torch.no_grad():
        preds = modelo(torch.from_numpy(X_test)).numpy()

    # Baseline de persistencia
    no2_std = float(np.std(y_train[:, 0]))
    no2_mean = float(np.mean(y_train[:, 0]))
    ultimo_no2 = X_test[:, -1, 0] * no2_std + no2_mean
    pred_pers = np.repeat(ultimo_no2[:, None], y_test.shape[1], axis=1)
    mae_pers_horas = np.mean(np.abs(y_test - pred_pers), axis=0)
    mae_gru_horas = np.mean(np.abs(y_test - preds), axis=0)

    plt.style.use("seaborn-v0_8-whitegrid")

    # ------------------------------------------------------------------
    # Gráfica 1: Serie temporal de 7 días (168 horas) en Test
    # ------------------------------------------------------------------
    n_horas = 168
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(y_test[:n_horas, 0], label="NO2 Real (µg/m³)", color="#1f2937", linewidth=1.8)
    ax.plot(preds[:n_horas, 0], label="Predicción GRU (t+1h)", color="#2563eb", linestyle="--", linewidth=1.5)
    ax.plot(preds[:n_horas, 5], label="Predicción GRU (t+6h)", color="#ea580c", alpha=0.85, linewidth=1.3)
    ax.set_title("Predicción de NO2 en Madrid (primeros 7 días de Test)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horas")
    ax.set_ylabel("Concentración NO2 (µg/m³)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(salida / "01_serie_temporal_test.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Gráfica 2: MAE por horizonte horario (GRU vs Persistencia)
    # ------------------------------------------------------------------
    horizontes = [f"t+{h}h" for h in range(1, y_test.shape[1] + 1)]
    x = np.arange(len(horizontes))
    ancho = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.8))
    barras_pers = ax.bar(x - ancho / 2, mae_pers_horas, ancho, label="Baseline Persistencia", color="#9ca3af")
    barras_gru = ax.bar(x + ancho / 2, mae_gru_horas, ancho, label="Modelo GRU (v1)", color="#2563eb")

    ax.bar_label(barras_pers, fmt="%.1f", padding=3, fontsize=9)
    ax.bar_label(barras_gru, fmt="%.1f", padding=3, fontsize=9, fontweight="bold")

    ax.set_title("Error Absoluto Medio (MAE) por horizonte de predicción", fontsize=12, fontweight="bold")
    ax.set_ylabel("MAE (µg/m³)")
    ax.set_xticks(x)
    ax.set_xticklabels(horizontes)
    ax.set_ylim(0, max(mae_pers_horas) * 1.18)
    ax.legend()
    fig.tight_layout()
    fig.savefig(salida / "02_mae_por_horizonte.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Gráfica 3: Dispersión Real vs. Predicho (t+1h y t+6h)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for idx, (h, titulo, color) in enumerate([(0, "Horizonte t+1h", "#2563eb"), (5, "Horizonte t+6h", "#ea580c")]):
        ax = axes[idx]
        ax.scatter(y_test[:, h], preds[:, h], alpha=0.15, s=8, color=color)
        limite = max(y_test[:, h].max(), preds[:, h].max())
        ax.plot([0, limite], [0, limite], color="#dc2626", linestyle="--", linewidth=1.3, label="Predicción perfecta")
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xlabel("NO2 Real (µg/m³)")
        if idx == 0:
            ax.set_ylabel("NO2 Predicho (µg/m³)")
        ax.legend(loc="upper left")

    fig.suptitle("Dispersión Real vs. Predicho en conjunto de Test", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(salida / "03_dispersion_real_vs_predicho.png", dpi=150)
    plt.close(fig)

    print(f"Gráficas guardadas correctamente en: {salida.resolve()}")


if __name__ == "__main__":
    generar_graficas_evaluacion()