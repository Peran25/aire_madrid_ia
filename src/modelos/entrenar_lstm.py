"""Entrenamiento y evaluación de red neuronal GRU para predicción de NO2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class PredictorNO2GRU(nn.Module):
    """Arquitectura GRU multicapa para pronóstico multi-horizonte (t+1..t+6)."""

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        horizonte: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.cabeza = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, horizonte),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # salida: (batch, seq_len, hidden_size) -> tomamos el último paso temporal
        salida, _ = self.gru(x)
        ultimo_estado = salida[:, -1, :]
        return self.cabeza(ultimo_estado)


def evaluar_baseline_persistencia(
    X_test: np.ndarray, y_test: np.ndarray, no2_mean: float, no2_std: float
) -> None:
    """
    Calcula el error de predecir que las próximas 6h serán iguales
    al último valor observado en t (feature 0 = no2 escalado).
    """
    ultimo_no2_real = X_test[:, -1, 0] * no2_std + no2_mean
    pred_persistencia = np.repeat(ultimo_no2_real[:, None], y_test.shape[1], axis=1)

    mae = np.mean(np.abs(y_test - pred_persistencia))
    rmse = np.sqrt(np.mean((y_test - pred_persistencia) ** 2))
    print(f"[Baseline Persistencia] Test MAE: {mae:.2f} µg/m³ | RMSE: {rmse:.2f} µg/m³")


def entrenar_modelo(
    ruta_tensores: str = "data/processed/tensores_no2.npz",
    ruta_modelo: str = "models/mejor_gru_no2.pt",
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> PredictorNO2GRU:
    """Entrena la red GRU, guarda el mejor checkpoint y evalúa en test."""
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando en dispositivo: {dispositivo}")

    datos = np.load(ruta_tensores)
    X_train, y_train = datos["X_train"], datos["y_train"]
    X_val, y_val = datos["X_val"], datos["y_val"]
    X_test, y_test = datos["X_test"], datos["y_test"]

    # Reconstruir media y std de NO2 a partir de X_train[:, -1, 0] y y_train[:, 0]
    # (o pasarlos explícitamente si guardas el scaler)
    no2_std = float(np.std(y_train[:, 0]))
    no2_mean = float(np.mean(y_train[:, 0]))
    evaluar_baseline_persistencia(X_test, y_test, no2_mean, no2_std)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    modelo = PredictorNO2GRU(
        num_features=X_train.shape[2],
        horizonte=y_train.shape[1],
    ).to(dispositivo)

    criterio = nn.SmoothL1Loss(beta=5.0)  # Huber loss: robusta ante picos extremos
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode="min", factor=0.5, patience=2
    )

    mejor_val_mae = float("inf")
    Path(ruta_modelo).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        modelo.train()
        perdida_train = 0.0

        for bx, by in train_loader:
            bx, by = bx.to(dispositivo), by.to(dispositivo)
            optimizador.zero_grad()
            pred = modelo(bx)
            loss = criterio(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            optimizador.step()
            perdida_train += loss.item() * len(bx)

        perdida_train /= len(X_train)

        # Validación en µg/m³ reales
        modelo.eval()
        abs_errors = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(dispositivo), by.to(dispositivo)
                pred = modelo(bx)
                abs_errors.append(torch.abs(pred - by).cpu().numpy())

        val_mae = float(np.concatenate(abs_errors, axis=0).mean())
        scheduler.step(val_mae)

        marca = ""
        if val_mae < mejor_val_mae:
            mejor_val_mae = val_mae
            torch.save(modelo.state_dict(), ruta_modelo)
            marca = "  <-- mejor modelo guardado"

        print(
            f"Época {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {perdida_train:.3f} | "
            f"Val MAE: {val_mae:.2f} µg/m³{marca}"
        )

    # Evaluación final en Test con el mejor checkpoint
    modelo.load_state_dict(torch.load(ruta_modelo, map_location=dispositivo))
    modelo.eval()
    with torch.no_grad():
        preds_test = modelo(torch.from_numpy(X_test).to(dispositivo)).cpu().numpy()

    mae_test = np.mean(np.abs(y_test - preds_test))
    rmse_test = np.sqrt(np.mean((y_test - preds_test) ** 2))
    print(f"\n[Modelo GRU] Test MAE global: {mae_test:.2f} µg/m³ | RMSE: {rmse_test:.2f} µg/m³")

    for h in range(y_test.shape[1]):
        mae_h = np.mean(np.abs(y_test[:, h] - preds_test[:, h]))
        print(f"  Horizonte t+{h+1}h -> MAE: {mae_h:.2f} µg/m³")

    return modelo