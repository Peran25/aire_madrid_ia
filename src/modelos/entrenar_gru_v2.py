"""Entrenamiento del modelo GRU v2 con entradas futuras conocidas y regularización."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class PredictorNO2GRUv2(nn.Module):
    """Combina el contexto histórico (GRU 24h) con la previsión meteo/horaria (6h)."""

    def __init__(
        self,
        num_features_pasado: int,
        num_features_futuro: int,
        horizonte: int = 6,
        hidden_size: int = 96,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=num_features_pasado,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)

        dim_futuro_aplanado = horizonte * num_features_futuro
        self.cabeza = nn.Sequential(
            nn.Linear(hidden_size + dim_futuro_aplanado, 96),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, horizonte),
        )

    def forward(self, x_pasado: torch.Tensor, x_futuro: torch.Tensor) -> torch.Tensor:
        salida, _ = self.gru(x_pasado)
        ctx_pasado = self.drop(self.norm(salida[:, -1, :]))
        ctx_futuro = x_futuro.reshape(x_futuro.size(0), -1)
        combinado = torch.cat([ctx_pasado, ctx_futuro], dim=1)
        return self.cabeza(combinado)


def entrenar_v2(
    ruta_tensores: str = "data/processed/tensores_no2_v2.npz",
    ruta_modelo: str = "models/mejor_gru_no2_v2.pt",
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    paciencia_early_stop: int = 5,
) -> PredictorNO2GRUv2:
    """Entrena el modelo v2 con Early Stopping y evalúa en Test."""
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datos = np.load(ruta_tensores)

    Xp_tr, Xf_tr, y_tr = datos["Xp_train"], datos["Xf_train"], datos["y_train"]
    Xp_va, Xf_va, y_va = datos["Xp_val"], datos["Xf_val"], datos["y_val"]
    Xp_te, Xf_te, y_te = datos["Xp_test"], datos["Xf_test"], datos["y_test"]

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(Xp_tr), torch.from_numpy(Xf_tr), torch.from_numpy(y_tr)
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(Xp_va), torch.from_numpy(Xf_va), torch.from_numpy(y_va)
        ),
        batch_size=512,
        shuffle=False,
    )

    modelo = PredictorNO2GRUv2(
        num_features_pasado=Xp_tr.shape[2],
        num_features_futuro=Xf_tr.shape[2],
        horizonte=y_tr.shape[1],
    ).to(dispositivo)

    # Beta más amplia (15.0) para no aplanar los picos > 100 µg/m³
    criterio = nn.SmoothL1Loss(beta=15.0)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode="min", factor=0.5, patience=2
    )

    mejor_val_mae = float("inf")
    epocas_sin_mejora = 0
    Path(ruta_modelo).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        modelo.train()
        perdida_train = 0.0

        for bxp, bxf, by in train_loader:
            bxp, bxf, by = bxp.to(dispositivo), bxf.to(dispositivo), by.to(dispositivo)
            optimizador.zero_grad()
            pred = modelo(bxp, bxf)
            loss = criterio(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            optimizador.step()
            perdida_train += loss.item() * len(bxp)

        perdida_train /= len(Xp_tr)

        modelo.eval()
        abs_errors = []
        with torch.no_grad():
            for bxp, bxf, by in val_loader:
                bxp, bxf, by = bxp.to(dispositivo), bxf.to(dispositivo), by.to(dispositivo)
                pred = modelo(bxp, bxf)
                abs_errors.append(torch.abs(pred - by).cpu().numpy())

        val_mae = float(np.concatenate(abs_errors, axis=0).mean())
        scheduler.step(val_mae)

        if val_mae < mejor_val_mae:
            mejor_val_mae = val_mae
            epocas_sin_mejora = 0
            torch.save(modelo.state_dict(), ruta_modelo)
            marca = "  <-- mejor modelo guardado"
        else:
            epocas_sin_mejora += 1
            marca = f"  (sin mejora: {epocas_sin_mejora}/{paciencia_early_stop})"

        print(
            f"Época {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {perdida_train:.3f} | "
            f"Val MAE: {val_mae:.2f} µg/m³{marca}"
        )

        if epocas_sin_mejora >= paciencia_early_stop:
            print("Early Stopping activado.")
            break

    modelo.load_state_dict(torch.load(ruta_modelo, map_location=dispositivo))
    modelo.eval()
    with torch.no_grad():
        preds_test = modelo(
            torch.from_numpy(Xp_te).to(dispositivo),
            torch.from_numpy(Xf_te).to(dispositivo),
        ).cpu().numpy()

    mae_test = np.mean(np.abs(y_te - preds_test))
    rmse_test = np.sqrt(np.mean((y_te - preds_test) ** 2))
    print(f"\n[Modelo GRU v2] Test MAE global: {mae_test:.2f} µg/m³ | RMSE: {rmse_test:.2f} µg/m³")

    for h in range(y_te.shape[1]):
        mae_h = np.mean(np.abs(y_te[:, h] - preds_test[:, h]))
        print(f"  Horizonte t+{h+1}h -> MAE: {mae_h:.2f} µg/m³")

    return modelo


if __name__ == "__main__":
    entrenar_v2()