"""
Phase 4: Multi-Task Neural Architecture (4_model.py)

Implements:
  - TireDegradationNet: Context Fusion + 2-Layer Stacked GRU + Dual Decoder Heads
    (Continuous Pace Degradation + Tire Cliff Risk Logits)
  - WithinLapPathEncoder1D: Optional 1D-CNN spatial encoder for raw 500-point lap traces
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WithinLapPathEncoder1D(nn.Module):
    """
    Optional 1D-CNN + Spatial Pooling encoder that compresses a 500-point
    meter-by-meter telemetry trace (X_norm, Y_norm, Speed, Throttle, Brake, Curvature)
    into a compact Lap Stress Vector of size `out_dim`.
    """

    def __init__(self, in_channels: int = 6, out_dim: int = 6) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(32, out_dim, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, raw_lap_trace: torch.Tensor) -> torch.Tensor:
        """
        Args:
            raw_lap_trace: (Batch_Size, Max_Laps, In_Channels, Num_Points)
        Returns:
            lap_stress: (Batch_Size, Max_Laps, Out_Dim)
        """
        b, l, c, p = raw_lap_trace.shape
        x = raw_lap_trace.view(b * l, c, p)
        pooled = self.conv(x).squeeze(-1)
        return pooled.view(b, l, -1)


class TireDegradationNet(nn.Module):
    """
    Context Fusion + 2-Layer Stacked GRU + Dual Decoder Multi-Task Network.

    Inputs:
        path_x:    (Batch_Size, Max_Laps, path_dim=6)
        context_x: (Batch_Size, Max_Laps, context_dim=4)
        lengths:   (Batch_Size,) valid lap counts per stint

    Outputs:
        pred_deg:          (Batch_Size, Max_Laps) predicted fuel-corrected pace loss (s)
        pred_cliff_logits: (Batch_Size, Max_Laps) raw logits for >0.25s cliff risk
    """

    def __init__(
        self,
        path_dim: int = 6,
        context_dim: int = 4,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # 1. Context Fusion Layer (Blends racing line stress + track conditions)
        self.fusion = nn.Sequential(
            nn.Linear(path_dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 2. Shared 2-Layer GRU Encoder (Tracks short-term & cumulative stint wear)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        # 3. Decoder Head 1: Continuous Pace Degradation (seconds lost)
        self.deg_decoder = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        # 4. Decoder Head 2: Tire Cliff Risk (probability logits)
        self.cliff_decoder = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        path_x: torch.Tensor,
        context_x: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Fuse path & environment features
        fused = self.fusion(torch.cat([path_x, context_x], dim=-1))

        # Pack sequences so GRU ignores zero-padded laps
        packed = nn.utils.rnn.pack_padded_sequence(
            fused, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        shared_state, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=path_x.size(1)
        )

        # Pass shared Layer 2 state into both specialized decoders
        pred_deg = self.deg_decoder(shared_state).squeeze(-1)
        pred_cliff_logits = self.cliff_decoder(shared_state).squeeze(-1)

        return pred_deg, pred_cliff_logits
