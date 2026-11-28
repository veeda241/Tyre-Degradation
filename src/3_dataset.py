"""
Phase 3: Sequence Tensor Formatting (3_dataset.py)

Provides:
  - FeatureScaler: z-score normalization fitted strictly on training-stint laps
  - StintDataset: PyTorch Dataset returning variable-length stint sequences
  - collate_stints: custom collate_fn packing variable-length stints into uniform batches
  - split_stints_by_event: race-weekend holdout split to prevent data leakage
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


@dataclass
class FeatureScaler:
    """Standardizes path_x (6 dims) and context_x (4 dims) across valid laps."""

    path_mean: np.ndarray
    path_std: np.ndarray
    context_mean: np.ndarray
    context_std: np.ndarray

    @classmethod
    def fit(cls, stints: list[dict[str, Any]], eps: float = 1e-6) -> "FeatureScaler":
        if not stints:
            raise ValueError("Cannot fit FeatureScaler on an empty stint list.")

        all_path = np.concatenate([s["path_x"] for s in stints], axis=0)
        all_ctx = np.concatenate([s["context_x"] for s in stints], axis=0)

        return cls(
            path_mean=all_path.mean(axis=0).astype(np.float32),
            path_std=np.maximum(all_path.std(axis=0), eps).astype(np.float32),
            context_mean=all_ctx.mean(axis=0).astype(np.float32),
            context_std=np.maximum(all_ctx.std(axis=0), eps).astype(np.float32),
        )

    def transform_path(self, path_x: np.ndarray) -> np.ndarray:
        return ((path_x - self.path_mean) / self.path_std).astype(np.float32)

    def transform_context(self, context_x: np.ndarray) -> np.ndarray:
        return ((context_x - self.context_mean) / self.context_std).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "path_mean": self.path_mean.tolist(),
            "path_std": self.path_std.tolist(),
            "context_mean": self.context_mean.tolist(),
            "context_std": self.context_std.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, list[float]]) -> "FeatureScaler":
        return cls(
            path_mean=np.array(payload["path_mean"], dtype=np.float32),
            path_std=np.array(payload["path_std"], dtype=np.float32),
            context_mean=np.array(payload["context_mean"], dtype=np.float32),
            context_std=np.array(payload["context_std"], dtype=np.float32),
        )


class StintDataset(Dataset):
    """
    Variable-length F1 stint sequence dataset.

    Each item corresponds to one contiguous tyre stint with:
      - path_x:    (L, 6) [lap_energy, max_lat_g, brake_intensity, path_offset, kerb_time, distance]
      - context_x: (L, 4) [compound_id, track_temp, air_temp, tyre_age]
      - y_deg:     (L,)   fuel-corrected pace degradation (seconds)
      - y_cliff:   (L,)   binary cliff risk flag (1 if >0.25s jump in next 2 laps)
    """

    def __init__(
        self,
        stints: list[dict[str, Any]],
        scaler: FeatureScaler | None = None,
    ) -> None:
        self.stints = stints
        self.scaler = scaler

    def __len__(self) -> int:
        return len(self.stints)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        stint = self.stints[idx]
        path_x = np.asarray(stint["path_x"], dtype=np.float32)
        context_x = np.asarray(stint["context_x"], dtype=np.float32)

        if self.scaler is not None:
            path_x = self.scaler.transform_path(path_x)
            context_x = self.scaler.transform_context(context_x)

        y_deg = np.asarray(stint["y_deg"], dtype=np.float32)
        y_cliff = np.asarray(stint["y_cliff"], dtype=np.float32)

        return {
            "path_x": torch.from_numpy(path_x),
            "context_x": torch.from_numpy(context_x),
            "y_deg": torch.from_numpy(y_deg),
            "y_cliff": torch.from_numpy(y_cliff),
            "length": int(len(y_deg)),
        }


def collate_stints(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """
    Pack variable-length stints into zero-padded 3D/2D batch tensors:
      - path_x:    (Batch_Size, Max_Laps, 6)
      - context_x: (Batch_Size, Max_Laps, 4)
      - y_deg:     (Batch_Size, Max_Laps)
      - y_cliff:   (Batch_Size, Max_Laps)
      - lengths:   (Batch_Size,)
    """
    path_seqs = [item["path_x"] for item in batch]
    ctx_seqs = [item["context_x"] for item in batch]
    deg_seqs = [item["y_deg"] for item in batch]
    cliff_seqs = [item["y_cliff"] for item in batch]
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)

    return {
        "path_x": pad_sequence(path_seqs, batch_first=True, padding_value=0.0),
        "context_x": pad_sequence(ctx_seqs, batch_first=True, padding_value=0.0),
        "y_deg": pad_sequence(deg_seqs, batch_first=True, padding_value=0.0),
        "y_cliff": pad_sequence(cliff_seqs, batch_first=True, padding_value=0.0),
        "lengths": lengths,
    }


def split_stints_by_event(
    stints: list[dict[str, Any]],
    holdout_events: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Hold out complete race weekends as the validation/test set.

    Falls back to holding out the final race event if none of `holdout_events`
    appear in `stints` (useful for small custom subsets).
    """
    events_present = list(dict.fromkeys(s["event"] for s in stints))
    if len(events_present) < 2:
        # Single-event fallback: 80/20 stint split
        split_idx = max(1, int(0.8 * len(stints)))
        return stints[:split_idx], stints[split_idx:]

    holdout_set = {e.lower() for e in holdout_events}
    val_stints = [s for s in stints if s["event"].lower() in holdout_set]
    train_stints = [s for s in stints if s["event"].lower() not in holdout_set]

    if not val_stints or not train_stints:
        fallback_val_event = events_present[-1]
        val_stints = [s for s in stints if s["event"] == fallback_val_event]
        train_stints = [s for s in stints if s["event"] != fallback_val_event]

    return train_stints, val_stints
