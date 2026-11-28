"""Unit and integration tests covering Phases 1 through 6."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

_extract = import_module("src.1_extract_telemetry")
_physics = import_module("src.2_physics_features")
_dataset = import_module("src.3_dataset")
_model = import_module("src.4_model")
_train = import_module("src.5_train")
_demo = import_module("src.demo_data")
_app = import_module("app")


def test_phase1_clean_lap_filtering_and_stint_segmentation() -> None:
    n = 12
    base_times = pd.to_timedelta(np.arange(n) * 90.0, unit="s")
    laps = pd.DataFrame(
        {
            "Driver": ["VER"] * n,
            "LapNumber": np.arange(1, n + 1),
            "LapTime": [pd.Timedelta(seconds=90.0)] * n,
            "Time": base_times,
            "PitInTime": [pd.NaT] * (n - 1) + [pd.Timedelta(seconds=5.0)],  # last lap pit-in
            "PitOutTime": [pd.Timedelta(seconds=5.0)] + [pd.NaT] * (n - 1),  # lap 1 pit-out
            "TrackStatus": ["1", "1", "1", "1", "1", "1", "1", "4", "1", "1", "1", "1"],  # lap 8 SC
            "Compound": ["MEDIUM"] * n,
            "Stint": [1] * n,
            "IsAccurate": [True] * n,
        }
    )

    clean = _extract.filter_clean_laps(laps)
    # Laps 1 (pit-out), 8 (SC), 12 (pit-in) removed -> remaining 2..7 (6 laps) and 9..11 (3 laps)
    assert list(clean["LapNumber"]) == [2, 3, 4, 5, 6, 7, 9, 10, 11]

    stints = _extract.segment_consecutive_stints(clean, min_stint_laps=5)
    # Only contiguous run 2..7 (>= 5 laps) survives; 9..11 (3 laps) is discarded
    assert list(stints["LapNumber"]) == [2, 3, 4, 5, 6, 7]


def test_phase2_curvature_physics_and_fuel_targets() -> None:
    # Circle of radius R = 200 m -> theoretical curvature kappa = 1 / 200 = 0.005
    radius = 200.0
    theta = np.linspace(0.0, 2.0 * np.pi, 500)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    dist = radius * theta

    kappa = _physics.compute_curvature(x, y, dist)
    # Interior points should match 1/R closely
    assert np.isclose(np.median(kappa[10:-10]), 1.0 / radius, rtol=0.03)

    tel = pd.DataFrame(
        {
            "Distance": dist,
            "X": x,
            "Y": y,
            "Speed": np.full_like(dist, 180.0),  # 50 m/s
            "Throttle": np.full_like(dist, 90.0),
            "Brake": np.zeros_like(dist),
        }
    )
    path_vec, spatial = _physics.compute_lap_physics_features(tel)
    assert path_vec.shape == (6,)
    assert np.all(np.isfinite(path_vec))
    assert spatial["x"].shape == (config.RESAMPLE_POINTS,)

    # Fuel burn test: 0.032 s/lap advantage removed + 0.5s cliff jump on lap 6
    lap_nums = np.arange(1, 8)
    true_deg = np.array([0.0, 0.05, 0.10, 0.16, 0.22, 0.58, 0.95])
    raw_times = 90.0 + true_deg - config.FUEL_BURN_SEC_PER_LAP * (lap_nums - 1)
    y_deg, y_cliff = _physics.compute_fuel_corrected_targets(raw_times, lap_nums)

    assert np.allclose(y_deg, true_deg, atol=1e-5)
    # On lap index 4 (0.22 -> 0.58 is +0.36 > 0.25), cliff_flag must be 1
    assert y_cliff[0] == 0.0
    assert y_cliff[4] == 1.0


def test_phase3_and_phase4_dataset_and_model_forward_backward() -> None:
    stints = _demo.generate_demo_stints(seed=7)[:8]
    scaler = _dataset.FeatureScaler.fit(stints)
    ds = _dataset.StintDataset(stints, scaler=scaler)
    loader = DataLoader(ds, batch_size=4, collate_fn=_dataset.collate_stints)

    batch = next(iter(loader))
    max_len = int(batch["lengths"].max())
    assert batch["path_x"].shape == (4, max_len, 6)
    assert batch["context_x"].shape == (4, max_len, 4)
    assert batch["y_deg"].shape == (4, max_len)
    assert batch["y_cliff"].shape == (4, max_len)

    model = _model.TireDegradationNet(**config.MODEL_CONFIG)
    pred_deg, pred_cliff_logits = model(batch["path_x"], batch["context_x"], batch["lengths"])
    assert pred_deg.shape == (4, max_len)
    assert pred_cliff_logits.shape == (4, max_len)

    loss, deg_l, cliff_l = _train.compute_masked_multitask_loss(
        pred_deg,
        pred_cliff_logits,
        batch["y_deg"],
        batch["y_cliff"],
        batch["lengths"],
        torch.nn.HuberLoss(reduction="none"),
        torch.nn.BCEWithLogitsLoss(reduction="none"),
    )
    loss.backward()
    assert np.isfinite(deg_l) and np.isfinite(cliff_l)

    # Also verify optional 1D-CNN spatial encoder
    cnn = _model.WithinLapPathEncoder1D(in_channels=6, out_dim=6)
    raw_trace = torch.randn(2, 5, 6, 500)
    assert cnn(raw_trace).shape == (2, 5, 6)


def test_phase5_training_and_phase6_what_if_simulation(tmp_path: Path) -> None:
    stints = _demo.generate_demo_stints(seed=11)[:48]
    ckpt_file = tmp_path / "test_ckpt.pt"
    result = _train.train_pipeline(
        stints=stints,
        epochs=6,
        batch_size=8,
        lr=2e-3,
        checkpoint_path=ckpt_file,
        is_demo=True,
    )
    assert ckpt_file.exists()
    assert result["metrics"]["mae_sec"] >= 0.0
    assert 0.0 <= result["metrics"]["roc_auc"] <= 1.0

    # Verify Phase 6 What-If perturbation shifts Sector 2 energy & model predictions
    payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    model = _model.TireDegradationNet(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    scaler = _dataset.FeatureScaler.from_dict(payload["scaler"])

    sample = stints[0]
    base_deg, base_cliff = _app.predict_stint(model, scaler, sample["path_x"], sample["context_x"])
    mod_path, mod_ctx, mod_spatial = _app.apply_sector2_what_if(
        sample, s2_wide_offset_m=2.5, s2_aggression_pct=20.0, track_temp_delta=5.0
    )
    mod_deg, mod_cliff = _app.predict_stint(model, scaler, mod_path, mod_ctx)

    assert mod_path[:, 0].mean() > sample["path_x"][:, 0].mean()
    assert mod_spatial is not None
    assert not np.allclose(base_deg, mod_deg)
    assert np.all((mod_cliff >= 0.0) & (mod_cliff <= 100.0))
