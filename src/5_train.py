"""
Phase 5: Multi-Task Training & Validation (5_train.py)

Trains TireDegradationNet with masked multi-task loss:
    L_total = HuberLoss(y_hat_deg, y_deg) + 0.5 * BCEWithLogitsLoss(y_hat_cliff, y_cliff)

Holds out 2-3 complete race weekends as the test/validation set and reports:
  - Pace degradation MAE (seconds)
  - Cliff detection F1-score & ROC-AUC

Usage:
    python src/5_train.py
    python src/5_train.py --demo --epochs 40
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

_dataset_mod = import_module("src.3_dataset")
_model_mod = import_module("src.4_model")
_demo_mod = import_module("src.demo_data")

FeatureScaler = _dataset_mod.FeatureScaler
StintDataset = _dataset_mod.StintDataset
collate_stints = _dataset_mod.collate_stints
split_stints_by_event = _dataset_mod.split_stints_by_event
TireDegradationNet = _model_mod.TireDegradationNet


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_valid_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Boolean float mask (Batch_Size, Max_Laps) with 1.0 on valid laps and 0.0 on padding."""
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return (idx < lengths.unsqueeze(1)).float()


def compute_masked_multitask_loss(
    pred_deg: torch.Tensor,
    pred_cliff_logits: torch.Tensor,
    y_deg: torch.Tensor,
    y_cliff: torch.Tensor,
    lengths: torch.Tensor,
    huber_fn: nn.Module,
    bce_fn: nn.Module,
    cliff_weight: float = config.TRAIN_CONFIG["cliff_loss_weight"],
) -> tuple[torch.Tensor, float, float]:
    """Compute masked Huber + 0.5 * BCEWithLogits loss ignoring zero-padded laps."""
    mask = make_valid_mask(lengths, pred_deg.size(1))
    denom = mask.sum().clamp_min(1.0)

    deg_loss = (huber_fn(pred_deg, y_deg) * mask).sum() / denom
    cliff_loss = (bce_fn(pred_cliff_logits, y_cliff) * mask).sum() / denom
    total = deg_loss + cliff_weight * cliff_loss
    return total, float(deg_loss.item()), float(cliff_loss.item())


@torch.no_grad()
def evaluate_model(
    model: TireDegradationNet,
    loader: DataLoader,
    device: torch.device,
    huber_fn: nn.Module,
    bce_fn: nn.Module,
    cliff_weight: float = config.TRAIN_CONFIG["cliff_loss_weight"],
) -> dict[str, float]:
    """Evaluate masked MAE (seconds), F1-score, and ROC-AUC on held-out weekends."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_deg_true: list[np.ndarray] = []
    all_deg_pred: list[np.ndarray] = []
    all_cliff_true: list[np.ndarray] = []
    all_cliff_prob: list[np.ndarray] = []

    for batch in loader:
        path_x = batch["path_x"].to(device)
        context_x = batch["context_x"].to(device)
        y_deg = batch["y_deg"].to(device)
        y_cliff = batch["y_cliff"].to(device)
        lengths = batch["lengths"].to(device)

        pred_deg, pred_cliff_logits = model(path_x, context_x, lengths)
        loss, _, _ = compute_masked_multitask_loss(
            pred_deg, pred_cliff_logits, y_deg, y_cliff, lengths, huber_fn, bce_fn, cliff_weight
        )
        total_loss += float(loss.item())
        n_batches += 1

        mask = make_valid_mask(lengths, pred_deg.size(1)).bool().cpu().numpy()
        probs = torch.sigmoid(pred_cliff_logits).cpu().numpy()

        all_deg_true.append(y_deg.cpu().numpy()[mask])
        all_deg_pred.append(pred_deg.cpu().numpy()[mask])
        all_cliff_true.append(y_cliff.cpu().numpy()[mask])
        all_cliff_prob.append(probs[mask])

    y_deg_true = np.concatenate(all_deg_true)
    y_deg_pred = np.concatenate(all_deg_pred)
    y_cliff_true = np.concatenate(all_cliff_true).astype(int)
    y_cliff_prob = np.concatenate(all_cliff_prob)

    mae = float(mean_absolute_error(y_deg_true, y_deg_pred))
    cliff_pred_bin = (y_cliff_prob >= 0.5).astype(int)
    f1 = float(f1_score(y_cliff_true, cliff_pred_bin, zero_division=0))

    if len(np.unique(y_cliff_true)) > 1:
        roc_auc = float(roc_auc_score(y_cliff_true, y_cliff_prob))
    else:
        roc_auc = 0.5

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "mae_sec": mae,
        "f1": f1,
        "roc_auc": roc_auc,
    }


def train_pipeline(
    stints: list[dict[str, Any]],
    epochs: int = config.TRAIN_CONFIG["epochs"],
    batch_size: int = config.TRAIN_CONFIG["batch_size"],
    lr: float = config.TRAIN_CONFIG["lr"],
    checkpoint_path: Path | None = None,
    is_demo: bool = False,
) -> dict[str, Any]:
    """Train TireDegradationNet and save best checkpoint + validation metrics."""
    config.ensure_directories()
    set_seed(config.TRAIN_CONFIG["seed"])

    train_stints, val_stints = split_stints_by_event(stints, config.HOLDOUT_EVENTS)
    scaler = FeatureScaler.fit(train_stints)

    train_ds = StintDataset(train_stints, scaler=scaler)
    val_ds = StintDataset(val_stints, scaler=scaler)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_stints,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_stints,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TireDegradationNet(**config.MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=config.TRAIN_CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    huber_fn = nn.HuberLoss(reduction="none", delta=0.5)
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []

    val_events = sorted({s["event"] for s in val_stints})
    print(
        f"[Train] Device={device} | Train stints={len(train_stints)} | "
        f"Holdout stints={len(val_stints)} ({', '.join(val_events)})"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            path_x = batch["path_x"].to(device)
            context_x = batch["context_x"].to(device)
            y_deg = batch["y_deg"].to(device)
            y_cliff = batch["y_cliff"].to(device)
            lengths = batch["lengths"].to(device)

            optimizer.zero_grad()
            pred_deg, pred_cliff_logits = model(path_x, context_x, lengths)
            loss, _, _ = compute_masked_multitask_loss(
                pred_deg, pred_cliff_logits, y_deg, y_cliff, lengths, huber_fn, bce_fn
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        scheduler.step()
        val_metrics = evaluate_model(model, val_loader, device, huber_fn, bce_fn)
        train_loss = float(np.mean(train_losses))

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            best_metrics = val_metrics
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
                f"MAE={val_metrics['mae_sec']:.3f}s | F1={val_metrics['f1']:.3f} | "
                f"AUC={val_metrics['roc_auc']:.3f}"
            )

    ckpt_file = checkpoint_path or (config.CHECKPOINTS_DIR / "tire_deg_gru.pt")
    torch.save(
        {
            "model_state_dict": best_state or model.state_dict(),
            "model_config": config.MODEL_CONFIG,
            "scaler": scaler.to_dict(),
            "val_metrics": best_metrics,
            "val_events": val_events,
            "history": history,
            "is_demo": is_demo,
        },
        ckpt_file,
    )

    metrics_file = config.CHECKPOINTS_DIR / "metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(
            {"val_events": val_events, "best_metrics": best_metrics, "is_demo": is_demo},
            f,
            indent=2,
        )

    print(
        f"[Done] Saved best checkpoint -> {ckpt_file} "
        f"(MAE={best_metrics.get('mae_sec', 0.0):.3f}s, "
        f"F1={best_metrics.get('f1', 0.0):.3f}, "
        f"ROC-AUC={best_metrics.get('roc_auc', 0.0):.3f})"
    )
    return {"checkpoint": str(ckpt_file), "metrics": best_metrics, "history": history}


def positive_int(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: Train Multi-Task Tire Degradation GRU.")
    parser.add_argument(
        "--data",
        type=Path,
        default=config.PROCESSED_DATA_DIR / "processed_stints.pkl",
        help="Path to Phase 2 processed stints pickle",
    )
    parser.add_argument("--epochs", type=positive_int, default=config.TRAIN_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=positive_int, default=config.TRAIN_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=config.TRAIN_CONFIG["lr"])
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic physics-grounded stints instead of FastF1 processed data",
    )
    args = parser.parse_args()

    is_demo = bool(args.demo)
    if args.demo or not args.data.exists():
        if not args.demo:
            print(
                f"[Info] Processed dataset not found at {args.data}. "
                "Falling back to physics demo dataset (run Phase 1 & 2 for real FastF1 data)."
            )
        stints = _demo_mod.generate_demo_stints()
        is_demo = True
    else:
        with open(args.data, "rb") as f:
            stints = pickle.load(f)

    train_pipeline(
        stints=stints,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        is_demo=is_demo,
    )


if __name__ == "__main__":
    main()
