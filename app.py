"""
Phase 6: Interactive Portfolio Dashboard (app.py)

Visualizes driver racing lines colored by tire energy and lets users simulate
"What-If" Sector 2 racing-line deviations & track conditions to watch the
2-Layer Stacked GRU's predicted pace degradation and tire cliff shift in real time.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

_dataset_mod = import_module("src.3_dataset")
_model_mod = import_module("src.4_model")
_demo_mod = import_module("src.demo_data")
_train_mod = import_module("src.5_train")

FeatureScaler = _dataset_mod.FeatureScaler
TireDegradationNet = _model_mod.TireDegradationNet


def apply_sector2_what_if(
    stint: dict[str, Any],
    s2_wide_offset_m: float = 0.0,
    s2_aggression_pct: float = 0.0,
    track_temp_delta: float = 0.0,
    compound_override: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray] | None]:
    """
    Perturb Sector 2 racing-line features & static context for real-time GRU simulation.

    Sector 2 corresponds to ~33% to 67% of circuit lap distance. Taking a wider apex /
    scrubbing kerbs in Sector 2 increases lateral offset, kerb time, and total lap
    tire energy while slightly altering peak lateral G load.
    """
    path_mod = np.array(stint["path_x"], dtype=np.float32, copy=True)
    ctx_mod = np.array(stint["context_x"], dtype=np.float32, copy=True)

    # Sector 2 accounts for ~1/3 of lap distance; scale physics impact proportionally
    s2_fraction = 0.34
    agg_factor = 1.0 + (s2_aggression_pct / 100.0) * s2_fraction
    wide_energy_penalty = 1.0 + 0.055 * s2_wide_offset_m

    # [lap_energy, max_lat_g, brake_intensity, path_offset, kerb_time, distance]
    path_mod[:, 0] = path_mod[:, 0] * agg_factor * wide_energy_penalty
    path_mod[:, 1] = path_mod[:, 1] * (1.0 + 0.5 * (s2_aggression_pct / 100.0) + 0.018 * s2_wide_offset_m)
    path_mod[:, 2] = path_mod[:, 2] * (1.0 + 0.3 * max(s2_aggression_pct, 0.0) / 100.0)
    path_mod[:, 3] = path_mod[:, 3] + s2_wide_offset_m * s2_fraction
    extra_kerb = min(0.30, max(0.0, (s2_wide_offset_m - 0.6) * 0.08))
    path_mod[:, 4] = np.clip(path_mod[:, 4] + extra_kerb, 0.0, 1.0)

    # Context: [compound_id, track_temp, air_temp, tyre_age]
    if compound_override and compound_override in config.COMPOUND_MAP:
        ctx_mod[:, 0] = float(config.COMPOUND_MAP[compound_override])
    ctx_mod[:, 1] = ctx_mod[:, 1] + float(track_temp_delta)

    spatial = stint.get("spatial_rep")
    spatial_mod = None
    if spatial is not None:
        dist = np.asarray(spatial["distance"], dtype=np.float32)
        total_d = max(float(dist[-1]), 1.0)
        s2_mask = (dist >= 0.33 * total_d) & (dist <= 0.67 * total_d)

        x = np.asarray(spatial["x"], dtype=np.float32, copy=True)
        y = np.asarray(spatial["y"], dtype=np.float32, copy=True)
        energy = np.asarray(spatial["point_energy"], dtype=np.float32, copy=True)

        # Shift X, Y outward along local normal in Sector 2 for visual feedback
        dx = np.gradient(x)
        dy = np.gradient(y)
        norm = np.maximum(np.hypot(dx, dy), 1e-6)
        nx, ny = -dy / norm, dx / norm

        coord_span = max(float(np.ptp(x)), float(np.ptp(y)))
        vis_scale = 18.0 if coord_span > 5000.0 else 4.5  # subtle visual scale for readability
        smooth_window = np.where(s2_mask, np.sin(np.pi * np.clip((dist / total_d - 0.33) / 0.34, 0.0, 1.0)), 0.0)
        shift = s2_wide_offset_m * vis_scale * smooth_window

        x_mod = x + nx * shift
        y_mod = y + ny * shift
        energy_mod = np.where(
            s2_mask,
            energy * (1.0 + s2_aggression_pct / 100.0 + 0.14 * s2_wide_offset_m),
            energy,
        )
        spatial_mod = {
            "x": x_mod,
            "y": y_mod,
            "distance": dist,
            "point_energy": energy_mod,
            "s2_mask": s2_mask,
        }

    return path_mod, ctx_mod, spatial_mod


@torch.no_grad()
def predict_stint(
    model: TireDegradationNet,
    scaler: FeatureScaler,
    path_x: np.ndarray,
    context_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run TireDegradationNet inference on one stint sequence."""
    model.eval()
    px = torch.from_numpy(scaler.transform_path(path_x)).unsqueeze(0)
    cx = torch.from_numpy(scaler.transform_context(context_x)).unsqueeze(0)
    lengths = torch.tensor([len(path_x)], dtype=torch.long)

    pred_deg, pred_cliff_logits = model(px, cx, lengths)
    deg = pred_deg.squeeze(0).cpu().numpy()
    cliff_prob = torch.sigmoid(pred_cliff_logits).squeeze(0).cpu().numpy() * 100.0
    return deg, cliff_prob


@st.cache_resource
def _load_model_cached(ckpt_mtime: float) -> tuple[TireDegradationNet, FeatureScaler, dict[str, Any]]:
    ckpt_path = config.CHECKPOINTS_DIR / "tire_deg_gru.pt"
    if not ckpt_path.exists():
        demo_stints = _demo_mod.generate_demo_stints()
        _train_mod.train_pipeline(demo_stints, epochs=25, batch_size=16, is_demo=True)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TireDegradationNet(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    scaler = FeatureScaler.from_dict(payload["scaler"])
    return model, scaler, payload


def load_model_and_scaler() -> tuple[TireDegradationNet, FeatureScaler, dict[str, Any]]:
    ckpt_path = config.CHECKPOINTS_DIR / "tire_deg_gru.pt"
    mtime = ckpt_path.stat().st_mtime if ckpt_path.exists() else 0.0
    return _load_model_cached(mtime)


@st.cache_data
def _load_stints_cached(processed_mtime: float) -> tuple[list[dict[str, Any]], bool]:
    processed_path = config.PROCESSED_DATA_DIR / "processed_stints.pkl"
    if processed_path.exists():
        import pickle

        with open(processed_path, "rb") as f:
            stints = pickle.load(f)
        if stints:
            return stints, False
    return _demo_mod.generate_demo_stints(), True


def load_stints() -> tuple[list[dict[str, Any]], bool]:
    processed_path = config.PROCESSED_DATA_DIR / "processed_stints.pkl"
    mtime = processed_path.stat().st_mtime if processed_path.exists() else 0.0
    return _load_stints_cached(mtime)


def build_track_map(
    base_spatial: dict[str, np.ndarray],
    mod_spatial: dict[str, np.ndarray] | None,
    has_what_if: bool,
) -> go.Figure:
    """Create Plotly racing-line scatter colored by predicted point-wise tire energy."""
    fig = go.Figure()

    x = base_spatial["x"]
    y = base_spatial["y"]
    dist = base_spatial["distance"]
    total_d = max(float(dist[-1]), 1.0)
    s2_mask = (dist >= 0.33 * total_d) & (dist <= 0.67 * total_d)
    energy = mod_spatial["point_energy"] if (has_what_if and mod_spatial is not None) else base_spatial["point_energy"]

    # Highlight Sector 2 corridor underneath
    fig.add_trace(
        go.Scatter(
            x=x[s2_mask],
            y=y[s2_mask],
            mode="lines",
            line=dict(color="rgba(255, 165, 0, 0.25)", width=16),
            name="Sector 2 Zone",
            hoverinfo="skip",
        )
    )

    if has_what_if and mod_spatial is not None:
        # Baseline reference line
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(color="rgba(160, 174, 192, 0.55)", width=2, dash="dot"),
                name="Baseline Line",
            )
        )
        plot_x, plot_y = mod_spatial["x"], mod_spatial["y"]
        line_label = "Modified Line (Energy)"
    else:
        plot_x, plot_y = x, y
        line_label = "Racing Line (Energy)"

    fig.add_trace(
        go.Scatter(
            x=plot_x,
            y=plot_y,
            mode="markers",
            marker=dict(
                size=6,
                color=energy,
                colorscale="Turbo",
                showscale=True,
                colorbar=dict(title="Tire Energy"),
            ),
            text=[f"Dist: {d:.0f}m | Energy: {e:.2f}" for d, e in zip(dist, energy)],
            hoverinfo="text",
            name=line_label,
        )
    )

    fig.update_layout(
        title="Circuit Racing Line Colored by Tire Energy",
        template="plotly_dark",
        height=470,
        margin=dict(l=15, r=15, t=45, b=15),
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def build_stint_curves(
    laps: np.ndarray,
    actual_deg: np.ndarray,
    base_deg: np.ndarray,
    base_cliff: np.ndarray,
    mod_deg: np.ndarray,
    mod_cliff: np.ndarray,
    cliff_threshold_pct: float,
    has_what_if: bool,
) -> go.Figure:
    """Plot fuel-corrected pace degradation and tire cliff probability curves."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Predicted Pace Degradation (Fuel-Corrected Delta, s)",
            "Predicted Tire Cliff Risk (%)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=laps,
            y=actual_deg,
            mode="markers+lines",
            name="Actual Fuel-Corrected",
            line=dict(color="#94A3B8", width=1.5, dash="dot"),
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=base_deg,
            mode="lines",
            name="Baseline GRU",
            line=dict(color="#38BDF8", width=3),
        ),
        row=1,
        col=1,
    )
    if has_what_if:
        fig.add_trace(
            go.Scatter(
                x=laps,
                y=mod_deg,
                mode="lines",
                name="What-If GRU",
                line=dict(color="#F97316", width=3),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=laps,
            y=base_cliff,
            mode="lines",
            name="Baseline Cliff %",
            line=dict(color="#38BDF8", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        ),
        row=2,
        col=1,
    )
    if has_what_if:
        fig.add_trace(
            go.Scatter(
                x=laps,
                y=mod_cliff,
                mode="lines",
                name="What-If Cliff %",
                line=dict(color="#F97316", width=2.5),
            ),
            row=2,
            col=1,
        )

    fig.add_hline(
        y=cliff_threshold_pct,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text=f"Cliff Alert ({cliff_threshold_pct:.0f}%)",
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Pace Loss (s)", row=1, col=1)
    fig.update_yaxes(title_text="Cliff Risk (%)", range=[0, 105], row=2, col=1)
    fig.update_xaxes(title_text="Stint Lap", row=2, col=1)
    fig.update_layout(
        template="plotly_dark",
        height=470,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="F1 Tire Degradation & Cliff Predictor",
        page_icon="🏎️",
        layout="wide",
    )

    st.title("F1 Physics-Informed Tire Degradation & Cliff Predictor")
    st.caption(
        "Context Fusion + 2-Layer Stacked GRU tracking cumulative thermal wear from "
        "racing-line curvature, lateral cornering G-load, and track conditions."
    )

    model, scaler, ckpt_meta = load_model_and_scaler()
    stints, using_demo_data = load_stints()

    mode_label = "Physics Demo Telemetry" if using_demo_data else "OpenF1 Extracted Telemetry"
    val_metrics = ckpt_meta.get("val_metrics", {})

    with st.sidebar:
        st.header("Session & Driver")
        st.info(f"Data source: **{mode_label}**")

        race_options = sorted({(int(s.get("season", 0)), s["event"]) for s in stints})
        selected_race = st.selectbox(
            "Grand Prix",
            race_options,
            format_func=lambda r: f"{r[0]} {r[1]}" if r[0] else r[1],
        )

        event_stints = [
            s
            for s in stints
            if (int(s.get("season", 0)), s["event"]) == selected_race
        ]
        drivers = sorted({s["driver"] for s in event_stints})
        selected_driver = st.selectbox("Driver", drivers)

        driver_stints = [s for s in event_stints if s["driver"] == selected_driver]
        stint_labels = [
            f"{s['compound']} | Laps {int(s['lap_numbers'][0])}–{int(s['lap_numbers'][-1])} ({len(s['y_deg'])} laps)"
            for s in driver_stints
        ]
        stint_idx = st.selectbox("Stint", range(len(driver_stints)), format_func=lambda i: stint_labels[i])
        stint = driver_stints[stint_idx]

        st.divider()
        st.header("What-If Sector 2 Simulator")
        s2_wide = st.slider("Sector 2 Wider Apex Offset (m)", 0.0, 4.0, 0.0, 0.25)
        s2_agg = st.slider("Sector 2 Lateral Load Change (%)", -15, 35, 0, 5)
        temp_delta = st.slider("Track Temp Delta (°C)", -10, 15, 0, 1)
        compound_choice = st.selectbox(
            "Compound Override",
            ["Original (" + stint["compound"] + ")", "SOFT", "MEDIUM", "HARD"],
        )
        cliff_thresh = st.slider("Cliff Alert Threshold (%)", 40, 85, 50, 5)

        st.divider()
        st.subheader("Held-Out Weekend Metrics")
        st.write(
            f"- **Pace MAE:** `{val_metrics.get('mae_sec', 0.0):.3f} s`\n"
            f"- **Cliff F1:** `{val_metrics.get('f1', 0.0):.3f}`\n"
            f"- **ROC-AUC:** `{val_metrics.get('roc_auc', 0.0):.3f}`"
        )

    compound_override = None if compound_choice.startswith("Original") else compound_choice
    has_what_if = (
        s2_wide != 0.0
        or s2_agg != 0
        or temp_delta != 0
        or compound_override is not None
    )

    base_path = stint["path_x"]
    base_ctx = stint["context_x"]
    base_deg, base_cliff = predict_stint(model, scaler, base_path, base_ctx)

    mod_path, mod_ctx, mod_spatial = apply_sector2_what_if(
        stint,
        s2_wide_offset_m=s2_wide,
        s2_aggression_pct=float(s2_agg),
        track_temp_delta=float(temp_delta),
        compound_override=compound_override,
    )
    mod_deg, mod_cliff = predict_stint(model, scaler, mod_path, mod_ctx)

    # First lap where cliff risk crosses threshold
    base_cliff_laps = np.where(base_cliff >= cliff_thresh)[0]
    mod_cliff_laps = np.where(mod_cliff >= cliff_thresh)[0]
    base_cliff_lap = int(base_cliff_laps[0] + 1) if len(base_cliff_laps) else None
    mod_cliff_lap = int(mod_cliff_laps[0] + 1) if len(mod_cliff_laps) else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Predicted Stint End Pace Loss",
        f"+{mod_deg[-1]:.2f}s",
        delta=f"{mod_deg[-1] - base_deg[-1]:+.2f}s" if has_what_if else None,
        delta_color="inverse",
    )
    c2.metric(
        "Mean Lap Tire Energy",
        f"{float(mod_path[:, 0].mean()):.1f}",
        delta=f"{float(mod_path[:, 0].mean() - base_path[:, 0].mean()):+.1f}" if has_what_if else None,
        delta_color="inverse",
    )
    c3.metric(
        "Predicted Cliff Onset",
        f"Stint Lap {mod_cliff_lap}" if mod_cliff_lap else "No Cliff",
        delta=(
            f"{mod_cliff_lap - base_cliff_lap:+d} laps"
            if (has_what_if and mod_cliff_lap and base_cliff_lap)
            else None
        ),
    )
    c4.metric(
        "Peak Cliff Risk",
        f"{float(mod_cliff.max()):.1f}%",
        delta=f"{float(mod_cliff.max() - base_cliff.max()):+.1f}%" if has_what_if else None,
        delta_color="inverse",
    )

    left_col, right_col = st.columns([1.0, 1.15])
    with left_col:
        base_spatial = stint.get("spatial_rep")
        if base_spatial is not None:
            st.plotly_chart(
                build_track_map(base_spatial, mod_spatial, has_what_if),
                use_container_width=True,
            )
        else:
            st.warning("Spatial (X, Y) coordinates unavailable for this stint.")

    with right_col:
        stint_laps = np.arange(1, len(base_deg) + 1)
        st.plotly_chart(
            build_stint_curves(
                laps=stint_laps,
                actual_deg=stint["y_deg"],
                base_deg=base_deg,
                base_cliff=base_cliff,
                mod_deg=mod_deg,
                mod_cliff=mod_cliff,
                cliff_threshold_pct=float(cliff_thresh),
                has_what_if=has_what_if,
            ),
            use_container_width=True,
        )

    with st.expander("Inspect Stint Physics & Context Tensors"):
        df_inspect = pd.DataFrame(mod_path, columns=config.PATH_FEATURES)
        for j, col_name in enumerate(config.CONTEXT_FEATURES):
            df_inspect[col_name] = mod_ctx[:, j]
        df_inspect["pred_deg_s"] = np.round(mod_deg, 3)
        df_inspect["pred_cliff_pct"] = np.round(mod_cliff, 1)
        df_inspect.insert(0, "stint_lap", np.arange(1, len(df_inspect) + 1))
        st.dataframe(df_inspect, use_container_width=True)


if __name__ == "__main__":
    main()
