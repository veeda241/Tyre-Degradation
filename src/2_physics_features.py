"""
Phase 2: Physics & Racing Line Feature Engineering (2_physics_features.py)

Transforms raw (X, Y, Speed, Throttle, Brake, Distance) lap telemetry into:
  1. Path curvature (kappa) on 500 equidistant distance points
  2. Lateral cornering load (kappa * v^2) & longitudinal slip energy
  3. Racing-line lateral deviation & kerb scrubbing vs. the ideal qualifying line
  4. Fuel-corrected pace degradation (0.032s/lap fuel burn removed) & binary cliff_flag

Usage:
    python src/2_physics_features.py
    python src/2_physics_features.py --input data/raw/raw_stints_2024.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

GRAVITY_MPS2 = 9.81


def resample_lap_telemetry(
    tel: pd.DataFrame, num_points: int = config.RESAMPLE_POINTS
) -> dict[str, np.ndarray]:
    """
    Resample lap telemetry onto `num_points` equidistant distance samples.

    Returns dictionary with arrays of length `num_points`:
      distance, x, y, speed_mps, throttle, brake
    """
    df = tel.sort_values("Distance").drop_duplicates(subset=["Distance"]).copy()
    dist = df["Distance"].to_numpy(dtype=np.float64)
    if len(dist) < 4 or dist[-1] <= dist[0]:
        raise ValueError("Lap telemetry does not span a valid positive distance.")

    dist_norm = dist - dist[0]
    total_dist = float(dist_norm[-1])
    grid = np.linspace(0.0, total_dist, num_points)

    x = np.interp(grid, dist_norm, df["X"].to_numpy(dtype=np.float64))
    y = np.interp(grid, dist_norm, df["Y"].to_numpy(dtype=np.float64))
    speed_kmh = np.interp(grid, dist_norm, df["Speed"].to_numpy(dtype=np.float64))
    throttle = np.interp(grid, dist_norm, df["Throttle"].to_numpy(dtype=np.float64))
    brake = np.interp(grid, dist_norm, df["Brake"].to_numpy(dtype=np.float64))

    return {
        "distance": grid,
        "total_distance": np.array([total_dist], dtype=np.float64),
        "x": x,
        "y": y,
        "speed_mps": np.clip(speed_kmh / 3.6, 0.0, None),
        "throttle": np.clip(throttle / 100.0 if throttle.max() > 1.5 else throttle, 0.0, 1.0),
        "brake": np.clip(brake / 100.0 if brake.max() > 1.5 else brake, 0.0, 1.0),
    }


def compute_curvature(
    x: np.ndarray, y: np.ndarray, distance: np.ndarray
) -> np.ndarray:
    """
    Compute discrete path curvature kappa = |x' y'' - y' x''| / (x'^2 + y'^2)^(3/2).
    """
    ds = float(np.mean(np.diff(distance))) if len(distance) > 1 else 1.0
    ds = max(ds, 1e-3)

    dx = np.gradient(x, ds)
    dy = np.gradient(y, ds)
    ddx = np.gradient(dx, ds)
    ddy = np.gradient(dy, ds)

    denom = np.power(dx**2 + dy**2 + 1e-8, 1.5)
    kappa = np.abs(dx * ddy - dy * ddx) / denom
    # Clamp extreme GPS/interpolation spikes above tightest hairpin curvature (~0.25 1/m)
    return np.clip(kappa, 0.0, 0.25)


def compute_lap_physics_features(
    tel: pd.DataFrame,
    ref_tree: cKDTree | None = None,
    num_points: int = config.RESAMPLE_POINTS,
    kerb_threshold_m: float = config.KERB_OFFSET_THRESHOLD_M,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Compute the 6-element physics stress vector for one lap plus spatial diagnostics.

    Returns:
      path_vec: np.ndarray of shape (6,) ->
        [lap_energy, max_lat_g, brake_intensity, path_offset, kerb_time, distance]
      spatial: dict with resampled (x, y, distance, point_energy, kappa, lat_g, lateral_offset)
    """
    res = resample_lap_telemetry(tel, num_points=num_points)
    dist = res["distance"]
    x, y = res["x"], res["y"]
    v = res["speed_mps"]
    throttle = res["throttle"]
    brake = res["brake"]
    total_dist = float(res["total_distance"][0])

    # 1. Path Curvature
    kappa = compute_curvature(x, y, dist)

    # 2. Lateral cornering acceleration (a_lat = kappa * v^2) & longitudinal slip proxy
    lat_accel = kappa * (v**2)
    lat_g = lat_accel / GRAVITY_MPS2

    d_throttle = np.abs(np.gradient(throttle))
    # Longitudinal demand combines braking effort and rapid throttle application
    long_slip = brake + 0.5 * d_throttle * (1.0 + throttle)

    # Point-wise tire energy density (normalized by distance step)
    ds = max(total_dist / max(num_points - 1, 1), 1e-3)
    point_energy = (lat_g + 0.65 * long_slip * (v / 30.0))
    lap_energy = float(np.sum(point_energy) * (ds / 1000.0))
    max_lat_g = float(np.percentile(lat_g, 99))
    brake_intensity = float(np.mean(brake * (v / 80.0)))

    # 3. Racing line deviation vs ideal qualifying line
    if ref_tree is not None:
        coords = np.column_stack([x, y])
        lateral_offset, _ = ref_tree.query(coords, k=1)
        # FastF1 X/Y coordinates are in 1/10 meter units (decimeters); scale to meters
        # if typical circuit bounding box spans > 10,000 units.
        coord_span = max(float(np.ptp(x)), float(np.ptp(y)))
        scale_to_m = 0.1 if coord_span > 5000.0 else 1.0
        lateral_offset_m = lateral_offset * scale_to_m
    else:
        lateral_offset_m = np.zeros_like(x)

    path_offset = float(np.mean(lateral_offset_m))
    kerb_time = float(np.mean(lateral_offset_m > kerb_threshold_m))

    path_vec = np.array(
        [
            lap_energy,
            max_lat_g,
            brake_intensity,
            path_offset,
            kerb_time,
            total_dist / 1000.0,  # circuit lap distance in km
        ],
        dtype=np.float32,
    )

    spatial = {
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "distance": dist.astype(np.float32),
        "point_energy": point_energy.astype(np.float32),
        "kappa": kappa.astype(np.float32),
        "lat_g": lat_g.astype(np.float32),
        "lateral_offset_m": lateral_offset_m.astype(np.float32),
    }
    return path_vec, spatial


def compute_fuel_corrected_targets(
    raw_lap_times: np.ndarray,
    lap_numbers: np.ndarray,
    fuel_burn_sec_per_lap: float = config.FUEL_BURN_SEC_PER_LAP,
    cliff_delta_threshold: float = config.CLIFF_DELTA_THRESHOLD,
    lookahead_laps: int = config.CLIFF_LOOKAHEAD_LAPS,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Isolate pure tyre degradation by removing the ~0.032s/lap fuel-burn speed gain,
    then subtracting Lap 1 of the stint.

    Because burning fuel lightens the car (~0.032s faster per lap), the fuel effect
    relative to stint start is `-0.032 * (lap - start_lap)`. Subtracting that fuel
    effect adds `+0.032 * (lap - start_lap)` back to raw lap times:
        fuel_corrected = raw_lap_time + 0.032 * (lap_number - stint_start_lap)
        y_deg = fuel_corrected - fuel_corrected[0]

    Creates binary `cliff_flag = 1` if degradation jumps by > 0.25s over the next 2 laps.
    """
    raw = np.asarray(raw_lap_times, dtype=np.float64)
    laps = np.asarray(lap_numbers, dtype=np.float64)
    rel_laps = laps - laps[0]

    fuel_corrected = raw + fuel_burn_sec_per_lap * rel_laps
    y_deg = (fuel_corrected - fuel_corrected[0]).astype(np.float32)

    n = len(y_deg)
    y_cliff = np.zeros(n, dtype=np.float32)
    for t in range(n):
        end_idx = min(n, t + lookahead_laps + 1)
        if t + 1 < end_idx:
            future_jump = float(np.max(y_deg[t + 1 : end_idx]) - y_deg[t])
            if future_jump > cliff_delta_threshold:
                y_cliff[t] = 1.0

    return y_deg, y_cliff


def build_reference_tree(ref_line: pd.DataFrame | None) -> cKDTree | None:
    """Create a KD-tree over the resampled qualifying reference racing line."""
    if ref_line is None or ref_line.empty:
        return None
    df = ref_line.sort_values("Distance").drop_duplicates(subset=["Distance"])
    dist = df["Distance"].to_numpy(dtype=np.float64)
    if len(dist) < 10 or dist[-1] <= dist[0]:
        return None
    dist_norm = dist - dist[0]
    grid = np.linspace(0.0, float(dist_norm[-1]), config.RESAMPLE_POINTS)
    rx = np.interp(grid, dist_norm, df["X"].to_numpy(dtype=np.float64))
    ry = np.interp(grid, dist_norm, df["Y"].to_numpy(dtype=np.float64))
    return cKDTree(np.column_stack([rx, ry]))


def process_raw_events(
    raw_events: list[dict[str, Any]],
    save_spatial: bool = True,
) -> list[dict[str, Any]]:
    """Convert raw extracted event stints into model-ready physics sequences."""
    processed_stints: list[dict[str, Any]] = []

    for ev in raw_events:
        ref_tree = build_reference_tree(ev.get("reference_line"))
        for stint in ev["stints"]:
            laps = stint["laps"]
            if len(laps) < config.MIN_STINT_LAPS:
                continue

            path_rows: list[np.ndarray] = []
            context_rows: list[np.ndarray] = []
            raw_times: list[float] = []
            lap_nums: list[int] = []
            spatial_laps: list[dict[str, np.ndarray]] = []

            compound_id = float(config.COMPOUND_MAP.get(stint["compound"].upper(), 1))

            valid_stint = True
            for lap_rec in laps:
                try:
                    path_vec, spatial = compute_lap_physics_features(
                        lap_rec["telemetry"], ref_tree=ref_tree
                    )
                except ValueError:
                    valid_stint = False
                    break

                path_rows.append(path_vec)
                context_rows.append(
                    np.array(
                        [
                            compound_id,
                            float(lap_rec["track_temp"]),
                            float(lap_rec["air_temp"]),
                            float(lap_rec["tyre_age"]),
                        ],
                        dtype=np.float32,
                    )
                )
                raw_times.append(float(lap_rec["lap_time_sec"]))
                lap_nums.append(int(lap_rec["lap_number"]))
                if save_spatial:
                    spatial_laps.append(spatial)

            if not valid_stint or len(path_rows) < config.MIN_STINT_LAPS:
                continue

            y_deg, y_cliff = compute_fuel_corrected_targets(
                np.array(raw_times), np.array(lap_nums)
            )

            record: dict[str, Any] = {
                "stint_id": stint["stint_id"],
                "season": stint["season"],
                "event": stint["event"],
                "driver": stint["driver"],
                "compound": stint["compound"],
                "lap_numbers": np.array(lap_nums, dtype=np.int32),
                "raw_lap_times": np.array(raw_times, dtype=np.float32),
                "path_x": np.stack(path_rows, axis=0),        # (L, 6)
                "context_x": np.stack(context_rows, axis=0),  # (L, 4)
                "y_deg": y_deg,                               # (L,)
                "y_cliff": y_cliff,                           # (L,)
            }
            if save_spatial and spatial_laps:
                record["spatial_rep"] = spatial_laps[0]
            processed_stints.append(record)

    return processed_stints


def run_feature_pipeline(
    input_path: Path | list[Path] | None = None,
    output_path: Path | None = None,
) -> Path:
    """Load Phase 1 raw stints, compute Phase 2 physics features, and save processed stints."""
    config.ensure_directories()
    if input_path is None:
        in_files = sorted(config.RAW_DATA_DIR.glob("raw_stints_*.pkl"))
        if not in_files:
            in_files = [config.RAW_DATA_DIR / f"raw_stints_{config.DEFAULT_SEASON}.pkl"]
    elif isinstance(input_path, list):
        in_files = input_path
    else:
        in_files = [input_path]

    out_file = output_path or (config.PROCESSED_DATA_DIR / "processed_stints.pkl")

    raw_events: list[dict[str, Any]] = []
    for fpath in in_files:
        print(f"[Physics] Loading raw telemetry from {fpath}...")
        with open(fpath, "rb") as f:
            raw_events.extend(pickle.load(f))

    processed = process_raw_events(raw_events)
    with open(out_file, "wb") as f:
        pickle.dump(processed, f, protocol=pickle.HIGHEST_PROTOCOL)

    total_laps = sum(len(s["y_deg"]) for s in processed)
    cliff_rate = (
        float(np.mean(np.concatenate([s["y_cliff"] for s in processed]))) if processed else 0.0
    )
    n_events = len({(s["season"], s["event"]) for s in processed})
    print(
        f"[Done] Processed {len(processed)} stints across {n_events} races ({total_laps} laps, "
        f"cliff rate={cliff_rate:.1%}) -> {out_file}"
    )
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Physics & racing-line feature pipeline.")
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=None,
        help="Path(s) to Phase 1 raw pickle(s); defaults to all data/raw/raw_stints_*.pkl",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output processed pickle path")
    args = parser.parse_args()
    run_feature_pipeline(input_path=args.input, output_path=args.output)


if __name__ == "__main__":
    main()
