"""
Physics-grounded synthetic F1 stint generator for offline testing & portfolio demo mode.

Produces realistic FastF1-compatible stint sequences (with 500-point circuit geometry,
curvature, lateral cornering G-load, racing-line offset, fuel-corrected pace delta,
and thermal cliff behavior) across multiple dry circuits so the entire pipeline and
Streamlit dashboard can be verified even before downloading 10+ races from FastF1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from importlib import import_module

_physics = import_module("src.2_physics_features")


def _generate_circuit_xy(circuit_seed: int, n_points: int = 500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a closed F1-like circuit loop with Sector 1/2/3 corners."""
    rng = np.random.default_rng(circuit_seed)
    theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=True)

    # Smooth closed harmonic loop mimicking fast sweepers + technical Sector 2 chicanes
    r = (
        950.0
        + 260.0 * np.cos(2 * theta + rng.uniform(0, 0.8))
        + 180.0 * np.sin(3 * theta + rng.uniform(0, 0.8))
        + 110.0 * np.cos(5 * theta + rng.uniform(0, 1.2))
        + 65.0 * np.sin(7 * theta)
    )
    x = r * np.cos(theta)
    y = 0.72 * r * np.sin(theta) + 120.0 * np.sin(2 * theta)

    ds = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    dist = np.cumsum(ds)
    dist -= dist[0]
    return dist, x, y


def generate_demo_stints(seed: int = 42) -> list[dict[str, Any]]:
    """
    Generate realistic multi-race, multi-driver stints matching Phase 2 output schema.
    """
    rng = np.random.default_rng(seed)

    circuits = [
        ("Bahrain", 5412.0, 42.0, 26.0, 101),
        ("Saudi Arabia", 6174.0, 36.0, 25.0, 102),
        ("Australia", 5278.0, 34.0, 21.0, 103),
        ("Japan", 5807.0, 38.0, 20.0, 104),
        ("China", 5451.0, 33.0, 19.0, 105),
        ("Miami", 5412.0, 46.0, 29.0, 106),
        ("Spain", 4657.0, 44.0, 27.0, 107),
        ("Austria", 4318.0, 41.0, 24.0, 108),
        ("Great Britain", 5891.0, 31.0, 19.0, 109),
        ("Hungary", 4381.0, 47.0, 29.0, 110),
        ("Italy", 5793.0, 43.0, 28.0, 111),
        ("Abu Dhabi", 5281.0, 35.0, 26.0, 112),
    ]
    drivers = ["VER", "LEC", "NOR", "HAM", "PIA", "SAI", "RUS", "ALO"]
    compounds = [
        ("SOFT", 0, (10, 18), 0.055),
        ("MEDIUM", 1, (16, 26), 0.036),
        ("HARD", 2, (22, 34), 0.023),
    ]

    stints: list[dict[str, Any]] = []

    for event_name, target_len_m, base_track_t, base_air_t, c_seed in circuits:
        dist_raw, base_x, base_y = _generate_circuit_xy(c_seed, config.RESAMPLE_POINTS)
        scale = target_len_m / max(float(dist_raw[-1]), 1.0)
        dist = dist_raw * scale
        base_x = base_x * scale
        base_y = base_y * scale
        kappa_base = _physics.compute_curvature(base_x, base_y, dist)

        # Speed profile inversely related to curvature
        base_speed_kmh = np.clip(315.0 / (1.0 + 115.0 * kappa_base), 78.0, 325.0)
        s2_mask = (dist >= 0.33 * target_len_m) & (dist <= 0.67 * target_len_m)

        for drv in drivers:
            # 2 stints per driver per race
            for stint_num in range(1, 3):
                comp_name, comp_id, (min_l, max_l), base_wear_rate = compounds[
                    (stint_num + drivers.index(drv)) % len(compounds)
                ]
                n_laps = int(rng.integers(min_l, max_l + 1))
                track_temp = float(base_track_t + rng.normal(0.0, 1.5))
                air_temp = float(base_air_t + rng.normal(0.0, 1.0))
                start_age = int(rng.choice([0, 0, 2, 4]))

                # Driver aggressiveness / wide-line tendency
                driver_aggression = float(rng.uniform(0.85, 1.25))
                cliff_onset = float(rng.uniform(0.66, 0.86) * n_laps)

                path_rows = []
                ctx_rows = []
                raw_times = []
                lap_nums = []
                spatial_rep = None

                cum_thermal_stress = 0.0
                base_lap_time = 78.0 + target_len_m / 230.0 + rng.normal(0.0, 0.3)

                for lap_idx in range(n_laps):
                    lap_num = (stint_num - 1) * 18 + lap_idx + 1
                    tyre_age = float(start_age + lap_idx + 1)

                    # Subtle line variation; more lateral drift later in stint
                    drift = (0.45 + 0.04 * lap_idx) * driver_aggression
                    lat_offset_profile = np.abs(
                        drift * (0.6 * np.sin(6 * np.linspace(0, np.pi, config.RESAMPLE_POINTS)) + 0.4 * s2_mask)
                        + rng.normal(0.0, 0.12, size=config.RESAMPLE_POINTS)
                    )

                    v_mps = (base_speed_kmh * (1.0 - 0.0025 * lap_idx)) / 3.6
                    lat_g = (kappa_base * (1.0 + 0.05 * (driver_aggression - 1.0))) * (v_mps**2) / 9.81
                    brake = np.clip(np.gradient(v_mps) < -0.5, 0.0, 1.0).astype(float)
                    long_slip = brake + 0.18 * (v_mps < 45.0)
                    point_energy = lat_g + 0.65 * long_slip * (v_mps / 30.0) + 0.15 * lat_offset_profile

                    ds = target_len_m / (config.RESAMPLE_POINTS - 1)
                    lap_energy = float(np.sum(point_energy) * (ds / 1000.0))
                    max_lat_g = float(np.percentile(lat_g, 99))
                    brake_intensity = float(np.mean(brake * (v_mps / 80.0)))
                    path_offset = float(np.mean(lat_offset_profile))
                    kerb_time = float(np.mean(lat_offset_profile > config.KERB_OFFSET_THRESHOLD_M))

                    path_vec = np.array(
                        [
                            lap_energy,
                            max_lat_g,
                            brake_intensity,
                            path_offset,
                            kerb_time,
                            target_len_m / 1000.0,
                        ],
                        dtype=np.float32,
                    )
                    path_rows.append(path_vec)
                    ctx_rows.append(
                        np.array([float(comp_id), track_temp, air_temp, tyre_age], dtype=np.float32)
                    )

                    # Physics-consistent cumulative thermal degradation + cliff
                    temp_factor = 1.0 + 0.015 * max(track_temp - 32.0, 0.0)
                    energy_factor = lap_energy / 35.0
                    cum_thermal_stress += base_wear_rate * temp_factor * energy_factor * (0.85 + 0.3 * path_offset)

                    cliff_penalty = 0.0
                    if lap_idx >= cliff_onset:
                        over = lap_idx - cliff_onset + 1.0
                        cliff_penalty = 0.22 * (over**1.35)

                    true_deg = cum_thermal_stress - base_wear_rate * temp_factor * energy_factor * (0.85 + 0.3 * path_offset) + cliff_penalty
                    # Raw lap time includes -0.032s/lap fuel burn advantage
                    raw_time = (
                        base_lap_time
                        + true_deg
                        - config.FUEL_BURN_SEC_PER_LAP * lap_idx
                        + float(rng.normal(0.0, 0.035))
                    )
                    raw_times.append(raw_time)
                    lap_nums.append(lap_num)

                    if lap_idx == 0:
                        spatial_rep = {
                            "x": base_x.astype(np.float32),
                            "y": base_y.astype(np.float32),
                            "distance": dist.astype(np.float32),
                            "point_energy": point_energy.astype(np.float32),
                            "kappa": kappa_base.astype(np.float32),
                            "lat_g": lat_g.astype(np.float32),
                            "lateral_offset_m": lat_offset_profile.astype(np.float32),
                        }

                y_deg, y_cliff = _physics.compute_fuel_corrected_targets(
                    np.array(raw_times), np.array(lap_nums)
                )

                stints.append(
                    {
                        "stint_id": f"2024_{event_name}_{drv}_S{stint_num}_{comp_name}",
                        "season": 2024,
                        "event": event_name,
                        "driver": drv,
                        "compound": comp_name,
                        "lap_numbers": np.array(lap_nums, dtype=np.int32),
                        "raw_lap_times": np.array(raw_times, dtype=np.float32),
                        "path_x": np.stack(path_rows, axis=0),
                        "context_x": np.stack(ctx_rows, axis=0),
                        "y_deg": y_deg,
                        "y_cliff": y_cliff,
                        "spatial_rep": spatial_rep,
                    }
                )

    return stints
