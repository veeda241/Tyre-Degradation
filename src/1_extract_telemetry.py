"""
Phase 1: Data Extraction & Cleaning (1_extract_telemetry.py)

Supports two telemetry backends producing an identical Phase 2 schema:
  - `openf1` (default): https://api.openf1.org/v1 REST API (no F1TV login needed)
  - `fastf1`: https://github.com/theOehrly/Fast-F1 (requires F1TV auth on v3.9+ for uncached live timing)
  - `auto`: uses `fastf1` when F1 credentials or `--auth-method` are configured, falling back to `openf1`

In both modes, this script:
  1. Removes pit-in and pit-out laps
  2. Removes Safety Car, VSC, yellow-flag, and red-flag laps
  3. Removes traffic / dirty-air laps (< 1.0s gap to car ahead)
  4. Groups consecutive clean laps on the same tyre set into contiguous stints (>= 5 laps)
  5. Saves synchronized (Distance, X, Y, Speed, Throttle, Brake) telemetry + Qualifying reference line

Usage:
    python src/1_extract_telemetry.py --season 2024
    python src/1_extract_telemetry.py --season 2024 --source openf1 --events Bahrain Spain
    python src/1_extract_telemetry.py --season 2024 --source fastf1 --auth-method browser
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


class OpenF1Client:
    """Rate-limited, disk-cached REST client for the OpenF1 API."""

    def __init__(
        self,
        base_url: str = config.OPENF1_BASE_URL,
        cache_dir: Path = config.OPENF1_CACHE_DIR,
        min_interval_sec: float = 2.1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0
        self._session = requests.Session()

    def _cache_file(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def get(self, endpoint: str, query: str = "") -> list[dict[str, Any]]:
        """
        Fetch an OpenF1 endpoint with optional raw query string (supporting `<`, `>`).
        Respects OpenF1's 30 req/min limit and Retry-After headers; caches responses on disk.
        """
        ep = endpoint.lstrip("/")
        url = f"{self.base_url}/{ep}" + (f"?{query}" if query else "")
        cache_path = self._cache_file(url)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        for attempt in range(5):
            elapsed = time.time() - self._last_req_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)

            self._last_req_ts = time.time()
            resp = self._session.get(url, timeout=45)

            if resp.status_code == 404:
                data: list[dict[str, Any]] = []
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                return data

            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 60))
                wait_s = max(2, retry_after) + 1
                print(f"  [RateLimit] OpenF1 429; waiting {wait_s}s before retry...")
                time.sleep(wait_s)
                continue

            if resp.status_code >= 500:
                wait_s = min(10.0, 1.0 * (2**attempt))
                time.sleep(wait_s)
                continue

            resp.raise_for_status()
            data = resp.json()
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            return data

        raise RuntimeError(f"OpenF1 request failed after retries: {url}")


# ---------------------------------------------------------------------------
# Shared Clean-Lap Filtering & Stint Segmentation
# ---------------------------------------------------------------------------

def _compute_time_gap_to_car_ahead(laps: pd.DataFrame) -> pd.Series:
    """
    Estimate each lap's time gap (seconds) to the car immediately ahead at lap finish.

    Uses `GapToAheadSec` if already populated (e.g. from OpenF1 `/intervals`),
    otherwise computes lap-finish `Time` differences across cars.
    """
    if "GapToAheadSec" in laps.columns:
        return pd.to_numeric(laps["GapToAheadSec"], errors="coerce").fillna(np.inf)

    if "Time" not in laps.columns or laps.empty:
        return pd.Series(np.inf, index=laps.index, dtype=float)

    valid_time = laps["Time"].dropna()
    if valid_time.empty:
        return pd.Series(np.inf, index=laps.index, dtype=float)

    df = laps[["Driver", "LapNumber", "Time"]].copy()
    df["TimeSec"] = df["Time"].dt.total_seconds()
    df = df.sort_values(["LapNumber", "TimeSec"], kind="mergesort")
    df["GapSec"] = df.groupby("LapNumber")["TimeSec"].diff().fillna(np.inf)
    return df["GapSec"].reindex(laps.index).fillna(np.inf)


def filter_clean_laps(
    laps: pd.DataFrame,
    min_gap_sec: float = config.MIN_DRIVER_AHEAD_GAP_SEC,
    green_status: str = config.TRACK_STATUS_GREEN,
) -> pd.DataFrame:
    """
    Filter out pit laps, non-green track status laps, inaccurate laps, and dirty-air laps.

    Filters applied:
      1. PitInTime.isna() & PitOutTime.isna()
      2. TrackStatus == '1' (green flag only; removes SC, VSC, yellow/red flags)
      3. Valid LapTime and dry/known compound
      4. Driver-ahead gap >= min_gap_sec (removes dirty-air traffic laps)
    """
    if laps.empty:
        return laps.copy()

    df = laps.copy()
    df["GapToAheadSec"] = _compute_time_gap_to_car_ahead(df)

    mask = (
        df["PitInTime"].isna()
        & df["PitOutTime"].isna()
        & (df["TrackStatus"].astype(str).str.strip() == str(green_status))
        & df["LapTime"].notna()
        & df["Compound"].notna()
        & (df["GapToAheadSec"] >= float(min_gap_sec))
    )

    if "IsAccurate" in df.columns:
        mask &= df["IsAccurate"].fillna(True).astype(bool)

    return df.loc[mask].copy()


def segment_consecutive_stints(
    clean_laps: pd.DataFrame, min_stint_laps: int = config.MIN_STINT_LAPS
) -> pd.DataFrame:
    """
    Group consecutive clean laps on the same tyre set (Driver + Stint + Compound)
    into contiguous stints, discarding stints shorter than `min_stint_laps`.
    """
    if clean_laps.empty:
        return clean_laps.copy()

    df = clean_laps.sort_values(["Driver", "LapNumber"]).copy()
    stint_col = df["Stint"] if "Stint" in df.columns else 1
    df["_stint_raw"] = stint_col

    lap_diff = df.groupby(["Driver", "_stint_raw", "Compound"])["LapNumber"].diff().fillna(1)
    df["_break"] = (lap_diff != 1).astype(int)
    df["CleanStintSeq"] = df.groupby(["Driver", "_stint_raw", "Compound"])["_break"].cumsum()
    df["StintKey"] = (
        df["Driver"].astype(str)
        + "_S"
        + df["_stint_raw"].astype(str)
        + "_"
        + df["Compound"].astype(str)
        + "_R"
        + df["CleanStintSeq"].astype(str)
    )

    counts = df.groupby("StintKey")["LapNumber"].transform("count")
    df = df.loc[counts >= int(min_stint_laps)].copy()
    return df.drop(columns=["_stint_raw", "_break"], errors="ignore")


# ---------------------------------------------------------------------------
# OpenF1 Backend
# ---------------------------------------------------------------------------

def _parse_ts(series_or_list: Any) -> pd.Series:
    return pd.to_datetime(series_or_list, format="ISO8601", utc=True, errors="coerce")


def _build_non_green_windows(
    rc_rows: list[dict[str, Any]],
) -> tuple[list[tuple[pd.Timestamp, pd.Timestamp]], set[int]]:
    """Parse OpenF1 `race_control` messages into non-green intervals & flagged laps."""
    if not rc_rows:
        return [], set()

    rc_df = pd.DataFrame(rc_rows)
    rc_df["ts"] = _parse_ts(rc_df["date"])
    rc_df = rc_df.dropna(subset=["ts"]).sort_values("ts")

    flagged_laps: set[int] = set()
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    sc_active_start: pd.Timestamp | None = None
    flag_active_start: pd.Timestamp | None = None

    for row in rc_df.itertuples(index=False):
        cat = str(getattr(row, "category", "") or "")
        flag = str(getattr(row, "flag", "") or "").upper()
        msg = str(getattr(row, "message", "") or "").upper()
        lap_num = getattr(row, "lap_number", None)
        ts = getattr(row, "ts")

        if cat == "SafetyCar":
            if "DEPLOYED" in msg:
                sc_active_start = sc_active_start or ts
                if pd.notna(lap_num):
                    flagged_laps.add(int(lap_num))
            elif any(k in msg for k in ("ENDING", "IN THIS LAP", "GREEN", "CLEAR")):
                if sc_active_start is not None:
                    windows.append((sc_active_start, ts))
                    sc_active_start = None
                if pd.notna(lap_num):
                    flagged_laps.add(int(lap_num))

        if flag in {"YELLOW", "DOUBLE YELLOW", "RED"}:
            flag_active_start = flag_active_start or ts
            if pd.notna(lap_num):
                flagged_laps.add(int(lap_num))
        elif flag in {"CLEAR", "GREEN"} and flag_active_start is not None:
            windows.append((flag_active_start, ts))
            flag_active_start = None

    if sc_active_start is not None:
        windows.append((sc_active_start, sc_active_start + pd.Timedelta(seconds=120)))
    if flag_active_start is not None:
        windows.append((flag_active_start, flag_active_start + pd.Timedelta(seconds=60)))

    return windows, flagged_laps


def _is_green_lap(
    t_start: pd.Timestamp,
    t_end: pd.Timestamp,
    lap_number: int,
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    flagged_laps: set[int],
) -> bool:
    if lap_number in flagged_laps:
        return False
    for w_start, w_end in windows:
        if t_start <= w_end and t_end >= w_start:
            return False
    return True


def _merge_car_and_location_telemetry(
    car_rows: list[dict[str, Any]],
    loc_rows: list[dict[str, Any]],
) -> pd.DataFrame | None:
    """Synchronize OpenF1 `car_data` and `location` and integrate Speed to compute Distance."""
    if len(car_rows) < 20 or len(loc_rows) < 20:
        return None

    car_df = pd.DataFrame(car_rows)
    loc_df = pd.DataFrame(loc_rows)

    car_df["ts"] = _parse_ts(car_df["date"])
    loc_df["ts"] = _parse_ts(loc_df["date"])
    car_df = car_df.dropna(subset=["ts", "speed"]).sort_values("ts")
    loc_df = loc_df.dropna(subset=["ts", "x", "y"]).sort_values("ts")

    if len(car_df) < 20 or len(loc_df) < 20:
        return None

    t_car = car_df["ts"].astype("int64").to_numpy() / 1e9
    t_loc = loc_df["ts"].astype("int64").to_numpy() / 1e9

    _, car_idx = np.unique(t_car, return_index=True)
    _, loc_idx = np.unique(t_loc, return_index=True)
    t_car = t_car[car_idx]
    car_df = car_df.iloc[car_idx]
    t_loc = t_loc[loc_idx]
    loc_df = loc_df.iloc[loc_idx]

    x_interp = np.interp(t_car, t_loc, loc_df["x"].to_numpy(dtype=np.float64))
    y_interp = np.interp(t_car, t_loc, loc_df["y"].to_numpy(dtype=np.float64))
    speed_kmh = car_df["speed"].to_numpy(dtype=np.float64)
    throttle = car_df["throttle"].to_numpy(dtype=np.float64)
    brake = car_df["brake"].to_numpy(dtype=np.float64)

    dt = np.clip(np.diff(t_car, prepend=t_car[0]), 0.0, 2.0)
    dist = np.cumsum((speed_kmh / 3.6) * dt)

    if len(dist) < 20 or dist[-1] <= 500.0:
        return None

    return pd.DataFrame(
        {
            "Distance": dist,
            "X": x_interp,
            "Y": y_interp,
            "Speed": speed_kmh,
            "Throttle": throttle,
            "Brake": brake,
        }
    )


def _match_openf1_session(
    sessions: list[dict[str, Any]], event_name: str
) -> dict[str, Any] | None:
    aliases = config.EVENT_ALIASES.get(event_name.lower(), [event_name])
    if isinstance(aliases, str):
        aliases = [aliases]
    needles = [a.lower() for a in aliases]

    now_utc = pd.Timestamp.now(tz="UTC")
    for sess in sessions:
        date_str = sess.get("date_start")
        if date_str:
            dt = pd.to_datetime(date_str, format="ISO8601", utc=True, errors="coerce")
            if pd.notna(dt) and dt > now_utc:
                continue  # skip future scheduled races that haven't occurred yet

        haystack = " ".join(
            str(sess.get(k, "") or "")
            for k in ("location", "circuit_short_name", "country_name")
        ).lower()
        if any(needle in haystack for needle in needles):
            return sess
    return None


def _extract_quali_reference_openf1(
    client: OpenF1Client, meeting_key: int
) -> pd.DataFrame | None:
    quali_sessions = client.get(
        "sessions", f"meeting_key={meeting_key}&session_name=Qualifying"
    )
    if not quali_sessions:
        return None

    q_sk = quali_sessions[0]["session_key"]
    q_laps = client.get("laps", f"session_key={q_sk}")
    valid = [
        l
        for l in q_laps
        if l.get("lap_duration")
        and l.get("date_start")
        and not l.get("is_pit_out_lap")
        and float(l["lap_duration"]) > 55.0
    ]
    if not valid:
        return None

    fastest = min(valid, key=lambda l: float(l["lap_duration"]))
    drv = fastest["driver_number"]
    t_start = pd.to_datetime(fastest["date_start"], format="ISO8601", utc=True)
    t_end = t_start + pd.Timedelta(seconds=float(fastest["lap_duration"]))
    s_iso = t_start.strftime("%Y-%m-%dT%H:%M:%S")
    e_iso = (t_end + pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S")

    car = client.get(
        "car_data", f"session_key={q_sk}&driver_number={drv}&date>={s_iso}&date<={e_iso}"
    )
    loc = client.get(
        "location", f"session_key={q_sk}&driver_number={drv}&date>={s_iso}&date<={e_iso}"
    )
    tel = _merge_car_and_location_telemetry(car, loc)
    return tel[["Distance", "X", "Y", "Speed"]].copy() if tel is not None else None


def _parse_interval_sec(val: Any) -> float:
    if val is None:
        return float(np.inf)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(np.inf)


def extract_event_openf1(
    client: OpenF1Client,
    race_session: dict[str, Any],
    event_name: str,
    season: int,
    max_drivers: int | None = None,
) -> dict[str, Any] | None:
    """Download, filter, and segment one dry Grand Prix using OpenF1."""
    sk = int(race_session["session_key"])
    mk = int(race_session["meeting_key"])
    print(f"[Extract:OpenF1] Loading {season} {event_name} Race (session_key={sk})...")

    weather_rows = client.get("weather", f"session_key={sk}")
    if weather_rows:
        w_df = pd.DataFrame(weather_rows)
        rain_frac = pd.to_numeric(w_df.get("rainfall"), errors="coerce").fillna(0).gt(0).mean()
        if rain_frac > 0.05:
            print(f"  [Skip] {event_name} appears wet (rainfall>{rain_frac:.1%}); skipping.")
            return None
        w_df["ts"] = _parse_ts(w_df["date"])
        w_df = w_df.dropna(subset=["ts"]).sort_values("ts")
        default_track_t = float(pd.to_numeric(w_df["track_temperature"], errors="coerce").median())
        default_air_t = float(pd.to_numeric(w_df["air_temperature"], errors="coerce").median())
    else:
        w_df = pd.DataFrame()
        default_track_t, default_air_t = 35.0, 25.0

    drivers_rows = client.get("drivers", f"session_key={sk}")
    drv_map = {
        int(d["driver_number"]): str(d.get("name_acronym") or d["driver_number"])
        for d in drivers_rows
    }

    stint_rows = client.get("stints", f"session_key={sk}")
    lap_rows = client.get("laps", f"session_key={sk}")
    pit_rows = client.get("pit", f"session_key={sk}")
    rc_rows = client.get("race_control", f"session_key={sk}")
    interval_rows = client.get("intervals", f"session_key={sk}")

    if not stint_rows or not lap_rows:
        print(f"  [Skip] Missing stints or laps for {event_name}.")
        return None

    wet_comp = sum(
        1 for s in stint_rows if str(s.get("compound", "")).upper() in {"INTERMEDIATE", "WET"}
    )
    if wet_comp / max(len(stint_rows), 1) > 0.10:
        print(f"  [Skip] {event_name} used wet/inter tyres; skipping.")
        return None

    pit_in_set = {(int(p["driver_number"]), int(p["lap_number"])) for p in pit_rows}
    non_green_windows, flagged_laps = _build_non_green_windows(rc_rows)

    intervals_by_drv: dict[int, pd.DataFrame] = {}
    if interval_rows:
        iv_df = pd.DataFrame(interval_rows)
        iv_df["ts"] = _parse_ts(iv_df["date"])
        iv_df["gap_sec"] = iv_df["interval"].apply(_parse_interval_sec)
        iv_df = iv_df.dropna(subset=["ts"]).sort_values("ts")
        for dnum, grp in iv_df.groupby("driver_number"):
            intervals_by_drv[int(dnum)] = grp

    stint_lookup: dict[tuple[int, int], tuple[int, str, int]] = {}
    for st_row in stint_rows:
        if (
            st_row.get("driver_number") is None
            or st_row.get("stint_number") is None
            or st_row.get("lap_start") is None
            or st_row.get("lap_end") is None
        ):
            continue
        dnum = int(st_row["driver_number"])
        snum = int(st_row["stint_number"])
        comp = str(st_row.get("compound") or "UNKNOWN").upper()
        age0 = int(st_row.get("tyre_age_at_start") or 0)
        l_start, l_end = int(st_row["lap_start"]), int(st_row["lap_end"])
        for ln in range(l_start, l_end + 1):
            stint_lookup[(dnum, ln)] = (snum, comp, age0 + (ln - l_start + 1))

    lap_records_tbl: list[dict[str, Any]] = []
    for lr in lap_rows:
        dnum = int(lr["driver_number"])
        lnum = int(lr["lap_number"])
        dur = lr.get("lap_duration")
        dstart = lr.get("date_start")
        if dur is None or dstart is None or float(dur) <= 0.0:
            continue

        t_start = pd.to_datetime(dstart, format="ISO8601", utc=True, errors="coerce")
        if pd.isna(t_start):
            continue
        t_end = t_start + pd.Timedelta(seconds=float(dur))

        st_info = stint_lookup.get((dnum, lnum))
        if st_info is None:
            continue
        snum, comp, tyre_age = st_info

        is_pit_in = (dnum, lnum) in pit_in_set
        is_pit_out = bool(lr.get("is_pit_out_lap", False))
        is_green = _is_green_lap(t_start, t_end, lnum, non_green_windows, flagged_laps)

        gap_sec = float(np.inf)
        iv_drv = intervals_by_drv.get(dnum)
        if iv_drv is not None and not iv_drv.empty:
            iv_lap = iv_drv.loc[(iv_drv["ts"] >= t_start) & (iv_drv["ts"] <= t_end), "gap_sec"]
            if not iv_lap.empty:
                gap_sec = float(iv_lap.median())
            else:
                nearest_i = (iv_drv["ts"] - t_end).abs().idxmin()
                gap_sec = float(iv_drv.loc[nearest_i, "gap_sec"])

        lap_records_tbl.append(
            {
                "DriverNumber": dnum,
                "Driver": drv_map.get(dnum, str(dnum)),
                "LapNumber": lnum,
                "LapTime": pd.Timedelta(seconds=float(dur)),
                "LapDurationSec": float(dur),
                "TimeStart": t_start,
                "TimeEnd": t_end,
                "PitInTime": pd.Timedelta(seconds=1) if is_pit_in else pd.NaT,
                "PitOutTime": pd.Timedelta(seconds=1) if is_pit_out else pd.NaT,
                "TrackStatus": "1" if is_green else "4",
                "Compound": comp if comp != "UNKNOWN" else None,
                "Stint": snum,
                "TyreAge": float(tyre_age),
                "GapToAheadSec": gap_sec,
            }
        )

    laps_df = pd.DataFrame(lap_records_tbl)
    clean_laps = filter_clean_laps(laps_df)
    stint_laps = segment_consecutive_stints(clean_laps)
    if stint_laps.empty:
        print(f"  [Skip] No clean stints >= {config.MIN_STINT_LAPS} laps for {event_name}.")
        return None

    ref_line = _extract_quali_reference_openf1(client, mk)

    # Fetch full-session car_data & location once per driver (minimizes API calls)
    unique_drivers = list(dict.fromkeys(int(d) for d in stint_laps["DriverNumber"]))
    if max_drivers is not None:
        unique_drivers = unique_drivers[: int(max_drivers)]

    driver_tel_cache: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for dnum in unique_drivers:
        try:
            car_rows = client.get("car_data", f"session_key={sk}&driver_number={dnum}")
            loc_rows = client.get("location", f"session_key={sk}&driver_number={dnum}")
        except Exception as exc:
            print(f"  [Warn] Skipping driver {dnum} in {event_name}: {exc}")
            continue
        if not car_rows or not loc_rows:
            continue
        c_df = pd.DataFrame(car_rows)
        l_df = pd.DataFrame(loc_rows)
        c_df["ts"] = _parse_ts(c_df["date"])
        l_df["ts"] = _parse_ts(l_df["date"])
        driver_tel_cache[dnum] = (c_df, l_df)

    stints: list[dict[str, Any]] = []
    for stint_key, grp in stint_laps.groupby("StintKey", sort=False):
        grp = grp.sort_values("LapNumber")
        dnum = int(grp["DriverNumber"].iloc[0])
        if dnum not in driver_tel_cache:
            continue

        driver = str(grp["Driver"].iloc[0])
        compound = str(grp["Compound"].iloc[0]).upper()
        car_df, loc_df = driver_tel_cache[dnum]

        lap_entries: list[dict[str, Any]] = []
        for _, row in grp.iterrows():
            t0, t1 = row["TimeStart"], row["TimeEnd"]
            c_slice = car_df.loc[(car_df["ts"] >= t0) & (car_df["ts"] <= t1)].to_dict("records")
            l_slice = loc_df.loc[(loc_df["ts"] >= t0) & (loc_df["ts"] <= t1)].to_dict("records")
            tel = _merge_car_and_location_telemetry(c_slice, l_slice)
            if tel is None:
                continue

            track_t, air_t = default_track_t, default_air_t
            if not w_df.empty:
                nearest_w = (w_df["ts"] - t1).abs().idxmin()
                t_val = pd.to_numeric(w_df.loc[nearest_w, "track_temperature"], errors="coerce")
                a_val = pd.to_numeric(w_df.loc[nearest_w, "air_temperature"], errors="coerce")
                if pd.notna(t_val):
                    track_t = float(t_val)
                if pd.notna(a_val):
                    air_t = float(a_val)

            lap_entries.append(
                {
                    "lap_number": int(row["LapNumber"]),
                    "lap_time_sec": float(row["LapDurationSec"]),
                    "tyre_age": float(row["TyreAge"]),
                    "track_temp": track_t,
                    "air_temp": air_t,
                    "telemetry": tel,
                }
            )

        if len(lap_entries) >= config.MIN_STINT_LAPS:
            stints.append(
                {
                    "event": event_name,
                    "season": season,
                    "stint_id": f"{season}_{event_name}_{stint_key}",
                    "driver": driver,
                    "compound": compound,
                    "laps": lap_entries,
                }
            )

    if not stints:
        print(f"  [Skip] No stints had valid synchronized telemetry for {event_name}.")
        return None

    if ref_line is None:
        fastest_lap = min(
            (lp for st in stints for lp in st["laps"]),
            key=lambda lp: lp["lap_time_sec"],
        )
        ref_line = fastest_lap["telemetry"][["Distance", "X", "Y", "Speed"]].copy()

    print(f"  [OK] {event_name} (OpenF1): extracted {len(stints)} clean stints.")
    return {
        "season": season,
        "event": event_name,
        "reference_line": ref_line,
        "stints": stints,
    }


# ---------------------------------------------------------------------------
# FastF1 Backend (https://github.com/theOehrly/Fast-F1)
# ---------------------------------------------------------------------------

def _configure_fastf1(auth_method: str | None = None) -> Any:
    import fastf1

    cache_dir = config.DATA_DIR / "fastf1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(fastf1.Cache, "configure"):
        fastf1.Cache.configure(cache_dir=str(cache_dir))
    else:
        fastf1.Cache.enable_cache(str(cache_dir))

    if auth_method and hasattr(fastf1, "set_auth_method"):
        fastf1.set_auth_method(auth_method)
    return fastf1


def _extract_lap_telemetry_fastf1(lap: Any) -> pd.DataFrame | None:
    try:
        tel = lap.get_telemetry()
    except Exception:
        return None
    if tel is None or tel.empty:
        return None
    if "Distance" not in tel.columns:
        try:
            tel = tel.add_distance()
        except Exception:
            return None
    try:
        tel = tel.add_driver_ahead()
    except Exception:
        pass

    required = ["Distance", "X", "Y", "Speed", "Throttle", "Brake"]
    if any(col not in tel.columns for col in required):
        return None

    keep_cols = list(required)
    for optional in ("DriverAhead", "DistanceToDriverAhead"):
        if optional in tel.columns:
            keep_cols.append(optional)

    out = tel[keep_cols].copy()
    out["Brake"] = out["Brake"].astype(float)
    out = out.dropna(subset=["Distance", "X", "Y", "Speed"]).reset_index(drop=True)
    return out if len(out) >= 20 else None


def _has_fastf1_dirty_air(
    tel: pd.DataFrame, min_gap_sec: float = config.MIN_DRIVER_AHEAD_GAP_SEC
) -> bool:
    if "DistanceToDriverAhead" not in tel.columns or "DriverAhead" not in tel.columns:
        return False
    has_ahead = tel["DriverAhead"].astype(str).str.strip() != ""
    if not has_ahead.any():
        return False
    sub = tel.loc[has_ahead]
    dist_ahead = pd.to_numeric(sub["DistanceToDriverAhead"], errors="coerce")
    speed_mps = np.maximum(pd.to_numeric(sub["Speed"], errors="coerce") / 3.6, 5.0)
    time_gap = (dist_ahead / speed_mps).dropna()
    return False if time_gap.empty else float(time_gap.median()) < float(min_gap_sec)


def extract_event_fastf1(
    fastf1_mod: Any, season: int, event_name: str
) -> dict[str, Any] | None:
    """Download, filter, and segment one dry Grand Prix using FastF1."""
    print(f"[Extract:FastF1] Loading {season} {event_name} Race...")
    session = fastf1_mod.get_session(season, event_name, "R")
    session.load(laps=True, telemetry=True, weather=True, messages=False)

    laps_df = session.laps  # raises DataNotLoadedError if F1TV auth failed
    weather = getattr(session, "weather_data", None)
    if weather is not None and not weather.empty and "Rainfall" in weather.columns:
        if pd.to_numeric(weather["Rainfall"], errors="coerce").fillna(0).mean() > 0.05:
            print(f"  [Skip] {event_name} appears wet; skipping.")
            return None

    if "Compound" in laps_df.columns:
        if laps_df["Compound"].astype(str).str.upper().isin(["INTERMEDIATE", "WET"]).mean() > 0.10:
            print(f"  [Skip] {event_name} used wet/inter tyres; skipping.")
            return None

    clean_laps = filter_clean_laps(laps_df)
    stint_laps = segment_consecutive_stints(clean_laps)
    if stint_laps.empty:
        print(f"  [Skip] No clean stints >= {config.MIN_STINT_LAPS} laps for {event_name}.")
        return None

    default_track_t, default_air_t = 35.0, 25.0
    if weather is not None and not weather.empty:
        t_med = pd.to_numeric(weather.get("TrackTemp"), errors="coerce").median()
        a_med = pd.to_numeric(weather.get("AirTemp"), errors="coerce").median()
        if pd.notna(t_med):
            default_track_t = float(t_med)
        if pd.notna(a_med):
            default_air_t = float(a_med)

    ref_line = None
    try:
        quali = fastf1_mod.get_session(season, event_name, "Q")
        quali.load(laps=True, telemetry=True, weather=False, messages=False)
        fastest_q = quali.laps.pick_fastest()
        if fastest_q is not None:
            q_tel = _extract_lap_telemetry_fastf1(fastest_q)
            if q_tel is not None:
                ref_line = q_tel[["Distance", "X", "Y", "Speed"]].copy()
    except Exception:
        pass

    stints: list[dict[str, Any]] = []
    for stint_key, grp in stint_laps.groupby("StintKey", sort=False):
        grp = grp.sort_values("LapNumber")
        driver = str(grp["Driver"].iloc[0])
        compound = str(grp["Compound"].iloc[0]).upper()
        lap_entries: list[dict[str, Any]] = []

        for _, lap in grp.iterrows():
            tel = _extract_lap_telemetry_fastf1(lap)
            if tel is None or _has_fastf1_dirty_air(tel):
                continue

            track_t, air_t = default_track_t, default_air_t
            if weather is not None and not weather.empty and "Time" in weather.columns:
                lt_ref = lap.get("Time")
                if pd.notna(lt_ref):
                    ni = (weather["Time"] - lt_ref).abs().idxmin()
                    tv = pd.to_numeric(weather.loc[ni, "TrackTemp"], errors="coerce")
                    av = pd.to_numeric(weather.loc[ni, "AirTemp"], errors="coerce")
                    if pd.notna(tv):
                        track_t = float(tv)
                    if pd.notna(av):
                        air_t = float(av)

            tyre_life = lap.get("TyreLife")
            tyre_age = float(tyre_life) if pd.notna(tyre_life) else float(len(lap_entries) + 1)

            lap_entries.append(
                {
                    "lap_number": int(lap["LapNumber"]),
                    "lap_time_sec": float(lap["LapTime"].total_seconds()),
                    "tyre_age": tyre_age,
                    "track_temp": track_t,
                    "air_temp": air_t,
                    "telemetry": tel[["Distance", "X", "Y", "Speed", "Throttle", "Brake"]],
                }
            )

        if len(lap_entries) >= config.MIN_STINT_LAPS:
            stints.append(
                {
                    "event": event_name,
                    "season": season,
                    "stint_id": f"{season}_{event_name}_{stint_key}",
                    "driver": driver,
                    "compound": compound,
                    "laps": lap_entries,
                }
            )

    if not stints:
        return None

    if ref_line is None:
        fastest_r = clean_laps.loc[clean_laps["LapTime"].idxmin()]
        r_tel = _extract_lap_telemetry_fastf1(fastest_r)
        if r_tel is not None:
            ref_line = r_tel[["Distance", "X", "Y", "Speed"]].copy()

    print(f"  [OK] {event_name} (FastF1): extracted {len(stints)} clean stints.")
    return {
        "season": season,
        "event": event_name,
        "reference_line": ref_line,
        "stints": stints,
    }


# ---------------------------------------------------------------------------
# Unified Orchestrator
# ---------------------------------------------------------------------------

def extract_season(
    season: int = config.DEFAULT_SEASON,
    events: list[str] | None = None,
    output_path: Path | None = None,
    source: str = "openf1",
    auth_method: str | None = None,
    max_drivers: int | None = None,
) -> Path:
    """Extract all configured dry race events using OpenF1, FastF1, or auto fallback."""
    config.ensure_directories()
    target_events = events or config.RACE_EVENTS
    out_file = output_path or (config.RAW_DATA_DIR / f"raw_stints_{season}.pkl")

    has_f1_creds = bool(os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))
    use_fastf1 = source == "fastf1" or (source == "auto" and (has_f1_creds or auth_method is not None))

    fastf1_mod = _configure_fastf1(auth_method) if (use_fastf1 or source == "fastf1") else None
    openf1_client = OpenF1Client() if source in ("openf1", "auto") else None
    openf1_sessions: list[dict[str, Any]] | None = None

    def _get_openf1_sessions() -> list[dict[str, Any]]:
        nonlocal openf1_sessions
        if openf1_sessions is None:
            assert openf1_client is not None
            openf1_sessions = openf1_client.get("sessions", f"year={season}&session_name=Race")
        return openf1_sessions

    extracted_events: list[dict[str, Any]] = []
    for event_name in target_events:
        payload = None

        if fastf1_mod is not None:
            try:
                payload = extract_event_fastf1(fastf1_mod, season, event_name)
            except Exception as exc:
                print(f"  [Warn] FastF1 failed on {season} {event_name}: {exc}")
                if source == "fastf1":
                    continue
                print("  [Fallback] Switching to OpenF1 API for this race...")

        if payload is None and openf1_client is not None:
            try:
                sessions = _get_openf1_sessions()
                sess = _match_openf1_session(sessions, event_name)
                if sess is None:
                    print(f"  [Warn] No OpenF1 Race session found matching '{event_name}' in {season}.")
                else:
                    payload = extract_event_openf1(
                        openf1_client, sess, event_name, season, max_drivers=max_drivers
                    )
            except Exception as exc:
                print(f"  [Error] OpenF1 failed on {season} {event_name}: {exc}")

        if payload is not None:
            extracted_events.append(payload)

    with open(out_file, "wb") as f:
        pickle.dump(extracted_events, f, protocol=pickle.HIGHEST_PROTOCOL)

    total_stints = sum(len(ev["stints"]) for ev in extracted_events)
    print(f"[Done] Saved {total_stints} stints across {len(extracted_events)} races -> {out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 1: Extract clean F1 stints via OpenF1 and/or FastF1."
    )
    parser.add_argument("--season", type=int, default=config.DEFAULT_SEASON, help="F1 season year")
    parser.add_argument(
        "--events",
        nargs="+",
        default=None,
        help="Optional subset of Grand Prix names (e.g. Bahrain Spain 'Great Britain')",
    )
    parser.add_argument(
        "--source",
        choices=["openf1", "fastf1", "auto"],
        default="openf1",
        help="Telemetry source: 'openf1' (no login needed), 'fastf1', or 'auto' (FastF1 with OpenF1 fallback)",
    )
    parser.add_argument(
        "--auth-method",
        choices=["password", "browser"],
        default=None,
        help="FastF1 3.9+ auth method when using --source fastf1 or auto",
    )
    parser.add_argument(
        "--max-drivers",
        type=int,
        default=None,
        help="Optional cap on number of drivers per race (for quick OpenF1 sampling)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output pickle file path")
    args = parser.parse_args()
    extract_season(
        season=args.season,
        events=args.events,
        output_path=args.output,
        source=args.source,
        auth_method=args.auth_method,
        max_drivers=args.max_drivers,
    )


if __name__ == "__main__":
    main()
