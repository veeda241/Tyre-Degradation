# Physics-Informed Multi-Task Sequence Modeling for Formula 1 Tyre Degradation and Thermal Cliff Prediction

A modular PyTorch + OpenF1 / FastF1 telemetry pipeline that transforms raw racing-line traces `(X, Y, Speed, Throttle, Brake)` into tyre-wear physics features, trains a **Context Fusion + 2-Layer Stacked GRU** multi-task network across race stints, and powers an interactive Streamlit + Plotly **"What-If" Racing-Line Simulator**.

---

## Architecture Pipeline

```text
[1. Telemetry & Track Path (OpenF1 API / FastF1)]
       │  (X, Y, Speed, Throttle, Brake, Intervals, Race Control)
       ▼
[2. Physics & Racing Line Feature Engineering]
       │  500-pt resampling, curvature κ, lateral G (κ·v²), longitudinal slip,
       │  qualifying-line lateral offset, & 0.032 s/lap fuel-burn correction
       ▼
[3. Context Fusion Layer]
       │  Linear(10 → 64) + LayerNorm + GELU
       │  Blends 6-D Lap Stress Vector + 4-D Track/Tyre Context
       ▼
[4. Across-Lap Stint Memory (2-Layer Stacked GRU)]
       │  Packed variable-length sequences tracking cumulative wear & thermal history
       ▼
[5. Dual Prediction Heads]
       ├──► Output 1: Fuel-Corrected Pace Degradation (+seconds lost)
       └──► Output 2: Tyre Cliff Risk Probability (% chance of >0.25s jump in next 2 laps)
```

---

## Project Directory Structure

```text
Tyre-Degradation/
├── config.py                     # Central paths, 2024–2026 event list, physics constants & hyperparameters
├── requirements.txt              # Python dependencies
├── app.py                        # Phase 6: Interactive Streamlit + Plotly What-If dashboard
├── src/
│   ├── __init__.py
│   ├── 1_extract_telemetry.py    # Phase 1: OpenF1 & FastF1 extraction, clean-lap & stint filtering
│   ├── 2_physics_features.py     # Phase 2: 500-pt resampling, curvature κ, tire energy & fuel-corrected targets
│   ├── 3_dataset.py              # Phase 3: PyTorch StintDataset, FeatureScaler & variable-length collate_fn
│   ├── 4_model.py                # Phase 4: TireDegradationNet (+ optional WithinLapPathEncoder1D)
│   ├── 5_train.py                # Phase 5: Masked Huber + BCE training & held-out weekend evaluation
│   └── demo_data.py              # Physics-grounded synthetic stint generator for offline demo/testing
├── data/
│   ├── openf1_cache/             # OpenF1 local JSON disk cache (auto-created, gitignored)
│   ├── raw/                      # Phase 1 output: raw_stints_<season>.pkl (gitignored)
│   └── processed/                # Phase 2 output: processed_stints.pkl (gitignored)
├── checkpoints/
│   ├── tire_deg_gru.pt           # Best trained model weights + scaler + holdout metrics (gitignored)
│   └── metrics.json              # Evaluation summary (MAE, F1-score, ROC-AUC)
└── tests/
    └── test_pipeline.py          # Unit & integration tests covering Phases 1–6
```

---

## Methodology & Phase Breakdown

### Phase 1: Data Extraction & Cleaning (`src/1_extract_telemetry.py`)
* **Dual Telemetry Backends**:
  * **OpenF1 API (`--source openf1`, default)**: Free REST extraction from `https://api.openf1.org/v1` with disk caching and automatic rate-limit handling (`30 req/min`, `Retry-After` backoff) — no F1TV subscription required.
  * **FastF1 (`--source fastf1` / `--source auto`)**: Integrates `theOehrly/Fast-F1` (`Cache.configure`, `--auth-method password|browser`) with automatic fallback to OpenF1.
* **Clean-Lap & Stint Filtering**:
  1. Drops pit-in and pit-out laps.
  2. Removes Safety Car, VSC, yellow-flag, and red-flag laps (`TrackStatus == '1'`).
  3. Removes traffic / dirty-air laps (`gap_to_car_ahead < 1.0s`).
  4. Groups contiguous clean laps on the same tyre set into stints (`>= 5` laps) and extracts the fastest Qualifying lap as the ideal reference racing line.

### Phase 2: Physics & Racing-Line Feature Engineering (`src/2_physics_features.py`)
* **Equidistant Resampling**: Interpolates `(X, Y, Speed, Throttle, Brake)` onto `500` equidistant distance points around the circuit.
* **Path Curvature**:
  $$\kappa = \frac{|x'y'' - y'x''|}{(x'^2 + y'^2)^{3/2}}$$
* **Lap Stress Vector (`path_x`, 6-D)**:
  `[lap_energy, max_lat_g, brake_intensity, path_offset, kerb_time, distance]` combining lateral cornering load ($\kappa \cdot v^2$), longitudinal braking/throttle slip, and `cKDTree` lateral deviation against the Qualifying line.
* **Fuel-Corrected Targets**: Removes the `0.032 s/lap` fuel-burn speed gain relative to stint start (`fuel_corrected = raw_time + 0.032 * (lap - start_lap)`), subtracts Stint Lap 1, and assigns `cliff_flag = 1` if degradation jumps by `> 0.25s` over the next `2` laps.
* **Multi-Season Merge**: Automatically combines all `data/raw/raw_stints_*.pkl` files into `data/processed/processed_stints.pkl`.

### Phase 3: Sequence Tensor Formatting (`src/3_dataset.py`)
* Packs variable-length stints into padded 3D tensors:
  * `path_x`: `(Batch_Size, Max_Laps, 6)`
  * `context_x`: `(Batch_Size, Max_Laps, 4)` → `[compound_id, track_temp, air_temp, tyre_age]`
  * `y_deg`, `y_cliff`: `(Batch_Size, Max_Laps)` + `lengths` tensor for sequence packing & loss masking.

### Phase 4 & 5: Multi-Task GRU & Masked Training (`src/4_model.py`, `src/5_train.py`)
* **`TireDegradationNet`**: `Linear + LayerNorm + GELU` context fusion → `pack_padded_sequence` → 2-layer stacked `GRU` (`hidden_dim=64`, `dropout=0.2`) → dual linear/ReLU decoders.
* **Masked Multi-Task Objective**:
  $$\mathcal{L}_{\text{total}} = \text{HuberLoss}(\hat{y}_{\text{deg}}, y_{\text{deg}}) + 0.5 \cdot \text{BCEWithLogitsLoss}(\hat{y}_{\text{cliff}}, y_{\text{cliff}})$$
* **Weekend-Level Holdout Split**: Evaluates generalization on complete unseen race weekends (`Spain`, `Great Britain`, `Las Vegas`, `Abu Dhabi`).

### Phase 6: Interactive Portfolio Dashboard (`app.py`)
* Select any extracted Grand Prix (`Season + Event`), driver, and stint.
* Inspect the circuit `(X, Y)` racing line colored by point-wise tire energy with Sector 2 highlighted.
* Simulate **"What-If" Sector 2 scenarios** (wider apex offset, lateral load %, track temperature delta, compound override) and watch the GRU's pace degradation and cliff risk curves update in real time.

---

## Extracted Dataset & Training Snapshot

* **Current Processed Dataset**: **668 stints across 14 Grand Prix weekends (8,418 clean laps, 37.6% cliff rate)** combining 13 dry 2024 races (`Bahrain`, `Saudi Arabia`, `Australia`, `Japan`, `China`, `Miami`, `Emilia Romagna`, `Spain`, `Austria`, `Hungary`, `Belgium`, `Italy`, `Abu Dhabi`) and `2026 Las Vegas`.
* **Holdout Evaluation (132 unseen stints across Spain, Abu Dhabi & Las Vegas)**: Pace Degradation **MAE = `0.486s`**.

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/veeda241/Tyre-Degradation.git
cd Tyre-Degradation
python -m venv .venv
# macOS and Linux
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
```

### 2. Extract Real Telemetry, Engineer Physics Features & Train
```bash
# Extract 2026 (or pass --season 2024 / --events "Las Vegas") via OpenF1:
python src/1_extract_telemetry.py --season 2026

# Or use FastF1 with automatic OpenF1 fallback:
python src/1_extract_telemetry.py --season 2026 --source auto --auth-method browser

# Merge all raw_stints_*.pkl -> processed_stints.pkl and train:
python src/2_physics_features.py
python src/5_train.py --epochs 60

# Launch the interactive dashboard:
streamlit run app.py
```

### 3. Quick Offline Demo Mode
```bash
python src/5_train.py --demo --epochs 40
streamlit run app.py
```

### 4. Run Tests
```bash
python -m pytest -v
```
