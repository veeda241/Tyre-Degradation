"""Central configuration for the Tyre-Degradation multi-task GRU pipeline."""

from pathlib import Path

# Directory layout
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OPENF1_CACHE_DIR = DATA_DIR / "openf1_cache"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# OpenF1 REST API settings (no F1TV account required)
OPENF1_BASE_URL = "https://api.openf1.org/v1"
DEFAULT_SEASON = 2026
RACE_EVENTS = [
    "Australia",
    "China",
    "Japan",
    "Bahrain",
    "Saudi Arabia",
    "Miami",
    "Spain",
    "Austria",
    "Great Britain",
    "Belgium",
    "Hungary",
    "Italy",
    "Austin",
    "Las Vegas",
    "Abu Dhabi",
]

# Maps human-friendly Grand Prix names to OpenF1 location / circuit keywords across 2024-2026
EVENT_ALIASES = {
    "bahrain": ["sakhir"],
    "saudi arabia": ["jeddah"],
    "australia": ["melbourne"],
    "japan": ["suzuka"],
    "china": ["shanghai"],
    "miami": ["miami"],
    "emilia romagna": ["imola"],
    "spain": ["barcelona", "catalunya"],
    "austria": ["spielberg"],
    "great britain": ["silverstone"],
    "hungary": ["budapest", "hungaroring"],
    "belgium": ["spa-francorchamps"],
    "italy": ["monza"],
    "austin": ["austin"],
    "las vegas": ["las vegas"],
    "abu dhabi": ["yas marina", "yas island"],
}

# Hold out complete race weekends for generalization evaluation
HOLDOUT_EVENTS = ["Spain", "Great Britain", "Las Vegas", "Abu Dhabi"]

# Filtering & stint segmentation thresholds
MIN_STINT_LAPS = 5
MIN_DRIVER_AHEAD_GAP_SEC = 1.0
TRACK_STATUS_GREEN = "1"

# Physics & feature engineering parameters
RESAMPLE_POINTS = 500
FUEL_BURN_SEC_PER_LAP = 0.032
CLIFF_DELTA_THRESHOLD = 0.25
CLIFF_LOOKAHEAD_LAPS = 2
KERB_OFFSET_THRESHOLD_M = 1.5

COMPOUND_MAP = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
    "WET": 4,
}
COMPOUND_NAMES = {v: k for k, v in COMPOUND_MAP.items()}

PATH_FEATURES = [
    "lap_energy",
    "max_lat_g",
    "brake_intensity",
    "path_offset",
    "kerb_time",
    "distance",
]

CONTEXT_FEATURES = [
    "compound_id",
    "track_temp",
    "air_temp",
    "tyre_age",
]

# Neural architecture & training hyperparameters
MODEL_CONFIG = {
    "path_dim": len(PATH_FEATURES),
    "context_dim": len(CONTEXT_FEATURES),
    "hidden_dim": 64,
    "dropout": 0.2,
}

TRAIN_CONFIG = {
    "batch_size": 16,
    "epochs": 60,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "cliff_loss_weight": 0.5,
    "seed": 42,
}


def ensure_directories() -> None:
    """Create required data and checkpoint directories if missing."""
    for path in (
        DATA_DIR,
        OPENF1_CACHE_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CHECKPOINTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
