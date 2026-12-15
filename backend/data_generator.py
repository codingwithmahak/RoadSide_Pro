"""Synthetic road accident dataset generator and schema validator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REQUIRED_FEATURE_COLUMNS: List[str] = [
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude",
    "area_type",
    "road_type",
    "junction_type",
    "speed_limit",
    "weather",
    "light_condition",
    "road_surface",
    "traffic_density",
    "visibility_km",
    "vehicles_involved",
    "driver_age_group",
    "alcohol_suspected",
]

TARGET_COLUMN = "severity"
SEVERITY_CLASSES = ["Slight", "Serious", "Fatal"]

CORRIDORS: List[Dict[str, object]] = [
    {"name": "I-35 North Corridor", "lat": 30.338, "lon": -97.705, "spread": 0.018, "road": "Highway", "speed": 65, "area": "Urban", "weight": 0.17},
    {"name": "I-35 Downtown Split", "lat": 30.268, "lon": -97.734, "spread": 0.012, "road": "Highway", "speed": 65, "area": "Urban", "weight": 0.16},
    {"name": "MoPac Expressway", "lat": 30.298, "lon": -97.775, "spread": 0.016, "road": "Highway", "speed": 65, "area": "Suburban", "weight": 0.13},
    {"name": "US-183 Research Blvd", "lat": 30.382, "lon": -97.742, "spread": 0.020, "road": "Arterial", "speed": 55, "area": "Suburban", "weight": 0.12},
    {"name": "SH-71 East Corridor", "lat": 30.214, "lon": -97.690, "spread": 0.022, "road": "Highway", "speed": 75, "area": "Rural", "weight": 0.11},
    {"name": "N Lamar Blvd", "lat": 30.318, "lon": -97.738, "spread": 0.014, "road": "Arterial", "speed": 45, "area": "Urban", "weight": 0.11},
    {"name": "S Congress Ave", "lat": 30.242, "lon": -97.752, "spread": 0.012, "road": "Collector", "speed": 35, "area": "Urban", "weight": 0.10},
    {"name": "E Riverside Dr", "lat": 30.236, "lon": -97.721, "spread": 0.015, "road": "Arterial", "speed": 45, "area": "Urban", "weight": 0.10},
]

DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def generate_synthetic_dataset(n_samples: int = 3600, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic road accident dataset with spatial hotspots and causal severity."""
    rng = np.random.default_rng(seed)

    corridor_weights = np.array([c["weight"] for c in CORRIDORS], dtype=float)
    corridor_weights /= corridor_weights.sum()
    corridor_idx = rng.choice(len(CORRIDORS), size=n_samples, p=corridor_weights)

    # Timestamps over 24 months (2024-01-01 to 2025-12-31)
    start_ts = pd.Timestamp("2024-01-01")
    end_ts = pd.Timestamp("2025-12-31 23:59:59")
    total_seconds = int((end_ts - start_ts).total_seconds())

    # Rush hour + late night weighted hours
    hour_probs = np.array([
        0.028, 0.025, 0.024, 0.018, 0.016, 0.022,
        0.038, 0.062, 0.072, 0.052, 0.044, 0.046,
        0.050, 0.048, 0.050, 0.056, 0.068, 0.078,
        0.066, 0.048, 0.036, 0.030, 0.028, 0.025,
    ], dtype=float)
    hour_probs /= hour_probs.sum()

    hours = rng.choice(24, size=n_samples, p=hour_probs)
    day_offsets = rng.integers(0, int(total_seconds // 86400), size=n_samples)
    minutes = rng.integers(0, 60, size=n_samples)
    timestamps = [
        start_ts + pd.Timedelta(days=int(d), hours=int(h), minutes=int(m))
        for d, h, m in zip(day_offsets, hours, minutes)
    ]
    ts_series = pd.Series(timestamps)
    days_of_week = ts_series.dt.day_name().tolist()
    months = ts_series.dt.month.to_numpy()

    latitudes = np.empty(n_samples, dtype=float)
    longitudes = np.empty(n_samples, dtype=float)
    corridors = []
    area_types = []
    road_types = []
    speed_limits = np.empty(n_samples, dtype=int)

    for i, idx in enumerate(corridor_idx):
        c = CORRIDORS[idx]
        latitudes[i] = float(c["lat"]) + rng.normal(0.0, float(c["spread"]))
        longitudes[i] = float(c["lon"]) + rng.normal(0.0, float(c["spread"]))
        corridors.append(str(c["name"]))
        area_types.append(str(c["area"]))
        road = str(c["road"])
        # Occasional variation in road type
        if rng.random() < 0.18:
            road = rng.choice(["Highway", "Arterial", "Collector", "Local Street", "Roundabout"])
        road_types.append(road)
        base_speed = int(c["speed"])
        if road == "Local Street":
            base_speed = int(rng.choice([25, 35]))
        elif road == "Roundabout":
            base_speed = int(rng.choice([25, 35]))
        elif rng.random() < 0.15:
            base_speed = int(rng.choice([35, 45, 55, 65]))
        speed_limits[i] = base_speed

    junction_types = rng.choice(
        ["Signalized Intersection", "Unsignalized Junction", "Highway Ramp", "Roundabout", "Midblock"],
        size=n_samples,
        p=[0.30, 0.20, 0.18, 0.08, 0.24],
    )

    weather = rng.choice(
        ["Clear", "Rain", "Heavy Rain", "Fog", "Windy"],
        size=n_samples,
        p=[0.58, 0.20, 0.09, 0.06, 0.07],
    )

    light_condition = []
    for h, area in zip(hours, area_types):
        if 7 <= h <= 17:
            light_condition.append("Daylight")
        elif h in (6, 18, 19):
            light_condition.append(rng.choice(["Dusk/Dawn", "Dark - Streetlights"], p=[0.65, 0.35]))
        else:
            no_light_p = 0.55 if area == "Rural" else (0.28 if area == "Suburban" else 0.12)
            light_condition.append(
                "Dark - No Streetlights" if rng.random() < no_light_p else "Dark - Streetlights"
            )

    road_surface = []
    visibility_km = np.empty(n_samples, dtype=float)
    for w in weather:
        if w == "Clear":
            road_surface.append(rng.choice(["Dry", "Loose Debris"], p=[0.95, 0.05]))
            visibility_km_val = rng.uniform(7.5, 10.0)
        elif w == "Rain":
            road_surface.append(rng.choice(["Wet", "Dry"], p=[0.90, 0.10]))
            visibility_km_val = rng.uniform(3.0, 7.0)
        elif w == "Heavy Rain":
            road_surface.append(rng.choice(["Standing Water", "Wet"], p=[0.60, 0.40]))
            visibility_km_val = rng.uniform(0.8, 3.2)
        elif w == "Fog":
            road_surface.append(rng.choice(["Wet", "Dry"], p=[0.55, 0.45]))
            visibility_km_val = rng.uniform(0.2, 1.8)
        else:  # Windy
            road_surface.append(rng.choice(["Dry", "Loose Debris"], p=[0.78, 0.22]))
            visibility_km_val = rng.uniform(5.0, 9.5)
        visibility_km[len(road_surface) - 1] = round(float(visibility_km_val), 2)

    traffic_density = []
    for h in hours:
        if h in (7, 8, 9, 16, 17, 18):
            traffic_density.append(rng.choice(["High", "Congested", "Moderate"], p=[0.45, 0.38, 0.17]))
        elif 10 <= h <= 15:
            traffic_density.append(rng.choice(["Moderate", "High", "Low"], p=[0.52, 0.30, 0.18]))
        else:
            traffic_density.append(rng.choice(["Low", "Moderate", "High"], p=[0.68, 0.24, 0.08]))

    vehicles_involved = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.18, 0.56, 0.18, 0.06, 0.02])
    driver_age_group = rng.choice(["18-25", "26-40", "41-60", "60+"], size=n_samples, p=[0.27, 0.36, 0.25, 0.12])

    alcohol_suspected = []
    for h, dow in zip(hours, days_of_week):
        base_p = 0.04
        if h >= 21 or h <= 3:
            base_p += 0.14
        if dow in ("Friday", "Saturday", "Sunday"):
            base_p += 0.06
        alcohol_suspected.append("Yes" if rng.random() < base_p else "No")

    # Compute latent risk score for realistic severity generation
    risk_latent = np.zeros(n_samples, dtype=float)
    for i in range(n_samples):
        score = -1.65
        score += (speed_limits[i] - 35) * 0.032
        if weather[i] == "Heavy Rain":
            score += 0.75
        elif weather[i] == "Fog":
            score += 0.85
        elif weather[i] == "Rain":
            score += 0.35

        if light_condition[i] == "Dark - No Streetlights":
            score += 0.95
        elif light_condition[i] == "Dark - Streetlights":
            score += 0.30
        elif light_condition[i] == "Dusk/Dawn":
            score += 0.25

        if road_surface[i] == "Standing Water":
            score += 0.70
        elif road_surface[i] == "Wet":
            score += 0.30
        elif road_surface[i] == "Loose Debris":
            score += 0.45

        if junction_types[i] in ("Highway Ramp", "Unsignalized Junction"):
            score += 0.40
        if area_types[i] == "Rural":
            score += 0.45
        if alcohol_suspected[i] == "Yes":
            score += 1.25
        if vehicles_involved[i] >= 3:
            score += 0.55
        if driver_age_group[i] in ("18-25", "60+"):
            score += 0.25
        if visibility_km[i] < 2.0:
            score += 0.65
        if traffic_density[i] == "Congested" and speed_limits[i] <= 45:
            score -= 0.35  # Low-speed fender-benders

        score += rng.normal(0.0, 0.55)
        risk_latent[i] = score

    severities = []
    casualties = np.empty(n_samples, dtype=int)
    for i, s in enumerate(risk_latent):
        if s > 1.35:
            sev = "Fatal"
            cas = int(rng.choice([1, 2, 3, 4], p=[0.45, 0.35, 0.15, 0.05]))
        elif s > 0.15:
            sev = "Serious"
            cas = int(rng.choice([1, 2, 3], p=[0.60, 0.30, 0.10]))
        else:
            sev = "Slight"
            cas = int(rng.choice([0, 1, 2], p=[0.55, 0.38, 0.07]))
        severities.append(sev)
        casualties[i] = cas

    df = pd.DataFrame(
        {
            "accident_id": [f"ACC-{i + 1:05d}" for i in range(n_samples)],
            "timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
            "hour": hours,
            "day_of_week": days_of_week,
            "month": months,
            "latitude": np.round(latitudes, 6),
            "longitude": np.round(longitudes, 6),
            "corridor": corridors,
            "area_type": area_types,
            "road_type": road_types,
            "junction_type": junction_types,
            "speed_limit": speed_limits,
            "weather": weather,
            "light_condition": light_condition,
            "road_surface": road_surface,
            "traffic_density": traffic_density,
            "visibility_km": visibility_km,
            "vehicles_involved": vehicles_involved,
            "casualties": casualties,
            "driver_age_group": driver_age_group,
            "alcohol_suspected": alcohol_suspected,
            "severity": severities,
        }
    )

    df = df.sort_values("timestamp", ascending=False).reset_index(drop=True)
    return df


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str], pd.DataFrame]:
    """Validate uploaded dataset schema and coerce basic types."""
    issues: List[str] = []
    cleaned = df.copy()

    missing_cols = [c for c in REQUIRED_FEATURE_COLUMNS + [TARGET_COLUMN] if c not in cleaned.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {', '.join(missing_cols)}")
        return False, issues, cleaned

    if len(cleaned) < 50:
        issues.append("Dataset must contain at least 50 rows for reliable ML training and evaluation.")
        return False, issues, cleaned

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(str).str.strip().str.title()
    valid_targets = set(SEVERITY_CLASSES)
    invalid_targets = set(cleaned[TARGET_COLUMN].unique()) - valid_targets
    if invalid_targets:
        issues.append(
            f"Target column '{TARGET_COLUMN}' contains unsupported values: {', '.join(sorted(invalid_targets))}. "
            f"Expected one of {SEVERITY_CLASSES}."
        )
        return False, issues, cleaned

    numeric_cols = ["hour", "month", "latitude", "longitude", "speed_limit", "visibility_km", "vehicles_involved"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "accident_id" not in cleaned.columns:
        cleaned["accident_id"] = [f"UPL-{i + 1:05d}" for i in range(len(cleaned))]
    if "timestamp" not in cleaned.columns:
        cleaned["timestamp"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    if "corridor" not in cleaned.columns:
        cleaned["corridor"] = "Uploaded Corridor"
    if "casualties" not in cleaned.columns:
        cleaned["casualties"] = 1

    # Drop rows with missing target or coordinates
    before = len(cleaned)
    cleaned = cleaned.dropna(subset=["latitude", "longitude", TARGET_COLUMN]).reset_index(drop=True)
    dropped = before - len(cleaned)
    if dropped > 0:
        issues.append(f"Dropped {dropped} rows with missing coordinates or severity.")

    return True, issues, cleaned


def ensure_sample_dataset(path: Path, n_samples: int = 3600) -> pd.DataFrame:
    """Load existing sample dataset or generate and save a fresh one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return pd.read_csv(path)
    df = generate_synthetic_dataset(n_samples=n_samples)
    df.to_csv(path, index=False)
    return df
