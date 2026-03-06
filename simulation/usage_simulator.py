"""
Infrastructure Usage Simulation Engine
Generates realistic time-series usage data for all asset types.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import random


# ─── Per-asset simulation profiles ─────────────────────────────────────────────
# Each profile controls: base_load, peak_hour_factor, noise_std, growth_rate
ASSET_PROFILES: Dict[str, Dict] = {
    # bridges
    "BRIDGE_001": dict(base_pct=0.72, peak=1.25, noise=0.05, trend=0.003, asset_type="bridge"),
    "BRIDGE_002": dict(base_pct=0.62, peak=1.18, noise=0.04, trend=0.001, asset_type="bridge"),
    "BRIDGE_003": dict(base_pct=0.90, peak=1.10, noise=0.06, trend=0.005, asset_type="bridge"),
    "BRIDGE_004": dict(base_pct=0.55, peak=1.20, noise=0.04, trend=0.001, asset_type="bridge"),
    "BRIDGE_005": dict(base_pct=0.68, peak=1.15, noise=0.04, trend=0.002, asset_type="bridge"),
    # roads
    "ROAD_001":   dict(base_pct=0.82, peak=1.20, noise=0.06, trend=0.004, asset_type="road"),
    "ROAD_002":   dict(base_pct=0.60, peak=1.22, noise=0.05, trend=0.002, asset_type="road"),
    "ROAD_003":   dict(base_pct=0.78, peak=1.18, noise=0.05, trend=0.003, asset_type="road"),
    "ROAD_004":   dict(base_pct=0.65, peak=1.25, noise=0.05, trend=0.001, asset_type="road"),
    "ROAD_005":   dict(base_pct=0.72, peak=1.15, noise=0.04, trend=0.002, asset_type="road"),
    # water pipelines
    "WATER_001":  dict(base_pct=0.80, peak=1.12, noise=0.03, trend=0.002, asset_type="water_pipeline"),
    "WATER_002":  dict(base_pct=0.75, peak=1.10, noise=0.03, trend=0.001, asset_type="water_pipeline"),
    "WATER_003":  dict(base_pct=0.72, peak=1.08, noise=0.03, trend=0.001, asset_type="water_pipeline"),
    "WATER_004":  dict(base_pct=0.78, peak=1.12, noise=0.03, trend=0.003, asset_type="water_pipeline"),
    "WATER_005":  dict(base_pct=0.52, peak=1.10, noise=0.02, trend=0.001, asset_type="water_pipeline"),
    # parking
    "PARK_001":   dict(base_pct=0.80, peak=1.15, noise=0.07, trend=0.002, asset_type="parking"),
    "PARK_002":   dict(base_pct=0.82, peak=1.12, noise=0.06, trend=0.002, asset_type="parking"),
    "PARK_003":   dict(base_pct=0.72, peak=1.10, noise=0.05, trend=0.001, asset_type="parking"),
    # facilities
    "FACILITY_001": dict(base_pct=0.60, peak=1.20, noise=0.08, trend=0.001, asset_type="public_facility"),
    "FACILITY_002": dict(base_pct=0.58, peak=1.25, noise=0.08, trend=0.001, asset_type="public_facility"),
    "FACILITY_003": dict(base_pct=0.42, peak=1.18, noise=0.07, trend=0.001, asset_type="public_facility"),
}


def _hour_factor(hour: int, asset_type: str) -> float:
    """Return a multiplier based on time of day and asset type."""
    if asset_type in ("bridge", "road"):
        # morning + evening rush
        if 7 <= hour <= 9 or 16 <= hour <= 19:
            return 1.0
        elif 10 <= hour <= 15:
            return 0.75
        elif 20 <= hour <= 23:
            return 0.55
        else:
            return 0.30
    elif asset_type == "water_pipeline":
        if 6 <= hour <= 9 or 18 <= hour <= 22:
            return 1.0
        elif 10 <= hour <= 17:
            return 0.80
        else:
            return 0.55
    elif asset_type == "parking":
        if 9 <= hour <= 12 or 14 <= hour <= 18:
            return 1.0
        elif 12 <= hour <= 14 or 18 <= hour <= 21:
            return 0.85
        else:
            return 0.30
    else:  # public_facility
        if 9 <= hour <= 12 or 14 <= hour <= 17:
            return 1.0
        elif 17 <= hour <= 20:
            return 0.80
        else:
            return 0.25


def generate_hourly_stream(
    asset_id: str,
    original_capacity: float,
    hours: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate hourly usage readings for a single asset over `hours` hours."""
    np.random.seed(seed)
    profile = ASSET_PROFILES.get(asset_id, dict(base_pct=0.65, peak=1.15, noise=0.05, trend=0.002, asset_type="road"))

    base = profile["base_pct"] * original_capacity
    noise_std = profile["noise"] * original_capacity
    trend_per_hr = profile["trend"] * original_capacity

    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    records = []
    for i in range(hours):
        ts = now - timedelta(hours=hours - 1 - i)
        hf = _hour_factor(ts.hour, profile["asset_type"])
        val = base * hf + trend_per_hr * i + np.random.normal(0, noise_std)
        val = max(0.0, min(val, original_capacity * 1.3))
        records.append({"timestamp": ts, "asset_id": asset_id, "usage": round(val, 1)})

    return pd.DataFrame(records)


def generate_daily_stream(
    asset_id: str,
    original_capacity: float,
    days: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate daily average usage for the past `days` days."""
    np.random.seed(seed + hash(asset_id) % 100)
    profile = ASSET_PROFILES.get(asset_id, dict(base_pct=0.65, peak=1.15, noise=0.05, trend=0.002, asset_type="road"))

    base = profile["base_pct"] * original_capacity
    noise_std = profile["noise"] * 0.5 * original_capacity
    trend_per_day = profile["trend"] * original_capacity * 12  # daily trend

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    records = []
    for i in range(days):
        day = today - timedelta(days=days - 1 - i)
        # weekend dip for traffic assets
        wd = day.weekday()
        weekend_factor = 0.75 if wd >= 5 and profile["asset_type"] in ("bridge", "road", "parking") else 1.0
        val = (base + trend_per_day * i) * weekend_factor + np.random.normal(0, noise_std)
        val = max(0.0, min(val, original_capacity * 1.3))
        records.append({"date": day.strftime("%Y-%m-%d"), "asset_id": asset_id, "daily_avg_usage": round(val, 1)})

    return pd.DataFrame(records)


def simulate_all_assets(
    assets,          # List[InfrastructureAsset]
    mode: str = "hourly",
    window: int = 24,
) -> pd.DataFrame:
    """
    Simulate usage data for all assets.
    mode: 'hourly' | 'daily'
    window: number of hours or days
    """
    frames = []
    for a in assets:
        seed = abs(hash(a.asset_id)) % 10000
        if mode == "hourly":
            df = generate_hourly_stream(a.asset_id, a.original_capacity, hours=window, seed=seed)
        else:
            df = generate_daily_stream(a.asset_id, a.original_capacity, days=window, seed=seed)
        df["asset_name"] = a.asset_name
        df["asset_type"] = a.asset_type
        df["zone"] = a.zone
        df["original_capacity"] = a.original_capacity
        df["structural_risk"] = a.structural_risk
        df["effective_capacity"] = a.effective_capacity
        df["capacity_unit"] = a.capacity_unit
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def get_current_usage_snapshot(assets) -> Dict[str, float]:
    """Return the latest simulated usage value for each asset."""
    snapshot = {}
    for a in assets:
        seed = abs(hash(a.asset_id)) % 10000
        df = generate_hourly_stream(a.asset_id, a.original_capacity, hours=1, seed=seed)
        snapshot[a.asset_id] = df["usage"].iloc[-1]
    return snapshot
