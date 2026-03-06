"""
Infrastructure Asset Management System
Defines the core data models and asset database for the Smart City Platform
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime
import json


# ─── Structural Health Constants ───────────────────────────────────────────────
HEALTH_FACTOR_MAP = {
    "LOW":      1.00,
    "MONITOR":  0.90,
    "MODERATE": 0.75,
    "HIGH":     0.50,
}

RISK_WEIGHT_MAP = {
    "LOW":      0.2,
    "MONITOR":  0.4,
    "MODERATE": 0.7,
    "HIGH":     1.0,
}

CRITICALITY_WEIGHT_MAP = {
    "LOW":    0.5,
    "MEDIUM": 0.75,
    "HIGH":   1.0,
}

UTILIZATION_STATES = {
    "UNDERUSE":         (0,    0.40),
    "OPTIMAL":          (0.40, 0.80),
    "CONGESTION_RISK":  (0.80, 1.00),
    "OVERLOADED":       (1.00, float("inf")),
}


@dataclass
class InfrastructureAsset:
    asset_id: str
    asset_name: str
    asset_type: str          # bridge | road | water_pipeline | parking | public_facility
    zone: str
    original_capacity: float
    capacity_unit: str
    current_usage: float
    structural_risk: str = "LOW"
    criticality: str = "HIGH"
    last_inspection: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # ── Derived properties ──────────────────────────────────────────────────────
    @property
    def health_factor(self) -> float:
        return HEALTH_FACTOR_MAP.get(self.structural_risk, 1.0)

    @property
    def effective_capacity(self) -> float:
        return self.original_capacity * self.health_factor

    @property
    def utilization(self) -> float:
        if self.effective_capacity == 0:
            return 0.0
        return self.current_usage / self.effective_capacity

    @property
    def utilization_state(self) -> str:
        u = self.utilization
        for state, (lo, hi) in UTILIZATION_STATES.items():
            if lo <= u < hi:
                return state
        return "OVERLOADED"

    @property
    def infrastructure_stress_index(self) -> float:
        u = min(self.utilization, 1.5)
        rw = RISK_WEIGHT_MAP.get(self.structural_risk, 0.2)
        cw = CRITICALITY_WEIGHT_MAP.get(self.criticality, 0.75)
        return round(u * rw * cw, 4)

    def to_dict(self) -> Dict:
        return {
            "asset_id": self.asset_id,
            "asset_name": self.asset_name,
            "asset_type": self.asset_type,
            "zone": self.zone,
            "original_capacity": self.original_capacity,
            "capacity_unit": self.capacity_unit,
            "current_usage": round(self.current_usage, 1),
            "structural_risk": self.structural_risk,
            "criticality": self.criticality,
            "health_factor": self.health_factor,
            "effective_capacity": round(self.effective_capacity, 1),
            "utilization_pct": round(self.utilization * 100, 1),
            "utilization_state": self.utilization_state,
            "stress_index": self.infrastructure_stress_index,
            "last_inspection": self.last_inspection,
            "timestamp": self.timestamp,
        }


# ─── Seed Asset Database ────────────────────────────────────────────────────────
SEED_ASSETS: List[Dict] = [
    # ── Downtown ──────────────────────────────────────────────────────────────
    dict(asset_id="BRIDGE_001", asset_name="Central Bridge A",      asset_type="bridge",          zone="Downtown",   original_capacity=1000, capacity_unit="veh/hr",    current_usage=820,  structural_risk="MODERATE", criticality="HIGH",   last_inspection="2024-11-15"),
    dict(asset_id="BRIDGE_002", asset_name="River Crossing B",      asset_type="bridge",          zone="Downtown",   original_capacity=800,  capacity_unit="veh/hr",    current_usage=540,  structural_risk="LOW",      criticality="HIGH",   last_inspection="2025-01-10"),
    dict(asset_id="ROAD_001",   asset_name="Main Street Corridor",  asset_type="road",            zone="Downtown",   original_capacity=2000, capacity_unit="veh/hr",    current_usage=1780, structural_risk="MONITOR",  criticality="HIGH",   last_inspection="2025-02-01"),
    dict(asset_id="PARK_001",   asset_name="Central Parking Hub",   asset_type="parking",         zone="Downtown",   original_capacity=500,  capacity_unit="spaces",    current_usage=430,  structural_risk="LOW",      criticality="MEDIUM", last_inspection="2025-01-20"),
    dict(asset_id="WATER_001",  asset_name="Downtown Water Main",   asset_type="water_pipeline",  zone="Downtown",   original_capacity=15000,capacity_unit="L/day",     current_usage=13200,structural_risk="MONITOR",  criticality="HIGH",   last_inspection="2025-01-05"),

    # ── North District ─────────────────────────────────────────────────────────
    dict(asset_id="BRIDGE_003", asset_name="North Highway Bridge",  asset_type="bridge",          zone="North",      original_capacity=1200, capacity_unit="veh/hr",    current_usage=1180, structural_risk="HIGH",     criticality="HIGH",   last_inspection="2024-09-30"),
    dict(asset_id="ROAD_002",   asset_name="North Ring Road",       asset_type="road",            zone="North",      original_capacity=2500, capacity_unit="veh/hr",    current_usage=1650, structural_risk="LOW",      criticality="HIGH",   last_inspection="2025-02-10"),
    dict(asset_id="WATER_002",  asset_name="North Pipeline Grid",   asset_type="water_pipeline",  zone="North",      original_capacity=12000,capacity_unit="L/day",     current_usage=9800, structural_risk="LOW",      criticality="HIGH",   last_inspection="2025-01-18"),
    dict(asset_id="FACILITY_001", asset_name="North Civic Center",  asset_type="public_facility", zone="North",      original_capacity=800,  capacity_unit="people/hr", current_usage=520,  structural_risk="LOW",      criticality="MEDIUM", last_inspection="2025-01-25"),

    # ── East Side ──────────────────────────────────────────────────────────────
    dict(asset_id="BRIDGE_004", asset_name="East Canal Bridge",     asset_type="bridge",          zone="East",       original_capacity=600,  capacity_unit="veh/hr",    current_usage=390,  structural_risk="LOW",      criticality="MEDIUM", last_inspection="2025-01-30"),
    dict(asset_id="ROAD_003",   asset_name="East Industrial Road",  asset_type="road",            zone="East",       original_capacity=1800, capacity_unit="veh/hr",    current_usage=1620, structural_risk="MODERATE", criticality="MEDIUM", last_inspection="2024-12-15"),
    dict(asset_id="WATER_003",  asset_name="East Water Distribution",asset_type="water_pipeline", zone="East",       original_capacity=10000,capacity_unit="L/day",     current_usage=7800, structural_risk="LOW",      criticality="HIGH",   last_inspection="2025-02-05"),
    dict(asset_id="PARK_002",   asset_name="East Shopping Parking", asset_type="parking",         zone="East",       original_capacity=600,  capacity_unit="spaces",    current_usage=550,  structural_risk="LOW",      criticality="LOW",    last_inspection="2025-01-15"),

    # ── West District ──────────────────────────────────────────────────────────
    dict(asset_id="ROAD_004",     asset_name="West Highway Bypass",   asset_type="road",            zone="West",       original_capacity=3000, capacity_unit="veh/hr",    current_usage=2100, structural_risk="LOW",      criticality="HIGH",   last_inspection="2025-02-15"),
    dict(asset_id="WATER_004",   asset_name="West Reservoir Pipe",   asset_type="water_pipeline",  zone="West",       original_capacity=20000,capacity_unit="L/day",     current_usage=16800,structural_risk="MODERATE", criticality="HIGH",   last_inspection="2024-10-20"),
    dict(asset_id="FACILITY_002",asset_name="West Sports Complex",   asset_type="public_facility", zone="West",       original_capacity=1500, capacity_unit="people/hr", current_usage=980,  structural_risk="LOW",      criticality="LOW",    last_inspection="2025-01-28"),
    dict(asset_id="PARK_003",   asset_name="West Commuter Parking", asset_type="parking",         zone="West",       original_capacity=400,  capacity_unit="spaces",    current_usage=310,  structural_risk="LOW",      criticality="LOW",    last_inspection="2025-02-01"),

    # ── South Zone ─────────────────────────────────────────────────────────────
    dict(asset_id="BRIDGE_005", asset_name="South Port Bridge",     asset_type="bridge",          zone="South",      original_capacity=900,  capacity_unit="veh/hr",    current_usage=650,  structural_risk="MONITOR",  criticality="HIGH",   last_inspection="2025-01-08"),
    dict(asset_id="ROAD_005",   asset_name="South Coastal Road",    asset_type="road",            zone="South",      original_capacity=1600, capacity_unit="veh/hr",    current_usage=1280, structural_risk="MONITOR",  criticality="MEDIUM", last_inspection="2024-12-01"),
    dict(asset_id="WATER_005",  asset_name="South Desalination Pipe",asset_type="water_pipeline", zone="South",      original_capacity=18000,capacity_unit="L/day",     current_usage=10200,structural_risk="LOW",      criticality="HIGH",   last_inspection="2025-02-08"),
    dict(asset_id="FACILITY_003",asset_name="South Community Hall", asset_type="public_facility", zone="South",      original_capacity=600,  capacity_unit="people/hr", current_usage=280,  structural_risk="LOW",      criticality="LOW",    last_inspection="2025-01-22"),
]


def build_asset_database() -> List[InfrastructureAsset]:
    """Instantiate all seed assets as InfrastructureAsset objects."""
    assets = []
    for a in SEED_ASSETS:
        assets.append(InfrastructureAsset(**a))
    return assets


def assets_to_dataframe(assets: List[InfrastructureAsset]) -> pd.DataFrame:
    return pd.DataFrame([a.to_dict() for a in assets])
