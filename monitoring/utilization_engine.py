"""
Utilization Monitoring Engine
Computes utilization, Infrastructure Stress Index, zone summaries,
predictive congestion detection, and maintenance recommendations.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime

# ── Local imports (relative-path safe) ─────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.asset_database import (
    InfrastructureAsset, HEALTH_FACTOR_MAP, RISK_WEIGHT_MAP,
    CRITICALITY_WEIGHT_MAP, UTILIZATION_STATES,
)


# ─── Utilization classification ─────────────────────────────────────────────────
def classify_utilization(utilization: float) -> str:
    for state, (lo, hi) in UTILIZATION_STATES.items():
        if lo <= utilization < hi:
            return state
    return "OVERLOADED"


STATE_COLORS = {
    "UNDERUSE":        "#3b82f6",   # blue
    "OPTIMAL":         "#22c55e",   # green
    "CONGESTION_RISK": "#f59e0b",   # amber
    "OVERLOADED":      "#ef4444",   # red
}

RISK_COLORS = {
    "LOW":      "#22c55e",
    "MONITOR":  "#3b82f6",
    "MODERATE": "#f59e0b",
    "HIGH":     "#ef4444",
}


# ─── Live utilization snapshot ──────────────────────────────────────────────────
def compute_live_utilization(assets: List[InfrastructureAsset]) -> pd.DataFrame:
    """Build a comprehensive utilization snapshot DataFrame."""
    rows = []
    for a in assets:
        u = a.utilization
        state = classify_utilization(u)
        rows.append({
            "asset_id": a.asset_id,
            "asset_name": a.asset_name,
            "asset_type": a.asset_type,
            "zone": a.zone,
            "original_capacity": a.original_capacity,
            "effective_capacity": round(a.effective_capacity, 1),
            "current_usage": round(a.current_usage, 1),
            "capacity_unit": a.capacity_unit,
            "utilization_pct": round(u * 100, 1),
            "utilization_state": state,
            "structural_risk": a.structural_risk,
            "health_factor": a.health_factor,
            "criticality": a.criticality,
            "stress_index": a.infrastructure_stress_index,
            "capacity_reduction": round((1 - a.health_factor) * 100, 1),
        })
    return pd.DataFrame(rows)


# ─── Time-series utilization (from simulation output) ──────────────────────────
def compute_timeseries_utilization(sim_df: pd.DataFrame) -> pd.DataFrame:
    """Add utilization columns to a simulation DataFrame."""
    df = sim_df.copy()
    usage_col = "usage" if "usage" in df.columns else "daily_avg_usage"
    df["utilization"] = df[usage_col] / df["effective_capacity"]
    df["utilization_pct"] = (df["utilization"] * 100).round(1)
    df["utilization_state"] = df["utilization"].apply(classify_utilization)
    return df


# ─── Infrastructure Stress Index (ISI) ─────────────────────────────────────────
def compute_isi(utilization: float, structural_risk: str, criticality: str) -> float:
    u = min(utilization, 1.5)
    rw = RISK_WEIGHT_MAP.get(structural_risk, 0.2)
    cw = CRITICALITY_WEIGHT_MAP.get(criticality, 0.75)
    return round(u * rw * cw, 4)


ISI_THRESHOLDS = [
    (0.70, "CRITICAL",  "#ef4444"),
    (0.50, "HIGH",      "#f97316"),
    (0.30, "MODERATE",  "#f59e0b"),
    (0.10, "LOW",       "#22c55e"),
    (0.00, "MINIMAL",   "#3b82f6"),
]


def classify_isi(isi: float) -> Tuple[str, str]:
    for threshold, label, color in ISI_THRESHOLDS:
        if isi >= threshold:
            return label, color
    return "MINIMAL", "#3b82f6"


# ─── Zone-Level Analysis ────────────────────────────────────────────────────────
def compute_zone_summary(live_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate utilization and stress by zone."""
    groups = []
    for zone, grp in live_df.groupby("zone"):
        avg_util = grp["utilization_pct"].mean()
        max_util = grp["utilization_pct"].max()
        avg_isi  = grp["stress_index"].mean()
        max_isi  = grp["stress_index"].max()
        overloaded = (grp["utilization_state"] == "OVERLOADED").sum()
        cong_risk  = (grp["utilization_state"] == "CONGESTION_RISK").sum()
        high_risk_assets = (grp["structural_risk"].isin(["HIGH", "MODERATE"])).sum()

        # Zone status logic
        if overloaded > 0 or max_util > 100:
            zone_status = "OVERLOADED"
            status_color = "#ef4444"
        elif cong_risk >= 2 or avg_util > 80:
            zone_status = "HIGH CONGESTION"
            status_color = "#f97316"
        elif avg_util > 65:
            zone_status = "MODERATE LOAD"
            status_color = "#f59e0b"
        else:
            zone_status = "NORMAL"
            status_color = "#22c55e"

        groups.append({
            "zone": zone,
            "num_assets": len(grp),
            "avg_utilization_pct": round(avg_util, 1),
            "max_utilization_pct": round(max_util, 1),
            "avg_stress_index": round(avg_isi, 3),
            "max_stress_index": round(max_isi, 3),
            "overloaded_assets": int(overloaded),
            "congestion_risk_assets": int(cong_risk),
            "high_risk_structural": int(high_risk_assets),
            "zone_status": zone_status,
            "status_color": status_color,
        })

    return pd.DataFrame(groups).sort_values("avg_utilization_pct", ascending=False)


# ─── Predictive Congestion Detection ──────────────────────────────────────────
def detect_congestion_trends(daily_df: pd.DataFrame, window_days: int = 3) -> pd.DataFrame:
    """
    For each asset, check if utilization has risen >10% over the last `window_days`.
    Returns assets with predicted congestion risk.
    """
    alerts = []
    for asset_id, grp in daily_df.groupby("asset_id"):
        grp = grp.sort_values("date").tail(window_days + 1)
        if len(grp) < window_days:
            continue

        utils = (grp["daily_avg_usage"] / grp["effective_capacity"]).values
        trend = utils[-1] - utils[0]   # change over window
        latest_risk = grp["structural_risk"].iloc[-1]

        if trend > 0.10 and latest_risk in ("MODERATE", "HIGH"):
            severity = "HIGH" if trend > 0.20 else "MEDIUM"
            alerts.append({
                "asset_id": asset_id,
                "asset_name": grp["asset_name"].iloc[-1],
                "zone": grp["zone"].iloc[-1],
                "asset_type": grp["asset_type"].iloc[-1],
                "utilization_change_pct": round(trend * 100, 1),
                "current_utilization_pct": round(utils[-1] * 100, 1),
                "structural_risk": latest_risk,
                "prediction": "CONGESTION RISK",
                "severity": severity,
                "message": (
                    f"Utilization rising {trend*100:.1f}% over {window_days} days "
                    f"with {latest_risk} structural risk → congestion predicted."
                ),
            })

    return pd.DataFrame(alerts) if alerts else pd.DataFrame(
        columns=["asset_id", "asset_name", "zone", "asset_type",
                 "utilization_change_pct", "current_utilization_pct",
                 "structural_risk", "prediction", "severity", "message"]
    )


# ─── Maintenance Recommendation Engine ─────────────────────────────────────────
RECOMMENDATION_RULES = [
    # (condition_fn, priority, recommendation)
    (lambda r: r["structural_risk"] == "HIGH" and r["stress_index"] > 0.5,
     "URGENT", "🔴 Schedule immediate structural inspection. High risk + high stress."),
    (lambda r: r["structural_risk"] == "HIGH",
     "URGENT", "🔴 Immediate structural assessment required. Asset at HIGH risk."),
    (lambda r: r["utilization_state"] == "OVERLOADED" and r["structural_risk"] in ("MODERATE", "HIGH"),
     "CRITICAL", "🚨 CRITICAL: Infrastructure overloaded under degraded structural condition. Restrict access and schedule emergency inspection."),
    (lambda r: r["utilization_state"] == "OVERLOADED",
     "HIGH", "⚠️ Usage exceeds effective capacity. Implement traffic/load diversion immediately."),
    (lambda r: r["utilization_state"] == "CONGESTION_RISK" and r["structural_risk"] == "MODERATE",
     "HIGH", "⚠️ Congestion risk on structurally degraded asset. Plan capacity management & inspection."),
    (lambda r: r["utilization_state"] == "CONGESTION_RISK",
     "MEDIUM", "🔶 Approaching capacity limits. Monitor closely and prepare contingency routing."),
    (lambda r: r["structural_risk"] == "MODERATE",
     "MEDIUM", "🔶 Schedule preventive structural inspection within 30 days."),
    (lambda r: r["structural_risk"] == "MONITOR",
     "LOW", "🔵 Continue monitoring. Inspect at next scheduled maintenance window."),
    (lambda r: r["stress_index"] > 0.4,
     "MEDIUM", "🔶 Elevated stress index detected. Review operational load management."),
]


def generate_recommendations(live_df: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for _, row in live_df.iterrows():
        r = row.to_dict()
        matched = []
        for condition, priority, text in RECOMMENDATION_RULES:
            try:
                if condition(r):
                    matched.append((priority, text))
            except Exception:
                pass
        if not matched:
            matched = [("OK", "✅ Asset operating within normal parameters.")]
        # take highest-priority recommendation
        priority_order = {"CRITICAL": 0, "URGENT": 1, "HIGH": 2, "MEDIUM": 3, "LOW": 4, "OK": 5}
        matched.sort(key=lambda x: priority_order.get(x[0], 99))
        priority, text = matched[0]
        recs.append({
            "asset_id": r["asset_id"],
            "asset_name": r["asset_name"],
            "asset_type": r["asset_type"],
            "zone": r["zone"],
            "priority": priority,
            "recommendation": text,
            "stress_index": r["stress_index"],
            "utilization_pct": r["utilization_pct"],
            "structural_risk": r["structural_risk"],
        })

    df = pd.DataFrame(recs)
    p_order = {"CRITICAL": 0, "URGENT": 1, "HIGH": 2, "MEDIUM": 3, "LOW": 4, "OK": 5}
    df["_sort"] = df["priority"].map(p_order)
    return df.sort_values("_sort").drop(columns="_sort")


# ─── City Infrastructure Health Score ─────────────────────────────────────────
def compute_city_health_score(live_df: pd.DataFrame) -> Dict:
    """
    Global health score (0–100) and per-category breakdown.
    Higher = healthier.
    """
    def category_score(subset: pd.DataFrame) -> float:
        if subset.empty:
            return 100.0
        avg_util  = subset["utilization_pct"].mean() / 100
        avg_risk  = subset["structural_risk"].map(
            {"LOW": 0.0, "MONITOR": 0.15, "MODERATE": 0.35, "HIGH": 0.70}
        ).mean()
        avg_isi   = subset["stress_index"].mean()
        raw = 1.0 - (avg_util * 0.4 + avg_risk * 0.4 + avg_isi * 0.2)
        return round(max(0.0, min(1.0, raw)) * 100, 1)

    transport  = live_df[live_df["asset_type"].isin(["bridge", "road"])]
    water      = live_df[live_df["asset_type"] == "water_pipeline"]
    facilities = live_df[live_df["asset_type"].isin(["parking", "public_facility"])]

    t_score = category_score(transport)
    w_score = category_score(water)
    f_score = category_score(facilities)

    city_score = round(t_score * 0.50 + w_score * 0.30 + f_score * 0.20, 1)

    return {
        "city_score": city_score,
        "transportation": t_score,
        "water_systems": w_score,
        "public_facilities": f_score,
        "grade": _score_to_grade(city_score),
        "color": _score_to_color(city_score),
    }


def _score_to_grade(score: float) -> str:
    if score >= 90: return "A"
    if score >= 80: return "B"
    if score >= 70: return "C"
    if score >= 60: return "D"
    return "F"


def _score_to_color(score: float) -> str:
    if score >= 80: return "#22c55e"
    if score >= 65: return "#f59e0b"
    return "#ef4444"
