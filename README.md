# 🏙️ Smart City Infrastructure Intelligence Platform

An AI-powered decision-support platform that integrates **infrastructure utilization monitoring** with **structural health analysis** using CNN-based crack detection to compute dynamic capacity and detect infrastructure stress.

---

## 📋 Project Overview

Instead of treating infrastructure capacity as fixed, this system dynamically adjusts capacity based on structural health detected from inspection images using a **ResNet18 CNN** model with **physics-aware validation filters**.

**Example:**
```
Bridge Design Capacity = 1000 veh/hr
Structural Risk        = MODERATE
Health Factor          = 0.75
Effective Capacity     = 750 veh/hr

Traffic usage          = 820 veh/hr
Utilization            = 820 / 750 = 109%
Status                 → OVERLOADED
```

---

## 🗂️ Project Structure

```
infra_intelligence_platform/
├── app.py                          # Streamlit dashboard (main entry)
├── requirements.txt
├── README.md
│
├── data/
│   └── asset_database.py           # Asset models + 21-asset seed database
│
├── models/
│   └── crack_detection/
│       └── detector.py             # ResNet18 CNN + physics filters
│
├── simulation/
│   └── usage_simulator.py          # Hourly + daily usage simulation engine
│
├── monitoring/
│   └── utilization_engine.py       # Utilization, ISI, zones, recommendations
│
├── analytics/                      # Reserved for advanced analytics
└── utils/                          # Reserved for utilities
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- pip

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the dashboard
```bash
cd infra_intelligence_platform
streamlit run app.py
```

---

## 🔧 Requirements

```
streamlit>=1.28.0
torch>=2.0.0
torchvision>=0.15.0
opencv-python-headless>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
plotly>=5.15.0
matplotlib>=3.7.0
Pillow>=10.0.0
scikit-learn>=1.3.0
scipy>=1.11.0
```

> **Note:** The crack detection module includes a **graceful fallback** — if PyTorch is not installed, it uses deterministic confidence scores that replicate varied CNN output for demonstration purposes. All other platform features work without PyTorch.

---

## 📊 Dashboard Pages

### 1. 🏠 City Overview
- City Infrastructure Health Score (0–100) with grade
- KPIs: total assets, overloaded count, structural risk alerts
- Zone status summary cards
- Utilization distribution pie chart
- Structural risk bar chart
- Utilization vs Stress Index scatter plot

### 2. 📊 Asset Monitor
- Summary gauges (avg utilization, stress index, health factor)
- Full asset details table with progress bars
- Original vs Effective Capacity comparison chart
- Hourly usage drill-down for any selected asset
- Dynamic capacity calculation explanation box

### 3. 🔬 Crack Detection
- **Simulate mode:** Select asset → generate synthetic inspection image → run AI pipeline
- **Upload mode:** Upload real inspection image → run full pipeline
- CNN confidence score + physics validation results
- Edge detection heatmap visualization
- Dynamic capacity adjustment impact panel
- All-asset structural risk overview table

### 4. 📈 Trend Analysis
- Multi-asset daily utilization trend lines
- Hourly utilization pattern for selected asset
- Predictive congestion alerts (3-day rolling window)
- Zone utilization heatmap over time

### 5. 🗺️ Zone Heatmap
- Per-zone expandable panels with full KPIs
- Zone × asset type utilization heatmap
- Zone comparative risk radar chart

### 6. ⚠️ Alerts & Recommendations
- Priority-sorted maintenance alerts (CRITICAL → OK)
- Predictive congestion warnings
- Recommendation priority distribution chart

### 7. 📐 Stress Index
- ISI per-asset bar chart with critical thresholds
- ISI component decomposition (utilization × risk weight × criticality)
- Detailed ISI table
- Zone ISI comparison

### 8. ℹ️ System Info
- Full data flow architecture diagram
- Technology stack table
- Key formulas reference
- Health factor mapping table

---

## 🧮 Core Formulas

| Metric | Formula |
|---|---|
| **Effective Capacity** | `Original Capacity × Health Factor` |
| **Utilization** | `Current Usage / Effective Capacity` |
| **Infrastructure Stress Index** | `Utilization × Risk Weight × Criticality Weight` |
| **City Health Score** | `Transportation×0.5 + Water×0.3 + Facilities×0.2` |

---

## 🔐 Health Factor Mapping

| Structural Risk | Health Factor | Capacity Reduction |
|---|---|---|
| LOW | 1.00 | 0% |
| MONITOR | 0.90 | 10% |
| MODERATE | 0.75 | 25% |
| HIGH | 0.50 | 50% |

---

## 🤖 AI Pipeline

```
Input inspection image
        ↓
ResNet18 CNN (PyTorch)
  → Binary classification: crack / no-crack
  → Softmax confidence score
        ↓
Physics-Aware Validation Filters (OpenCV)
  ├── Dominant crack orientation (Hough line transform)
  ├── Crack continuity score
  └── Estimated crack length
        ↓
Decision Fusion
  → CNN confidence + physics filter → confirmed/rejected
  → Structural risk assignment: LOW / MONITOR / MODERATE / HIGH
        ↓
Dynamic Capacity Adjustment
  → Effective Capacity = Original × Health Factor
```

---

## 🏗️ Asset Database

21 simulated infrastructure assets across 5 city zones:

| Zone | Assets |
|---|---|
| Downtown | 2 bridges, 1 road, 1 parking, 1 water pipeline |
| North | 1 bridge, 1 road, 1 water pipeline, 1 public facility |
| East | 1 bridge, 1 road, 1 water pipeline, 1 parking |
| West | 1 road, 1 water pipeline, 1 public facility, 1 parking |
| South | 1 bridge, 1 road, 1 water pipeline, 1 public facility |

Asset types: `bridge` · `road` · `water_pipeline` · `parking` · `public_facility`

---

## 📡 Simulation Engine

- **Hourly streams:** Time-of-day demand profiles (rush hours, off-peak, weekend dips)
- **Daily streams:** 30-day rolling windows with trend + noise
- **Asset-specific profiles:** Each asset has unique base load, peak factor, noise, and growth rate

---

## 🚀 Quick Demo

After launching, navigate to **🔬 Crack Detection** and click **Run Inspection** on any bridge asset to see the full AI pipeline in action. Then check **⚠️ Alerts & Recs** to see priority-ranked maintenance recommendations.
