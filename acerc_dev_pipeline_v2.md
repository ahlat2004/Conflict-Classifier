# ACERC — Complete Development Pipeline & Work Packages
**Version:** 2.0 — Interactive World Map UI  
**Project:** Armed Conflict Escalation Risk Classifier  
**Stack:** FastAPI · Flutter · XGBoost · TF-IDF · SHAP · flutter_map · GeoJSON  
**Course:** CSC487 — Introduction to Data Science | Bahria University Islamabad | Spring 2026  

---

## 1. Project Summary

ACERC is a machine learning system that classifies the current escalation risk level of a country into four tiers — LOW, MEDIUM, HIGH, CRITICAL — based on conflict event patterns from the UCDP GED dataset. The trained model is served via a FastAPI REST backend and consumed by a Flutter frontend featuring an **interactive world map**.

The ML model is already trained and exported. This document covers everything needed to build the backend and frontend around it.

**What the app does:** The user opens a world map. All countries start grey. They tap any country — a bottom sheet slides up with pre-filled conflict data sliders and an Analyse button. After prediction, that country fills with its risk tier colour on the map (green/amber/red/black). The map becomes a living global risk dashboard as more countries are analysed.

---

## 2. Trained Model Artefacts

These four files come from the Kaggle training notebook and must be placed in `backend/artefacts/`:

| File | Description |
|---|---|
| `acerc_xgb_model.pkl` | Trained XGBoost classifier (15 features → 4-class output) |
| `acerc_tfidf.pkl` | Fitted TF-IDF vectoriser (transforms `conflict_text` → 5 features) |
| `acerc_scaler.pkl` | StandardScaler (LR baseline only — not used in primary inference) |
| `acerc_meta.json` | Feature list, tier map, TF-IDF vocabulary, model F1 score |

**`acerc_meta.json` structure:**
```json
{
  "features": [
    "roll_events", "roll_deaths", "mom_delta", "civilian_ratio",
    "state_ratio", "actor_diversity", "roll_conflicts",
    "event_volatility", "month_num", "year",
    "tfidf_<term1>", "tfidf_<term2>", "tfidf_<term3>",
    "tfidf_<term4>", "tfidf_<term5>"
  ],
  "n_features": 15,
  "tier_labels": ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
  "tier_map": {"0": "LOW", "1": "MEDIUM", "2": "HIGH", "3": "CRITICAL"},
  "tfidf_vocab": {"<term>": 0},
  "tfidf_names": ["tfidf_<term1>"],
  "year_split": 2020,
  "year_start": 2000,
  "model_f1": 0.9987
}
```

---

## 3. System Architecture

```
Flutter App (Dart)
    │
    │  GET  /health
    │  GET  /countries
    │  GET  /country-snapshot/{country_name}   ← NEW — pre-fills map sliders
    │  POST /predict
    ▼
FastAPI Backend (Python)
    │
    ├── Load acerc_xgb_model.pkl      (at startup)
    ├── Load acerc_tfidf.pkl          (at startup)
    ├── Load acerc_meta.json          (at startup)
    ├── Load country_snapshots.csv    (at startup)  ← NEW
    │
    ├── /country-snapshot → returns last known feature values for a country
    ├── Transform conflict_text → 5 TF-IDF features (server-side)
    ├── Assemble 15-feature vector
    ├── model.predict()               → tier_index
    ├── model.predict_proba()         → 4 probabilities
    ├── shap.TreeExplainer()          → 15 SHAP values
    │
    └── Return JSON response to Flutter
```

---

## 4. Repository Structure

```
acerc/
├── backend/
│   ├── main.py
│   ├── models/
│   │   └── predictor.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── request.py
│   │   └── response.py
│   ├── data/
│   │   ├── countries.json           # name → conflict_text + iso_code
│   │   └── country_snapshots.csv    # last known monthly feature values per country
│   ├── artefacts/
│   │   ├── acerc_xgb_model.pkl
│   │   ├── acerc_tfidf.pkl
│   │   ├── acerc_scaler.pkl
│   │   └── acerc_meta.json
│   ├── requirements.txt
│   └── Dockerfile
│
└── frontend/
    └── acerc_app/
        ├── lib/
        │   ├── main.dart
        │   ├── screens/
        │   │   ├── map_screen.dart        # replaces home + input screens
        │   │   └── detail_screen.dart     # full SHAP + report view
        │   ├── models/
        │   │   ├── predict_request.dart
        │   │   ├── predict_response.dart
        │   │   └── country_data.dart      # NEW — holds snapshot + map state
        │   ├── services/
        │   │   └── api_service.dart
        │   └── widgets/
        │       ├── risk_badge.dart
        │       ├── confidence_chart.dart
        │       ├── shap_chart.dart
        │       └── country_bottom_sheet.dart  # NEW — tap → slide up panel
        ├── assets/
        │   ├── countries.json
        │   └── world_countries.geojson    # NEW — country polygon boundaries
        └── pubspec.yaml
```

---

## 5. Work Package Breakdown

---

### WP-01 — FastAPI Project Setup

**Goal:** Bare FastAPI app that loads all model artefacts at startup and returns a health check.

**`requirements.txt`:**
```
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.0
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.4.2
xgboost==2.0.3
shap==0.45.0
joblib==1.4.0
python-multipart==0.0.9
```

**`main.py` — startup loader:**
```python
import json, joblib, shap
import pandas as pd
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

app = FastAPI(
    title       = "ACERC API",
    description = "Armed Conflict Escalation Risk Classifier",
    version     = "2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

BASE = Path(__file__).parent / "artefacts"

model     = joblib.load(BASE / "acerc_xgb_model.pkl")
tfidf     = joblib.load(BASE / "acerc_tfidf.pkl")
meta      = json.loads((BASE / "acerc_meta.json").read_text())
explainer = shap.TreeExplainer(model)

FEATURES   = meta["features"]
TIER_MAP   = meta["tier_map"]
TFIDF_COLS = meta["tfidf_names"]

@app.get("/health")
def health():
    return {
        "status"     : "ok",
        "model_f1"   : meta["model_f1"],
        "n_features" : meta["n_features"],
        "tier_labels": meta["tier_labels"],
    }
```

**Acceptance criteria:**
- `uvicorn main:app --reload` starts without errors
- `GET /health` returns `{"status": "ok", ...}`
- All 4 artefacts load successfully

---

### WP-02 — Request & Response Schemas

**Goal:** Typed Pydantic models for the predict endpoint.

**`schemas/request.py`:**
```python
from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    roll_events      : float = Field(..., ge=0)
    roll_deaths      : float = Field(..., ge=0)
    mom_delta        : float = Field(...)
    civilian_ratio   : float = Field(..., ge=0, le=1)
    state_ratio      : float = Field(..., ge=0, le=1)
    actor_diversity  : float = Field(..., ge=0)
    roll_conflicts   : float = Field(..., ge=0)
    event_volatility : float = Field(..., ge=0)
    month_num        : int   = Field(..., ge=1, le=12)
    year             : int   = Field(..., ge=2000, le=2024)
    conflict_text    : str   = Field(...)

    model_config = {
        "json_schema_extra": {
            "example": {
                "roll_events": 22.3, "roll_deaths": 145.0,
                "mom_delta": 0.42, "civilian_ratio": 0.31,
                "state_ratio": 0.78, "actor_diversity": 4.5,
                "roll_conflicts": 2.1, "event_volatility": 8.7,
                "month_num": 6, "year": 2022,
                "conflict_text": "syria government forces islamic state"
            }
        }
    }
```

**`schemas/response.py`:**
```python
from pydantic import BaseModel
from typing import Dict

class PredictResponse(BaseModel):
    risk_tier     : str
    tier_index    : int
    probabilities : Dict[str, float]
    shap_values   : Dict[str, float]
    tier_color    : str
    confidence    : float

class SnapshotResponse(BaseModel):
    country        : str
    iso_code       : str
    conflict_text  : str
    roll_events    : float
    roll_deaths    : float
    mom_delta      : float
    civilian_ratio : float
    state_ratio    : float
    actor_diversity: float
    roll_conflicts : float
    event_volatility: float
    month_num      : int
    year           : int
    has_data       : bool   # False if country has no snapshot — use defaults

TIER_COLORS = {
    "LOW"     : "#2E7D32",
    "MEDIUM"  : "#F9A825",
    "HIGH"    : "#C62828",
    "CRITICAL": "#1A1A1A",
}
```

**Acceptance criteria:**
- Request schema validates all 11 fields
- Invalid ranges return HTTP 422
- `SnapshotResponse` serialises to clean JSON with `has_data` flag

---

### WP-03 — Predictor (Inference Engine)

**Goal:** Core inference logic — builds feature vector, runs model, computes SHAP.

**`models/predictor.py`:**
```python
import re
import numpy  as np
import pandas as pd

def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r'[^a-z\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def predict(req, model, tfidf, explainer, meta):
    FEATURES   = meta["features"]
    TFIDF_COLS = meta["tfidf_names"]
    TIER_MAP   = meta["tier_map"]

    quant = {
        k: getattr(req, k)
        for k in FEATURES if not k.startswith("tfidf_")
    }

    cleaned      = clean_text(req.conflict_text)
    tfidf_vector = tfidf.transform([cleaned]).toarray()[0]
    tfidf_part   = dict(zip(TFIDF_COLS, tfidf_vector.tolist()))

    row      = pd.DataFrame([{**quant, **tfidf_part}])[FEATURES]
    tier_idx = int(model.predict(row)[0])
    proba    = model.predict_proba(row)[0].tolist()

    shap_vals = explainer.shap_values(row)
    shap_dict = {
        FEATURES[i]: round(float(shap_vals[0, i, tier_idx]), 4)
        for i in range(len(FEATURES))
    }

    tier_name = TIER_MAP[str(tier_idx)]
    return {
        "risk_tier"    : tier_name,
        "tier_index"   : tier_idx,
        "probabilities": {TIER_MAP[str(i)]: round(p, 4) for i, p in enumerate(proba)},
        "shap_values"  : shap_dict,
        "tier_color"   : {
            "LOW":"#2E7D32","MEDIUM":"#F9A825",
            "HIGH":"#C62828","CRITICAL":"#1A1A1A"
        }[tier_name],
        "confidence"   : round(proba[tier_idx], 4),
    }
```

**Acceptance criteria:**
- Returns all 6 response fields given valid input
- SHAP dict has exactly 15 keys
- `conflict_text` cleaned server-side before TF-IDF

---

### WP-04 — Country Snapshot Endpoint

**Goal:** Pre-compute the last known monthly feature values for every country and expose them via a `/country-snapshot/{country_name}` endpoint. This is what makes the map interactive — when a user taps a country, the sliders auto-fill with real data rather than forcing manual entry.

**How to generate `country_snapshots.csv`:**

Add this cell to the Kaggle notebook and run it after training:

```python
# Export last known snapshot per country
snapshot = (
    monthly.sort_values('year_month')
           .groupby('country')
           .last()
           .reset_index()
)

snapshot_cols = ['country', 'roll_events', 'roll_deaths', 'mom_delta',
                 'civilian_ratio', 'state_ratio', 'actor_diversity',
                 'roll_conflicts', 'event_volatility', 'month_num', 'year']

snapshot[snapshot_cols].to_csv('country_snapshots.csv', index=False)
print(f'Exported {len(snapshot)} country snapshots')
```

Download `country_snapshots.csv` from Kaggle output and place it in `backend/data/`.

**Add to `main.py`:**
```python
from schemas.response import SnapshotResponse

# Load snapshots at startup
snapshots_path = Path(__file__).parent / "data" / "country_snapshots.csv"
snapshots_df   = pd.read_csv(snapshots_path)
snapshots_df   = snapshots_df.set_index('country')

@app.get("/countries")
def get_countries():
    return {"countries": sorted(countries_data.keys())}

@app.get("/country-snapshot/{country_name}", response_model=SnapshotResponse)
def get_snapshot(country_name: str):
    c = countries_data.get(country_name)
    if not c:
        raise HTTPException(status_code=404, detail=f"Country not found: {country_name}")

    conflict_text = (
        f"{c.get('conflict_name','')} "
        f"{c.get('side_a','')} "
        f"{c.get('side_b','')}".strip()
    )

    # Return real snapshot if available, else safe defaults
    if country_name in snapshots_df.index:
        row = snapshots_df.loc[country_name]
        return SnapshotResponse(
            country         = country_name,
            iso_code        = c.get("iso_code", ""),
            conflict_text   = conflict_text,
            roll_events     = float(row.get("roll_events", 2.0)),
            roll_deaths     = float(row.get("roll_deaths", 5.0)),
            mom_delta       = float(row.get("mom_delta", 0.0)),
            civilian_ratio  = float(row.get("civilian_ratio", 0.1)),
            state_ratio     = float(row.get("state_ratio", 0.3)),
            actor_diversity = float(row.get("actor_diversity", 2.0)),
            roll_conflicts  = float(row.get("roll_conflicts", 1.0)),
            event_volatility= float(row.get("event_volatility", 1.0)),
            month_num       = int(row.get("month_num", 1)),
            year            = int(row.get("year", 2024)),
            has_data        = True,
        )
    else:
        return SnapshotResponse(
            country=country_name, iso_code=c.get("iso_code",""),
            conflict_text=conflict_text,
            roll_events=2.0, roll_deaths=5.0, mom_delta=0.0,
            civilian_ratio=0.1, state_ratio=0.3, actor_diversity=2.0,
            roll_conflicts=1.0, event_volatility=1.0,
            month_num=1, year=2024, has_data=False,
        )

@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    from models.predictor import predict as run_predict
    return run_predict(req, model, tfidf, explainer, meta)
```

**Updated `data/countries.json` — add `iso_code` to every entry:**
```json
{
  "Syria": {
    "iso_code"     : "SYR",
    "conflict_name": "Syria: Government",
    "side_a"       : "Government of Syria",
    "side_b"       : "IS, SDF, HTS"
  },
  "Afghanistan": {
    "iso_code"     : "AFG",
    "conflict_name": "Afghanistan: Taliban",
    "side_a"       : "Taliban",
    "side_b"       : "Government of Afghanistan"
  },
  "Somalia": {
    "iso_code"     : "SOM",
    "conflict_name": "Somalia: Al-Shabaab",
    "side_a"       : "Al-Shabaab",
    "side_b"       : "Government of Somalia, AMISOM"
  },
  "Iraq": {
    "iso_code"     : "IRQ",
    "conflict_name": "Iraq: Government",
    "side_a"       : "Government of Iraq",
    "side_b"       : "IS, armed militias"
  },
  "Yemen": {
    "iso_code"     : "YEM",
    "conflict_name": "Yemen: Houthi",
    "side_a"       : "Houthi forces",
    "side_b"       : "Government of Yemen, Saudi coalition"
  },
  "Ukraine": {
    "iso_code"     : "UKR",
    "conflict_name": "Ukraine: Government",
    "side_a"       : "Government of Ukraine",
    "side_b"       : "Russia, DPR, LPR"
  },
  "Sudan": {
    "iso_code"     : "SDN",
    "conflict_name": "Sudan: RSF",
    "side_a"       : "Rapid Support Forces",
    "side_b"       : "Sudan Armed Forces"
  },
  "Ethiopia": {
    "iso_code"     : "ETH",
    "conflict_name": "Ethiopia: TPLF",
    "side_a"       : "Government of Ethiopia",
    "side_b"       : "TPLF, OLA"
  },
  "Nigeria": {
    "iso_code"     : "NGA",
    "conflict_name": "Nigeria: Boko Haram",
    "side_a"       : "Boko Haram",
    "side_b"       : "Government of Nigeria, MNJTF"
  },
  "Pakistan": {
    "iso_code"     : "PAK",
    "conflict_name": "Pakistan: TTP",
    "side_a"       : "Government of Pakistan",
    "side_b"       : "TTP, BLA"
  },
  "India": {
    "iso_code"     : "IND",
    "conflict_name": "India: Maoists",
    "side_a"       : "Government of India",
    "side_b"       : "CPI-Maoist, ULFA"
  },
  "Myanmar": {
    "iso_code"     : "MMR",
    "conflict_name": "Myanmar: Military",
    "side_a"       : "Tatmadaw",
    "side_b"       : "PDF, ethnic armed groups"
  },
  "Mali": {
    "iso_code"     : "MLI",
    "conflict_name": "Mali: Jihadists",
    "side_a"       : "Government of Mali",
    "side_b"       : "JNIM, GSIM, Wagner Group"
  },
  "DR Congo": {
    "iso_code"     : "COD",
    "conflict_name": "DRC: M23",
    "side_a"       : "Government of DRC",
    "side_b"       : "M23, ADF, FDLR"
  },
  "Mozambique": {
    "iso_code"     : "MOZ",
    "conflict_name": "Mozambique: ANSAR",
    "side_a"       : "Ansar al-Sunna",
    "side_b"       : "Government of Mozambique, SADC forces"
  },
  "Libya": {
    "iso_code"     : "LBY",
    "conflict_name": "Libya: GNA",
    "side_a"       : "Government of National Accord",
    "side_b"       : "LNA, militias"
  },
  "Central African Republic": {
    "iso_code"     : "CAF",
    "conflict_name": "CAR: Seleka",
    "side_a"       : "Government of CAR",
    "side_b"       : "Seleka, anti-Balaka, Wagner Group"
  },
  "Burkina Faso": {
    "iso_code"     : "BFA",
    "conflict_name": "Burkina Faso: Jihadists",
    "side_a"       : "Government of Burkina Faso",
    "side_b"       : "JNIM, GSIM"
  },
  "South Sudan": {
    "iso_code"     : "SSD",
    "conflict_name": "South Sudan: SPLM-IO",
    "side_a"       : "Government of South Sudan",
    "side_b"       : "SPLM-IO, armed militias"
  },
  "Colombia": {
    "iso_code"     : "COL",
    "conflict_name": "Colombia: FARC dissidents",
    "side_a"       : "Government of Colombia",
    "side_b"       : "FARC-EP, ELN"
  }
}
```

**Acceptance criteria:**
- `GET /country-snapshot/Syria` returns all 13 fields including real data values
- `GET /country-snapshot/Norway` returns defaults with `has_data: false`
- `GET /countries` returns sorted list of all country names

---

### WP-05 — Dockerfile & Local Run

**Goal:** Containerise the backend so Flutter can target a stable URL.

**`Dockerfile`:**
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Run commands:**
```bash
# Without Docker
uvicorn main:app --reload --port 8000

# With Docker
docker build -t acerc-api .
docker run -p 8000:8000 acerc-api
```

**Flutter base URL:**
```dart
const String BASE_URL = 'http://10.0.2.2:8000';  // emulator
const String BASE_URL = 'http://192.168.x.x:8000'; // physical device
```

**Acceptance criteria:**
- `curl http://localhost:8000/health` returns 200
- `curl http://localhost:8000/country-snapshot/Syria` returns full snapshot
- Flutter emulator can reach `10.0.2.2:8000`

---

### WP-06 — Flutter Project Setup & Theme

**Goal:** Scaffold the Flutter app with two-screen navigation, dark military theme, and all dependencies.

**`pubspec.yaml`:**
```yaml
dependencies:
  flutter:
    sdk: flutter
  http: ^1.2.0
  flutter_map: ^6.1.0          # interactive world map
  latlong2: ^0.9.0             # coordinate types for flutter_map
  fl_chart: ^0.67.0            # confidence + SHAP bar charts
  provider: ^6.1.2             # state management
  google_fonts: ^6.2.1         # typography

dev_dependencies:
  flutter_test:
    sdk: flutter
  flutter_lints: ^3.0.0

flutter:
  assets:
    - assets/countries.json
    - assets/world_countries.geojson
```

**GeoJSON asset — download and place in `assets/`:**

Download `ne_110m_admin_0_countries.geojson` from Natural Earth Data (public domain, ~700KB).
URL: `https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson`

Each feature in this GeoJSON has a `properties.ISO_A3` field — this is the ISO code that links to `iso_code` in your `countries.json`.

**Navigation flow:**
```
MapScreen  (app opens here — full screen world map)
    └── [tap country] → CountryBottomSheet slides up
                            └── [tap "Full Report"] → DetailScreen
                                                          └── [Back] → MapScreen
```

**`main.dart`:**
```dart
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'screens/map_screen.dart';

void main() => runApp(const AcercApp());

class AcercApp extends StatelessWidget {
  const AcercApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ACERC',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF4B5320),
          brightness: Brightness.dark,
        ),
        textTheme: GoogleFonts.interTextTheme(ThemeData.dark().textTheme),
        useMaterial3: true,
      ),
      home: const MapScreen(),
    );
  }
}
```

**Acceptance criteria:**
- `flutter pub get` completes without errors
- App launches on Android emulator
- Dark military-olive theme applied globally

---

### WP-07 — Dart Data Models

**Goal:** Typed Dart classes for API request, response, and country state.

**`models/predict_request.dart`:**
```dart
class PredictRequest {
  final double rollEvents;
  final double rollDeaths;
  final double momDelta;
  final double civilianRatio;
  final double stateRatio;
  final double actorDiversity;
  final double rollConflicts;
  final double eventVolatility;
  final int    monthNum;
  final int    year;
  final String conflictText;

  const PredictRequest({
    required this.rollEvents,    required this.rollDeaths,
    required this.momDelta,      required this.civilianRatio,
    required this.stateRatio,    required this.actorDiversity,
    required this.rollConflicts, required this.eventVolatility,
    required this.monthNum,      required this.year,
    required this.conflictText,
  });

  Map<String, dynamic> toJson() => {
    'roll_events'      : rollEvents,
    'roll_deaths'      : rollDeaths,
    'mom_delta'        : momDelta,
    'civilian_ratio'   : civilianRatio,
    'state_ratio'      : stateRatio,
    'actor_diversity'  : actorDiversity,
    'roll_conflicts'   : rollConflicts,
    'event_volatility' : eventVolatility,
    'month_num'        : monthNum,
    'year'             : year,
    'conflict_text'    : conflictText,
  };
}
```

**`models/predict_response.dart`:**
```dart
class PredictResponse {
  final String              riskTier;
  final int                 tierIndex;
  final Map<String, double> probabilities;
  final Map<String, double> shapValues;
  final String              tierColor;
  final double              confidence;

  const PredictResponse({
    required this.riskTier,      required this.tierIndex,
    required this.probabilities, required this.shapValues,
    required this.tierColor,     required this.confidence,
  });

  factory PredictResponse.fromJson(Map<String, dynamic> json) =>
    PredictResponse(
      riskTier      : json['risk_tier'],
      tierIndex     : json['tier_index'],
      probabilities : Map<String, double>.from(json['probabilities']),
      shapValues    : Map<String, double>.from(json['shap_values']),
      tierColor     : json['tier_color'],
      confidence    : (json['confidence'] as num).toDouble(),
    );
}
```

**`models/country_data.dart`:**
```dart
// Holds runtime map state for a single country
class CountryData {
  final String  name;
  final String  isoCode;
  final String  conflictText;
  // Current slider values (pre-filled from snapshot, editable by user)
  double rollEvents;
  double rollDeaths;
  double momDelta;
  double civilianRatio;
  double stateRatio;
  double actorDiversity;
  double rollConflicts;
  double eventVolatility;
  int    monthNum;
  int    year;
  // Result — null until analysed
  PredictResponse? result;
  bool hasSnapshot;

  CountryData({
    required this.name,         required this.isoCode,
    required this.conflictText, required this.rollEvents,
    required this.rollDeaths,   required this.momDelta,
    required this.civilianRatio,required this.stateRatio,
    required this.actorDiversity,required this.rollConflicts,
    required this.eventVolatility,required this.monthNum,
    required this.year,         required this.hasSnapshot,
    this.result,
  });

  factory CountryData.fromSnapshotJson(Map<String, dynamic> json) =>
    CountryData(
      name            : json['country'],
      isoCode         : json['iso_code'],
      conflictText    : json['conflict_text'],
      rollEvents      : (json['roll_events']      as num).toDouble(),
      rollDeaths      : (json['roll_deaths']      as num).toDouble(),
      momDelta        : (json['mom_delta']         as num).toDouble(),
      civilianRatio   : (json['civilian_ratio']   as num).toDouble(),
      stateRatio      : (json['state_ratio']      as num).toDouble(),
      actorDiversity  : (json['actor_diversity']  as num).toDouble(),
      rollConflicts   : (json['roll_conflicts']   as num).toDouble(),
      eventVolatility : (json['event_volatility'] as num).toDouble(),
      monthNum        : json['month_num'] as int,
      year            : json['year']     as int,
      hasSnapshot     : json['has_data'] as bool,
    );

  // Colour to paint this country on the map
  Color get mapColor {
    if (result == null) return Colors.grey.withOpacity(0.3);
    return switch (result!.riskTier) {
      'LOW'      => const Color(0xFF2E7D32),
      'MEDIUM'   => const Color(0xFFF9A825),
      'HIGH'     => const Color(0xFFC62828),
      'CRITICAL' => const Color(0xFF1A1A1A),
      _          => Colors.grey,
    };
  }
}
```

**Acceptance criteria:**
- `PredictRequest.toJson()` keys match FastAPI field names exactly
- `CountryData.mapColor` returns correct colour for all 5 states (null + 4 tiers)

---

### WP-08 — API Service (Dart)

**Goal:** HTTP client for all FastAPI endpoints.

**`services/api_service.dart`:**
```dart
import 'dart:convert';
import 'dart:async';
import 'package:http/http.dart' as http;
import '../models/predict_request.dart';
import '../models/predict_response.dart';
import '../models/country_data.dart';

class ApiService {
  static const String _base = 'http://10.0.2.2:8000';

  static Future<bool> isAlive() async {
    try {
      final res = await http
          .get(Uri.parse('$_base/health'))
          .timeout(const Duration(seconds: 5));
      return res.statusCode == 200;
    } catch (_) { return false; }
  }

  static Future<List<String>> getCountries() async {
    final res = await http.get(Uri.parse('$_base/countries'));
    if (res.statusCode == 200) {
      return List<String>.from(jsonDecode(res.body)['countries']);
    }
    throw Exception('Failed to load countries');
  }

  // Fetch pre-filled snapshot for a country (called on map tap)
  static Future<CountryData> getSnapshot(String countryName) async {
    final encoded = Uri.encodeComponent(countryName);
    final res = await http
        .get(Uri.parse('$_base/country-snapshot/$encoded'))
        .timeout(const Duration(seconds: 8));
    if (res.statusCode == 200) {
      return CountryData.fromSnapshotJson(jsonDecode(res.body));
    }
    throw Exception('Snapshot not found for $countryName');
  }

  // Run prediction
  static Future<PredictResponse> predict(PredictRequest request) async {
    final res = await http.post(
      Uri.parse('$_base/predict'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(request.toJson()),
    ).timeout(
      const Duration(seconds: 15),
      onTimeout: () => throw TimeoutException('Request timed out'),
    );
    if (res.statusCode == 200) {
      return PredictResponse.fromJson(jsonDecode(res.body));
    }
    final error = jsonDecode(res.body);
    throw Exception(error['detail'] ?? 'Prediction failed');
  }
}
```

**Acceptance criteria:**
- `getSnapshot()` returns `CountryData` with pre-filled values
- `predict()` times out cleanly at 15s
- All methods throw typed exceptions, never return null

---

### WP-09 — Map Screen

**Goal:** Full-screen interactive world map. Countries start grey. Tapping a country fetches its snapshot and opens the bottom sheet.

**`screens/map_screen.dart` — outline:**
```dart
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:latlong2/latlong.dart';

class MapScreen extends StatefulWidget {
  const MapScreen({super.key});
  @override State<MapScreen> createState() => _MapScreenState();
}

class _MapScreenState extends State<MapScreen> {
  // ISO code → CountryData (populated as user taps countries)
  final Map<String, CountryData> _analysedCountries = {};
  List<dynamic> _geoFeatures = [];
  bool _mapLoaded = false;

  @override
  void initState() {
    super.initState();
    _loadGeoJson();
  }

  Future<void> _loadGeoJson() async {
    final raw  = await rootBundle.loadString('assets/world_countries.geojson');
    final data = jsonDecode(raw);
    setState(() {
      _geoFeatures = data['features'];
      _mapLoaded   = true;
    });
  }

  // Convert GeoJSON polygon coordinates to flutter_map LatLng lists
  List<LatLng> _coordsToLatLng(List coords) {
    return coords.map((c) => LatLng(c[1].toDouble(), c[0].toDouble())).toList();
  }

  // Determine fill colour for a country polygon
  Color _colorForIso(String isoCode) {
    final entry = _analysedCountries[isoCode];
    return entry?.mapColor ?? Colors.grey.withOpacity(0.25);
  }

  // Called when user taps a polygon
  void _onCountryTap(String countryName, String isoCode) async {
    try {
      final snapshot = await ApiService.getSnapshot(countryName);
      if (!mounted) return;
      // Open bottom sheet
      showModalBottomSheet(
        context: context,
        isScrollControlled: true,
        backgroundColor: const Color(0xFF1A1E14),
        shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        ),
        builder: (_) => CountryBottomSheet(
          countryData: snapshot,
          onResult: (result) {
            setState(() {
              snapshot.result = result;
              _analysedCountries[isoCode] = snapshot;
            });
          },
        ),
      );
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not load data for $countryName')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('ACERC — Global Risk Map'),
        backgroundColor: const Color(0xFF2F3615),
        actions: [
          // Legend pill
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: Row(children: [
              _legendDot(const Color(0xFF2E7D32), 'LOW'),
              _legendDot(const Color(0xFFF9A825), 'MED'),
              _legendDot(const Color(0xFFC62828), 'HIGH'),
              _legendDot(const Color(0xFF1A1A1A), 'CRIT'),
            ]),
          ),
        ],
      ),
      body: !_mapLoaded
          ? const Center(child: CircularProgressIndicator())
          : FlutterMap(
              options: const MapOptions(
                initialCenter: LatLng(20, 0),
                initialZoom: 2.0,
                minZoom: 1.5,
                maxZoom: 8.0,
              ),
              children: [
                // Dark tile layer
                TileLayer(
                  urlTemplate:
                    'https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}.png',
                  subdomains: const ['a','b','c','d'],
                ),
                // Country polygons
                PolygonLayer(
                  polygons: _buildPolygons(),
                ),
              ],
            ),
    );
  }

  List<Polygon> _buildPolygons() {
    final polygons = <Polygon>[];
    for (final feature in _geoFeatures) {
      final props   = feature['properties'];
      final name    = props['NAME']   ?? '';
      final isoCode = props['ISO_A3'] ?? '';
      final geom    = feature['geometry'];
      final color   = _colorForIso(isoCode);

      if (geom['type'] == 'Polygon') {
        polygons.add(Polygon(
          points     : _coordsToLatLng(geom['coordinates'][0]),
          color      : color,
          borderColor: Colors.white24,
          borderStrokeWidth: 0.5,
          isFilled   : true,
          // Tap detection via GestureDetector wrapping — see note below
        ));
      } else if (geom['type'] == 'MultiPolygon') {
        for (final ring in geom['coordinates']) {
          polygons.add(Polygon(
            points     : _coordsToLatLng(ring[0]),
            color      : color,
            borderColor: Colors.white24,
            borderStrokeWidth: 0.5,
            isFilled   : true,
          ));
        }
      }
    }
    return polygons;
  }

  Widget _legendDot(Color color, String label) => Padding(
    padding: const EdgeInsets.symmetric(horizontal: 4),
    child: Row(children: [
      Container(width: 10, height: 10, decoration: BoxDecoration(
        color: color, shape: BoxShape.circle)),
      const SizedBox(width: 3),
      Text(label, style: const TextStyle(fontSize: 10, color: Colors.white70)),
    ]),
  );
}
```

> **Tap detection note:** `flutter_map` v6 polygon tap is handled via the `onTap` callback on `PolygonLayer` or by wrapping with a `MapEventTap` listener and doing point-in-polygon detection. Use `flutter_map`'s `onTap` in `MapOptions` and match the tapped `LatLng` against polygon bounds, or use the `polygon_hit_test` package. The outline above shows the structure — the tap handler calls `_onCountryTap(name, isoCode)`.

**Acceptance criteria:**
- World map renders with all country polygons
- Grey countries turn coloured after being analysed
- Tapping a country opens the bottom sheet without errors
- Legend shows all 4 tier colours

---

### WP-10 — Country Bottom Sheet

**Goal:** Slide-up panel that shows pre-filled sliders for the tapped country, an Analyse button, and the risk result after prediction.

**`widgets/country_bottom_sheet.dart` — outline:**
```dart
class CountryBottomSheet extends StatefulWidget {
  final CountryData countryData;
  final void Function(PredictResponse) onResult;
  const CountryBottomSheet({required this.countryData, required this.onResult, super.key});
  @override State<CountryBottomSheet> createState() => _CountryBottomSheetState();
}

class _CountryBottomSheetState extends State<CountryBottomSheet> {
  late double _rollEvents;
  late double _rollDeaths;
  late double _momDelta;
  late double _civilianRatio;
  late double _stateRatio;
  late double _actorDiversity;
  late double _rollConflicts;
  late double _eventVolatility;
  PredictResponse? _result;
  bool _loading = false;

  @override
  void initState() {
    super.initState();
    // Pre-fill from snapshot
    final d = widget.countryData;
    _rollEvents      = d.rollEvents;
    _rollDeaths      = d.rollDeaths;
    _momDelta        = d.momDelta;
    _civilianRatio   = d.civilianRatio;
    _stateRatio      = d.stateRatio;
    _actorDiversity  = d.actorDiversity;
    _rollConflicts   = d.rollConflicts;
    _eventVolatility = d.eventVolatility;
  }

  void _analyse() async {
    setState(() => _loading = true);
    try {
      final req = PredictRequest(
        rollEvents      : _rollEvents,
        rollDeaths      : _rollDeaths,
        momDelta        : _momDelta,
        civilianRatio   : _civilianRatio,
        stateRatio      : _stateRatio,
        actorDiversity  : _actorDiversity,
        rollConflicts   : _rollConflicts,
        eventVolatility : _eventVolatility,
        monthNum        : widget.countryData.monthNum,
        year            : widget.countryData.year,
        conflictText    : widget.countryData.conflictText,
      );
      final result = await ApiService.predict(req);
      setState(() => _result = result);
      widget.onResult(result);   // update map colour
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(e.toString())),
      );
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      initialChildSize : _result == null ? 0.65 : 0.55,
      maxChildSize     : 0.95,
      minChildSize     : 0.3,
      expand           : false,
      builder: (_, controller) => SingleChildScrollView(
        controller: controller,
        padding: const EdgeInsets.all(20),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          // Drag handle
          Center(child: Container(
            width: 40, height: 4,
            margin: const EdgeInsets.only(bottom: 16),
            decoration: BoxDecoration(
              color: Colors.white24,
              borderRadius: BorderRadius.circular(2),
            ),
          )),
          Text(widget.countryData.name,
               style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
          if (!widget.countryData.hasSnapshot)
            const Padding(
              padding: EdgeInsets.only(top: 4),
              child: Text('No snapshot data — using defaults',
                          style: TextStyle(color: Colors.orange, fontSize: 12)),
            ),
          const SizedBox(height: 16),

          // Show result if available
          if (_result != null) ...[
            RiskBadge(
              tierName  : _result!.riskTier,
              tierColor : _result!.tierColor,
              confidence: _result!.confidence,
            ),
            const SizedBox(height: 12),
            ConfidenceChart(probabilities: _result!.probabilities),
            const SizedBox(height: 12),
            TextButton(
              onPressed: () => Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => DetailScreen(
                    countryName: widget.countryData.name,
                    response   : _result!,
                  ),
                ),
              ),
              child: const Text('View Full Report →'),
            ),
            const Divider(height: 32),
          ],

          // Sliders — always visible for adjustment
          _buildSlider('Events / month',    _rollEvents,      0, 150,
                        (v) => setState(() => _rollEvents = v)),
          _buildSlider('Deaths / month',    _rollDeaths,      0, 2000,
                        (v) => setState(() => _rollDeaths = v)),
          _buildSlider('MoM delta',         _momDelta,       -1, 5,
                        (v) => setState(() => _momDelta = v)),
          _buildSlider('Civilian ratio',    _civilianRatio,   0, 1,
                        (v) => setState(() => _civilianRatio = v)),
          _buildSlider('State ratio',       _stateRatio,      0, 1,
                        (v) => setState(() => _stateRatio = v)),
          _buildSlider('Actor diversity',   _actorDiversity,  0, 30,
                        (v) => setState(() => _actorDiversity = v)),
          _buildSlider('Conflict fronts',   _rollConflicts,   0, 10,
                        (v) => setState(() => _rollConflicts = v)),
          _buildSlider('Event volatility',  _eventVolatility, 0, 50,
                        (v) => setState(() => _eventVolatility = v)),
          const SizedBox(height: 20),

          // Analyse button
          SizedBox(
            width: double.infinity,
            child: ElevatedButton(
              style: ElevatedButton.styleFrom(
                backgroundColor: const Color(0xFF4B5320),
                padding: const EdgeInsets.symmetric(vertical: 14),
              ),
              onPressed: _loading ? null : _analyse,
              child: _loading
                  ? const SizedBox(
                      width: 20, height: 20,
                      child: CircularProgressIndicator(strokeWidth: 2))
                  : Text(_result == null ? 'Analyse Risk' : 'Re-Analyse'),
            ),
          ),
        ]),
      ),
    );
  }

  Widget _buildSlider(String label, double value, double min, double max,
                      ValueChanged<double> onChanged) {
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
        Text(label, style: const TextStyle(fontSize: 13, color: Colors.white70)),
        Text(value.toStringAsFixed(1),
             style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold)),
      ]),
      Slider(
        value    : value.clamp(min, max),
        min      : min, max: max,
        onChanged: onChanged,
        activeColor: const Color(0xFF4B5320),
      ),
      const SizedBox(height: 4),
    ]);
  }
}
```

**Acceptance criteria:**
- Bottom sheet slides up on country tap
- Sliders pre-populated from snapshot values
- After Analyse, risk badge and confidence chart appear above sliders
- "View Full Report" navigates to DetailScreen
- Country colour updates on map immediately after result

---

### WP-11 — Detail Screen

**Goal:** Full-screen report with complete SHAP chart, threat summary, and all model outputs.

**`screens/detail_screen.dart` — layout:**
```
AppBar: "[Country Name] — Full Risk Report"
│
├── Panel A: Risk Tier Badge (large)
│   ├── Tier name + colour
│   ├── Confidence %
│   └── Threat summary text
│
├── Panel B: Confidence Chart
│   └── 4-bar horizontal chart (fl_chart)
│
└── Panel C: SHAP Explanation
    ├── Section header: "What drove this prediction"
    └── Diverging bar chart — all 15 features
        positive = pushed toward tier (green)
        negative = pushed away from tier (red)
        sorted by absolute SHAP value descending
```

**Threat summary logic:**
```dart
String buildThreatSummary(PredictResponse r) {
  final topFeature = (r.shapValues.entries.toList()
    ..sort((a, b) => b.value.abs().compareTo(a.value.abs())))
    .first.key
    .replaceAll('_', ' ')
    .replaceAll('tfidf ', '');

  return switch (r.riskTier) {
    'LOW'      => 'Situation is stable. Primary signal: $topFeature.',
    'MEDIUM'   => 'Elevated tension detected. Key driver: $topFeature.',
    'HIGH'     => 'Active conflict present. Critical factor: $topFeature.',
    'CRITICAL' => 'Crisis-level activity. Dominant signal: $topFeature.',
    _          => 'Assessment complete.',
  };
}
```

**Acceptance criteria:**
- All 15 SHAP bars render with correct positive/negative colouring
- Threat summary string correctly names top SHAP feature
- Back button returns to MapScreen with map colours preserved

---

### WP-12 — Reusable Widgets

**Goal:** Three standalone widgets shared across bottom sheet and detail screen.

**`widgets/risk_badge.dart`:**
```dart
// Large coloured rounded container
// Params: tierName, tierColor (hex), confidence
// Shows: tier name in bold white text + confidence percentage below
```

**`widgets/confidence_chart.dart`:**
```dart
// Horizontal bar chart — 4 bars using fl_chart
// Params: probabilities Map<String, double>
// Each bar coloured by tier colour
// Percentage labels at end of each bar
// X-axis 0.0 → 1.0
```

**`widgets/shap_chart.dart`:**
```dart
// Diverging horizontal bar chart — 15 bars
// Params: shapValues Map<String, double>
// Positive SHAP → bar extends right, green (#2E7D32)
// Negative SHAP → bar extends left,  red  (#C62828)
// Centre vertical line at 0
// Feature labels on Y-axis (underscores → spaces, tfidf_ stripped)
// Sorted by absolute value descending (most important at top)
```

**Acceptance criteria:**
- `RiskBadge` renders for all 4 tiers with correct colour
- `ConfidenceChart` 4 bars sum to ~100%
- `ShapChart` diverges correctly, positive right, negative left

---

### WP-13 — Error Handling

**Goal:** Graceful handling of all failure modes.

| Case | Handling |
|---|---|
| FastAPI unreachable | `SnackBar`: "Cannot connect to server." |
| Country has no snapshot | Show "No data — using defaults" badge in bottom sheet |
| HTTP 422 | `SnackBar` with FastAPI `detail` field |
| HTTP 500 | `SnackBar`: "Server error. Try again." |
| Timeout > 15s | `SnackBar`: "Request timed out." |
| GeoJSON fails to load | Show spinner with retry button |
| SHAP values all zero | Hide SHAP panel, show "Explanation unavailable" |

**Acceptance criteria:**
- App never shows unhandled exception screen
- All error states show readable SnackBar messages
- Loading indicators dismissed in all code paths

---

## 6. Development Order

```
WP-01  FastAPI setup + artefact loading
WP-02  Request / response + snapshot schemas
WP-03  Predictor inference engine
WP-04  /predict, /countries, /country-snapshot endpoints
       + generate country_snapshots.csv from Kaggle notebook
WP-05  Dockerfile + local run verification
       ── Backend complete. Verify all 4 endpoints in Swagger UI ──
WP-06  Flutter scaffold + navigation + theme + GeoJSON asset
WP-07  Dart data models (request, response, country_data)
WP-08  API service (getSnapshot + predict + isAlive)
WP-09  Map screen (GeoJSON polygons + tap handler)
WP-10  Country bottom sheet (sliders + analyse + result)
WP-12  Reusable widgets (badge, confidence chart, SHAP chart)
WP-11  Detail screen (full report)
WP-13  Error handling across all screens
       ── Frontend complete. Full E2E test ──
```

---

## 7. Integration Test Checklist

```
Backend
[ ] GET  /health              → 200, correct model_f1
[ ] GET  /countries           → 200, non-empty sorted list
[ ] GET  /country-snapshot/Syria    → 200, all 13 fields, has_data: true
[ ] GET  /country-snapshot/Iceland  → 200, has_data: false, defaults returned
[ ] POST /predict             → 200, all 6 response fields present
[ ] POST /predict month_num=13 → 422 validation error

Flutter
[ ] World map renders all country polygons in grey
[ ] Tapping Syria → bottom sheet slides up with pre-filled sliders
[ ] Snapshot values populate sliders correctly
[ ] Tapping "Analyse Risk" calls API, button shows spinner
[ ] After result, Syria polygon turns risk tier colour on map
[ ] Confidence chart renders 4 bars summing to ~100%
[ ] "View Full Report" navigates to DetailScreen
[ ] SHAP chart shows 15 bars, positive green, negative red
[ ] Back from DetailScreen → MapScreen with Syria still coloured
[ ] Tapping a second country → new bottom sheet, map gains second colour
[ ] Killing FastAPI mid-request → SnackBar error, no crash
[ ] App runs on physical Android device
```

---

## 8. Key Constants Reference

```python
# FastAPI
TIER_NAMES   = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
TIER_COLORS  = {"LOW":"#2E7D32","MEDIUM":"#F9A825","HIGH":"#C62828","CRITICAL":"#1A1A1A"}
N_FEATURES   = 15
YEAR_SPLIT   = 2020
YEAR_START   = 2000
```

```dart
// Flutter
const String BASE_URL = 'http://10.0.2.2:8000';

const tierColors = {
  'LOW'     : Color(0xFF2E7D32),
  'MEDIUM'  : Color(0xFFF9A825),
  'HIGH'    : Color(0xFFC62828),
  'CRITICAL': Color(0xFF1A1A1A),
};

// Slider ranges
const sliderRanges = {
  'roll_events'      : (0.0,  150.0),
  'roll_deaths'      : (0.0, 2000.0),
  'mom_delta'        : (-1.0,    5.0),
  'civilian_ratio'   : (0.0,    1.0),
  'state_ratio'      : (0.0,    1.0),
  'actor_diversity'  : (0.0,   30.0),
  'roll_conflicts'   : (0.0,   10.0),
  'event_volatility' : (0.0,   50.0),
};
```

---

*ACERC v2.0 Development Pipeline | CSC487 Introduction to Data Science | Bahria University Islamabad | Spring 2026*
