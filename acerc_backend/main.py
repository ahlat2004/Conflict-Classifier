import json
import joblib
import shap
import pandas as pd
from pathlib import Path

from fastapi            import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas.request  import PredictRequest
from schemas.response import PredictResponse, SnapshotResponse
from models.predictor import predict as run_predict


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "ACERC API",
    description = "Armed Conflict Escalation Risk Classifier",
    version     = "2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# ── Load artefacts at startup ─────────────────────────────────────────────────
BASE = Path(__file__).parent / "artefacts"

try:
    model     = joblib.load(BASE / "acerc_xgb_model.pkl")
    tfidf     = joblib.load(BASE / "acerc_tfidf.pkl")
    meta      = json.loads((BASE / "acerc_meta.json").read_text())
    explainer = shap.TreeExplainer(model)
    print("✅ acerc_xgb_model.pkl  loaded")
    print("✅ acerc_tfidf.pkl      loaded")
    print("✅ acerc_meta.json      loaded")
    print("✅ SHAP TreeExplainer   ready")
except FileNotFoundError as e:
    raise RuntimeError(f"Artefact missing: {e}")

FEATURES   = meta["features"]
TIER_MAP   = meta["tier_map"]
TFIDF_COLS = meta["tfidf_names"]


# ── Load country lookup ───────────────────────────────────────────────────────
DATA = Path(__file__).parent / "data"

countries_data = json.loads((DATA / "countries.json").read_text())
print(f"✅ countries.json       loaded — {len(countries_data)} countries")


# ── Load country snapshots ────────────────────────────────────────────────────
snapshots_path = DATA / "country_snapshots.csv"

if snapshots_path.exists():
    snapshots_df = pd.read_csv(snapshots_path).set_index("country")
    print(f"✅ country_snapshots.csv loaded — {len(snapshots_df)} rows")
else:
    snapshots_df = pd.DataFrame()
    print("⚠️  country_snapshots.csv not found — all snapshots will use defaults")


# ── Default snapshot values (used when country has no data) ──────────────────
DEFAULTS = {
    "roll_events"      : 2.0,
    "roll_deaths"      : 5.0,
    "mom_delta"        : 0.0,
    "civilian_ratio"   : 0.10,
    "state_ratio"      : 0.30,
    "actor_diversity"  : 2.0,
    "roll_conflicts"   : 1.0,
    "event_volatility" : 1.0,
    "month_num"        : 1,
    "year"             : 2024,
}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """API status and model metadata."""
    return {
        "status"           : "ok",
        "model_f1"         : meta["model_f1"],
        "n_features"       : meta["n_features"],
        "tier_labels"      : meta["tier_labels"],
        "n_countries"      : len(countries_data),
        "snapshots_loaded" : not snapshots_df.empty,
    }


@app.get("/countries", tags=["Countries"])
def get_countries():
    """Alphabetically sorted list of supported countries."""
    return {"countries": sorted(countries_data.keys())}


@app.get(
    "/country-snapshot/{country_name}",
    response_model = SnapshotResponse,
    tags           = ["Countries"],
)
def get_snapshot(country_name: str):
    """
    Return last known monthly feature values for a country.
    Used by Flutter to pre-fill the map bottom sheet sliders.
    If no snapshot exists, returns safe defaults with has_data=False.
    """
    c = countries_data.get(country_name)
    if not c:
        raise HTTPException(
            status_code = 404,
            detail      = f"Country '{country_name}' not in countries.json."
        )

    conflict_text = (
        f"{c.get('conflict_name', '')} "
        f"{c.get('side_a', '')} "
        f"{c.get('side_b', '')}"
    ).strip()

    has_data = (
        not snapshots_df.empty
        and country_name in snapshots_df.index
    )

    if has_data:
        row = snapshots_df.loc[country_name]
        return SnapshotResponse(
            country          = country_name,
            iso_code         = c.get("iso_code", ""),
            conflict_text    = conflict_text,
            roll_events      = float(row.get("roll_events",      DEFAULTS["roll_events"])),
            roll_deaths      = float(row.get("roll_deaths",      DEFAULTS["roll_deaths"])),
            mom_delta        = float(row.get("mom_delta",        DEFAULTS["mom_delta"])),
            civilian_ratio   = float(row.get("civilian_ratio",   DEFAULTS["civilian_ratio"])),
            state_ratio      = float(row.get("state_ratio",      DEFAULTS["state_ratio"])),
            actor_diversity  = float(row.get("actor_diversity",  DEFAULTS["actor_diversity"])),
            roll_conflicts   = float(row.get("roll_conflicts",   DEFAULTS["roll_conflicts"])),
            event_volatility = float(row.get("event_volatility", DEFAULTS["event_volatility"])),
            month_num        = int(row.get("month_num", DEFAULTS["month_num"])),
            year             = int(row.get("year",      DEFAULTS["year"])),
            has_data         = True,
        )
    else:
        return SnapshotResponse(
            country          = country_name,
            iso_code         = c.get("iso_code", ""),
            conflict_text    = conflict_text,
            has_data         = False,
            **DEFAULTS,
        )


@app.post(
    "/predict",
    response_model = PredictResponse,
    tags           = ["Prediction"],
)
def predict_endpoint(req: PredictRequest):
    """
    Classify conflict escalation risk tier.
    Accepts 10 quantitative features + raw conflict_text string.
    TF-IDF transform applied server-side.
    Returns tier, confidence, per-class probabilities, and SHAP values.
    """
    return run_predict(req, model, tfidf, explainer, meta)