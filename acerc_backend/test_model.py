import joblib, json, re
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path("artefacts")
model = joblib.load(BASE / "acerc_xgb_model.pkl")
tfidf = joblib.load(BASE / "acerc_tfidf.pkl")
meta  = json.loads((BASE / "acerc_meta.json").read_text())

print(f"✅ Model loaded   — F1: {meta['model_f1']}")
print(f"✅ Features       — {meta['n_features']}")
print(f"✅ TF-IDF terms   — {meta['tfidf_names']}")

FEATURES   = meta["features"]
TFIDF_COLS = meta["tfidf_names"]
TIER_MAP   = meta["tier_map"]

def predict(roll_events, roll_deaths, mom_delta, civilian_ratio,
            state_ratio, actor_diversity, roll_conflicts,
            event_volatility, month_num, year, conflict_text):
    text     = re.sub(r'[^a-z\s]', ' ', conflict_text.lower())
    tfidf_w  = tfidf.transform([text]).toarray()[0]
    quant    = dict(roll_events=roll_events, roll_deaths=roll_deaths,
                    mom_delta=mom_delta, civilian_ratio=civilian_ratio,
                    state_ratio=state_ratio, actor_diversity=actor_diversity,
                    roll_conflicts=roll_conflicts, event_volatility=event_volatility,
                    month_num=month_num, year=year)
    row      = pd.DataFrame([{**quant, **dict(zip(TFIDF_COLS, tfidf_w))}])[FEATURES]
    idx      = int(model.predict(row)[0])
    proba    = model.predict_proba(row)[0]
    print(f"  → {TIER_MAP[str(idx)]:10s}  ({proba[idx]*100:.1f}% confidence)")

print("\nTest 1 — CRITICAL expected:")
predict(55,620,0.8,0.45,0.85,12,4,18,6,2022,"syria government islamic state rebel")

print("Test 2 — LOW expected:")
predict(1,2,0.0,0.05,0.1,1,1,0.3,3,2023,"norway peaceful")

print("Test 3 — HIGH expected:")
predict(28,180,0.4,0.35,0.6,6,3,9,9,2021,"afghanistan taliban armed attack")

print("Test 4 — MEDIUM expected:")
predict(8,35,0.1,0.2,0.4,3,1,2,1,2020,"mali militia tension government")