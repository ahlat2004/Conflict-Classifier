import re
import numpy  as np
import pandas as pd


def clean_text(s: str) -> str:
    """Lowercase, strip non-alpha, collapse whitespace."""
    s = str(s).lower()
    s = re.sub(r'[^a-z\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def predict(req, model, tfidf, explainer, meta: dict) -> dict:
    """
    Build the 15-feature vector, run XGBoost inference,
    compute SHAP values, return structured response dict.
    """
    FEATURES   = meta["features"]
    TFIDF_COLS = meta["tfidf_names"]
    TIER_MAP   = meta["tier_map"]
    TIER_COLORS = {
        "LOW"     : "#2E7D32",
        "MEDIUM"  : "#F9A825",
        "HIGH"    : "#C62828",
        "CRITICAL": "#1A1A1A",
    }

    # ── 1. Quantitative features ──────────────────────────────────────────────
    quant = {
        k: float(getattr(req, k))
        for k in FEATURES
        if not k.startswith("tfidf_")
    }

    # ── 2. TF-IDF features — server-side transform ────────────────────────────
    cleaned      = clean_text(req.conflict_text)
    tfidf_vector = tfidf.transform([cleaned]).toarray()[0]
    tfidf_part   = {
        col: float(val)
        for col, val in zip(TFIDF_COLS, tfidf_vector)
    }

    # ── 3. Assemble 15-feature row in exact training order ────────────────────
    row = pd.DataFrame([{**quant, **tfidf_part}])[FEATURES]

    # ── 4. Predict ────────────────────────────────────────────────────────────
    tier_idx = int(model.predict(row)[0])
    proba    = model.predict_proba(row)[0].tolist()
    tier_name = TIER_MAP[str(tier_idx)]

    # ── 5. SHAP values for predicted class ────────────────────────────────────
    shap_vals = explainer.shap_values(row)
    shap_dict = {
        FEATURES[i]: round(float(shap_vals[0, i, tier_idx]), 4)
        for i in range(len(FEATURES))
    }

    return {
        "risk_tier"    : tier_name,
        "tier_index"   : tier_idx,
        "probabilities": {
            TIER_MAP[str(i)]: round(p, 4)
            for i, p in enumerate(proba)
        },
        "shap_values"  : shap_dict,
        "tier_color"   : TIER_COLORS[tier_name],
        "confidence"   : round(proba[tier_idx], 4),
    }