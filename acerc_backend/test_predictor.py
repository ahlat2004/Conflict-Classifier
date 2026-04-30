import requests

BASE = "http://localhost:8000"

# Test 1 — CRITICAL
r = requests.post(f"{BASE}/predict", json={
    "roll_events": 55, "roll_deaths": 620, "mom_delta": 0.8,
    "civilian_ratio": 0.45, "state_ratio": 0.85,
    "actor_diversity": 12, "roll_conflicts": 4,
    "event_volatility": 18, "month_num": 6, "year": 2022,
    "conflict_text": "syria government forces islamic state rebel"
})
print(f"Test 1 — Expected CRITICAL : {r.json()['risk_tier']} ({r.json()['confidence']*100:.1f}%)")

# Test 2 — LOW
r = requests.post(f"{BASE}/predict", json={
    "roll_events": 1, "roll_deaths": 2, "mom_delta": 0.0,
    "civilian_ratio": 0.05, "state_ratio": 0.1,
    "actor_diversity": 1, "roll_conflicts": 1,
    "event_volatility": 0.3, "month_num": 3, "year": 2023,
    "conflict_text": "norway peaceful government"
})
print(f"Test 2 — Expected LOW      : {r.json()['risk_tier']} ({r.json()['confidence']*100:.1f}%)")

# Test 3 — Validation error
r = requests.post(f"{BASE}/predict", json={
    "roll_events": 10, "roll_deaths": 50, "mom_delta": 0.1,
    "civilian_ratio": 0.2, "state_ratio": 0.4,
    "actor_diversity": 3, "roll_conflicts": 1,
    "event_volatility": 2, "month_num": 13,  # INVALID
    "year": 2022, "conflict_text": "test"
})
print(f"Test 3 — Expected 422      : HTTP {r.status_code}")

# Test 4 — SHAP keys check
r = requests.post(f"{BASE}/predict", json={
    "roll_events": 22, "roll_deaths": 120, "mom_delta": 0.3,
    "civilian_ratio": 0.3, "state_ratio": 0.6,
    "actor_diversity": 5, "roll_conflicts": 2,
    "event_volatility": 7, "month_num": 4, "year": 2021,
    "conflict_text": "afghanistan taliban armed attack government"
})
data = r.json()
print(f"Test 4 — SHAP key count    : {len(data['shap_values'])} (expected 15)")
print(f"         Response fields   : {list(data.keys())}")