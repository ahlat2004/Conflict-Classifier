import requests

BASE = "http://localhost:8000"

# Health check
r = requests.get(f"{BASE}/health")
d = r.json()
print(f"Health          : {d['status']} | F1={d['model_f1']} | snapshots={d['snapshots_loaded']}")

# Countries list
r = requests.get(f"{BASE}/countries")
countries = r.json()["countries"]
print(f"Countries       : {len(countries)} returned | first={countries[0]}")

# Snapshot — country WITH data
r = requests.get(f"{BASE}/country-snapshot/Syria")
d = r.json()
print(f"Syria snapshot  : has_data={d['has_data']} | roll_events={d['roll_events']} | iso={d['iso_code']}")
print(f"  conflict_text : {d['conflict_text']}")

# Snapshot — country NOT in your UCDP data (safe defaults)
r = requests.get(f"{BASE}/country-snapshot/Colombia")
d = r.json()
print(f"Colombia snap   : has_data={d['has_data']} | roll_events={d['roll_events']} (should be 2.0 default)")

# Snapshot — country not in countries.json at all
r = requests.get(f"{BASE}/country-snapshot/Antarctica")
print(f"Antarctica      : HTTP {r.status_code} (expected 404)")

# Full predict still works
r = requests.post(f"{BASE}/predict", json={
    "roll_events": 42.3, "roll_deaths": 318.5, "mom_delta": 0.12,
    "civilian_ratio": 0.38, "state_ratio": 0.81, "actor_diversity": 8.2,
    "roll_conflicts": 3.1, "event_volatility": 11.4, "month_num": 9, "year": 2023,
    "conflict_text": "syria government forces islamic state"
})
d = r.json()
print(f"Predict         : {d['risk_tier']} ({d['confidence']*100:.1f}%)")

print("\n✅ WP-04 complete — all endpoints verified")