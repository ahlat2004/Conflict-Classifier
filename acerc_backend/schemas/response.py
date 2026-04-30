from pydantic import BaseModel
from typing  import Dict


TIER_COLORS: Dict[str, str] = {
    "LOW"     : "#2E7D32",
    "MEDIUM"  : "#F9A825",
    "HIGH"    : "#C62828",
    "CRITICAL": "#1A1A1A",
}


class PredictResponse(BaseModel):
    risk_tier     : str
    tier_index    : int
    probabilities : Dict[str, float]
    shap_values   : Dict[str, float]
    tier_color    : str
    confidence    : float

    model_config = {
        "json_schema_extra": {
            "example": {
                "risk_tier"    : "HIGH",
                "tier_index"   : 2,
                "probabilities": {
                    "LOW": 0.03, "MEDIUM": 0.10,
                    "HIGH": 0.69, "CRITICAL": 0.18
                },
                "shap_values"  : {"roll_events": 0.41, "roll_deaths": 0.29},
                "tier_color"   : "#C62828",
                "confidence"   : 0.6891
            }
        }
    }


class SnapshotResponse(BaseModel):
    country          : str
    iso_code         : str
    conflict_text    : str
    roll_events      : float
    roll_deaths      : float
    mom_delta        : float
    civilian_ratio   : float
    state_ratio      : float
    actor_diversity  : float
    roll_conflicts   : float
    event_volatility : float
    month_num        : int
    year             : int
    has_data         : bool   # False = country not in snapshots, defaults used

    model_config = {
        "json_schema_extra": {
            "example": {
                "country"         : "Syria",
                "iso_code"        : "SYR",
                "conflict_text"   : "syria government forces islamic state",
                "roll_events"     : 42.3,
                "roll_deaths"     : 318.5,
                "mom_delta"       : 0.12,
                "civilian_ratio"  : 0.38,
                "state_ratio"     : 0.81,
                "actor_diversity" : 8.2,
                "roll_conflicts"  : 3.1,
                "event_volatility": 11.4,
                "month_num"       : 9,
                "year"            : 2023,
                "has_data"        : True
            }
        }
    }