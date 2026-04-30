from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    roll_events      : float = Field(..., ge=0,   description="3-month rolling avg event count")
    roll_deaths      : float = Field(..., ge=0,   description="3-month rolling avg deaths")
    mom_delta        : float = Field(...,          description="Month-over-month % change")
    civilian_ratio   : float = Field(..., ge=0, le=1, description="Civilian death fraction")
    state_ratio      : float = Field(..., ge=0, le=1, description="State-based event fraction")
    actor_diversity  : float = Field(..., ge=0,   description="Rolling avg distinct armed groups")
    roll_conflicts   : float = Field(..., ge=0,   description="Rolling avg distinct conflict names")
    event_volatility : float = Field(..., ge=0,   description="Rolling std of event count")
    month_num        : int   = Field(..., ge=1, le=12, description="Calendar month")
    year             : int   = Field(..., ge=2000, le=2024, description="Calendar year")
    conflict_text    : str   = Field(..., description="conflict_name + side_a + side_b concatenated")

    model_config = {
        "json_schema_extra": {
            "example": {
                "roll_events"    : 22.3,
                "roll_deaths"    : 145.0,
                "mom_delta"      : 0.42,
                "civilian_ratio" : 0.31,
                "state_ratio"    : 0.78,
                "actor_diversity": 4.5,
                "roll_conflicts" : 2.1,
                "event_volatility": 8.7,
                "month_num"      : 6,
                "year"           : 2022,
                "conflict_text"  : "syria government forces islamic state"
            }
        }
    }
