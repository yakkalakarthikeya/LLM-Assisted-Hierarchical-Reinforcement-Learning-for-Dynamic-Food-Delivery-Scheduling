"""Validated, bounded operational context. Numeric simulator facts stay separate."""
from dataclasses import dataclass, asdict
import math

@dataclass(frozen=True)
class Context:
    order_id: str
    contextual_urgency: float
    delay_risk: float
    pickup_disruption: float
    exception_flag: int
    confidence: float
    summary: str
    source: str

    def features(self):
        return [self.contextual_urgency, self.delay_risk, self.pickup_disruption,
                float(self.exception_flag), self.confidence]

def validate(data, order_id, source="api"):
    if not isinstance(data, dict) or data.get("order_id") != order_id:
        raise ValueError("Context order_id does not match")
    scores = []
    for key in ("contextual_urgency", "delay_risk", "pickup_disruption", "confidence"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid normalized field {key}")
        scores.append(float(value))
    flag = data.get("exception_flag")
    if type(flag) is not int or flag not in (0, 1):
        raise ValueError("Invalid exception_flag")
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 500:
        raise ValueError("Invalid summary")
    return Context(order_id, scores[0], scores[1], scores[2], flag, scores[3], summary, source)
