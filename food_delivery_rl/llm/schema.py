"""Validated, bounded operational context. Numeric simulator facts stay separate."""
from dataclasses import dataclass, asdict
import math

SCORES = ("delay_risk", "pickup_disruption", "confidence")


def response_format(order_id, use_schema=False):
    if not use_schema:
        return {"type":"json_object"}
    properties = {field:{"type":"number","minimum":0,"maximum":1} for field in SCORES}
    properties.update(order_id={"type":"string","enum":[order_id]},
                      exception_flag={"type":"integer","enum":[0,1]}, summary={"type":"string"})
    schema = dict(type="object", properties=properties, required=list(properties), additionalProperties=False)
    return dict(type="json_schema", json_schema=dict(name="dispatch_context", strict=True, schema=schema))

@dataclass(frozen=True)
class Context:
    order_id: str
    delay_risk: float
    pickup_disruption: float
    exception_flag: int
    confidence: float
    summary: str
    source: str

    def features(self):
        return [self.delay_risk, self.pickup_disruption,
                float(self.exception_flag), self.confidence]

def validate(data, order_id, source="api"):
    if not isinstance(data, dict) or data.get("order_id") != order_id:
        raise ValueError("Context order_id does not match")
    scores = []
    for key in SCORES:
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
    delay_risk, pickup_disruption, confidence = scores
    return Context(order_id, delay_risk, pickup_disruption, flag, confidence, summary, source)
