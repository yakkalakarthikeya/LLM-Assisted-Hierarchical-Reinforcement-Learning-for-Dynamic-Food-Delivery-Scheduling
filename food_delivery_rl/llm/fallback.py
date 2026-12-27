"""Deterministic text-only fallback for development and offline experiments."""
from .schema import Context

def interpret(order_id, messages):
    text = " ".join(messages).lower()
    urgent = any(w in text for w in ("urgent", "earlier delays", "soon"))
    prep = any(w in text for w in ("overloaded", "preparation may", "additional time"))
    pickup = any(w in text for w in ("congestion", "pickup area"))
    staffing = "staffing disruption" in text
    return Context(order_id, 0.85 if urgent else 0.15, 0.8 if prep else (0.6 if urgent else 0.15),
                   0.8 if pickup else (0.6 if prep else 0.0), int(prep or pickup or staffing), 0.55,
                   "Deterministic keyword interpretation of operational messages.", "fallback")
