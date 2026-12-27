"""Optional OpenAI-compatible API with validation, timeout, cache and fallback."""
from dataclasses import asdict
import json
import logging
import os
import time
import urllib.request
from . import fallback
from .cache import ContextCache
from .prompt import SYSTEM_PROMPT
from .schema import validate

log = logging.getLogger(__name__)

class ContextInterpreter:
    def __init__(self, config):
        if config.mode not in ("fallback", "api", "neutral"):
            raise ValueError("LLM mode must be fallback, api or neutral")
        self.config = config
        self.cache = ContextCache(config.cache_path if config.mode == "api" else None)
        self.stats = dict(calls=0, cache_hits=0, failures=0, latency_seconds=0.0,
                          input_tokens=0, output_tokens=0, estimated_cost=0.0)
        self._local = {}
        self.records = {}
        self.last_error = None

    def interpret(self, order_id, messages):
        started = time.perf_counter()
        self.last_error = None
        key = self.cache.key([self.config.endpoint, self.config.model, SYSTEM_PROMPT, order_id, list(messages)])
        if key in self._local:
            return self._local[key]
        if self.config.mode == "neutral":
            from .schema import Context
            result = Context(order_id, 0.0, 0.0, 0.0, 0, 0.0, "Context disabled.", "neutral")
        elif self.config.mode == "fallback":
            result = fallback.interpret(order_id, messages)
        else:
            result = self._api_or_fallback(key, order_id, messages)
        self._local[key] = result
        self.records[order_id] = dict(request=dict(mode=self.config.mode, model=self.config.model
            if self.config.mode == "api" else None, messages=list(messages),
            system_prompt=SYSTEM_PROMPT if self.config.mode == "api" else None),
            parsed=asdict(result), validation="validated" if result.source in ("api", "cached") else
            ("fallback" if result.source == "fallback" else "disabled"),
            error=self.last_error, latency_ms=1000*(time.perf_counter()-started))
        return result

    def _api_or_fallback(self, key, order_id, messages):
        cached = self.cache.get(key)
        if cached:
            try:
                result = validate(cached, order_id, source="cached")
                self.stats["cache_hits"] += 1
                return result
            except ValueError:
                pass
        start = time.perf_counter()
        try:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is missing")
            payload = dict(model=self.config.model, temperature=0,
                           response_format={"type": "json_object"},
                           messages=[{"role": "system", "content": SYSTEM_PROMPT},
                                     {"role": "user", "content": json.dumps({"order_id": order_id, "messages": list(messages)})}])
            req = urllib.request.Request(self.config.endpoint, data=json.dumps(payload).encode(),
                                         headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
            self.stats["calls"] += 1
            with urllib.request.urlopen(req, timeout=self.config.timeout) as response:
                body = json.load(response)
            usage = body.get("usage", {})
            inp, out = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
            self.stats["input_tokens"] += inp
            self.stats["output_tokens"] += out
            self.stats["estimated_cost"] += (inp * self.config.input_cost_per_million +
                                             out * self.config.output_cost_per_million) / 1e6
            data = json.loads(body["choices"][0]["message"]["content"])
            result = validate(data, order_id)
            self.cache.put(key, data)
            return result
        except (OSError, ValueError, KeyError, IndexError, TypeError, TimeoutError) as exc:
            self.stats["failures"] += 1
            self.last_error = type(exc).__name__
            log.warning("Context API failed for %s (%s); using fallback", order_id, type(exc).__name__)
            return fallback.interpret(order_id, messages)
        finally:
            self.stats["latency_seconds"] += time.perf_counter() - start
