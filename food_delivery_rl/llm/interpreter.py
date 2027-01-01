"""Optional OpenAI-compatible API with validation, timeout, cache and fallback."""
from dataclasses import asdict, replace
import json
import logging
import os
import time
import urllib.request
from . import fallback
from .cache import ContextCache
from .prompt import SYSTEM_PROMPT
from .schema import response_format, validate

log = logging.getLogger(__name__)

class ContextInterpreter:
    def __init__(self, config):
        if config.mode not in ("fallback", "api", "neutral", "cached"):
            raise ValueError("LLM mode must be fallback, api, cached or neutral")
        self.config = config
        self.cache = ContextCache(config.cache_path if config.mode in ("api", "cached") else None)
        self.stats = dict(calls=0, cache_hits=0, failures=0, latency_seconds=0.0,
                          input_tokens=0, output_tokens=0, estimated_cost=0.0)
        self._local = {}
        self.records = {}
        self.last_error = None

    def interpret(self, order_id, messages):
        started = time.perf_counter()
        self.last_error = None
        prompt_id = "context" if self.config.reuse_messages else order_id
        cache_fields = [self.config.endpoint, self.config.model, SYSTEM_PROMPT, prompt_id, list(messages)]
        if self.config.structured_schema:
            cache_fields.append("structured-schema-v1")
        key = self.cache.key(cache_fields)
        local_key = (order_id, key)
        if local_key in self._local:
            return self._local[local_key]
        if self.config.mode == "neutral":
            from .schema import Context
            result = Context(order_id, 0.0, 0.0, 0, 0.0, "Context disabled.", "neutral")
        elif self.config.mode == "fallback":
            result = fallback.interpret(order_id, messages)
        else:
            result = self._api_or_fallback(key, prompt_id, messages)
            result = replace(result, order_id=order_id)
        self._local[local_key] = result
        self.records[order_id] = dict(request=dict(mode=self.config.mode, model=self.config.model
            if self.config.mode in ("api", "cached") else None, messages=list(messages),
            system_prompt=SYSTEM_PROMPT if self.config.mode in ("api", "cached") else None),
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
        if self.config.mode == "cached":
            if self.config.strict_cache:
                raise ValueError("Required LLM context is missing or invalid in the study cache")
            self.last_error = "CacheMiss"
            return fallback.interpret(order_id, messages)
        start = time.perf_counter()
        try:
            api_key = os.environ.get(self.config.api_key_env) if self.config.api_key_env else None
            if not api_key and self.config.api_key_env:
                raise ValueError("LLM API key is missing")
            payload = dict(model=self.config.model, temperature=0,
                           max_tokens=384,
                           response_format=response_format(order_id, self.config.structured_schema),
                           messages=[{"role": "system", "content": SYSTEM_PROMPT},
                                     {"role": "user", "content": json.dumps({"order_id": order_id, "messages": list(messages)})}])
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(self.config.endpoint, data=json.dumps(payload).encode(), headers=headers)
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
