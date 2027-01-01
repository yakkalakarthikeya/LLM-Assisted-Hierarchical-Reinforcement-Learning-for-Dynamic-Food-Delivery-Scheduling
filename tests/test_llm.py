import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from food_delivery_rl.config import LLMConfig
from food_delivery_rl.llm.interpreter import ContextInterpreter
from food_delivery_rl.llm.schema import validate

def valid():
    return dict(order_id="O", delay_risk=.4, pickup_disruption=.2,
                exception_flag=1, confidence=.9, summary="Kitchen delay.")

class LLMTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(validate(valid(), "O").source, "api")
        for key, value in (("confidence", float("nan")), ("exception_flag", True), ("delay_risk", 2)):
            data = valid()
            data[key] = value
            self.assertRaises(ValueError, validate, data, "O")
        self.assertRaises(ValueError, validate, valid(), "OTHER")

    def test_fallback_and_neutral(self):
        interp = ContextInterpreter(LLMConfig())
        ctx = interp.interpret("O", ["Restaurant kitchen is overloaded."])
        self.assertEqual(ctx.source, "fallback")
        self.assertGreater(ctx.delay_risk, .5)
        self.assertEqual(interp.interpret("P", ["Customer urgently needs this order."]).delay_risk, .15)
        self.assertEqual(ContextInterpreter(LLMConfig(mode="neutral")).interpret("O", []).confidence, 0)

    def test_api_cache_and_invalid_response(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
            cfg = LLMConfig(mode="api", cache_path=os.path.join(tmp, "cache.json"))
            response = json.dumps({"choices": [{"message": {"content": json.dumps(valid())}}],
                                   "usage": {"prompt_tokens": 20, "completion_tokens": 10}}).encode()
            with patch("urllib.request.urlopen", return_value=io.BytesIO(response)) as request:
                interpreter = ContextInterpreter(cfg)
                self.assertEqual(interpreter.interpret("O", ["message"]).source, "api")
                self.assertEqual(interpreter.stats["input_tokens"], 20)
                self.assertEqual(ContextInterpreter(cfg).interpret("O", ["message"]).source, "cached")
                self.assertEqual(request.call_count, 1)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"choices": []}')):
                interp = ContextInterpreter(cfg)
                self.assertEqual(interp.interpret("X", ["urgent"]).source, "fallback")
                self.assertEqual(interp.stats["failures"], 1)

    def test_timeout(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
            cfg = LLMConfig(mode="api", cache_path=os.path.join(tmp, "cache.json"))
            with patch("urllib.request.urlopen", side_effect=TimeoutError()):
                interp = ContextInterpreter(cfg)
                self.assertEqual(interp.interpret("O", ["urgent"]).source, "fallback")
                self.assertEqual(interp.stats["failures"], 1)
