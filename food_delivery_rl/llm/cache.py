"""Small persistent JSON cache, keyed by model, prompt and message content."""
import hashlib
import json
from pathlib import Path

class ContextCache:
    def __init__(self, path):
        self.path = Path(path) if path else None
        self.data = {}
        if self.path and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(self.data, dict):
                    self.data = {}
            except (ValueError, OSError):
                self.data = {}

    @staticmethod
    def key(payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temp = self.path.with_suffix(self.path.suffix + ".tmp")
                temp.write_text(json.dumps(self.data), encoding="utf-8")
                temp.replace(self.path)
            except OSError:
                pass
