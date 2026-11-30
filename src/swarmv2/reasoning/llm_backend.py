"""LLM planner backend: OpenAI-compatible or Gemini JSON mode over urllib, temperature 0, replayable cache.

Keys come from the process environment or the gitignored .env (GEMINI_API_KEY, OPENAI_API_KEY, or the
variable named by api_key_env, e.g. DEEPSEEK_API_KEY with a DeepSeek base_url). Every request/response pair is
appended to a JSONL cache; replay_only=True serves from it and never touches the network.
"""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

SYSTEM_PROMPT = (
    "You are the mission planner of a drone swarm. You never output thrust, rates or velocities. Reply with one JSON "
    "object with exactly these keys: thought (short string), flight_mode (STEADY|AGILE), agility_alpha (0..1), "
    "formation_preset (DIAMOND|COLUMN|V_SHAPE|LINE), formation_scale_m, cruise_speed_cap_mps, target_agl_m, "
    "waypoint_offset_world ([x, y, z] metres), replan_trigger_sec (0.5..2). Prefer STEADY and COLUMN in narrow "
    "terrain, STEADY in strong wind, AGILE only in open terrain. Input: a JSON world digest with your last decisions.")
_DEFAULTS = {"openai": ("gpt-4o-mini", "https://api.openai.com/v1", "OPENAI_API_KEY"),
             "gemini": ("gemini-2.0-flash", "https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY")}


class ReplayMiss(RuntimeError):
    pass


def load_env(path=None):
    """KEY=VALUE pairs of the nearest .env (cwd upward), without touching os.environ."""
    candidates = [Path(path)] if path else [p / ".env" for p in (Path.cwd(), *Path.cwd().parents)]
    for candidate in candidates:
        if candidate.is_file():
            values = {}
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    values[key.strip()] = value.strip().strip("'\"")
            return values
    return {}


class LLMBackend:
    def __init__(self, provider="openai", model=None, base_url=None, api_key_env=None, cache_path=None,
                 timeout_s=8.0, replay_only=False, transport=None, env_path=None):
        if provider not in _DEFAULTS:
            raise ValueError(f"provider must be one of {tuple(_DEFAULTS)}")
        d_model, d_url, d_key = _DEFAULTS[provider]
        self.provider, self.model = provider, model or d_model
        self.base_url, self.key_name = (base_url or d_url).rstrip("/"), api_key_env or d_key
        self.timeout_s, self.replay_only, self.env_path = timeout_s, replay_only, env_path
        self.transport = transport or self._urlopen
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        if self.cache_path and self.cache_path.is_file():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row["response"]
        self.hits = self.calls = 0

    def _key(self):
        return os.environ.get(self.key_name) or load_env(self.env_path).get(self.key_name)

    def request(self, digest):
        """(url without secrets, body dict, headers builder) for a digest."""
        user = json.dumps(digest, sort_keys=True, separators=(",", ":"))
        if self.provider == "gemini":
            url = f"{self.base_url}/models/{self.model}:generateContent"
            body = {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
        else:
            url = f"{self.base_url}/chat/completions"
            body = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]}
        return url, body

    def _urlopen(self, url, body, key):
        headers = {"Content-Type": "application/json"}
        if self.provider == "gemini":
            headers["x-goog-api-key"] = key
        else:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as response:  # noqa: S310 (fixed https endpoints)
            return json.loads(response.read().decode("utf-8"))

    def _text(self, reply):
        if self.provider == "gemini":
            return reply["candidates"][0]["content"]["parts"][0]["text"]
        return reply["choices"][0]["message"]["content"]

    def __call__(self, digest):
        url, body = self.request(digest)
        key = hashlib.sha256(json.dumps([url, body], sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        if self.replay_only:
            raise ReplayMiss(key[:12])
        secret = self._key()
        if not secret:
            raise RuntimeError(f"{self.key_name} not set in the environment or .env")
        self.calls += 1
        text = self._text(self.transport(url, body, secret))
        self.cache[key] = text
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "request": body, "response": text}) + "\n")
        return text
