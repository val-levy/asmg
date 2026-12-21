"""Inference boundary. Everything that calls a model goes through Backend, so the Rust port
(or a local student) only has to implement `complete`."""
import json
import os
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).parent.parent
ENV_ALLOWLIST = {"OPENROUTER_API_KEY"}  # only these are ever pulled from .env files


def load_env(paths=(ROOT / ".env", ROOT / "experiments" / ".env")):
    """Set allowlisted vars from KEY=value files. A variable already in the environment wins."""
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.strip().removeprefix("export ")
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() in ENV_ALLOWLIST:
                    os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def api_key() -> str | None:
    """OPENROUTER_API_KEY env, then ~/.asmg/config.toml (`api_key_env` names a var, or `api_key`), then in-repo .env."""
    if key := os.environ.get("OPENROUTER_API_KEY"):
        return key
    from asmg.home import config_path
    try:
        cfg = tomllib.loads(config_path().read_text())
    except (OSError, tomllib.TOMLDecodeError):
        cfg = {}
    if cfg.get("api_key_env") and os.environ.get(cfg["api_key_env"]):
        return os.environ[cfg["api_key_env"]]
    if cfg.get("api_key"):
        return cfg["api_key"]
    load_env()  # dev fallback inside the repo checkout
    return os.environ.get("OPENROUTER_API_KEY")


@dataclass
class Reply:
    text: str
    cost: float = 0.0
    seconds: float = 0.0


class Backend(Protocol):
    def complete(self, model: str, prompt: str, max_tokens: int = 4000, temperature: float = 0.0,
                 reasoning: bool = True) -> Reply: ...


class OpenRouterBackend:
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def complete(self, model: str, prompt: str, max_tokens: int = 4000, temperature: float = 0.0,
                 reasoning: bool = True) -> Reply:
        """reasoning=False turns off the model's thinking step (Haiku 5.5 accepts it, Sonnet 5.5 rejects it)."""
        key = api_key()
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY, or api_key / api_key_env in ~/.asmg/config.toml.")
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                           "temperature": temperature, "max_tokens": max_tokens,
                           "usage": {"include": True},
                           **({} if reasoning else {"reasoning": {"enabled": False}})}).encode()
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        for attempt in range(5):
            start = time.time()
            try:
                with urllib.request.urlopen(urllib.request.Request(self.URL, body, headers), timeout=120) as r:
                    data = json.load(r)
                break
            except OSError as e:
                if isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503):
                    raise
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError("OpenRouter failed after 5 attempts")
        return Reply(data["choices"][0]["message"]["content"] or "",
                     data.get("usage", {}).get("cost", 0.0), time.time() - start)
