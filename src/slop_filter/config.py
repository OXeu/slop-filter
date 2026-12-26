"""Environment-based configuration for the user's OpenAI-compatible LLM annotator.

Reads `.env` and `.env.local` (precedence: `os.environ` > `.env.local` > `.env`).
Accepts both the short names (`BASE_URL`, `MODEL_API_KEY`, `MODELS`) and `SLOP_LLM_*` aliases.
NEVER reads `DEEPSEEK_API_KEY`, and NEVER prints raw API keys or base URLs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILES: Tuple[Path, ...] = (ROOT / ".env", ROOT / ".env.local")


def parse_dotenv(path: Path) -> Dict[str, str]:
    """Minimal stdlib .env parser supporting comments, optional `export`, and quotes."""
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        if key:
            values[key] = val
    return values


def _is_placeholder(value: str) -> bool:
    low = value.strip().lower()
    return (
        not low
        or "replace-with-" in low
        or "your-api-key" in low
        or "your-model-id" in low
        or "api.example.com" in low
    )


def _normalize_base_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if not clean.startswith(("http://", "https://")):
        raise ConfigError("BASE_URL / SLOP_LLM_BASE_URL must start with http:// or https://.")
    if clean.endswith("/chat/completions"):
        clean = clean[: -len("/chat/completions")].rstrip("/")
    return clean


def _parse_models(raw: str) -> Tuple[str, ...]:
    items: list[str] = []
    seen: set[str] = set()
    for part in raw.replace("\n", ",").split(","):
        m = part.strip().strip("'\"")
        if m and not _is_placeholder(m) and m not in seen:
            seen.add(m)
            items.append(m)
    return tuple(items)


class ConfigError(RuntimeError):
    """Raised when required LLM configuration is missing or invalid."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    models: Tuple[str, ...]
    concurrency: int = 16
    batch_size: int = 8
    timeout: float = 90.0
    temperature: float = 0.0
    max_tokens: int = 2048

    @property
    def model(self) -> str:
        return self.models[0]

    @property
    def chat_completions_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def resolve_model(self, selector: str) -> str:
        """Resolve a model either by 0-based index string or exact model ID."""
        sel = selector.strip()
        if sel.isdigit():
            idx = int(sel)
            if 0 <= idx < len(self.models):
                return self.models[idx]
            raise ConfigError(f"Model index {idx} out of range (0..{len(self.models) - 1}).")
        if sel in self.models:
            return sel
        raise ConfigError(f"Requested model not found in configured MODELS list (count={len(self.models)}).")

    def safe_summary(self) -> Dict[str, object]:
        """Return a strictly redacted summary with NO api_key or base_url leaked."""
        return {
            "base_url": "<CONFIGURED>" if self.base_url else "<MISSING>",
            "api_key": "<SET>" if self.api_key else "<MISSING>",
            "model_count": len(self.models),
            "concurrency": self.concurrency,
            "batch_size": self.batch_size,
            "timeout": self.timeout,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


def load_llm_config(
    env_file: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> LLMConfig:
    """Load OpenAI-compatible LLM config.

    Precedence: `environ` (`os.environ`) > `.env.local` > `.env`.
    If `env_file` is explicitly provided, only that file is read (plus `environ`).
    Explicitly ignores `DEEPSEEK_API_KEY`.
    """
    file_vals: Dict[str, str] = {}
    if env_file is not None:
        file_vals.update(parse_dotenv(env_file))
    else:
        for p in DEFAULT_ENV_FILES:
            file_vals.update(parse_dotenv(p))

    env_map = os.environ if environ is None else environ

    def get_any(names: Tuple[str, ...], default: str = "") -> str:
        for name in names:
            if name in env_map and env_map[name] != "":
                return env_map[name]
        for name in names:
            if name in file_vals and file_vals[name] != "":
                return file_vals[name]
        return default

    base_url = get_any(("SLOP_LLM_BASE_URL", "BASE_URL"))
    api_key = get_any(("SLOP_LLM_API_KEY", "MODEL_API_KEY"))
    models_raw = get_any(("SLOP_LLM_MODELS", "SLOP_LLM_MODEL", "MODELS"))
    models = _parse_models(models_raw)

    missing = []
    if _is_placeholder(base_url):
        missing.append("BASE_URL (or SLOP_LLM_BASE_URL)")
    if _is_placeholder(api_key):
        missing.append("MODEL_API_KEY (or SLOP_LLM_API_KEY)")
    if not models:
        missing.append("MODELS (or SLOP_LLM_MODEL / SLOP_LLM_MODELS)")
    if missing:
        raise ConfigError(
            f"Missing or placeholder LLM config: {', '.join(missing)}.\n"
            "Copy `.env.example` to `.env` or `.env.local` (both gitignored) and configure "
            "your OpenAI-compatible endpoint, or export those environment variables."
        )

    def get_int(name: str, default: int, lo: int, hi: int) -> int:
        raw = get_any((name,), str(default)).strip()
        try:
            val = int(raw)
        except ValueError as exc:
            raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc
        if not (lo <= val <= hi):
            raise ConfigError(f"{name} must be in [{lo}, {hi}], got {val}.")
        return val

    def get_float(name: str, default: float, lo: float, hi: float) -> float:
        raw = get_any((name,), str(default)).strip()
        try:
            val = float(raw)
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc
        if not (lo <= val <= hi):
            raise ConfigError(f"{name} must be in [{lo}, {hi}], got {val}.")
        return val

    return LLMConfig(
        base_url=_normalize_base_url(base_url),
        api_key=api_key.strip(),
        models=models,
        concurrency=get_int("SLOP_LLM_CONCURRENCY", 16, 1, 128),
        batch_size=get_int("SLOP_LLM_BATCH_SIZE", 8, 1, 32),
        timeout=get_float("SLOP_LLM_TIMEOUT", 90.0, 5.0, 600.0),
        temperature=get_float("SLOP_LLM_TEMPERATURE", 0.0, 0.0, 2.0),
        max_tokens=get_int("SLOP_LLM_MAX_TOKENS", 2048, 128, 16384),
    )
