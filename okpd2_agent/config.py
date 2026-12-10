"""Чтение настроек из settings.toml."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_FILE = PROJECT_ROOT / "settings.toml"

ALLOWED_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
DEFAULT_MODEL = "claude-sonnet-5-5"

# Ключ API: стандартная переменная или отдельная для проекта
# (отдельное имя не мешает собственной авторизации Claude Code).
API_KEY_VARS = ("ANTHROPIC_API_KEY", "OKPD2_ANTHROPIC_KEY")
NO_KEY_MESSAGE = ("Не задан ключ API: установите переменную окружения ANTHROPIC_API_KEY "
                  "или OKPD2_ANTHROPIC_KEY и перезапустите приложение.")


def api_key() -> str | None:
    for var in API_KEY_VARS:
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return None


@dataclass
class Settings:
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    fallbacks: bool = True
    query_expansion: bool = True
    data_dir: Path = PROJECT_ROOT / "data"
    max_candidates: int = 30
    log_path: Path = PROJECT_ROOT / "logs" / "requests.jsonl"
    cache_dir: Path = PROJECT_ROOT / ".cache"
    state_dir: Path | None = None

    @property
    def synonyms_path(self) -> Path:
        return (self.state_dir or self.data_dir) / "synonyms.csv"


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings(path: Path | None = None) -> Settings:
    path = path or Path(os.environ.get("OKPD2_SETTINGS", SETTINGS_FILE))
    s = Settings()
    if path.exists():
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        model = raw.get("model", DEFAULT_MODEL)
        if model not in ALLOWED_MODELS:
            raise ValueError(f"Модель {model!r} не поддерживается. Допустимо: {', '.join(ALLOWED_MODELS)}")
        s.model = model
        s.effort = raw.get("effort", s.effort)
        s.fallbacks = bool(raw.get("fallbacks", s.fallbacks))
        s.query_expansion = bool(raw.get("query_expansion", s.query_expansion))
        if s.effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError(f"Недопустимое значение effort: {s.effort!r}")
        if "data_dir" in raw:
            s.data_dir = _resolve(raw["data_dir"])
        s.max_candidates = int(raw.get("max_candidates", s.max_candidates))
        if "log_path" in raw:
            s.log_path = _resolve(raw["log_path"])
        if "cache_dir" in raw:
            s.cache_dir = _resolve(raw["cache_dir"])
    volume_path = os.environ.get("RAILWAY_VOLUME_MOUNT_PATH")
    if volume_path:
        s.state_dir = Path(volume_path)
        s.log_path = s.state_dir / "logs" / "requests.jsonl"
        s.cache_dir = s.state_dir / "cache"
    return s
