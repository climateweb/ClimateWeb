from __future__ import annotations

import os
import re
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _expand_env(text: str) -> str:
    def replace(match: re.Match) -> str:
        key = match.group(1)
        return os.getenv(key, match.group(0))

    return _ENV_PATTERN.sub(replace, text)


def load_settings(path: str = "config/settings.yaml") -> Dict[str, Any]:
    # Load .env file before expanding environment variables
    load_dotenv()
    
    with open(path, "r", encoding="utf-8") as handle:
        raw = handle.read()
    expanded = _expand_env(raw)
    return yaml.safe_load(expanded) or {}
