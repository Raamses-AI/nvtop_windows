"""Settings: built-in defaults < config file < environment < command line."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

DEFAULTS: Dict[str, Any] = {
    "interval": 0.5,          # seconds per frame; -d matches nvtop (tenths of a second)
    "history": 240,           # frames kept per sparkline
    "no_plot": False,
    "no_color": False,
    "no_ansi": False,        # plain newline frames: pipes, log capture, CI
    "fahrenheit": False,
    "process_max": 10,
    "show_engines": True,
    "show_processes": True,
    "min_cols": 30,
    "alert_on_temp": 85.0,    # the headline feature; None disables it
    "alert_off_temp": 80.0,   # hysteresis floor, stops red/green strobing
    "alert_on_util": None,
    "alert_off_util": None,
    "alert_on_power": None,
    "alert_off_power": None,
    "exit_on_alert": False,
    "config_path": "",
    "frames": None,           # int; None = run until Ctrl-C
    "once": False,
    "json_out": False,
}

ENV_MAP = {
    "LLMWATCH_INTERVAL": ("interval", "float"),
    "LLMWATCH_TEMP_ALERT": ("alert_on_temp", "float"),
    "LLMWATCH_TEMP_FLOOR": ("alert_off_temp", "float"),
    "LLMWATCH_UTIL_ALERT": ("alert_on_util", "float"),
    "LLMWATCH_POWER_ALERT": ("alert_on_power", "float"),
    "LLMWATCH_FAHRENHEIT": ("fahrenheit", "bool"),
    "LLMWATCH_NO_COLOR": ("no_color", "bool"),
    "NO_COLOR": ("no_color", "bool"),
    "LLMWATCH_PROCESS_MAX": ("process_max", "int"),
    "LLMWATCH_HISTORY": ("history", "int"),
}

_FALSY = {"0", "false", "no", "off", ""}


def coerce(spec: str, raw: str) -> Any:
    if spec == "bool":
        return raw.strip().lower() not in _FALSY
    if spec == "int":
        return int(float(raw))
    if spec == "float":
        if raw.strip().lower() in ("none", "off", "disable", ""):
            return None
        return float(raw)
    return raw


def from_file(path: str) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in DEFAULTS}


def from_env() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for env_name, (key, spec) in ENV_MAP.items():
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        out[key] = coerce(spec, raw)
    return out


def merge(cli_overrides: Dict[str, Any], path: str = "") -> Dict[str, Any]:
    """Precedence: defaults < file < env < CLI. Returned dict is render-ready."""
    merged: Dict[str, Any] = dict(DEFAULTS)
    merged.update(from_file(path or os.environ.get("LLMWATCH_CONFIG", "")))
    merged.update(from_env())
    merged.update({k: v for k, v in cli_overrides.items() if v is not None})
    if merged.get("alert_off_temp") is not None and merged.get("alert_on_temp") is not None:
        if float(merged["alert_off_temp"]) > float(merged["alert_on_temp"]):
            merged["alert_off_temp"] = float(merged["alert_on_temp"]) - 1.0
    merged["interval"] = max(0.05, float(merged["interval"]))
    merged["history"] = max(4, int(merged["history"]))
    return merged


def write_config(path: str, values: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(values, fh, indent=2, sort_keys=True)


__all__ = ["DEFAULTS", "ENV_MAP", "merge", "from_file", "from_env", "coerce", "write_config"]
