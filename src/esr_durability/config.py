"""Config loading. A config is a nested dict read from YAML, with env-var overrides for the judge."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """dict with attribute access for nested sections (cfg.model.base)."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    @property
    def run_dir(self) -> Path:  # type: ignore[override]
        return Path(self["run_dir"])

    def hash(self) -> str:
        """Short hash of the scientific config (env-only fields such as keys are never in the dict)."""
        blob = json.dumps(self, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def _deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | os.PathLike, overrides: dict | None = None) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if "extends" in raw:
        parent = load_config(path.parent / raw.pop("extends"))
        raw = _deep_update(copy.deepcopy(dict(parent)), raw)
    if overrides:
        raw = _deep_update(raw, overrides)
    # Judge provider/model are configurable through the environment (key arrives at kickoff).
    judge = raw.setdefault("judge", {})
    if os.environ.get("JUDGE_PROVIDER"):
        judge["provider"] = os.environ["JUDGE_PROVIDER"]
    if os.environ.get("JUDGE_MODEL"):
        judge["model"] = os.environ["JUDGE_MODEL"]
    if os.environ.get("JUDGE_MAX_CONCURRENCY"):
        judge["max_concurrency"] = int(os.environ["JUDGE_MAX_CONCURRENCY"])
    return Config(raw)


def parse_overrides(pairs: list[str]) -> dict:
    """Turn ["loop.rounds=1", "seed=3"] into a nested dict, values parsed as YAML."""
    out: dict = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out
