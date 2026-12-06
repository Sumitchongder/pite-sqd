"""YAML experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .benchmark import BenchConfig
from .systems import SystemConfig


@dataclass
class ExperimentConfig:
    name: str
    system: SystemConfig
    bench: BenchConfig
    output_dir: str = "results"
    cache_dir: str = "data"
    notes: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def outdir(self) -> Path:
        return Path(self.output_dir) / self.name


def _build(cls, d: dict):
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**d)


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = raw
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return ExperimentConfig(
        name=raw["name"],
        system=_build(SystemConfig, raw["system"]),
        bench=_build(BenchConfig, raw.get("bench", {})),
        output_dir=raw.get("output_dir", "results"),
        cache_dir=raw.get("cache_dir", "data"),
        notes=raw.get("notes", ""),
        extra=raw.get("extra", {}),
    )
