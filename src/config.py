"""Read and parse the project configuration file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

VALID_SOURCES = ("huggingface", "local")


@dataclass(frozen=True)
class DatasetConfig:
    """Reading contract for one URL dataset."""

    name: str
    source: str
    raw_file: str
    role: str
    rename: Mapping[str, str]
    origin_note: str = ""

    # huggingface only
    repo_id: str = ""
    revision: str = "main"
    columns: tuple[str, ...] = ()

    # local only
    download_url: str = ""

    # labels: either mapped from a raw column, or one fixed value for every row
    label_map: Mapping[Any, int] | None = None
    fixed_label: int | None = None

    def __post_init__(self) -> None:
        if self.source not in VALID_SOURCES:
            raise ValueError(f"{self.name}: source must be one of {VALID_SOURCES}, got {self.source!r}")
        if self.source == "huggingface" and not self.repo_id:
            raise ValueError(f"{self.name}: source huggingface needs 'repo_id'")
        if (self.label_map is None) == (self.fixed_label is None):
            raise ValueError(f"{self.name}: set exactly one of 'label_map' or 'fixed_label'")
        if "url" not in self.rename.values():
            raise ValueError(f"{self.name}: 'rename' must map some raw column to 'url'")

    @classmethod
    def from_mapping(cls, name: str, raw: Mapping[str, Any]) -> "DatasetConfig":
        return cls(
            name=name,
            source=str(raw["source"]).lower(),
            raw_file=raw["raw_file"],
            role=raw.get("role", ""),
            rename=dict(raw["rename"]),
            origin_note=raw.get("origin_note", ""),
            repo_id=raw.get("repo_id", ""),
            revision=str(raw.get("revision", "main")),
            columns=tuple(raw.get("columns", ())),
            download_url=raw.get("download_url", ""),
            label_map=dict(raw["label_map"]) if raw.get("label_map") else None,
            fixed_label=raw.get("fixed_label"),
        )


@dataclass(frozen=True)
class ProjectConfig:
    raw: dict[str, Any]
    datasets: Mapping[str, DatasetConfig]
    config_path: Path = field(repr=False)

    @property
    def root(self) -> Path:
        return self.config_path.parent.parent

    @property
    def name(self) -> str:
        return str(self.raw.get("project", {}).get("name", "project"))

    @property
    def random_state(self) -> int:
        return int(self.raw.get("project", {}).get("random_state", 42))

    @property
    def cleaning(self) -> dict[str, Any]:
        return self.raw.get("cleaning", {}) or {}

    def path(self, key: str) -> Path:
        """Resolve a key from `paths` into an absolute path."""
        paths = self.raw["paths"]
        if key not in paths:
            raise KeyError(f"Unknown path key {key!r}. Available keys: {', '.join(sorted(paths))}")
        return self.root / paths[key]

    def raw_path(self, name: str) -> Path:
        return self.path("data_raw") / self.datasets[name].raw_file

    def interim_path(self, name: str) -> Path:
        return self.path("data_interim") / f"{name}.parquet"


def load_config(path: str | Path = "configs/base.yaml") -> ProjectConfig:
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)

    specs = raw.get("data", {}).get("datasets", {})
    if not specs:
        raise ValueError("No datasets configured under 'data.datasets'.")

    return ProjectConfig(
        raw=raw,
        datasets={name: DatasetConfig.from_mapping(name, spec) for name, spec in specs.items()},
        config_path=config_path,
    )
