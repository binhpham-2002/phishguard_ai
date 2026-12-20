"""Write and read the cleaned splits made by Notebook 03.

Every split file has its SHA-256 recorded in data/manifests/splits.json, and
every read checks it, so the ML and the DL notebooks (Mac or Colab) are proven
to use the same rows.

The two test sets (PhreshPhish test and PhishTank test) are locked: they are read
only through load_test(..., final=True), once, at the end of the project.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import ProjectConfig

OPEN_SPLITS = ("train", "val", "phishtank_dev")
TEST_SETS = ("phreshphish_test", "phishtank_test")


def split_path(config: ProjectConfig, name: str) -> Path:
    return config.path("data_processed") / f"{name}.parquet"


def manifest_path(config: ProjectConfig) -> Path:
    return config.path("manifests") / "splits.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_splits(config: ProjectConfig, frames: dict[str, pd.DataFrame], settings: dict) -> Path:
    """Write every split and record its SHA-256, row count and the settings used."""
    for name, frame in frames.items():
        path = split_path(config, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    manifest = {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
        "files": {
            name: {"rows": len(frame), "sha256": _sha256(split_path(config, name))}
            for name, frame in frames.items()
        },
    }
    path = manifest_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path


def _read_checked(config: ProjectConfig, name: str) -> pd.DataFrame:
    path = split_path(config, name)
    expected = json.loads(manifest_path(config).read_text())["files"][name]["sha256"]
    if _sha256(path) != expected:
        raise RuntimeError(f"{path.name} differs from the file Notebook 03 wrote. Re-run Notebook 03.")
    return pd.read_parquet(path)


def load_split(config: ProjectConfig, name: str) -> pd.DataFrame:
    """Read train, val or phishtank_dev. Test sets are refused here."""
    if name not in OPEN_SPLITS:
        raise PermissionError(f"{name!r} is not an open split. Use load_test(..., final=True).")
    return _read_checked(config, name)


def load_test(config: ProjectConfig, name: str, final: bool = False) -> pd.DataFrame:
    """Read a locked test set. Only for the single final evaluation."""
    if name not in TEST_SETS:
        raise KeyError(f"Unknown test set {name!r}. Choose one of {TEST_SETS}.")
    if not final:
        raise PermissionError(f"{name} is locked. Pass final=True only for the final evaluation.")
    return _read_checked(config, name)
