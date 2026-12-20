"""Read and write DataFrames, dispatching on file extension."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CSV_SUFFIXES = {".csv", ".txt"}
PARQUET_SUFFIXES = {".parquet", ".pq"}


def read_frame(path: str | Path, **kwargs) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in CSV_SUFFIXES:
        return pd.read_csv(path, **kwargs)
    if suffix in PARQUET_SUFFIXES:
        return pd.read_parquet(path, **kwargs)

    raise ValueError(
        f"Unsupported file extension: {suffix!r} ({path.name}). "
        f"Only {sorted(CSV_SUFFIXES | PARQUET_SUFFIXES)} can be read."
    )


def write_frame(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix in CSV_SUFFIXES:
        frame.to_csv(path, index=False)
    elif suffix in PARQUET_SUFFIXES:
        frame.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported file extension for writing: {suffix!r}")

    return path
