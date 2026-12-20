"""Bring raw data onto the machine: PhreshPhish from HuggingFace, PhishTank
from a file the user downloads by hand.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import DatasetConfig, ProjectConfig


class IngestionError(RuntimeError):
    """Raw data could not be retrieved."""


# --------------------------------------------------------------------------
# HuggingFace (PhreshPhish)
# --------------------------------------------------------------------------
def resolve_revision(spec: DatasetConfig) -> str:
    """Turn a branch name such as 'main' into the commit hash it points to."""
    from huggingface_hub import HfApi

    return HfApi().dataset_info(spec.repo_id, revision=spec.revision).sha


def fetch_from_huggingface(spec: DatasetConfig, destination: Path) -> str:
    """Download only `spec.columns` of every shard and write one parquet file.

    Parquet is columnar, so pyarrow fetches only the requested column chunks.
    Never use datasets.load_dataset() here: it would pull the html column too.
    A `split` column (train / test) is added from the shard file name.
    Returns the commit hash that was read.
    """
    import pyarrow.dataset as pa_ds
    from huggingface_hub import HfFileSystem

    commit = resolve_revision(spec)
    fs = HfFileSystem()
    frames = []
    started = time.time()

    for split in ("train", "test"):
        pattern = f"datasets/{spec.repo_id}@{commit}/data/{split}-*.parquet"
        shards = sorted(fs.glob(pattern))
        if not shards:
            raise IngestionError(f"No shard matches {pattern}")
        print(f"[{split}] {len(shards)} shards, columns {list(spec.columns)}")

        for index, shard in enumerate(shards, 1):
            table = pa_ds.dataset(shard, filesystem=fs, format="parquet").to_table(
                columns=list(spec.columns)
            )
            part = table.to_pandas()
            part["split"] = split
            frames.append(part)
            print(f"  [{index:>3}/{len(shards)}] {Path(shard).name:28} "
                  f"{table.num_rows:>8,} rows  ({time.time() - started:.0f}s)", flush=True)

    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(destination, index=False)
    return commit


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def ensure_raw_file(config: ProjectConfig, name: str, refresh: bool = False) -> dict:
    """Make sure the raw file of one dataset is in data/raw. Returns a manifest entry."""
    spec = config.datasets[name]
    path = config.raw_path(name)
    commit = None

    if spec.source == "huggingface":
        if path.exists() and not refresh:
            print(f"[{name}] using existing {path.name} (pass refresh=True to download again)")
            commit = "unknown - existing local file reused"
        else:
            print(f"[{name}] downloading from HuggingFace: {spec.repo_id}@{spec.revision}")
            commit = fetch_from_huggingface(spec, path)

    elif spec.source == "local":
        if not path.exists():
            raise IngestionError(
                f"[{name}] {path} not found.\n"
                f"Download it from {spec.download_url} and save it as data/raw/{spec.raw_file}."
            )
        print(f"[{name}] found {path.name}")

    return {
        "dataset": name,
        "source": spec.source,
        "origin": spec.repo_id or spec.download_url,
        "revision": commit,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        "file_modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    }


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(config: ProjectConfig, entries: list[dict]) -> Path:
    manifest_path = config.path("manifests") / "ingestion_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "project": config.name,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "files": entries,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path
