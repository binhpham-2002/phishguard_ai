"""Bring every raw dataset to one schema: url, label (0/1), date, plus the
dataset's own extra columns. No row is dropped here: duplicates and odd URLs
are reported, so the EDA can see them.
"""

from __future__ import annotations

import pandas as pd

from src.config import DatasetConfig

STANDARD_FIRST = ["url", "label", "date"]


def missing_raw_columns(raw: pd.DataFrame, spec: DatasetConfig) -> list[str]:
    return [column for column in spec.rename if column not in raw.columns]


def to_interim(raw: pd.DataFrame, spec: DatasetConfig) -> pd.DataFrame:
    missing = missing_raw_columns(raw, spec)
    if missing:
        raise ValueError(f"{spec.name}: raw file has no column(s) {missing}")

    frame = raw[list(spec.rename)].rename(columns=spec.rename).copy()
    frame["url"] = frame["url"].astype("string").str.strip()

    if spec.fixed_label is not None:
        frame["label"] = pd.Series(int(spec.fixed_label), index=frame.index, dtype="int8")
    else:
        mapped = frame["label"].map(spec.label_map)
        unknown = frame.loc[mapped.isna(), "label"].value_counts(dropna=False)
        if not unknown.empty:
            raise ValueError(f"{spec.name}: labels not in label_map: {unknown.to_dict()}")
        frame["label"] = mapped.astype("int8")

    if "date" in frame:
        parsed = pd.to_datetime(frame["date"], utc=True, errors="coerce")
        frame["date"] = parsed.dt.tz_localize(None)

    ordered = [c for c in STANDARD_FIRST if c in frame] + [c for c in frame if c not in STANDARD_FIRST]
    return frame[ordered].reset_index(drop=True)


def check_format(name: str, frame: pd.DataFrame) -> dict:
    """Hard checks (must pass) and soft counts (reported only)."""
    url = frame["url"]
    labels = set(frame["label"].unique())
    return {
        "dataset": name,
        "rows": len(frame),
        # hard checks
        "has url/label/date": {"url", "label", "date"} <= set(frame.columns),
        "labels are 0/1": labels <= {0, 1},
        "no empty urls": int((url.isna() | (url.str.len() == 0)).sum()) == 0,
        "all dates parsed": int(frame["date"].isna().sum()) == 0,
        # soft counts
        "duplicate urls": int(url.duplicated().sum()),
        "urls without scheme": int((~url.str.match(r"(?i)^https?://")).sum()),
    }
