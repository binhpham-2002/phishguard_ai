"""Turning URLs into network inputs for Notebook 05.

Everything is fitted on train only and saved, so a trained network encodes a new
URL (in the browser extension, for example) exactly as in training.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PAD, UNKNOWN = 0, 1
WORD = re.compile(r"[A-Za-z0-9]+")


def choose_length(lengths: pd.Series, quantile: float = 0.99, step: int = 32) -> int:
    """The `quantile` of training lengths, rounded up to a multiple of `step`."""
    return int(math.ceil(float(lengths.quantile(quantile)) / step) * step)


class Vocabulary:
    """Token-to-index map fitted on training URLs. Index 0 = padding, 1 = unknown.

    kind="char": one token per character (case kept).
    kind="word": runs of letters and digits, lower-cased (URLNet's word branch).
    """

    def __init__(self, kind: str = "char", min_count: int = 100, max_size: int | None = None):
        if kind not in ("char", "word"):
            raise ValueError("kind must be 'char' or 'word'")
        self.kind, self.min_count, self.max_size = kind, min_count, max_size
        self.index: dict[str, int] = {}

    def tokens(self, url: str) -> list[str]:
        return list(url) if self.kind == "char" else [w.lower() for w in WORD.findall(url)]

    def fit(self, urls) -> "Vocabulary":
        counts = Counter()
        for url in urls:
            counts.update(self.tokens(url))
        kept = sorted((t for t, n in counts.items() if n >= self.min_count), key=lambda t: (-counts[t], t))
        if self.max_size:
            kept = kept[: self.max_size - 2]
        self.index = {t: i + 2 for i, t in enumerate(kept)}
        return self

    @property
    def size(self) -> int:
        return len(self.index) + 2

    def encode(self, urls, length: int) -> np.ndarray:
        """One row per URL: its first `length` tokens as indices, padded with 0."""
        out = np.zeros((len(urls), length), dtype=np.int32)
        lookup = self.index.get
        for row, url in enumerate(urls):
            codes = [lookup(t, UNKNOWN) for t in self.tokens(url)[:length]]
            out[row, : len(codes)] = codes
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"kind": self.kind, "index": self.index}, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        record = json.loads(Path(path).read_text())
        vocab = cls(kind=record["kind"])
        vocab.index = record["index"]
        return vocab


class FeatureScaler:
    """log1p, then standardise. Fitted on train only, saved as JSON."""

    def fit(self, frame: pd.DataFrame) -> "FeatureScaler":
        self.columns = list(frame.columns)
        logged = self._log1p(frame)
        self.mean = logged.mean(axis=0)
        self.scale = logged.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        return self

    def _log1p(self, frame: pd.DataFrame) -> np.ndarray:
        return np.log1p(np.clip(frame[self.columns].to_numpy(dtype=np.float64), 0.0, None))

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return ((self._log1p(frame) - self.mean) / self.scale).astype(np.float32)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"columns": self.columns, "mean": self.mean.tolist(),
                                          "scale": self.scale.tolist()}))

    @classmethod
    def load(cls, path: str | Path) -> "FeatureScaler":
        record = json.loads(Path(path).read_text())
        scaler = cls()
        scaler.columns = record["columns"]
        scaler.mean, scaler.scale = np.asarray(record["mean"]), np.asarray(record["scale"])
        return scaler
