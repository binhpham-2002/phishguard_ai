"""Cluster bootstrap over sites for Notebook 10.

URLs of one site are not independent (one campaign, one platform), so a resample
draws whole sites with replacement: every URL of a drawn site comes along, as many
times as the site was drawn. Each resample is a vector of URL weights, and every
metric is a weighted count, so models and decision methods are compared on the same
resamples (paired).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def site_weights(sites: pd.Series, n_boot: int = 1000, seed: int = 0, chunk: int = 50):
    """Yield (b x n_urls) arrays of URL weights, `chunk` resamples at a time."""
    codes, uniques = pd.factorize(sites)
    n_sites = len(uniques)
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        drawn = rng.multinomial(n_sites, np.full(n_sites, 1 / n_sites), size=size)
        yield drawn[:, codes].astype(np.float32)


def weighted_rate(weights: np.ndarray, hit, rows) -> np.ndarray:
    """Share of the weighted `rows` that are `hit`, for every resample."""
    hit, rows = np.asarray(hit, bool), np.asarray(rows, bool)
    return (weights @ (hit & rows)) / (weights @ rows)


class WeightedAUC:
    """ROC-AUC under URL weights; ties count one half. The sort is done once."""

    def __init__(self, scores, y):
        scores, y = np.asarray(scores), np.asarray(y)
        self.order = np.argsort(scores, kind="mergesort")
        _, self.starts = np.unique(scores[self.order], return_index=True)
        self.positive = y[self.order] == 1

    def __call__(self, weights: np.ndarray) -> np.ndarray:
        w = weights[:, self.order]
        pos = np.add.reduceat(w * self.positive, self.starts, axis=1)
        neg = np.add.reduceat(w * ~self.positive, self.starts, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        return (pos * (below + 0.5 * neg)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def interval(draws, estimate: float, level: float = 0.95) -> dict:
    """Point estimate and percentile interval."""
    low, high = np.nanquantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return {"estimate": estimate, "low": float(low), "high": float(high)}


def paired(draws, estimate: float, level: float = 0.95) -> dict:
    """Interval of a difference and a two-sided bootstrap p-value; 'separable' when the
    interval leaves out 0."""
    draws = np.asarray(draws)
    out = interval(draws, estimate, level)
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    out.update({"p-value": float(min(p, 1.0)), "separable": not (out["low"] <= 0 <= out["high"])})
    return out
