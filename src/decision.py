"""Three-way decisions for Notebook 07: block a URL, send it to deep analysis, or allow it.

A policy turns a risk value into an action with two thresholds:
    risk >  block threshold          -> BLOCK    (set so at most 1% of benign URLs are blocked)
    risk <= allow threshold          -> ALLOW    (set so a chosen share of phishing is let through)
    anything in between              -> ANALYZE  (sent to deep analysis)

Baselines use the model score as the risk. The risk-aware policy learns the risk
from the score plus three signals: how much the 3 seeds disagree (uncertainty),
whether the site was seen in train (new site), and the hosting group. It can also
set one block threshold per group (new sites, known sites), and refit itself as
new labels arrive (adaptive).

Thresholds are always set on data that comes before the rows they are used on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.evaluation import threshold_at_fpr
from src.features import HOSTING_CATEGORIES

SEEDS = (43, 44, 45)          # the final seeds of Notebooks 05 and 06 (seed 42 was used by their
                              # hyperparameter searches), repeated here so this module runs without torch
ALLOW, ANALYZE, BLOCK = 0, 1, 2
SIGNALS = ("uncertainty", "new_site", "hosting")
HOSTING_COLUMNS = [f"hosting_{i}" for i in range(len(HOSTING_CATEGORIES))]


# ---------------------------------------------------------------- inputs

def seed_scores(run_dir: Path, split: str) -> np.ndarray:
    """Saved logits of the 3 seeds, one column per seed."""
    return np.column_stack([np.load(Path(run_dir) / f"seed{s}" / f"{split}_scores.npy") for s in SEEDS])


def signal_table(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Score (mean logit of the seeds) and every signal, one row per URL."""
    table = pd.DataFrame({
        "score": scores.mean(axis=1),
        "uncertainty": scores.std(axis=1),
        "new_site": (~frame.site_in_train.to_numpy()).astype(int),
    })
    codes = pd.Categorical(frame.hosting, categories=HOSTING_CATEGORIES).codes
    for i, column in enumerate(HOSTING_COLUMNS):
        table[column] = (codes == i).astype(int)
    return table


def columns_for(signals) -> list[str]:
    columns = ["score"]
    for name in signals:
        columns += HOSTING_COLUMNS if name == "hosting" else [name]
    return columns


# ---------------------------------------------------------------- risk model

class RiskModel:
    """P(phishing | score, signals), learned with LightGBM.

    `fit` also keeps out-of-fold risk for its own rows (5 folds), so thresholds set on
    those rows are not set on predictions the model has already seen the answers for.
    """

    def __init__(self, signals=SIGNALS, seed: int = 0):
        self.columns = columns_for(signals)
        self.seed = seed

    def _new(self):
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=200, random_state=self.seed, verbose=-1)

    def fit(self, table: pd.DataFrame, y: np.ndarray) -> "RiskModel":
        X, y = table[self.columns].reset_index(drop=True), np.asarray(y)
        self.oof = np.zeros(len(y))
        for fit_rows, held_out in StratifiedKFold(5, shuffle=True, random_state=self.seed).split(X, y):
            model = self._new().fit(X.iloc[fit_rows], y[fit_rows])
            self.oof[held_out] = model.predict_proba(X.iloc[held_out])[:, 1]
        self.model = self._new().fit(X, y)
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(table[self.columns])[:, 1]


# ---------------------------------------------------------------- policy

@dataclass
class Policy:
    block: dict           # group -> block threshold; group is new_site (0/1), or -1 for one shared threshold
    allow: float

    def route(self, risk: np.ndarray, new_site: np.ndarray) -> np.ndarray:
        risk = np.asarray(risk)
        if -1 in self.block:
            block_at = np.full(len(risk), self.block[-1])
        else:
            block_at = np.where(np.asarray(new_site) == 1, self.block[1], self.block[0])
        actions = np.full(len(risk), ANALYZE)
        actions[risk <= self.allow] = ALLOW
        actions[risk > block_at] = BLOCK
        return actions


def fit_policy(risk, y, new_site, miss_target: float | None, per_group: bool, fpr: float = 0.01) -> Policy:
    """Block threshold(s) at `fpr` of benign URLs, then the allow threshold that lets
    `miss_target` of all phishing through. miss_target=None means no deep analysis:
    everything not blocked is allowed (prediction only)."""
    risk, y, new_site = np.asarray(risk), np.asarray(y), np.asarray(new_site)
    if per_group:
        block = {g: threshold_at_fpr(y[new_site == g], risk[new_site == g], fpr) for g in (0, 1)}
    else:
        block = {-1: threshold_at_fpr(y, risk, fpr)}
    blocked = Policy(block, -np.inf).route(risk, new_site) == BLOCK

    if miss_target is None:
        return Policy(block, np.inf)
    passed = np.sort(risk[(y == 1) & ~blocked])           # phishing that the block step lets through
    k = int(np.floor(miss_target * (y == 1).sum()))        # how many of them may be allowed
    allow = -np.inf if k == 0 else (np.inf if k >= len(passed) else float(passed[k - 1]))
    return Policy(block, allow)


# ---------------------------------------------------------------- walk forward in time

@dataclass(frozen=True)
class Method:
    name: str
    signals: tuple | None     # None: the raw model score is the risk (baselines)
    per_group: bool           # one block threshold for new sites and one for known sites
    adaptive: bool            # refit at the start of every period on all labels seen so far
    analysis: bool = True     # False: prediction only, nothing is sent to deep analysis


class WalkForward:
    """Decide period by period. Before each period, the risk model and the thresholds are
    fitted on earlier rows only: the first period's rows for a static method, every row before
    the period for an adaptive one (labels are assumed to arrive by then)."""

    def __init__(self, table: pd.DataFrame, y, dates, starts: list[str]):
        self.table, self.y = table.reset_index(drop=True), np.asarray(y)
        self.dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
        self.new_site = self.table.new_site.to_numpy()
        self.starts = [pd.Timestamp(s) for s in starts]     # period starts, then the end of the last period
        self._models = {}

    def model(self, signals: tuple, before: pd.Timestamp) -> tuple[RiskModel, np.ndarray]:
        key = (signals, before)
        if key not in self._models:
            history = (self.dates < before).to_numpy()
            self._models[key] = (RiskModel(signals).fit(self.table[history], self.y[history]), history)
        return self._models[key]

    def _risk(self, method: Method, before: pd.Timestamp, table: pd.DataFrame):
        """Risk on the history rows (for thresholds) and on `table` (to decide)."""
        if method.signals is None:
            history = (self.dates < before).to_numpy()
            return history, self.table.score.to_numpy()[history], table.score.to_numpy()
        model, history = self.model(method.signals, before)
        return history, model.oof, model.predict(table)

    def policy(self, method: Method, before: pd.Timestamp, miss_target, table: pd.DataFrame):
        history, risk_history, risk = self._risk(method, before, table)
        policy = fit_policy(risk_history, self.y[history], self.new_site[history],
                            miss_target if method.analysis else None, method.per_group)
        return policy, risk

    def run(self, method: Method, miss_target) -> pd.DataFrame:
        """Risk and action for every row from the first period start to the end."""
        parts = []
        for start, end in zip(self.starts[:-1], self.starts[1:]):
            rows = ((self.dates >= start) & (self.dates < end)).to_numpy()
            if not rows.any():
                continue
            policy, risk = self.policy(method, start if method.adaptive else self.starts[0],
                                       miss_target, self.table[rows])
            parts.append(pd.DataFrame({"row": np.flatnonzero(rows), "period": start.date().isoformat(),
                                       "risk": risk,
                                       "action": policy.route(risk, self.new_site[rows])}))
        return pd.concat(parts, ignore_index=True)

    def apply_latest(self, method: Method, miss_target, table: pd.DataFrame) -> np.ndarray:
        """Actions on another set (e.g. PhishTank-dev) with the policy in use at the end:
        fitted on every labelled row (adaptive) or on the first period's history (static)."""
        before = self.starts[-1] if method.adaptive else self.starts[0]
        policy, risk = self.policy(method, before, miss_target, table)
        return policy.route(risk, table.new_site.to_numpy())


# ---------------------------------------------------------------- outcomes

def outcomes(actions, y, new_site, analyst_recall: float = 1.0, analyst_fpr: float = 0.0) -> dict:
    """Rates for one set of decisions. Deep analysis catches `analyst_recall` of the phishing
    it receives and wrongly blocks `analyst_fpr` of the benign URLs it receives."""
    actions, y, new_site = np.asarray(actions), np.asarray(y), np.asarray(new_site)
    phish, benign = y == 1, y == 0

    def share(rows, action):
        return float((actions[rows] == action).mean()) if rows.any() else np.nan

    out = {
        "missed (auto-allowed)": share(phish, ALLOW),
        "blocked phishing": share(phish, BLOCK),
        "block FPR": share(benign, BLOCK),
        "block FPR (new sites)": share(benign & (new_site == 1), BLOCK),
        "analysis rate": float((actions == ANALYZE).mean()),
        "analysis rate (phishing)": share(phish, ANALYZE),
        "analysis rate (benign)": share(benign, ANALYZE),
    }
    out["missed (final)"] = out["missed (auto-allowed)"] + out["analysis rate (phishing)"] * (1 - analyst_recall)
    out["false blocks (final)"] = out["block FPR"] + out["analysis rate (benign)"] * analyst_fpr
    return out


def decision_cost(rates: dict, prevalence: float, w_miss: float = 10, w_false_block: float = 5,
                  w_analysis: float = 1) -> float:
    """Cost per 1,000 URLs at a given share of phishing: a missed phishing URL costs `w_miss`,
    a wrongly blocked benign URL `w_false_block`, one deep analysis `w_analysis`."""
    analysed = prevalence * rates["analysis rate (phishing)"] + (1 - prevalence) * rates["analysis rate (benign)"]
    return 1000 * (prevalence * w_miss * rates["missed (final)"]
                   + (1 - prevalence) * w_false_block * rates["false blocks (final)"]
                   + w_analysis * analysed)


def trade_off_curve(risk, y, blocked, points: int = 200) -> pd.DataFrame:
    """Analysis rate against missed phishing as the allow threshold moves (block step fixed)."""
    risk, y, blocked = np.asarray(risk), np.asarray(y), np.asarray(blocked)
    open_rows = ~blocked
    rows = []
    for t in np.unique(np.quantile(risk[open_rows], np.linspace(0, 1, points))):
        allowed = open_rows & (risk <= t)
        rows.append({"missed": float(allowed[y == 1].mean()),
                     "analysis rate": float((open_rows & ~allowed).mean())})
    return pd.DataFrame(rows)


def expected_calibration_error(y, p, bins: int = 15) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[index == b].mean() - p[index == b].mean()) * (index == b).mean()
                     for b in range(bins) if (index == b).any()))
