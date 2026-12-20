"""Hyperparameter search for the two pre-trained models of Notebook 06.

The models are those of `src/nlp.py`. The encoder is pre-trained, so only the
fine-tuning settings are searched, plus the dropout before the output layer.
With the default settings (`DEFAULTS`) a model is fine-tuned exactly as in the
first version of Notebook 06, so the defaults can be run as trial 0 of every search.

Every setting is chosen from a short list (`SPACE`), so a trial can be rebuilt
from its saved `params.json` and a search can resume after a Colab session ends
(`restore_study` of `src/dl_tuning.py`).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.dl_tuning import restore_study as _restore_study
from src.nlp import MODELS, URLClassifier

_LR = [1e-5, 2e-5, 3e-5, 5e-5, 1e-4]
_COMMON = {"weight_decay": [0.0, 0.01, 0.1], "warmup": [0.03, 0.06, 0.1], "dropout": [0.1, 0.2, 0.3]}

# The list of values each setting is chosen from, per model.
# warmup = share of all steps over which the learning rate rises, before it decays linearly to 0.
# CANINE-s batch size stops at 128 to stay within GPU memory (its inputs are longer).
SPACE = {
    "DistilBERT (cased)": {"lr": _LR, "batch_size": [64, 128, 256], **_COMMON},
    "CANINE-s": {"lr": _LR, "batch_size": [64, 128], **_COMMON},
}

# The settings of the first version of Notebook 06 (src/nlp.py). `dropout` is the
# value in each checkpoint's own configuration (DistilBERT seq_classif_dropout, CANINE hidden_dropout_prob).
DEFAULTS = {
    "DistilBERT (cased)": {"lr": 5e-5, "batch_size": 256, "weight_decay": 0.01, "warmup": 0.06, "dropout": 0.2},
    "CANINE-s": {"lr": 3e-5, "batch_size": 128, "weight_decay": 0.01, "warmup": 0.06, "dropout": 0.1},
}

for _name, _space in SPACE.items():
    assert set(_space) == set(DEFAULTS[_name]), f"{_name}: SPACE and DEFAULTS name different settings"
    for _key, _value in DEFAULTS[_name].items():
        assert _value in _space[_key], f"{_name}: default {_key}={_value} is not in the search space"
    assert DEFAULTS[_name]["lr"] == MODELS[_name]["lr"] and DEFAULTS[_name]["batch_size"] == MODELS[_name]["batch_size"]


def head_dropout(model: URLClassifier) -> nn.Dropout:
    """The dropout layer just before the output layer (named `dropout` in both models)."""
    layer = getattr(model.model, "dropout", None)
    if not isinstance(layer, nn.Dropout):
        raise AttributeError(f"{type(model.model).__name__} has no `dropout` layer before its output layer")
    return layer


def build(name: str, seed: int, params: dict) -> URLClassifier:
    """The pre-trained encoder with a new output layer; same seed, same starting weights."""
    torch.manual_seed(seed)
    model = URLClassifier(MODELS[name]["checkpoint"])
    head_dropout(model).p = params["dropout"]
    return model


def suggest(trial, name: str) -> dict:
    """One value per setting, chosen by Optuna from the lists in SPACE."""
    return {key: trial.suggest_categorical(key, values) for key, values in SPACE[name].items()}


def restore_study(study, name: str, folder: Path) -> int:
    """Add the finished trials saved in `folder` to `study`; delete unfinished ones."""
    return _restore_study(study, name, folder, space=SPACE[name])
