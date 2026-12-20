"""Hyperparameter search for the five networks of Notebook 05.

The networks are those of `src/dl_models.py` with their sizes made adjustable.
With the default settings (`DEFAULTS`) each one is built exactly as in the first
version of Notebook 05, so the defaults can be run as trial 0 of every search.

Every setting is chosen from a short list (`SPACE`), so a trial can be rebuilt
from its saved `params.json` and a search can resume after a Colab session ends.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from torch import nn

from src.dl_data import PAD
from src.dl_models import CharCNNEncoder


def _head(in_dim: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, 1))


class CharCNN(nn.Module):
    def __init__(self, char_vocab: int, embed_dim: int = 32, filters: int = 256, hidden: int = 128,
                 dropout: float = 0.5, **_):
        super().__init__()
        self.chars = CharCNNEncoder(char_vocab, embed_dim=embed_dim, filters=filters)
        self.head = _head(self.chars.out_dim, hidden, dropout)

    def forward(self, chars, **_):
        return self.head(self.chars(chars)).squeeze(1)


class HybridCharCNN(nn.Module):
    def __init__(self, char_vocab: int, n_features: int, embed_dim: int = 32, filters: int = 256,
                 feature_dim: int = 32, hidden: int = 128, dropout: float = 0.5, **_):
        super().__init__()
        self.chars = CharCNNEncoder(char_vocab, embed_dim=embed_dim, filters=filters)
        self.features = nn.Sequential(nn.Linear(n_features, feature_dim), nn.ReLU())
        self.head = _head(self.chars.out_dim + feature_dim, hidden, dropout)

    def forward(self, chars, features, **_):
        return self.head(torch.cat([self.chars(chars), self.features(features)], dim=1)).squeeze(1)


class URLNet(nn.Module):
    def __init__(self, char_vocab: int, word_vocab: int, char_filters: int = 128, word_embed: int = 64,
                 word_filters: int = 128, hidden: int = 128, dropout: float = 0.5, **_):
        super().__init__()
        self.chars = CharCNNEncoder(char_vocab, filters=char_filters)
        self.words = CharCNNEncoder(word_vocab, embed_dim=word_embed, filters=word_filters, widths=(1, 2, 3, 4))
        self.head = _head(self.chars.out_dim + self.words.out_dim, hidden, dropout)

    def forward(self, chars, words, **_):
        return self.head(torch.cat([self.chars(chars), self.words(words)], dim=1)).squeeze(1)


class CNNBiLSTM(nn.Module):
    def __init__(self, char_vocab: int, embed_dim: int = 32, filters: int = 128, lstm_hidden: int = 128,
                 hidden: int = 128, dropout: float = 0.5, **_):
        super().__init__()
        self.embed = nn.Embedding(char_vocab, embed_dim, padding_idx=PAD)
        self.conv = nn.Conv1d(embed_dim, filters, 5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(filters, lstm_hidden, batch_first=True, bidirectional=True)
        self.head = _head(2 * lstm_hidden, hidden, dropout)

    def forward(self, chars, **_):
        h = self.pool(torch.relu(self.conv(self.embed(chars).transpose(1, 2)))).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out.amax(dim=1)).squeeze(1)


class CharTransformer(nn.Module):
    def __init__(self, char_vocab: int, length: int, d_model: int = 128, heads: int = 4, layers: int = 3,
                 attention_dropout: float = 0.1, hidden: int = 128, dropout: float = 0.5, **_):
        super().__init__()
        self.embed = nn.Embedding(char_vocab, d_model, padding_idx=PAD)
        self.position = nn.Parameter(torch.zeros(1, length, d_model))
        nn.init.normal_(self.position, std=0.02)
        block = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=4 * d_model, dropout=attention_dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head = _head(d_model, hidden, dropout)

    def forward(self, chars, **_):
        pad = chars == PAD
        h = self.encoder(self.embed(chars) + self.position[:, : chars.shape[1]], src_key_padding_mask=pad)
        h = h.masked_fill(pad.unsqueeze(-1), 0.0)
        pooled = h.sum(dim=1) / (~pad).sum(dim=1, keepdim=True).clamp(min=1)
        return self.head(pooled).squeeze(1)


# name -> (class, inputs it reads)
NETWORKS = {
    "Char-CNN": (CharCNN, ("chars",)),
    "Hybrid Char-CNN": (HybridCharCNN, ("chars", "features")),
    "URLNet": (URLNet, ("chars", "words")),
    "CNN-BiLSTM": (CNNBiLSTM, ("chars",)),
    "Char-Transformer": (CharTransformer, ("chars",)),
}

# Settings of the training loop (not of the network)
TRAINING_KEYS = ("lr", "batch_size", "weight_decay")

_COMMON = {
    "lr": [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3],
    "batch_size": [256, 512, 1024],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "dropout": [0.1, 0.2, 0.3, 0.4, 0.5],
    "hidden": [64, 128, 256],
}

# The list of values each setting is chosen from, per network
SPACE = {
    "Char-CNN": {**_COMMON, "embed_dim": [16, 32, 64], "filters": [128, 256, 384]},
    "Hybrid Char-CNN": {**_COMMON, "embed_dim": [16, 32, 64], "filters": [128, 256, 384],
                        "feature_dim": [16, 32, 64]},
    "URLNet": {**_COMMON, "char_filters": [64, 128, 256], "word_embed": [32, 64, 128],
               "word_filters": [64, 128, 256]},
    "CNN-BiLSTM": {**_COMMON, "embed_dim": [16, 32, 64], "filters": [64, 128, 256],
                   "lstm_hidden": [64, 128, 256]},
    "Char-Transformer": {**_COMMON, "lr": [5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3], "batch_size": [256, 512],
                         "d_model": [64, 128, 256], "heads": [4, 8], "layers": [2, 3, 4],
                         "attention_dropout": [0.0, 0.1, 0.2]},
}

# The settings of the first version of Notebook 05 (the networks of src/dl_models.py)
_DEFAULT_TRAINING = {"batch_size": 512, "weight_decay": 0.0, "dropout": 0.5, "hidden": 128}
DEFAULTS = {
    "Char-CNN": {"lr": 1e-3, **_DEFAULT_TRAINING, "embed_dim": 32, "filters": 256},
    "Hybrid Char-CNN": {"lr": 1e-3, **_DEFAULT_TRAINING, "embed_dim": 32, "filters": 256, "feature_dim": 32},
    "URLNet": {"lr": 1e-3, **_DEFAULT_TRAINING, "char_filters": 128, "word_embed": 64, "word_filters": 128},
    "CNN-BiLSTM": {"lr": 1e-3, **_DEFAULT_TRAINING, "embed_dim": 32, "filters": 128, "lstm_hidden": 128},
    "Char-Transformer": {"lr": 3e-4, **_DEFAULT_TRAINING, "d_model": 128, "heads": 4, "layers": 3,
                         "attention_dropout": 0.1},
}

for _name, _space in SPACE.items():
    for _key, _value in DEFAULTS[_name].items():
        assert _value in _space[_key], f"{_name}: default {_key}={_value} is not in the search space"


def split_params(params: dict) -> tuple[dict, dict]:
    """(training settings, network settings)."""
    training = {k: v for k, v in params.items() if k in TRAINING_KEYS}
    network = {k: v for k, v in params.items() if k not in TRAINING_KEYS}
    return training, network


def build(name: str, seed: int, sizes: dict, params: dict) -> nn.Module:
    """Same seed, same starting weights, on any machine (built on the CPU)."""
    _, network = split_params(params)
    torch.manual_seed(seed)
    return NETWORKS[name][0](**sizes, **network)


def suggest(trial, name: str) -> dict:
    """One value per setting, chosen by Optuna from the lists in SPACE."""
    return {key: trial.suggest_categorical(key, values) for key, values in SPACE[name].items()}


def distributions(name: str, space: dict | None = None) -> dict:
    """Optuna distributions of the lists in `space` (default: SPACE[name])."""
    import optuna
    space = SPACE[name] if space is None else space
    return {key: optuna.distributions.CategoricalDistribution(values) for key, values in space.items()}


def params_text(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def restore_study(study, name: str, folder: Path, space: dict | None = None) -> int:
    """Add the finished trials saved in `folder` to `study`; delete unfinished ones.

    A trial folder holds params.json (written before training) and done.json
    (written when the run ends). A folder without done.json is a trial that
    a Colab session cut off: it is deleted and trained again under a new number.
    `space` is the search space of the trials (default: SPACE[name]; Notebook 06
    passes its own).
    """
    import optuna
    folder = Path(folder)
    restored = 0
    for trial_dir in sorted(folder.glob("trial*")):
        done, params_file = trial_dir / "done.json", trial_dir / "params.json"
        if not (done.exists() and params_file.exists()):
            shutil.rmtree(trial_dir)
            continue
        record, params = json.loads(done.read_text()), json.loads(params_file.read_text())
        steps = {row["epoch"]: row["val_recall"] for row in record["log"]}
        if record.get("stopped") == "pruned":
            trial = optuna.trial.create_trial(params=params, distributions=distributions(name, space),
                                              state=optuna.trial.TrialState.PRUNED, intermediate_values=steps)
        else:
            best = max(row["val_recall"] for row in record["log"])
            trial = optuna.trial.create_trial(params=params, distributions=distributions(name, space), value=best,
                                              intermediate_values=steps)
        study.add_trial(trial)
        restored += 1
    return restored
