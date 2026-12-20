"""Pre-trained language models for Notebook 06, fine-tuned to score URLs.

Each model is a HuggingFace encoder with a one-logit classification head, so it
plugs into the same training loop as Notebook 05 (src/dl_train.py).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch import nn

# name -> settings. `length` = None means: chosen from the training URLs (99th percentile of token counts).
MODELS = {
    "DistilBERT (cased)": {"checkpoint": "distilbert-base-cased", "lr": 5e-5, "batch_size": 256, "length": None},
    "CANINE-s": {"checkpoint": "google/canine-s", "lr": 3e-5, "batch_size": 128, "length": None},
}


class URLClassifier(nn.Module):
    """A pre-trained encoder plus a one-logit head."""

    def __init__(self, checkpoint: str):
        super().__init__()
        from transformers import AutoModelForSequenceClassification

        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=1)

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)


def load_tokenizer(checkpoint: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(checkpoint)


def token_length(tokenizer, urls: pd.Series, quantile: float = 0.99, step: int = 16,
                 sample: int = 20_000, seed: int = 42) -> int:
    """The `quantile` of token counts on a sample of training URLs, rounded up to `step`."""
    picked = urls.sample(min(sample, len(urls)), random_state=seed).tolist()
    counts = [len(ids) for ids in tokenizer(picked, add_special_tokens=True)["input_ids"]]
    return int(math.ceil(np.quantile(counts, quantile) / step) * step)


def tokenize(tokenizer, urls: pd.Series, length: int, chunk: int = 50_000) -> dict:
    """input_ids and attention_mask as CPU tensors, padded or cut to `length`."""
    ids, mask = [], []
    for start in range(0, len(urls), chunk):
        part = tokenizer(urls.iloc[start:start + chunk].tolist(), padding="max_length", truncation=True,
                         max_length=length, return_tensors="pt")
        ids.append(part["input_ids"])
        mask.append(part["attention_mask"])
    return {"input_ids": torch.cat(ids), "attention_mask": torch.cat(mask)}
