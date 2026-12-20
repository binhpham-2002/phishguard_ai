"""The five networks of Notebook 05. Each returns one logit per URL.

Inputs, by name: `chars` (character indices), `words` (word indices, URLNet
only), `features` (scaled URL features, hybrid only).
"""

from __future__ import annotations

import torch
from torch import nn

from src.dl_data import PAD


def _head(in_dim: int, hidden: int = 128, dropout: float = 0.5) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, 1))


class CharCNNEncoder(nn.Module):
    """Convolutions of several widths over character embeddings, max over positions."""

    def __init__(self, vocab_size: int, embed_dim: int = 32, filters: int = 256,
                 widths: tuple[int, ...] = (3, 4, 5, 6)):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(embed_dim, filters, w, padding=w - 1) for w in widths)
        self.out_dim = filters * len(widths)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x).transpose(1, 2)                         # batch, embed, length
        return torch.cat([torch.relu(conv(e)).amax(dim=2) for conv in self.convs], dim=1)


class CharCNN(nn.Module):
    def __init__(self, char_vocab: int, **_):
        super().__init__()
        self.chars = CharCNNEncoder(char_vocab)
        self.head = _head(self.chars.out_dim)

    def forward(self, chars, **_):
        return self.head(self.chars(chars)).squeeze(1)


class HybridCharCNN(nn.Module):
    """Char-CNN joined with a small branch for the URL features of Notebook 04."""

    def __init__(self, char_vocab: int, n_features: int, **_):
        super().__init__()
        self.chars = CharCNNEncoder(char_vocab)
        self.features = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU())
        self.head = _head(self.chars.out_dim + 32)

    def forward(self, chars, features, **_):
        return self.head(torch.cat([self.chars(chars), self.features(features)], dim=1)).squeeze(1)


class URLNet(nn.Module):
    """URLNet-style (Le et al., 2018), simplified: a character CNN and a word CNN, joined.
    The original also builds word embeddings from characters; that part is left out."""

    def __init__(self, char_vocab: int, word_vocab: int, **_):
        super().__init__()
        self.chars = CharCNNEncoder(char_vocab, filters=128)
        self.words = CharCNNEncoder(word_vocab, embed_dim=64, filters=128, widths=(1, 2, 3, 4))
        self.head = _head(self.chars.out_dim + self.words.out_dim)

    def forward(self, chars, words, **_):
        return self.head(torch.cat([self.chars(chars), self.words(words)], dim=1)).squeeze(1)


class CNNBiLSTM(nn.Module):
    """One convolution finds short patterns; a bidirectional LSTM reads their order."""

    def __init__(self, char_vocab: int, embed_dim: int = 32, filters: int = 128, lstm_hidden: int = 128, **_):
        super().__init__()
        self.embed = nn.Embedding(char_vocab, embed_dim, padding_idx=PAD)
        self.conv = nn.Conv1d(embed_dim, filters, 5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(filters, lstm_hidden, batch_first=True, bidirectional=True)
        self.head = _head(2 * lstm_hidden)

    def forward(self, chars, **_):
        h = self.pool(torch.relu(self.conv(self.embed(chars).transpose(1, 2)))).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out.amax(dim=1)).squeeze(1)


class CharTransformer(nn.Module):
    """A small transformer encoder over characters, trained from scratch."""

    def __init__(self, char_vocab: int, length: int, d_model: int = 128, heads: int = 4,
                 layers: int = 3, **_):
        super().__init__()
        self.embed = nn.Embedding(char_vocab, d_model, padding_idx=PAD)
        self.position = nn.Parameter(torch.zeros(1, length, d_model))
        nn.init.normal_(self.position, std=0.02)
        block = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=4 * d_model, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head = _head(d_model)

    def forward(self, chars, **_):
        pad = chars == PAD
        h = self.encoder(self.embed(chars) + self.position[:, : chars.shape[1]], src_key_padding_mask=pad)
        h = h.masked_fill(pad.unsqueeze(-1), 0.0)
        pooled = h.sum(dim=1) / (~pad).sum(dim=1, keepdim=True).clamp(min=1)   # mean over real characters
        return self.head(pooled).squeeze(1)


# name -> (class, inputs it reads, learning rate)
NETWORKS = {
    "Char-CNN": (CharCNN, ("chars",), 1e-3),
    "Hybrid Char-CNN": (HybridCharCNN, ("chars", "features"), 1e-3),
    "URLNet": (URLNet, ("chars", "words"), 1e-3),
    "CNN-BiLSTM": (CNNBiLSTM, ("chars",), 1e-3),
    "Char-Transformer": (CharTransformer, ("chars",), 3e-4),
}


def build(name: str, seed: int, **sizes) -> nn.Module:
    """Same seed, same starting weights, on any machine (built on the CPU)."""
    torch.manual_seed(seed)
    return NETWORKS[name][0](**sizes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
