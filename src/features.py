"""URL inputs for the classical models: character n-grams and a small set of
hand-made URL features. URLs arrive without scheme (Notebook 03 strips it).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.eda import CATEGORY_COLOURS, url_parts

HOSTING_CATEGORIES = tuple(CATEGORY_COLOURS)


def drop_query(urls: pd.Series) -> pd.Series:
    """Cut everything from the first '?' or '#', so a model cannot see the query."""
    return urls.str.replace(r"[?#].*$", "", regex=True)


def ngram_vectorizer(n_features: int = 2**20):
    """Character 3- to 5-grams, hashed (no vocabulary to store), TF-IDF weighted."""
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=n_features,
                          alternate_sign=False, norm=None, dtype=np.float32),
        TfidfTransformer(sublinear_tf=True),
    )


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = np.fromiter(Counter(text).values(), dtype=float)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def url_features(urls: pd.Series) -> pd.DataFrame:
    """About 20 readable numbers per URL."""
    parts = url_parts(urls)
    host = parts["host"]
    rest = urls.str.split("/", n=1).str[1].fillna("")
    path = rest.str.replace(r"[?#].*$", "", regex=True)
    query = urls.str.extract(r"\?([^#]*)", expand=False).fillna("")

    features = pd.DataFrame({
        "url_length": urls.str.len(),
        "host_length": host.str.len(),
        "path_length": path.str.len(),
        "query_length": query.str.len(),
        "path_depth": parts["path_depth"],
        "subdomain_levels": parts["subdomain_levels"],
        "num_dots": urls.str.count(r"\."),
        "num_hyphens": urls.str.count("-"),
        "num_digits": urls.str.count(r"\d"),
        "num_specials": urls.str.count(r"[@~_%=&+]"),
        "digit_ratio": urls.str.count(r"\d") / urls.str.len().clip(lower=1),
        "host_digits": host.str.count(r"\d"),
        "host_hyphens": host.str.count("-"),
        "url_entropy": urls.map(_entropy),
        "host_entropy": host.map(_entropy),
        "has_query": parts["has_query"].astype(int),
        "host_is_ip": parts["host_is_ip"].astype(int),
    }, index=urls.index)
    for category in HOSTING_CATEGORIES:
        name = "hosting_" + "".join(c if c.isalnum() else "_" for c in category).strip("_")
        features[name] = (parts["hosting"] == category).astype(int)   # LightGBM refuses ':' and '/' in names
    return features
