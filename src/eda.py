"""Helpers for Notebooks 01 and 02: column profiles, URL parts, hosting
categories, and the EDA figures.
"""

from __future__ import annotations

import ipaddress
from functools import lru_cache
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Style (same palette as MSET-PROJECT)
# --------------------------------------------------------------------------
LEGIT, PHISHING, EXTERNAL = "#2a78d6", "#eb6834", "#1baf7a"
INK_PRIMARY, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, SURFACE = "#e5e4e0", "#fcfcfb"

GROUP_COLOURS = {
    "PhreshPhish train · benign": "#2a78d6",
    "PhreshPhish test · benign": "#184f95",
    "PhreshPhish train · phishing": "#eb6834",
    "PhreshPhish test · phishing": "#a8431a",
    "PhishTank · phishing": "#1baf7a",
}
CATEGORY_COLOURS = {
    "own domain": "#d6d4ce",
    "free hosting / site builder": "#eb6834",
    "big platform / cloud storage": "#4a3aa7",
    "shortener / QR": "#1baf7a",
    "IP address": "#d03b3b",
}


def style(ax, grid_axis="both"):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=9)
    return ax


def title(ax, text):
    ax.set_title(text, color=INK_PRIMARY, fontsize=12, loc="left", pad=12)


# --------------------------------------------------------------------------
# Notebook 01: what is in each column
# --------------------------------------------------------------------------
def column_profile(frame: pd.DataFrame, n_examples: int = 3) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        values = frame[column]
        non_null = values.dropna()
        examples = non_null.astype(str).drop_duplicates().head(n_examples)
        rows.append({
            "column": column,
            "dtype": str(values.dtype),
            "non_null": int(values.notna().sum()),
            "null_%": round(100 * values.isna().mean(), 2),
            "unique": int(non_null.astype(str).nunique()),
            "examples": " | ".join(e[:60] for e in examples),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# URL parts
# --------------------------------------------------------------------------
# Hosting lists are a heuristic. A host on none of them counts as "own domain",
# so every other category is a lower bound.
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "qrco.de", "q-r.to", "l.ead.me", "rb.gy", "cutt.ly",
    "is.gd", "ow.ly", "shorturl.at", "tiny.cc", "goo.gl", "buff.ly", "rebrand.ly", "s.id",
    "t.ly", "me-qr.com", "lnkd.in", "bl.ink", "v.gd", "urlz.fr", "qr.codes", "qr-codes.io",
    "l.wl.co", "shorturl.ac", "1drv.ms", "forms.gle", "linktr.ee",
}
FREE_HOSTING = {
    "github.io", "gitbook.io", "pages.dev", "workers.dev", "r2.dev", "vercel.app",
    "netlify.app", "web.app", "firebaseapp.com", "herokuapp.com", "glitch.me", "onrender.com",
    "replit.app", "repl.co", "azurewebsites.net", "000webhostapp.com", "weebly.com",
    "weeblysite.com", "wixsite.com", "wixstudio.io", "godaddysites.com", "square.site",
    "webflow.io", "framer.app", "framer.website", "blogspot.com", "wordpress.com",
    "carrd.co", "mystrikingly.com", "yolasite.com", "jimdosite.com", "site123.me",
    "webnode.page", "ngrok-free.app", "ngrok.io", "ipfs.io", "dweb.link", "cf-ipfs.com",
    "pinata.cloud", "surge.sh", "fly.dev", "notion.site", "canva.site", "my.canva.site",
}
BIG_PLATFORMS = {
    "docs.google.com", "sites.google.com", "drive.google.com", "storage.googleapis.com",
    "firebasestorage.googleapis.com", "script.google.com", "dropbox.com",
    "dropboxusercontent.com", "onedrive.live.com", "sharepoint.com", "express.adobe.com",
    "acrobat.adobe.com", "jotform.com", "forms.office.com", "amazonaws.com",
    "blob.core.windows.net", "digitaloceanspaces.com", "canva.com", "box.com",
}


def _matches(host: str, suffixes: set[str]) -> bool:
    parts = host.split(".")
    return any(".".join(parts[i:]) in suffixes for i in range(len(parts)))


@lru_cache(maxsize=1)
def _extractor():
    import tldextract

    # Bundled public suffix list (no network), ICANN section only, so a whole
    # platform such as github.io groups as one site.
    return tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=False)


@lru_cache(maxsize=None)
def host_info(host: str) -> tuple[str, int, bool, str]:
    """(site, subdomain levels, is IP, hosting category) for one host."""
    if not host:
        return "", 0, False, "own domain"
    try:
        ipaddress.ip_address(host.strip("[]"))
        return host, 0, True, "IP address"
    except ValueError:
        pass

    ext = _extractor()(host)
    site = ext.top_domain_under_public_suffix or host
    levels = len(ext.subdomain.split(".")) if ext.subdomain else 0

    if _matches(host, SHORTENERS):
        category = "shortener / QR"
    elif _matches(host, FREE_HOSTING):
        category = "free hosting / site builder"
    elif _matches(host, BIG_PLATFORMS):
        category = "big platform / cloud storage"
    else:
        category = "own domain"
    return site, levels, False, category


def split_url(url: str) -> tuple[str, str, str, str]:
    """(scheme, host, path, query) - a URL without a scheme is read as http."""
    text = str(url).strip()
    if "://" not in text[:12]:
        text = "http://" + text
    try:
        parts = urlsplit(text)
        host = (parts.hostname or "").lower()
    except ValueError:
        return "", "", "", ""
    if host.startswith("www."):
        host = host[4:]
    return parts.scheme.lower(), host, parts.path, parts.query


def url_parts(urls: pd.Series) -> pd.DataFrame:
    """One row of simple, readable URL properties per URL."""
    split = pd.DataFrame(urls.map(split_url).tolist(), index=urls.index,
                         columns=["scheme", "host", "path", "query"])
    info = pd.DataFrame(split["host"].map(host_info).tolist(), index=urls.index,
                        columns=["site", "subdomain_levels", "host_is_ip", "hosting"])
    has_scheme = urls.str.match(r"(?i)^https?://")
    return pd.DataFrame({
        "host": split["host"],
        "site": info["site"],
        "hosting": info["hosting"],
        "url_length": urls.str.len(),
        "is_https": has_scheme & (split["scheme"] == "https"),
        "has_path": ~split["path"].isin(["", "/"]),
        "path_depth": split["path"].str.strip("/").map(lambda p: len(p.split("/")) if p else 0),
        "has_query": split["query"] != "",
        "subdomain_levels": info["subdomain_levels"],
        "host_is_ip": info["host_is_ip"],
    }, index=urls.index)


@lru_cache(maxsize=1)
def _private_extractor():
    import tldextract

    # Private section included: abc.github.io and xyz.github.io are two sites
    return tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)


@lru_cache(maxsize=None)
def _site_of_host(host: str) -> str:
    if not host:
        return ""
    return _private_extractor()(host).top_domain_under_public_suffix or host


def site_key(urls: pd.Series) -> pd.Series:
    """The site a URL belongs to: its registrable domain, private suffixes included.
    Used to tell whether a val/test URL sits on a site already seen in train."""
    return urls.map(lambda u: _site_of_host(split_url(u)[1]))


def url_key(urls: pd.Series) -> pd.Series:
    """Loose identity for overlap checks: no scheme, no www., no trailing slash, lower case."""
    return (urls.str.lower()
                .str.replace(r"^https?://", "", regex=True)
                .str.replace(r"^www\.", "", regex=True)
                .str.rstrip("/"))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_monthly_counts(phresh: pd.DataFrame, phishtank: pd.DataFrame):
    """Top: PhreshPhish URLs per month by label, test months shaded.
    Bottom: PhishTank URLs per submission month."""
    import matplotlib.pyplot as plt

    month = phresh["date"].dt.to_period("M")
    counts = phresh.groupby([month, "label"]).size().unstack(fill_value=0)
    months = pd.period_range(counts.index.min(), counts.index.max(), freq="M")
    counts = counts.reindex(months, fill_value=0).reindex(columns=[0, 1], fill_value=0)
    x = np.arange(len(months))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.4), height_ratios=[3, 2])
    style(top, "y")
    top.bar(x - 0.2, counts[0], width=0.4, color=LEGIT, label="benign", zorder=3)
    top.bar(x + 0.2, counts[1], width=0.4, color=PHISHING, label="phishing", zorder=3)

    test_months = set(phresh.loc[phresh["split"] == "test", "date"].dt.to_period("M"))
    for i, m in enumerate(months):
        if m in test_months:
            top.axvspan(i - 0.5, i + 0.5, color=GRID, alpha=0.6, zorder=1)
    empty = np.flatnonzero(counts[0].to_numpy() == 0)
    if len(empty):
        top.scatter(empty - 0.2, np.zeros(len(empty)), marker="x", s=40, color=LEGIT,
                    zorder=4, clip_on=False, label="no benign URL that month")
    top.set_xticks(x, [m.strftime("%y-%m") for m in months], fontsize=8, rotation=90)
    top.set_ylabel("URLs", color=INK_SECONDARY, fontsize=9)
    top.legend(frameon=False, fontsize=9, loc="upper center")
    title(top, "PhreshPhish: URLs per month  ·  shaded = months that appear in the official test split")

    pt_month = phishtank["date"].dt.to_period("M").value_counts().sort_index()
    pt_months = pd.period_range(pt_month.index.min(), pt_month.index.max(), freq="M")
    pt_month = pt_month.reindex(pt_months, fill_value=0)
    style(bottom, "y")
    bottom.bar(np.arange(len(pt_months)), pt_month.values, color=EXTERNAL, zorder=3)
    step = max(1, len(pt_months) // 24)
    bottom.set_xticks(np.arange(len(pt_months))[::step],
                      [m.strftime("%y-%m") for m in pt_months][::step], fontsize=8, rotation=90)
    bottom.set_ylabel("URLs", color=INK_SECONDARY, fontsize=9)
    title(bottom, "PhishTank: phishing URLs per submission month (all still online on download day)")
    fig.tight_layout()
    return fig


def plot_binary_properties(table: pd.DataFrame):
    """Dot plot: share of URLs with each yes/no property, one dot per group.
    `table` has properties as rows and groups as columns (values 0..1)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(table) + 1.6))
    style(ax, "x")
    y = np.arange(len(table))[::-1]
    offsets = np.linspace(0.24, -0.24, len(table.columns))   # one lane per group, so dots never hide each other
    for group, offset in zip(table.columns, offsets):
        ax.scatter(table[group] * 100, y + offset, s=60, color=GROUP_COLOURS.get(group, INK_MUTED),
                   label=group, zorder=3, edgecolor=SURFACE, linewidth=1.2)
    ax.set_yticks(y, table.index, color=INK_PRIMARY, fontsize=10)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("% of URLs in the group", color=INK_SECONDARY, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.3 / len(table)), ncol=3)
    title(ax, "Simple URL properties by group")
    fig.tight_layout()
    return fig


def plot_length_ecdf(lengths: dict[str, pd.Series], clip: int = 200):
    """Cumulative share of URLs up to each length, one line per group."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    style(ax)
    for group, values in lengths.items():
        v = np.sort(np.minimum(values.to_numpy(), clip))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=GROUP_COLOURS.get(group, INK_MUTED),
                linewidth=2, label=f"{group} (median {int(values.median())})")
    ax.set_xlim(0, clip)
    ax.set_xlabel(f"URL length in characters (values above {clip} shown at {clip})",
                  color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("share of URLs at or below", color=INK_SECONDARY, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    title(ax, "URL length by group")
    fig.tight_layout()
    return fig


def plot_hosting_mix(shares: pd.DataFrame):
    """Stacked bars: hosting category mix per group. `shares` has groups as rows."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 0.6 * len(shares) + 1.8))
    style(ax, "x")
    y = np.arange(len(shares))[::-1]
    left = np.zeros(len(shares))
    for category in CATEGORY_COLOURS:
        if category not in shares:
            continue
        values = shares[category].to_numpy() * 100
        ax.barh(y, values, left=left, color=CATEGORY_COLOURS[category], label=category,
                height=0.6, zorder=3, edgecolor=SURFACE, linewidth=1)
        left += values
    ax.set_yticks(y, shares.index, color=INK_PRIMARY, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of URLs in the group", color=INK_SECONDARY, fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    title(ax, "Where the URLs are hosted")
    fig.tight_layout()
    return fig


def plot_hosting_over_time(shares: dict[str, pd.DataFrame], counts: dict[str, pd.Series],
                           categories: tuple[str, ...], partial: dict[str, set] | None = None):
    """Hosting mix of phishing URLs per quarter, both datasets on one time axis.

    Top panel: phishing URLs per quarter (how much each point rests on).
    One panel per hosting category below: % of that quarter's phishing URLs.
    `shares[name]` is quarter x category, `counts[name]` is URLs per quarter.
    `partial[name]` holds quarters cut short by the end of that dataset; they
    are drawn as hollow points.
    """
    import matplotlib.pyplot as plt

    colours = {"PhreshPhish": PHISHING, "PhishTank": EXTERNAL}
    quarters = sorted(set().union(*(set(t.index) for t in shares.values())))
    quarters = list(pd.period_range(quarters[0], quarters[-1], freq="Q"))
    x = {q: i for i, q in enumerate(quarters)}
    partial = partial or {}

    fig, axes = plt.subplots(len(categories) + 1, 1, figsize=(11, 2.0 * len(categories) + 2.6),
                             sharex=True, height_ratios=[1.3] + [1] * len(categories))

    top = style(axes[0], "y")
    width = 0.8 / len(counts)
    for k, (name, n) in enumerate(counts.items()):
        offset = (k - (len(counts) - 1) / 2) * width
        top.bar([x[q] + offset for q in n.index], n.values, width=width,
                color=colours.get(name, INK_MUTED), label=name, zorder=3)
    top.set_ylabel("URLs", color=INK_SECONDARY, fontsize=9)
    top.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    title(top, "Phishing URLs per quarter  ·  the shares below rest on these counts")

    for ax, category in zip(axes[1:], categories):
        style(ax, "y")
        for name, table in shares.items():
            if category not in table:
                continue
            colour = colours.get(name, INK_MUTED)
            ax.plot([x[q] for q in table.index], table[category] * 100, marker="o", markersize=4,
                    linewidth=2, color=colour)
            cut = [q for q in table.index if q in partial.get(name, set())]
            ax.scatter([x[q] for q in cut], table.loc[cut, category] * 100, s=40, zorder=4,
                       facecolor=SURFACE, edgecolor=colour, linewidth=1.8)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_ylabel("%", color=INK_SECONDARY, fontsize=9)
        ax.text(0.005, 0.92, category, transform=ax.transAxes, va="top",
                fontsize=10, weight="bold", color=INK_PRIMARY)

    axes[-1].set_xticks(range(len(quarters)), [str(q) for q in quarters], fontsize=8, rotation=90)
    if any(partial.values()):
        axes[-1].set_xlabel("hollow point = quarter cut short by the end of that dataset",
                            color=INK_SECONDARY, fontsize=8, loc="right")
    fig.tight_layout()
    return fig


def plot_top_targets(train_counts: pd.Series, test_counts: pd.Series, top: int = 15):
    """Most-impersonated brands: share of phishing URLs, train vs test."""
    import matplotlib.pyplot as plt

    train_share = train_counts / train_counts.sum()
    test_share = test_counts / test_counts.sum()
    brands = (train_share.add(test_share, fill_value=0)).sort_values(ascending=False).head(top).index
    y = np.arange(len(brands))[::-1]

    fig, ax = plt.subplots(figsize=(9, 0.38 * len(brands) + 1.6))
    style(ax, "x")
    ax.barh(y + 0.2, train_share.reindex(brands, fill_value=0) * 100, height=0.4,
            color=GROUP_COLOURS["PhreshPhish train · phishing"], label="train", zorder=3)
    ax.barh(y - 0.2, test_share.reindex(brands, fill_value=0) * 100, height=0.4,
            color=GROUP_COLOURS["PhreshPhish test · phishing"], label="test", zorder=3)
    ax.set_yticks(y, brands, color=INK_PRIMARY, fontsize=9)
    ax.set_xlabel("% of the split's phishing URLs", color=INK_SECONDARY, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    title(ax, f"PhreshPhish: top {top} impersonated brands, train vs test")
    fig.tight_layout()
    return fig
