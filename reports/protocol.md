# Protocol and Change Log

**MSET Project 2 · Phishing URL Detection · Binh Duc Pham**

This file records the rules of the project and when each was fixed, in
particular **what was fixed before the test sets were opened** (Notebook 08,
2026-10-17 18:50:53 UTC) and **what was done afterwards**.

It was written on 2026-10-17, after the final test. The rules themselves are in
the notebooks and `src/`, dated by the files and by `data/manifests/`; this file
collects them in one place. Where a rule was decided in conversation and not in a
notebook, this is said.

---

## 1. Data (Notebooks 00–03)

| Item | Rule / value | Where |
|---|---|---|
| Sources | PhreshPhish (Hugging Face `phreshphish/phreshphish`, columns url, label, date, target; HTML never downloaded) and PhishTank `verified_online.csv` (phishing only) | `configs/base.yaml`, NB00 |
| Scheme | `http://` / `https://` removed from every URL: all 5,741 PhreshPhish URLs without a scheme were benign, a label cue | NB03 cell 4 |
| Loose duplicates | Same URL up to scheme, `www.`, trailing `/` and case. PhreshPhish: 13,336 duplicates and 5 URLs with both labels dropped (666,315 → 652,974). PhishTank: 1,433 dropped (62,428 → 60,995) | NB03 cell 6 |
| PhishTank ∩ PhreshPhish | 11,890 PhishTank URLs already in PhreshPhish removed (49,105 left) | NB03 cell 10 |
| Split by time | train 2024-07-02 – 2025-06-30 (361,855; 49.8% phishing) · val 2025-07-01 – 2025-09-07 (123,904; 23.7%) · PhreshPhish official test 2025-09-08 – 2025-12-16 (166,542; 45.2%); 673 official-train rows on or after the first test day dropped | NB03 cell 8 |
| PhishTank split | dev = submitted on or before 2025-12-16 (21,647); test = after (27,458) | NB03 cell 10 |
| Flags | `site` = registrable domain (tldextract 5.4.0, private suffixes included); `site_in_train`; `hosting` group (hand-made lists in `src/eda.py`); `month_both_labels` | NB03, `src/eda.py` |
| Integrity | SHA-256 of every split in `data/manifests/splits.json` (written 2026-10-17 00:51:16 UTC); every read checks it; test sets readable only through `load_test(..., final=True)` | `src/splits.py` |

**Seen before the test was opened (disclosed):** NB02 (EDA, on the raw dataset)
and NB03 printed aggregate statistics of the official test split: size, phishing
share, months, hosting mix, top targets, share on known sites. **No model,
threshold or method was chosen with them.** No test URL was scored and no test
label was used by any model before Notebook 08.

## 2. Models and validation (Notebooks 04–06)

**Common rules**
- Same `train`, `val`, `phishtank_dev`, hash-checked.
- Decision metric: **recall at 1% FPR**. The threshold is the smallest score that
  flags at most 1% of validation benign URLs (`src/evaluation.py`; a URL is
  phishing when score > threshold). Secondary: ROC-AUC, accuracy, precision, F1.
- Also reported:
  - recall and FPR on new sites (site not in train), at the same threshold;
  - recall on PhishTank-dev;
  - CPU milliseconds per URL (one thread, one URL at a time).

| Notebook | Models | Training rules |
|---|---|---|
| NB04 | Logistic Regression, Linear SVM, Naive Bayes (char 3–5-gram TF-IDF, hashed); LightGBM, Random Forest (22 URL features); each on the full URL and without the query | Default settings, one fit, no tuning |
| NB05 | Char-CNN, Hybrid Char-CNN, URLNet (simplified), CNN-BiLSTM, Char-Transformer | 3 seeds (42, 43, 44); up to 30 epochs; best epoch by val recall@1%FPR (ROC-AUC breaks ties); stop after 3 epochs without improvement; inputs fitted on train only (85 characters, length 192; 8,078 words; 22 features) |
| NB06 | DistilBERT (cased), CANINE-s | 3 seeds; up to 6 epochs, patience 1; warm-up 6%, weight decay 0.01, bfloat16; input length 128 / 176 tokens |

**Validation results** (mean of 3 seeds):

| Model | recall@1%FPR | CPU ms/URL |
|---|---|---|
| DistilBERT | 0.754 | 133 |
| CANINE-s | 0.734 | 226 |
| Hybrid Char-CNN | 0.731 | 1.3 |
| CNN-BiLSTM | 0.728 | 2.2 |
| Char-CNN | 0.712 | 1.2 |
| URLNet | 0.707 | 1.3 |
| Linear SVM (NB04, one fit) | 0.691 | – |
| Char-Transformer | 0.627 | 7.2 |

Sources: `reports/nb04_ml_validation.parquet`, `nb05_dl_validation.parquet`,
`nb06_nlp_validation.parquet`.

**Model choice (fixed before the test; decided in conversation, not written in a notebook):**
- **Main model:** the highest validation recall among models under 10 ms per URL
  on a CPU. This is **Hybrid Char-CNN**; CNN-BiLSTM is 0.003 lower, which is
  within seed noise.
- **Upper reference:** **DistilBERT**, the highest recall at any speed.
- Only these two were scored on the test sets.

## 3. Decision system (Notebook 07, validation only)

| Item | Rule / value |
|---|---|
| Actions | block (risk > block threshold) · deep analysis · allow (risk ≤ allow threshold) |
| Block threshold | at most 1% of benign URLs; P: one threshold for new sites and one for known sites |
| Allow threshold | set so that a target share of all phishing is auto-allowed: 10%, 5%, 2% |
| Baselines | B0: prediction only (block threshold, no analysis); B1: score band on the raw model score |
| P | risk = LightGBM (300 trees, learning rate 0.03, 15 leaves, at least 200 rows per leaf) on mean logit of the 3 seeds, their standard deviation, new-site flag, hosting group (one-hot); thresholds set on 5-fold out-of-fold risk; refit before each period on all labels older than the period |
| Ablations | P − refit, − uncertainty, − new-site flag (also removes per-group thresholds), − hosting, − group thresholds, − all signals |
| Periods (val) | history: July 2025; evaluated: 1–15 Aug, 16–31 Aug, 1–7 Sep 2025 |
| Deep analysis | not built; assumed to catch 90 / 95 / 99% of phishing it receives and to wrongly block 10 / 5 / 1% of benign it receives |
| Cost | per 1,000 URLs: miss 10, wrong block 5, analysis 1; shown at the evaluation mix, 5% and 1% phishing; weight grid and break-even against B0 |
| Risk-model choice | LightGBM over a spline logistic regression, chosen by 5-fold log-loss on July only (exploration in a scratch script, not in a notebook) |

## 4. Final test (Notebook 08)

- **Opened** 2026-10-17 18:50:53 UTC on Colab (A100); logged in
  `data/manifests/final_test_log.json`.
- **Check before scoring:** each saved model scored the first 2,000 validation
  URLs again and had to reproduce its saved scores. The largest gap was 0.0000.
- **Scored:** Hybrid Char-CNN and DistilBERT, 3 seeds each, on both test sets.
- **Model metrics:** each seed at its own validation threshold. The test-threshold
  recall is shown for reference only.
- **Decisions:** the NB07 methods and targets, unchanged.
  - PhreshPhish test is decided in monthly periods: from 8 Sep, Oct, Nov, and
    1–16 Dec.
  - P refits before each month on validation plus the test months already
    decided.
  - Static methods keep the validation fit.
  - PhishTank-test is decided with the policy in use at the end.

## 5. After the test (nothing tuned)

| Notebook / item | What | Reads test |
|---|---|---|
| NB09 Error analysis | where P misses; Robinhood support-scam campaign on trusted sites in September; December benign brand pages; PhishTank-test misses; hosting-list gaps | yes (logged) |
| NB10 Bootstrap | 1,000 site-clustered resamples; 95% intervals; paired DistilBERT − Hybrid and P − B1 | yes (logged) |
| 3-seed ensemble numbers | score = mean of the 3 seeds, threshold set on validation; computed after NB08 and reported in NB10 | yes |

The NB09 and NB10 analyses were first run on copies of the test files in a
scratch environment (after NB08), then delivered as notebooks. The final numbers
of the report are those of NB08; NB09 and NB10 explain them and give their
uncertainty.

## 6. Change log

| Date (2026) | Change | Reason | Effect |
|---|---|---|---|
| 16 Oct | PhishTank split into dev / test at the last PhreshPhish date; NB04 re-run on `phishtank_dev` | Keep a PhishTank part unseen until the end | NB04 numbers on PhishTank now on dev only |
| 16 Oct | NB05 runs that reached their 15-epoch limit while still improving (all Hybrid seeds, URLNet seed 43) trained again with a 30-epoch limit; earlier runs kept as `seed<n>_max15` | Rule: runs stopped by the limit are re-run when the limit is raised | Validation recall unchanged within noise (Hybrid 0.731) |
| 16–17 Oct | NB06 runs that reached the 3-epoch limit (all CANINE seeds, DistilBERT 42 and 44) trained again with a 6-epoch limit, from scratch; earlier runs kept as `seed<n>_max3` | Same rule | DistilBERT 0.754 |
| 17 Oct | First NB07 numbers reported in conversation came from out-of-date copies of the scores (before the re-runs). Corrected by the Colab run of NB07 | Stale copies in the scratch environment | Conclusions unchanged; numbers in this file and the report are from the corrected run |
| 17 Oct | `src/decision.py`: no torch import; LightGBM fitted on a DataFrame; empty periods skipped. `src/dl_data.py`: `FeatureScaler.load` | Run on the Mac without torch; silence warnings; score new URLs in NB08 | NB07 re-run gives identical decision results |
| 17 Oct 18:50 UTC | Test sets opened (NB08) | – | Final results |
| 17 Oct | NB09, NB10 added | Explain the errors and give intervals | No model, threshold or method changed |

## 7. Known weaknesses (for the report's limitations)

1. **Validation was used for many choices:** epoch, model, thresholds and P's
   design. Validation numbers are optimistic. NB07's evaluation weeks (Aug–Sep)
   were also part of the data that chose each model's epoch.
2. **The test is the same source as train, later in time.** The cross-source test
   (PhishTank) has phishing only, so no FPR.
3. **The 1% FPR threshold did not transfer:** test FPR 1.4%, 2.9% on new sites.
   P's automatic-block FPR on test is 1.2% [1.0, 1.4].
4. **The test mix is uneven.** 45% phishing; October is two thirds of the URLs;
   September recall is about 50%. Report results per month.
5. **Deep analysis is assumed, not built.**
6. **"Known site" means seen in train, not seen as benign.** printerval.com was
   all phishing in train and still got the lower risk.
7. **Hosting lists are hand-made and out of date** (ghost.io, powr.io, goodreads,
   zendesk counted as own domain).
8. **At realistic phishing shares (about 1%),** most automatic blocks at 1% FPR
   would be wrong.
