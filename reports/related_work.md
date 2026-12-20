# Related Work and Positioning

**MSET Project 2 · Phishing URL Detection · Binh Duc Pham**
Written 2026-10-17, after the final test (Notebooks 08–10). It places the
project's research question next to the closest published work, and says which
claims are safe and which are not.

**Research question.** Can an adaptive, risk-aware decision system improve
phishing defence under distribution shift while controlling false positives,
analysis costs and unsafe automated actions?

**What the project built.** A URL model (Hybrid Char-CNN, 3 seeds) gives a score.
A policy then takes one of three actions per URL: **block**, send to **deep
analysis**, or **allow**. The risk-aware policy (P) learns the risk from the score
plus three signals (seed disagreement, new site, hosting group). It has one block
threshold per site group (at most 1% false positives each), and it refits every
month on labels that have arrived. It is evaluated month by month on later data
against a score-band baseline (B1) and prediction only (B0), with ablations and a
cost model.

---

## 1. Neighbouring lines of work

### 1.1 Phishing URL detection under drift

- **Fernando & Komninos** [1] train URL-feature models (RF, Bayesian network,
  MLP) on one year and test on later years (2016–2024). Detection falls from
  about 86% to 48–66%, and FPR rises (up to 52.6%). Their framework scores each
  sample's drift, flags abnormal samples, re-labels extreme ones and retrains
  after enough flags. There is **no reject option and no analyst**, and the
  thresholds are not tied to a false-positive budget.
- **PhreshPhish** [2], the dataset used here, already argues that results depend
  strongly on the base rate. It provides benchmarks at phishing shares of
  0.05%–5%, and says legitimate sites should "only be rarely, if ever, blocked".
  Its baselines read **URL and HTML** together and report average precision.
  They are not URL-only models at a fixed FPR.
- **Evaluation pitfalls.** Temporal bias and wrong base rates are known problems
  in security ML: TESSERACT [11] and Arp et al. [12]. The project's time-ordered
  splits, locked test sets and base-rate analysis follow these recommendations.
  They are good practice, not a contribution.

### 1.2 Abstaining and deferring: theory

- **Reject option.** Chow [6] trades errors against rejections. **Selective
  classification** for deep networks fixes a target risk and maximises coverage
  (Geifman & El-Yaniv [7]).
- **Learning to defer** trains the model together with the choice of when to
  pass a case to a human expert (Madras et al. [8]; Mozannar & Sontag [9]).
- **Three-way decisions** in rough-set theory (accept / reject / defer) is the
  same idea under another name (Yao [13]).
- The project's three actions are an instance of this family. P is a simple
  version: one learned risk, two thresholds, no joint training.

### 1.3 Rejection under drift in security (closest in spirit)

- **Transcend / Transcendent** (Jordaney et al. [14]; Barbero et al. [3])
  reject malware predictions that conformal evaluation marks as unreliable under
  drift, so analysts inspect them.
- **DRMD** [4] casts Android malware detection as reinforcement learning with a
  *reject* action that sends a sample to manual inspection, at a cost, inside a
  monthly active-learning budget. It reports gains in Area Under Time.
- These works are about **malware** (Android apps), measured with F1 over time.
  They do **not** separate a safe automatic *block* from a cheap *allow* with a
  false-positive cap per site group.

### 1.4 Cascades and fusion for phishing

- **Alajaji** [5]: a cheap model decides phishing emails unless its calibrated
  probability falls in a band. Those emails go to a transformer, and the
  deferral rate is the one knob. It covers **email bodies**, has a binary output
  (no block/allow split), no false-positive constraint and no time-ordered split.
- **ExpertFusion** [10]: by its title, it fuses calibrated experts for **phishing
  URL detection under distribution shift and target-prior uncertainty**. It is
  the closest title found. **Its full text could not be accessed in this
  session, so it must be read before the report claims novelty.**

### 1.5 Uncertainty under shift

- The **spread across independently trained networks** is the deep-ensemble
  uncertainty of Lakshminarayanan et al. [15].
- Ovadia et al. [16] show that uncertainty and calibration degrade under dataset
  shift. This matches the finding here: P's risk model was recalibrated in July
  and still missed the September campaign.

### 1.6 Abuse of trusted platforms (explains the September failure)

- **Free website builders.** Phishing on free builders gets the builder's
  domain, certificate and domain age. Blocklists cover it far less, for example
  Google Safe Browsing 18.4% against 74.2% for self-hosted phishing (Roy et al.
  [17]).
- **Legitimate SaaS** is used the same way (Unit 42 [18]).
- **Tech-support scams** rank pages through SEO [19]. In 2025, scammers were
  reported placing fake support numbers on real brands' help pages [20]. The
  September Robinhood campaign of Notebook 09, fake support pages on goodreads,
  ca.gov, zendesk and imdb, is a case of this. A URL-only model cannot see it.

---

## 2. Positioning

| | URL phishing | Time-ordered test | Reject / defer | Separate auto-block safety (FP cap per site group) | Cost model with analysis | Ablation of signals |
|---|---|---|---|---|---|---|
| Fernando & Komninos [1] | yes | yes (years) | no (re-label) | no | no | partial |
| PhreshPhish baselines [2] | URL + HTML | yes | no | no (base rates only) | no | no |
| Transcendent [3] | no (malware) | yes | yes | no | workload only | – |
| DRMD [4] | no (malware) | yes | yes (RL) | no | rejection cost | yes |
| Alajaji [5] | no (email) | no | yes (cascade) | no | latency | yes |
| ExpertFusion [10] | yes | shift: by title | **unknown** | **unknown** | **unknown** | **unknown** |
| **This project** | yes | yes (monthly, walk forward) | yes (deep analysis) | yes | yes (weights + break-even) | yes |

## 3. What the report can claim

**Safe to claim (measured, with Notebook 10 intervals):**
- On a later-in-time test set, a three-way policy using risk signals needs about
  half the deep analysis of a score band at the same target (Hybrid 22.5% vs
  45.4%; DistilBERT 14.3% vs 29.9%).
- It lowers automatic-block false positives on new sites from about 3% to about
  1.1%.
- In exchange, about 1 point more phishing is auto-allowed.
- All three differences are separable.
- The new-site signal and the per-group block thresholds are the parts that
  matter. Hosting group adds nothing with the current hand-made list.
- Refitting cannot prevent a sudden campaign. September was missed by every
  method, and the drop afterwards came mostly from the campaign ending.

**Claim only with care:**
- **"First" or "novel."** Selective prediction, deferral and rejection under
  drift are established (§1.2–1.3). The safe wording is that the project
  **applies and evaluates** a cost- and safety-constrained three-way policy for
  URL-based phishing under temporal and source shift. Even that is safe only
  after reading [10].
- **Deep analysis is assumed** (90–99% accurate), not built.
- **The test is the same source as train** (PhreshPhish), shifted in time. The
  cross-source part (PhishTank-test) has phishing only.

**Do not claim:**
- That the policy keeps automatic blocks under 1% FPR on new data. Test block FPR
  is 1.2% [1.0, 1.4].
- That the system is ready for real traffic at a 1% FPR. At a 1% phishing share,
  most blocks would be wrong.

## 4. Before the report

1. Read ExpertFusion [10] in full (through the SJSU library) and update §2.
2. If the report needs one more security-specific deferral reference, search
   "learning to defer" in intrusion detection or SOC triage. The surveys in [21]
   are a starting point.

---

## References

✓ = opened or confirmed online in this session (2026-10-17). Others are
standard references cited from background knowledge; check the bibliographic
details before the report.

1. ✓ W. D. Fernando, N. Komninos. *Evaluating and Combating the Impact of Concept Drift on the Performance of Machine Learning-Based Phishing Detection Systems.* arXiv:2606.11471, 2026. https://arxiv.org/abs/2606.11471
2. ✓ T. Dalton et al. (OpenText). *PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark.* arXiv:2507.10854v2, 2026. https://arxiv.org/abs/2507.10854
3. ✓ F. Barbero, F. Pendlebury, F. Pierazzi, L. Cavallaro. *Transcending TRANSCEND: Revisiting Malware Classification in the Presence of Concept Drift.* arXiv:2010.03856 (published at IEEE S&P 2022 — venue from background knowledge, check). https://arxiv.org/abs/2010.03856
4. ✓ S. McFadden et al. *DRMD: Deep Reinforcement Learning for Malware Detection under Concept Drift.* arXiv:2508.18839. https://arxiv.org/abs/2508.18839
5. ✓ A. Alajaji. *Classical-First Selective Cascades for Resource-Constrained Phishing Email Detection.* Electronics 15(14):3051, 2026. https://doi.org/10.3390/electronics15143051
6. C. K. Chow. *On Optimum Recognition Error and Reject Tradeoff.* IEEE Trans. Information Theory 16(1), 1970.
7. ✓ Y. Geifman, R. El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017. https://arxiv.org/abs/1705.08500
8. D. Madras, T. Pitassi, R. Zemel. *Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer.* NeurIPS 2018.
9. ✓ H. Mozannar, D. Sontag. *Consistent Estimators for Learning to Defer to an Expert.* ICML 2020. https://proceedings.mlr.press/v119/mozannar20b.html
10. ✓ (title only) *ExpertFusion: Calibrated Multi-Expert Decision Fusion for Phishing URL Detection under Distribution Shift and Target-Prior Uncertainty.* Expert Systems with Applications, 2026. https://www.sciencedirect.com/science/article/abs/pii/S0957417426029957
11. F. Pendlebury, F. Pierazzi, R. Jordaney, J. Kinder, L. Cavallaro. *TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time.* USENIX Security 2019.
12. D. Arp et al. *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022.
13. Y. Yao. *Three-Way Decisions with Probabilistic Rough Sets.* Information Sciences 180(3), 2010.
14. R. Jordaney et al. *Transcend: Detecting Concept Drift in Malware Classification Models.* USENIX Security 2017.
15. B. Lakshminarayanan, A. Pritzel, C. Blundell. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017.
16. Y. Ovadia et al. *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty under Dataset Shift.* NeurIPS 2019.
17. ✓ S. S. Roy, U. Karanjit, S. Nilizadeh. *A Large-Scale Analysis of Phishing Websites Hosted on Free Web Hosting Domains* (arXiv:2212.02563); published as *Phishing in the Free Waters*, ACM IMC 2023. https://dl.acm.org/doi/10.1145/3618257.3624812
18. ✓ Palo Alto Networks Unit 42. *Legitimate SaaS Platforms Being Used to Host Phishing Attacks.* https://unit42.paloaltonetworks.com/platform-abuse-phishing/
19. ✓ B. Srinivasan et al. *Exposing Search and Advertisement Abuse Tactics and Infrastructure of Technical Support Scammers.* WWW 2018. https://www.securitee.org/files/tss_www2018.pdf
20. ✓ K. Beek. *Scammers Spread False Support Info Using Legitimate Websites.* Dark Reading, 19 June 2025. https://www.darkreading.com/cloud-security/scammers-spread-false-support-info-legitimate-websites
21. ✓ *Alert Fatigue in Security Operations Centres: Research Challenges and Opportunities.* ACM (journal and year to check). https://dl.acm.org/doi/full/10.1145/3723158
