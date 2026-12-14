# Can Uncertainty and Explanations Tell Us Which Tox21 NR-AhR Predictions to Trust? A Scaffold-Split Study with a Single Frozen Test Evaluation

<!-- OUTLINE
Abstract
1 Introduction
2 Data and cleaning
3 Methods (3.1 to 3.8)
4 Results (4.1 validation, 4.2 test)
5 Discussion
6 Limitations
7 External screening (Stage 10)
8 Conclusion
9 Reproducibility
References
Appendix A to D
-->

**Reproducibility status:** Stages 00 to 05 were re-run from scratch in a fresh clone on 2026-12-13 and passed on the second run (with the LightGBM baseline row excluded and documented, and Stages 06 onwards not retrained; see section 9). External screening (Stage 10) is complete and reported in section 7.

## Abstract

When a wet laboratory can afford to test only a small number of chemicals, a researcher needs to know which model predictions deserve trust before committing experimental budget. We investigate one assay from the Tox21 benchmark, the Aryl Hydrocarbon Receptor (`NR-AhR`, 6,185 labelled organic molecules, 746 active), using a Bemis-Murcko scaffold split (77 actives in validation and 77 in test). Our primary model combines a message-passing graph neural network with 155 RDKit 2D descriptors in a five-seed ensemble, which we evaluate alongside simpler baselines, uncertainty estimators, conformal prediction sets, atom-level explanations, counterfactual molecular edits, and a simulated lab-budget selection task. Every modelling decision and threshold was fixed on validation before opening the test set once.

On the held-out test scaffolds, the hybrid ensemble achieved a ROC-AUC of 0.872 (95% bootstrap interval 0.826 to 0.911), performing no differently from a plain graph network (0.876) and only marginally above an unweighted logistic regression on descriptors (0.846). To detect misclassified compounds, the model's plain probability distance from the decision boundary, $0.5 - |p - 0.5|$, matched or beat every dedicated uncertainty score tested; ensemble disagreement (epistemic uncertainty) and a heteroscedastic Gaussian logit head added no value. Class-conditional conformal sets calibrated for 0.90 coverage captured 0.857 of test actives overall, but coverage fell to 0.826 on the third of test molecules least similar to the training set. Under a simulated budget of picking 10 compounds from 200, ranking by predicted probability yielded 7.64 actives on average compared with 1.24 at random, and no uncertainty-aware strategy improved upon plain probability ranking. Finally, when the frozen model was applied to external human `AhR` data from ChEMBL, separation against size- and ring-matched decoys dropped sharply to ROC-AUC 0.613 (0.563 to 0.659) for 101 agonists and 0.739 (0.683 to 0.794) for 79 antagonists. At the 0.248 decision threshold, 96.0% of ChEMBL agonists passed, but so did 71.7% of their matched decoys, overturning both pre-registered expectations for the external screen. Overall, predicted probabilities rank candidates effectively inside the Tox21 chemical domain, whereas scores and thresholds fail to generalise cleanly to unfamiliar drug-like chemistry. All results describe activity in the Tox21 `NR-AhR` in vitro assay rather than clinical or biological toxicity.

---

## 1 Introduction

**Motivation.** Virtual screening models can score thousands of candidate molecules in seconds, yet a wet lab can test only a handful. A raw predicted score does not by itself tell an experimentalist whether a high-scoring molecule is a genuine hit or an overconfident guess on unfamiliar chemistry. In practice, researchers need two things: a reliable way to prioritise which $k$ compounds to test first, and an honest warning when an individual prediction is likely to be wrong.

**The gap we test.** Deep learning studies in molecular property prediction routinely propose extra machinery to build trust, including deep ensembles, Monte Carlo dropout, heteroscedastic output heads, conformal prediction sets, feature-attribution heatmaps, and counterfactual molecule edits. In practice, these tools are rarely benchmarked against the simplest baseline already produced by any classifier: the plain predicted probability itself. Here we test each method directly against the zero-cost confidence score $0.5 - |p - 0.5|$, and we subject every explanation method to falsifiable sanity checks that it can fail.

**Research questions.**

1. How accurate and how well calibrated is the model when evaluated on molecules with unseen ring scaffolds?
2. Can any dedicated uncertainty score identify wrong predictions more effectively than the model's plain predicted probability?
3. Does class-conditional conformal prediction maintain its target coverage on active compounds and on molecules dissimilar to the training set?
4. Do Integrated Gradients explanations pass completeness, deletion-faithfulness, randomisation, and seed-stability checks, and do they enrich attribution on our pre-registered list of `AhR` ligand classes (Appendix A, unverified)?
5. Can small, chemically valid edits flip a model prediction, and do those edits produce plausible molecules?
6. When lab budget restricts testing to $k$ compounds out of a library of 200, does any uncertainty- or diversity-aware strategy beat ranking by predicted probability?
7. Does the frozen model hold up on external human `AhR` data from ChEMBL (known actives versus matched decoys, and approved drugs)?

**Contributions.**
(i) A strict anti-leakage protocol in which all models, hyperparameters, thresholds, and evaluation rules are fixed on validation prior to a single hash-locked test evaluation.
(ii) A head-to-head comparison of uncertainty, conformal, and triage strategies against plain predicted probability.
(iii) Transparent reporting of negative and weak findings without post-hoc spin (sections 4, 6, and 7).
(iv) A pre-registered external stress test on ChEMBL `AhR` actives and approved drugs.
(v) Full executable scripts, paired notebooks, and audit logs (`src/`, `stages/`, `notebooks/`, `reports/`).

---

## 2 Data and cleaning

**Data source.** We use the Tox21 table from the MoleculeNet benchmark (Wu et al., 2018; Huang et al., 2016), fetched from Kaggle via `kagglehub` (`epicskills/tox21-dataset`). The raw table contains 7,831 rows across 12 in vitro assays (7 nuclear receptor and 5 stress response pathways), with binary labels (`0`, `1`, or missing; `reports/RESULTS_LOG.md`, Stage 1).

**Raw inspection.** Before altering any data, an initial audit found 8 unparseable SMILES strings (all aluminium-containing entries), 245 multi-fragment records (salts or mixtures), 546 molecules carrying a net formal charge, and 80 inorganic entries lacking carbon. No duplicate canonical SMILES were present in the raw file, meaning duplicates only emerge once salts and charges are standardised.

**Standardisation and filtering pipeline** (`src/data.py`, applied sequentially):

1. **Parse with RDKit:** Strings that RDKit cannot parse are dropped as `invalid`.
2. **Strip counter-ions and keep the largest fragment:** For multi-fragment SMILES, we retain the fragment with the most heavy atoms (breaking ties alphabetically by canonical SMILES). If any discarded fragment contains an element outside common salt counter-ions (`C, H, N, O, F, P, S, Cl, Br, I, Na, K, Li, Ca, Mg`), we drop the entire record (`removed_metal_fragment`) because biological activity might belong to a heavy metal rather than the organic fragment. The common ionic-liquid counter-ion $\text{BF}_4^-$ is explicitly permitted.
3. **Neutralise charges:** Ionisable groups are neutralised with RDKit's `Uncharger`, while permanent charges (such as quaternary ammonium centres) are preserved.
4. **Keep organic chemistry only:** Molecules containing atoms outside `C, H, N, O, F, P, S, Cl, Br, I` or lacking any carbon atom are dropped (`non_organic_element`), as 2D descriptors and graph features are designed for organic compounds.
5. **Minimum size:** Single-heavy-atom species (fewer than 2 heavy atoms) are dropped (`too_small`).
6. **Deduplicate cleaned structures:** Rows that map to the same canonical cleaned SMILES are merged per assay. Where duplicate rows agree or only one row carries a label, that label is kept; where duplicate rows disagree (`0` versus `1`), the assay label is set to missing rather than guessed. The first `mol_id` is retained.

**Cleaning summary.**

| Outcome reason           | Rows |
| ------------------------ | ---- |
| `ok`                     | 7386 |
| `ok_fragment_stripped`   | 206  |
| `non_organic_element`    | 206  |
| `removed_metal_fragment` | 25   |
| `invalid`                | 8    |
| `too_small`              | 0    |

From 7,831 raw rows, 239 were removed and 7,592 survived structure cleaning. Deduplicating 139 post-cleaning duplicate groups yielded **7,410 unique organic molecules**, with 72 conflicting `(molecule, assay)` entries set to missing. The most frequent excluded elements were Si (64), Sn (19), Hg (14), As (9), B (8), Se (6), and Au (5). Full counts appear in Appendix C and `reports/cleaning_log.csv`.

**Choice of target assay (`NR-AhR`).** Following exploratory analysis (Stage 2), we selected `NR-AhR` as a single well-powered endpoint: it provides 6,185 labelled molecules with 746 actives (12.1% positive rate) distributed across 337 distinct active ring scaffolds, and unlike the androgen or oestrogen receptor assays (`NR-AR`/`NR-AR-LBD` correlation 0.58; `NR-ER`/`NR-ER-LBD` correlation 0.55), it has no near-duplicate partner assay in Tox21. Throughout this paper, _"active"_ strictly denotes a label of `1` in the Tox21 `NR-AhR` assay.

**Dataset characteristics shaping our design** (Stage 2). First, because inactives outnumber actives by 7.3 to 1, raw classification accuracy is misleading; we evaluate ranking with ROC-AUC and PR-AUC alongside proper probabilistic scoring rules. Second, missingness in Tox21 is structured rather than random (for instance, 351 of the 365 molecules tested in exactly two assays carry labels only for `SR-ARE` and `SR-HSE`). Third, ring scaffolds are highly skewed: most scaffolds contain a single molecule, whereas a simple benzene core accounts for 19% of the dataset and 21.2% of molecules are acyclic.

---

## 3 Methods

### 3.1 Features and scaffold split

**Balanced scaffold split** (`src/splits.py`). To prevent the model from memorising close structural analogues across splits, each molecule is assigned its Bemis-Murcko ring framework using RDKit (Bemis and Murcko, 1996; Landrum, 2025). Treating all acyclic molecules as a single scaffold group would dump 21% of the dataset into one partition, so each acyclic molecule forms its own group, ensuring acyclic compounds appear in validation and test just as they do in real screening libraries. Any scaffold group larger than half the target validation size (such as the 1,218-molecule benzene group) is placed directly into training. The remaining groups are shuffled (seed 42) and packed greedily into train, validation, and test partitions targeting an 80/10/10 ratio. Zero scaffold overlap across splits is verified programmatically.

| Split      | Molecules | Actives | Acyclic | Active rate |
| ---------- | --------- | ------- | ------- | ----------- |
| train      | 4948      | 592     | 1048    | 12.0%       |
| validation | 618       | 77      | 192     | 12.5%       |
| test       | 619       | 77      | 197     | 12.4%       |

Across all 6,185 labelled molecules there are 3,301 scaffold groups. Using Morgan fingerprints (radius 2, 2,048 bits; Rogers and Hahn, 2010), the mean Tanimoto similarity of held-out molecules to their closest training neighbour is 0.516 on validation and 0.524 on test, compared with 0.586 and 0.583 under a random split. Because small acyclic molecules and rare ring variants still share substructures with training compounds, the scaffold split is moderately harder than a random split rather than an extreme chemical shift.

**RDKit 2D descriptors** (`src/features.py`). We compute all 217 RDKit 2D descriptors and fit the preprocessing pipeline on **training rows only** to prevent leakage: 0 columns exceeded the 5% missing-value cutoff, 34 constant or near-constant columns were removed (variance below $10^{-8}$ or a single value occupying over 99% of training rows), and 28 redundant columns were pruned (absolute Pearson correlation above 0.95 with an earlier kept column), leaving **155 descriptors**. Remaining missing values are imputed with training medians, extreme values are clipped to the training 0.5th and 99.5th percentiles, and each feature is standardised to zero mean and unit variance on train. Because at least one descriptor is clipped in 24.5% of train, 29.6% of validation, and 30.7% of test molecules, descriptor clipping fires too frequently to serve as a meaningful out-of-domain warning; fingerprint similarity to the training set is used instead.

**Tanimoto similarity.** For binary Morgan fingerprint vectors $a$ and $b$, Tanimoto similarity is $T(a,b) = |a \wedge b| / |a \vee b|$. A molecule's nearest-train similarity is its maximum $T$ across all 4,948 training molecules (`nearest_train_similarity` in `src/uq.py`).

**Molecular graphs** (`src/graphs.py`). Heavy atoms form graph nodes (explicit and isotope hydrogens such as `[2H]` are folded into implicit hydrogen counts), and each covalent bond becomes two directed edges. Each atom carries 31 one-hot or binary features: element (`C, N, O, F, P, S, Cl, Br, I`, plus `other`), heavy-atom degree (`0` to `5`), formal charge (`-1, 0, +1, other`), total hydrogens (`0` to `4`), hybridisation (`sp, sp2, sp3, other`), aromaticity, and ring membership. Each bond carries 6 features: bond order (`single, double, triple, aromatic`), conjugation, and ring membership.

### 3.2 Hybrid and graph neural network architectures

Model definitions live in `src/models.py` (`Hybrid`, `GNN`). For a given molecule, let $x_v \in \mathbb{R}^{31}$ denote the feature vector of atom $v$, $e_{uv} \in \mathbb{R}^{6}$ the feature vector of bond $uv$, and $z \in \mathbb{R}^{155}$ the standardised descriptor vector.

**Graph branch.** An initial linear projection maps atom features to a 64-dimensional hidden state, $h_v^{(0)} = W_{\text{in}} x_v + b_{\text{in}}$. Across layers $l = 1, \dots, 5$, atoms exchange messages via `GINEConv` (the edge-featured Graph Isomorphism Network operator of Xu et al., 2019 and Hu et al., 2020, using PyTorch Geometric defaults with fixed $\epsilon = 0$; Fey and Lenssen, 2019):

$$
m_v^{(l)} = \text{MLP}^{(l)}\Big( (1+\epsilon)\, h_v^{(l-1)} + \sum_{u \in \mathcal{N}(v)} \text{ReLU}\big(h_u^{(l-1)} + W_e^{(l)} e_{uv} + b_e^{(l)}\big) \Big),
$$

where $W_e^{(l)} e_{uv} + b_e^{(l)}$ is PyTorch Geometric's linear edge encoder (`Linear(6, 64)` with bias, accounting for 320 parameters across the 5 layers) and $\text{MLP}^{(l)}$ is a two-layer network (`Linear(64, 64) -> ReLU -> Linear(64, 64)`). Each message-passing step is wrapped in batch normalisation, ReLU activation, dropout ($p = 0.4$), and a residual skip connection:

$$
h_v^{(l)} = h_v^{(l-1)} + \text{Dropout}_{0.4}\big(\text{ReLU}(\text{BN}(m_v^{(l)}))\big).
$$

Global mean and max pooling across all heavy atoms of the molecule are concatenated to form a 128-dimensional graph representation, $g = [\,\text{mean}_v\, h_v^{(5)} \,;\, \max_v\, h_v^{(5)}\,] \in \mathbb{R}^{128}$.

**Descriptor branch.** In parallel, the 155 scaled descriptors pass through a compact two-layer network to produce a 128-dimensional tabular embedding: $d = \text{ReLU}\big(W_2\, \text{Dropout}_{0.4}(\text{ReLU}(W_1 z + b_1)) + b_2\big) \in \mathbb{R}^{128}$, with $W_1 \in \mathbb{R}^{128 \times 155}$.

**Fusion and prediction head.** Based on validation model selection (section 3.3), the two branches are joined by simple concatenation, $f = [\,g\,;\,d\,] \in \mathbb{R}^{256}$ (learned gating and branch dropout were tested and offered no advantage). A two-layer classification head maps $f$ to a scalar logit $s$ and predicted active probability $p$:

$$
s = w^\top\, \text{Dropout}_{0.4}\big(\text{ReLU}(W_3 f + b_3)\big) + b_4, \qquad p = \sigma(s), \quad W_3 \in \mathbb{R}^{64 \times 256}.
$$

The final hybrid architecture has 99,521 trainable parameters, compared with 54,849 for the plain GNN (which applies the same head structure directly to $g \in \mathbb{R}^{128}$). Averaging predictions across five independently seeded training runs gives the ensemble probability $\bar p = \frac{1}{5}\sum_{m=1}^{5} p_m$.

**Heteroscedastic Gaussian logit head** (evaluated as a reference variant on the plain GNN). To test whether a network can learn input-dependent noise directly, an optional two-output head predicts both a mean logit $\mu$ and a raw scale $r$, converted into a positive logit spread $\nu = \text{softplus}(r) + 10^{-3}$. A naive textbook implementation averages binary cross-entropy across Monte Carlo logit draws $z_t \sim \mathcal{N}(\mu, \nu^2)$. Because cross-entropy is strictly convex in the logit, Jensen's inequality guarantees that adding zero-mean noise always increases the expected loss, causing $\nu$ to collapse towards zero during training (in our initial Stage 6B check, mean $\nu$ collapsed to 0.007 on correct predictions). Instead, `src/train.py` optimises the negative log-likelihood of the **Monte Carlo-averaged probability** over $T = 20$ standard normal draws $z_{it} = \mu_i + \nu_i \varepsilon_{it}$, $\varepsilon_{it} \sim \mathcal{N}(0,1)$:

$$
\mathcal{L}_{\text{Gauss}} = -\frac{1}{B}\sum_{i=1}^{B} \log\Big( \frac{1}{T}\sum_{t=1}^{T} \sigma(z_{it})^{y_i}\,\big(1-\sigma(z_{it})\big)^{1-y_i} \Big).
$$

To illustrate why this prevents collapse, consider a confident wrong prediction with mean logit $+4$ and true label $0$: as $\nu$ increases across $0.01, 1,$ and $3$, the averaged cross-entropy rises ($4.018 \to 4.026 \to 4.213$, penalising spread), whereas $\mathcal{L}_{\text{Gauss}}$ falls ($4.018 \to 3.567 \to 2.069$, rewarding spread on uncertain or mislabelled points). At inference time, predicted probabilities average $\sigma(\mu + \nu\varepsilon)$ over 100 draws using a fixed random generator.

### 3.3 Training and model selection

**Objective and early stopping.** All neural classifiers are trained with unweighted binary cross-entropy,

$$
\mathcal{L}_{\text{BCE}} = -\frac{1}{B}\sum_{i=1}^{B}\big[\, y_i \log p_i + (1-y_i)\log(1-p_i)\,\big],
$$

so that output probabilities remain calibrated estimates of the true class rate rather than artificially inflated scores (up-weighting positives severely distorts log-loss and Brier score, as shown in section 4.1). Models are optimised using AdamW (weight decay $10^{-5}$, batch size 64) with early stopping on validation negative log-likelihood (NLL; patience 10 and up to 80 epochs for search and final models, versus patience 15 in the initial Stage 6B check), restoring the best-epoch weights. Validation NLL provides a much smoother stopping signal than ROC-AUC when only 77 validation actives are available.

**Classical descriptor baselines** (Stage 5). We tuned a compact 9-setting grid (3 values of one primary hyperparameter per model family) across Random Forest, LightGBM, and Logistic Regression on the 155 scaled descriptors. Class-weighted Logistic Regression ($C = 0.1$) achieved the highest validation ROC-AUC (0.892) and was selected as the Stage 5 ranking baseline. Once Stage 6C revealed that balanced class weights inflate NLL, we added an **unweighted Logistic Regression** ($C = 0.1$, fitted strictly on train) from Stage 6D onwards as a fair calibration and probability baseline.

**GNN hyperparameter search** (Stage 6C). Using Optuna's TPE sampler (seed 42; Akiba et al., 2019), we ran 20 trials over hidden dimension $\{64, 128, 256, 512\}$, depth $\{2, 3, 4, 5\}$, dropout $\{0.0, 0.1, 0.2, 0.3, 0.4\}$, and log-uniform learning rate $[3\times10^{-4}, 3\times10^{-3}]$, averaging best-epoch validation NLL across 2 seeds per trial. Under our pre-registered simplicity rule (pick the smallest parameter count among trials within 0.005 NLL of the best), 8 trials qualified and the rule selected hidden size 64, depth 5, dropout 0.4, and learning rate 0.00049 (54,849 parameters). Across all 20 trials, validation NLL spanned a narrow band (0.2382 to 0.2553), and the chosen configuration performed comparably to our untuned Stage 6B defaults (5-seed mean NLL 0.251 versus 0.248 over 3 seeds for the defaults).

**Hybrid fusion selection** (Stage 6D). Fixing the GNN branch to the Stage 6C settings, we tested 6 hybrid combinations: concatenation versus learned gated fusion crossed with branch dropout $\{0.0, 0.1, 0.2\}$ (2 seeds each). All six configurations landed within 0.2303 to 0.2340 mean validation NLL, well inside the 0.005 simplicity margin, so our pre-registered preference order (concatenation before gating, lower branch dropout first) selected concatenation with zero branch dropout.

**Statistical comparison rule.** Whenever two models or scores $a$ and $b$ are compared on the same split, we compute a paired percentile bootstrap of the metric difference $M(a) - M(b)$ (`paired_bootstrap_diff` in `src/metrics.py`, 1,000 molecule resamples with replacement, seed 42, skipping any single-class resample). One method is declared better or worse **only if the 95% interval (2.5th to 97.5th percentile) excludes zero**; otherwise we report no clear difference and favour the simpler method. Standalone model metrics use analogous 1,000-resample percentile intervals (`bootstrap_ci`).

**Seeds and GPU non-determinism.** Final ensembles use seeds `0` through `4`. Because CUDA scatter-max pooling operations in PyTorch Geometric are not bit-deterministic, re-running identical code with the same seed shifts single-run metrics slightly (for instance, 0.889 versus 0.886 ROC-AUC between an initial script run and notebook execution in Stage 6B), which is much smaller than the bootstrap intervals.

### 3.4 Uncertainty quantification and conformal sets

Uncertainty experiments (`src/uq.py`) centre on the five-seed hybrid ensemble, benchmarking every candidate score against plain probability uncertainty, $u_{\text{plain}} = 0.5 - |\bar p - 0.5|$.

**Entropy decomposition.** Using natural-log binary entropy $H(q) = -q\ln q - (1-q)\ln(1-q)$ (with probabilities clipped to $[10^{-7}, 1-10^{-7}]$) across ensemble members $p_1, \dots, p_M$ ($M = 5$):

$$
U_{\text{total}} = H(\bar p), \qquad U_{\text{alea}} = \frac{1}{M}\sum_{m=1}^{M} H(p_m), \qquad U_{\text{epi}} = U_{\text{total}} - U_{\text{alea}}.
$$

Here $U_{\text{epi}}$ equals the mutual information between the predicted label and the ensemble member index, measuring how strongly the five seeds disagree (Kendall and Gal, 2017; Lakshminarayanan et al., 2017). Because $H(\bar p)$ is a strictly decreasing function of $|\bar p - 0.5|$, total entropy $U_{\text{total}}$ produces the exact same molecular ranking as $u_{\text{plain}}$ (Spearman correlation 1.000) and is therefore not an independent uncertainty method.

**Monte Carlo dropout** (Gal and Ghahramani, 2016). Using the seed-0 hybrid checkpoint, we keep dropout layers active while holding batch normalisation in evaluation mode across 30 stochastic forward passes, applying the same entropy decomposition across passes.

**Heteroscedastic Gaussian head.** Evaluated via the five-seed heteroscedastic GNN ensemble from section 3.2; based on Stage 6B findings (section 4.1), we treat its predicted spread $\nu$ as an empirical uncertainty score rather than labelling it true aleatoric noise.

**Calibration metrics.** We report NLL, Brier score $\frac{1}{N}\sum_i (p_i - y_i)^2$, and Expected Calibration Error (ECE) computed across 10 equal-count bins $B_1,\dots,B_{10}$ of sorted predicted probabilities (adapting Guo et al., 2017 from equal-width to equal-count bins so sparse high-probability regions remain populated):

$$
\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N}\,\big|\,\bar y_b - \bar p_b\,\big|.
$$

**Error detection and risk-coverage curves.** Defining the binary misclassification indicator $w_i = \mathbb{1}[(\bar p_i \ge 0.5) \ne y_i]$, error-detection performance is measured by the ROC-AUC of an uncertainty score $u$ for predicting $w$. Sorting molecules from most confident to least confident ($w_{(1)}, \dots, w_{(N)}$), selective classification risk at coverage $c = j/N$ is $R(c) = \frac{1}{j}\sum_{i \le j} w_{(i)}$. We summarise the curve via the Area Under the Risk-Coverage curve, $\text{AURC} = \int_{1/N}^{1} R(c)\,dc$, integrated with the trapezoid rule across the $N$ discrete coverage points $c = 1/N, \dots, 1$ (omitting $[0, 1/N]$ and leaving width $1 - 1/N$ unnormalised changes AURC by at most $1/N \approx 0.0016$; lower AURC is better).

**Learned combined score.** To check whether epistemic spread adds complementary signal when paired with total entropy, a standardised logistic regression on $[U_{\text{total}}, U_{\text{epi}}]$ is trained to predict errors $w$. On validation (Stage 7A) we used 5-fold stratified cross-validation; for the frozen test run (Stage 11C), the combiner was fitted once on all validation errors and applied unchanged to test molecules.

**Applicability-domain similarity bins.** Within validation and test separately, molecules are partitioned into three equal-count terciles (low, middle, high) of nearest-train Tanimoto similarity.

**Class-conditional split conformal prediction** (Vovk et al., 2005; Angelopoulos and Bates, 2021). Because active molecules make up only 12% of the dataset, standard marginal conformal prediction can achieve 90% overall coverage simply by covering almost all negatives while missing most actives. To enforce per-class validity, we compute the least-ambiguous-classifier nonconformity score $s(x, y) = 1 - \bar p_y(x)$ (where $\bar p_1 = \bar p$ and $\bar p_0 = 1 - \bar p$) separately for each true class $c \in \{0, 1\}$ across its $n_c$ calibration examples, taking the finite-sample quantile:

$$
q_c = s_{(r_c)}, \qquad r_c = \lceil (n_c + 1)(1 - \alpha) \rceil,
$$

where $s_{(j)}$ is the $j$-th smallest calibration score in class $c$ (setting $q_c = \infty$ if $r_c > n_c$). A new molecule receives the prediction set $C(x) = \{\,c : 1 - \bar p_c(x) \le q_c\,\}$, which guarantees $P(y \in C(x) \mid y = c) \ge 1 - \alpha$ whenever calibration and test examples are exchangeable. We first studied variability across 200 stratified half-splits of validation, then froze the full-validation thresholds at $\alpha = 0.1$: $q_0 = 0.2483$ and $q_1 = 0.9293$. Practically, a molecule is assigned $\{\text{negative}\}$ when $\bar p < 0.071$, $\{\text{positive}\}$ when $\bar p > 0.248$, and $\{\text{both}\}$ in between. Test-set coverage intervals use exact Clopper-Pearson 95% binomial limits (Clopper and Pearson, 1934).

### 3.5 Atom-level explanations (`XAI`)

**Joint-path Integrated Gradients** (Sundararajan et al., 2017), implemented from scratch in `src/xai.py`. Because our hybrid model takes two inputs simultaneously, we integrate gradients of the raw logit $s$ (in evaluation mode) along a single straight-line path from an all-zero baseline (zero atom features on the same graph topology and zero scaled descriptors, corresponding to training-set descriptor means) to the actual input $(X, z)$ over 50 trapezoid steps:

$$
\text{IG}_i = x_i \int_0^1 \frac{\partial\, s(\alpha X, \alpha z)}{\partial x_i}\, d\alpha \;\approx\; x_i \sum_{j=0}^{50} w_j\, \frac{\partial\, s(\alpha_j X, \alpha_j z)}{\partial x_i}\cdot\frac{1}{50},
$$

where $\alpha_j = j/50$ and trapezoid weights are $w_j = 1/2$ at the endpoints $j \in \{0, 50\}$ and $1$ elsewhere. Bond features remain fixed along the path and are not attributed. Summing across an atom's 31 features yields its signed atom importance $a_v = \sum_k \text{IG}_{v,k}$. By the completeness axiom, total atom and descriptor attributions must sum to the logit change from baseline, $\sum_v a_v + \sum_j \text{IG}_{z_j} = s(X,z) - s(0,0)$; we require a median relative completeness error below 5% across molecules (with a pre-registered fallback to 200 steps if exceeded). Single-model plots and deletion checks use seed 0, while substructure enrichment uses ensemble-mean atom scores across all five seeds.

**Deletion faithfulness test.** Across molecules with seed-0 predicted probability $p \ge 0.5$ and at least 6 heavy atoms, we mask $k = \max(1, \text{round}(0.2\, n_{\text{atoms}}))$ heavy atoms by zeroing their node-feature rows (leaving descriptors untouched) and measure the resulting drop in predicted probability. Masking the top-$k$ attributed atoms is compared against masking $k$ random atoms (averaged over 20 draws per molecule) and the $k$ most negative atoms; faithfulness passes if the paired mean drop (top-$k$ minus random) exceeds zero with a 95% bootstrap interval excluding zero.

**Parameter-randomisation sanity check.** Following Adebayo-style falsification, we re-initialise either the final classification head alone or all network weights (seed 42) and compute per-molecule Spearman rank correlations against trained atom scores, flagging a warning if the all-layers median correlation exceeds 0.5.

**Seed stability.** Across molecules with at least 6 heavy atoms, we measure agreement among the five ensemble members via mean pairwise Spearman correlation across all 10 seed pairs and mean pairwise Jaccard overlap of the top-3 positive atoms (benchmarked against random atom rankings).

**Pre-registered substructure enrichment.** Prior to running any attribution experiment, eight `AhR`-associated structural motifs (Appendix A) were locked in `PLAN.md` from general chemical knowledge (unverified against a specialist review). For a molecule of $n$ heavy atoms with matched motif atoms $A$ and positive attribution mass $a_v^+ = \max(a_v, 0)$, enrichment is defined as

$$
E = \frac{\sum_{v \in A} a_v^+ \,/\, \sum_{v} a_v^+}{|A| / n},
$$

so $E = 1$ indicates uniform attribution density and $E > 1$ indicates positive attribution concentrated on the motif. Mean enrichment is evaluated over qualifying molecules (those matching the motif with ensemble $\bar p \ge 0.5$) against a 1,000-permutation within-molecule null, requiring at least 10 qualifying molecules and a 95% bootstrap interval strictly above the null 95% range to claim enrichment.

### 3.6 Counterfactual molecular edits

Implemented in `src/counterfactual.py` and `src/predict.py`, counterfactual search asks whether tiny, chemically valid edits can flip the hybrid ensemble's decision without leaving the training chemical domain. All edit rules were fixed beforehand; if few flips succeeded, the protocol forbade expanding the edit vocabulary.

**Allowed local edits.** Starting from the heavy-atom molecule, we enumerate three edit classes without opening, closing, or resizing rings: (1) deleting a terminal non-ring heavy atom (degree 1); (2) swapping a single atom among `C <-> N`, `O <-> S`, `F <-> Cl`, or `Cl <-> Br`; and (3) attaching `-F`, `-Cl`, `-CH3`, `-OH`, or `-NH2` via a single bond to any carbon bearing at least one hydrogen. Candidate structures must sanitise in RDKit, remain a single fragment, pass `clean_smiles` with status `"ok"`, and differ canonically from the starting molecule.

**Two-level beam search and flip criteria.** Level 1 evaluates every valid single edit; Level 2 expands all valid single edits of the 20 Level-1 candidates closest to the target probability. Both originals and candidates are scored through `predict_smiles` (which matches stored validation ensemble predictions within $7.1\times10^{-8}$). Using the conformal negative cutoff $\tau = 0.248$:

- **Active to inactive** (starting from all 41 validation molecules with $\bar p \ge 0.5$): a flip succeeds only if the ensemble mean **and all five individual seed probabilities** fall below $\tau$.
- **Inactive to active** (starting from 60 validation molecules with $\bar p \le 0.1$, sampled at seed 0): a flip succeeds if $\bar p \ge 0.5$ and all five seed probabilities reach at least $\tau$.

**Plausibility and selection.** A flipped candidate is deemed plausible if its nearest-train Tanimoto similarity is at least 0.371 (the 25th percentile of validation molecules). Among successful plausible candidates, the one with highest Tanimoto similarity to the starting molecule wins (breaking ties by fewer edits, then canonical SMILES). We also compare flip rates for edits touching top-3 `XAI` atoms versus other atoms, test cross-model agreement on the plain GNN and unweighted logistic regression, and check whether any winning counterfactual appears in the Tox21 train or validation tables (excluding test rows to keep test labels untouched).

### 3.7 Simulated lab-budget decision

Implemented in `src/decision.py` and `stages/09_decision.py`, this experiment models a wet lab that receives a screening library of 200 candidate compounds and has budget to test only $k = 10$ or $k = 20$. Six selection strategies were pre-registered before viewing results:

1. **Random selection** (uninformed baseline);
2. **Top $k$ by ensemble probability $\bar p$** (greedy probability ranking);
3. **In-domain probability ranking:** top $k$ by $\bar p$ restricted to molecules with nearest-train similarity $\ge 0.40$ (backfilling with highest remaining $\bar p$ if fewer than $k$ qualify);
4. **Cautious lower confidence bound:** top $k$ by $\bar p_{\text{lcb}} = \bar p - \text{sd}$, using the population standard deviation across the five ensemble members;
5. **Conformal positive filter:** top $k$ by $\bar p$ restricted to molecules with singleton conformal set $\{\text{positive}\}$ at $\alpha = 0.1$ (with the same backfill rule);
6. **Diversity-capped cautious ranking:** strategy 4 capped at a maximum of 2 picks per Bemis-Murcko scaffold (treating each acyclic compound as its own group).

Two non-pre-registered reference rows provide context: ranking by unweighted logistic regression, and an omniscient oracle that picks true actives first.

**Bootstrap library simulation.** We draw 200 bootstrap resamples of the evaluation split (taking unique molecules per resample, roughly 63% of the split) and sample 50 libraries of 200 compounds without replacement from each pool, giving 10,000 paired libraries per strategy. We report mean active hits (with 2.5th to 97.5th library percentiles), hit enrichment over random ($\text{mean hits} / (k \times \text{mean library active rate})$), distinct scaffolds selected, mean similarity to train, and backfill frequency. Strategies are compared against plain probability ranking (strategy 2) using the 95% interval of pool-mean differences across the 200 resamples. A companion **skip-rule analysis** compares skipping conformal $\{\text{negative}\}$ compounds (Rule A) against skipping an equal count of lowest-probability compounds (Rule B), measuring how much testing effort is saved versus what fraction of true actives is accidentally discarded.

### 3.8 Evaluation protocol and pre-registration

- **Strict validation containment.** Every architecture choice, hyperparameter, early-stopping epoch, conformal quantile, decision threshold (`0.248`), similarity cutoff (`0.40`), counterfactual plausibility cutoff (`0.371`), and combined uncertainty weight was chosen or fitted exclusively on training and validation splits. Consequently, validation metrics are optimistic and held-out test metrics provide the honest internal benchmark.
- **Stage-wise pre-registration.** Search spaces, simplicity rules, baseline comparisons against $u_{\text{plain}}$, `XAI` pass/fail criteria, structural motif lists, budget strategies, and counterfactual edit rules were written into `PLAN.md` before executing each stage.
- **Pre-test expectations.** Before opening the test set, we recorded three expectations: (1) test ROC-AUC would land within roughly 0.04 of validation (0.908) with wide intervals; (2) class-conditional active coverage might slip below 0.90 under scaffold shift; and (3) the hybrid ensemble would not clearly beat unweighted logistic regression.
- **Single frozen test run.** `stages/11c_final_test.py` opened the test set once. Git tag `pre-test-freeze` marks commit `b24b9d6` (covering code and plans through Stage 11B), and SHA-256 checksums for all 13 frozen model, preprocessor, and threshold files (`reports/frozen_hashes.txt`) matched before and after evaluation. Only one runtime compatibility fix was required (`np.trapezoid` in NumPy 2 falling back to `np.trapz` under pinned NumPy 1.26), and a validation dry run confirmed exact reproduction of Stages 7A through 9 prior to running on test.
- **Scope of git tags.** Because the Stage 11C section of `PLAN.md` and `stages/11c_final_test.py` were committed together with the test outputs in commit `d3c5767` (tag `stage10-prereg`), git history proves that model weights and Stage 0 to 11B code were frozen prior to testing, whereas pre-registration of the specific Stage 11C script and expectations rests on the project log. By contrast, the entire Stage 10 external screening specification was committed and tagged at `stage10-prereg` (`d3c5767`) before any ChEMBL data were downloaded or scored, and all 13 frozen file hashes matched again after Stage 10 completed (section 7.6).
- **Post hoc transparency.** Any check added after viewing stage results is explicitly flagged in the text and catalogued in Appendix D.

---

## 4 Results

Tables report point estimates alongside 95% percentile bootstrap intervals (or exact Clopper-Pearson binomial intervals for conformal coverage). Because validation and test contain only 77 active compounds each, confidence intervals are wide; differences whose paired 95% intervals include zero are treated as indistinguishable from noise.

### 4.1 Validation development results (618 molecules, 77 actives)

**Baseline and neural model comparison.** Across the 20 classical descriptor runs (Stage 5), ROC-AUC spanned a narrow range from 0.863 to 0.892. Logistic regression achieved the highest validation point estimate (0.892, versus 0.873 for random forest and 0.866 for LightGBM, with overlapping intervals) and was selected as the simplest baseline. _(Reproducibility note: in two fresh-clone re-runs on the same machine, logistic regression and random forest reproduced identically, whereas LightGBM selected `num_leaves = 31` with ROC-AUC 0.8775 and PR-AUC 0.6008 instead of stored `num_leaves = 63` with 0.866 and 0.588; cause untested, baseline choice unaffected.)_

| Model                                                    | ROC-AUC                | PR-AUC                 | NLL                    | Brier                  |
| -------------------------------------------------------- | ---------------------- | ---------------------- | ---------------------- | ---------------------- |
| logistic regression, balanced weights (Stage 5 baseline) | 0.892 (0.856 to 0.925) | 0.580 (0.466 to 0.689) | 0.374 (0.323 to 0.430) | 0.119 (0.102 to 0.137) |
| logistic regression, unweighted                          | 0.892 (0.854 to 0.926) | 0.592 (0.473 to 0.697) | 0.249 (0.200 to 0.304) | 0.075 (0.059 to 0.092) |
| plain GNN, 5-seed ensemble                               | 0.893 (0.857 to 0.928) | 0.605 (0.492 to 0.714) | 0.245 (0.202 to 0.292) | 0.073 (0.060 to 0.089) |
| hybrid, 5-seed ensemble                                  | 0.908 (0.876 to 0.936) | 0.617 (0.501 to 0.716) | 0.231 (0.188 to 0.278) | 0.071 (0.057 to 0.087) |

An early comparison suggested that the GNN dramatically improved NLL over the Stage 5 baseline (`-0.129`, `-0.181` to `-0.079`), but this gap was purely an artefact of `class_weight="balanced"` pushing baseline probabilities away from the 12.5% base rate. Against unweighted logistic regression, the plain GNN's NLL difference disappeared (`-0.004`, `-0.028` to `+0.021`). Comparing the 5-seed hybrid ensemble against the plain GNN (`+0.015` ROC-AUC, `-0.008` to `+0.038`; `+0.013` PR-AUC, `-0.066` to `+0.085`; `-0.013` NLL, `-0.035` to `+0.008`) and against unweighted logistic regression (`+0.016` ROC-AUC, `-0.002` to `+0.038`; `+0.025` PR-AUC, `-0.026` to `+0.079`; `-0.018` NLL, `-0.040` to `+0.001`), **none of the three model families is clearly superior on validation**. We retained the hybrid ensemble as our primary model because it integrates both molecular graphs and descriptors for reliability analysis, not because validation proved it more accurate.

Zeroing either input branch of the trained hybrid at inference time lowered point-estimate ROC-AUC from 0.908 (0.876 to 0.936) to 0.888 (0.852 to 0.922, graph zeroed) and 0.874 (0.835 to 0.907, descriptors zeroed); because these intervals overlap and were not tested via paired bootstrap, this check is purely descriptive. Meanwhile, the heteroscedastic Gaussian logit head failed to improve the GNN (paired ensemble NLL difference `-0.002`, `-0.007` to `+0.002`), and its learned spread $\nu$ ranked classification errors almost identically to $|p - 0.5|$ (error-detection ROC-AUC 0.820 versus 0.825, paired difference `-0.005`, `-0.022` to `+0.010`, Spearman 0.98 on hetero seed 0). Cross-family disagreement $|p_{\text{GNN}} - p_{\text{LR}}|$ also underperformed plain probability uncertainty at spotting errors (0.814 versus 0.882, paired difference `-0.068`, `-0.108` to `-0.031`).

**Uncertainty and error detection (Stage 7A).**

| Method                          | ROC-AUC | NLL   | Brier | ECE                    |
| ------------------------------- | ------- | ----- | ----- | ---------------------- |
| logistic regression, unweighted | 0.892   | 0.249 | 0.075 | 0.024 (0.015 to 0.050) |
| hybrid seed 0                   | 0.907   | 0.233 | 0.072 | 0.017 (0.012 to 0.043) |
| hybrid deep ensemble            | 0.908   | 0.231 | 0.071 | 0.013 (0.012 to 0.042) |
| hybrid MC dropout (30 passes)   | 0.905   | 0.235 | 0.073 | 0.022 (0.014 to 0.047) |
| hetero GNN ensemble             | 0.896   | 0.242 | 0.073 | 0.027 (0.018 to 0.052) |

Calibration error intervals overlap across all five rows. Within the five-seed hybrid ensemble, individual seeds agree very closely (mean epistemic mutual information 0.0044, compared with 0.0175 across 30 MC dropout passes on seed 0).

| Uncertainty score for catching errors (64 wrong of 618)                | Error-detection ROC-AUC | Paired difference vs plain score | Error rate keeping 80% most confident | AURC                      |
| ---------------------------------------------------------------------- | ----------------------- | -------------------------------- | ------------------------------------- | ------------------------- |
| (a) $0.5 - \lvert p - 0.5 \rvert$ (identical ranking to total entropy) | 0.882 (0.848 to 0.915)  |                                  | 0.038                                 | 0.0194 (0.0124 to 0.0275) |
| (c) epistemic uncertainty alone                                        | 0.806 (0.763 to 0.845)  | -0.076 (-0.110 to -0.044)        | 0.069                                 | 0.0285 (0.0199 to 0.0392) |
| (d) combined logistic score (5-fold CV)                                | 0.865 (0.823 to 0.905)  | -0.017 (-0.031 to -0.007)        | 0.038                                 | 0.0230 (0.0141 to 0.0338) |

**Ensemble disagreement adds no error-detection signal beyond plain probability.** On validation, $0.5 - |p - 0.5|$ (tied identically with total entropy) achieved higher error-detection ROC-AUC than both epistemic uncertainty alone and the cross-validated combination. Confidence abstention worked well: baseline classification error (0.104 across all molecules) fell progressively to 0.067 (retaining 90%), 0.038 (80%), 0.025 (70%), and 0.003 (50%). Across nearest-train similarity terciles (low, middle, high), error rates were 0.131 (0.087 to 0.175), 0.126 (0.083 to 0.170), and 0.053 (0.029 to 0.087), with weak negative Spearman correlations between similarity and error (`-0.13`, `-0.19` to `-0.05`) and between similarity and epistemic uncertainty (`-0.26`, `-0.33` to `-0.19`), driven largely by the high-similarity tercile containing only 11 actives.

**Conformal prediction on validation half-splits (Stage 7B, 200 repeats, target 0.90).**

| Method            | Overall coverage       | Active coverage        | Inactive coverage      | Mean set size |
| ----------------- | ---------------------- | ---------------------- | ---------------------- | ------------- |
| marginal          | 0.900 (0.864 to 0.935) | 0.388 (0.237 to 0.579) | 0.973 (0.948 to 0.993) | 1.009         |
| class-conditional | 0.900 (0.848 to 0.942) | 0.917 (0.769 to 1.000) | 0.898 (0.838 to 0.944) | 1.207         |

Marginal conformal prediction hit 0.900 overall coverage by covering 97.3% of inactives while missing more than three-fifths of true actives (covering only 0.388 at target 0.90, 0.653 at 0.95, and 0.103 at 0.80). Class-conditional thresholds restored balanced coverage across both classes (0.917 for actives, 0.898 for inactives) at the cost of abstaining with two-label sets `{both}` on roughly 21% of compounds. Even so, with ~38 calibration actives per half-split, finite-sample variability is substantial: a single split fell more than 0.01 below the 0.90 target in 36% of repeats overall and 26% for actives. Moreover, restricting attention to the 79% of molecules receiving singleton conformal sets yielded a 9.8% error rate at threshold 0.5 (7.3% to 12.4%), significantly worse than the 3.9% error rate (1.3% to 7.9%) achieved by keeping the top 79% most confident molecules via plain probability (paired difference `+5.9` percentage points, `+2.0` to `+9.9`), because asymmetric class thresholds place the uncertain `{both}` band over $\bar p \in [0.071, 0.248]$ rather than straddling 0.5. Mean class-conditional coverage across low, middle, and high similarity terciles was 0.872 (0.803 to 0.932), 0.871 (0.804 to 0.930), and 0.958 (0.915 to 0.991).

![Coverage of actives over 200 half-splits of validation](reports/figures/07b_coverage.png)

**Atom-level explanations (Stages 8A and 8B, seed 0 unless noted).**

| Sanity or stability check                           | Validation result                                                                                                                                                                        |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Completeness (50 trapezoid steps)                   | Median relative error 0.0023 (95th percentile 0.0387); **PASS** (0.16% to 0.29% across all 5 seeds)                                                                                      |
| Deletion faithfulness (55 molecules)                | Top-$k$ probability drop +0.119 (+0.105 to +0.133) vs random +0.033 (+0.029 to +0.037) and lowest -0.011 (-0.017 to -0.006); paired top minus random +0.086 (+0.074 to +0.097); **PASS** |
| Weight randomisation, all layers                    | Median Spearman -0.15 (10th to 90th percentile -0.51 to +0.28); **no warning**                                                                                                           |
| Weight randomisation, head only                     | Median Spearman -0.57 (-0.87 to +0.07), cause unresolved; absolute-score correlations were +0.32 (head only) and +0.32 (all layers), ruling out a simple sign flip                       |
| Seed stability (593 molecules, $\ge 6$ heavy atoms) | Median pairwise Spearman 0.453 (0.159 to 0.668); median top-3 Jaccard 0.270 (0.110 to 0.600) vs 0.108 (0.058 to 0.251) random baseline                                                   |
| Stability vs prediction confidence                  | Spearman +0.01 (-0.08 to +0.09) with epistemic uncertainty; +0.03 (-0.05 to +0.12) with plain uncertainty                                                                                |
| Attribution instability as an error detector        | Exploratory ROC-AUC 0.518 (0.443 to 0.588) vs 0.877 (0.840 to 0.911) for plain uncertainty                                                                                               |

Integrated Gradients accurately decomposes the model's logit shift and passes deletion faithfulness: masking the highest-attributed atoms lowers predicted activity substantially more than masking random atoms. However, explanation consistency across independently trained seeds is only moderate (sharing roughly one of the top three atoms on average), so single-seed heatmaps should not be over-interpreted. Attribution stability neither tracks model confidence nor flags wrong predictions, and dividing total attribution mass between the graph and descriptor branches is uninformative because both encode overlapping features (such as aromatic ring counts) relative to an unphysical zero baseline. Visually, fused aromatic carbons receive strong positive attribution in true positives and **equally strong attribution in false positives**, illustrating that explanations reveal what triggers the network rather than whether its prediction is correct. _(Note: table numbers reflect the saved outputs in `notebooks/08a_xai.ipynb` and `notebooks/08b_xai.ipynb`; GPU non-determinism caused minor third-decimal shifts from an earlier script log, such as 0.453 versus 0.456 median stability, and head-only randomisation upper percentile +0.07 in `08a_xai.ipynb` versus +0.06 in `08b_xai.ipynb`.)_

![Ensemble-mean integrated gradients for eight validation molecules](reports/figures/08b_ensemble_attribution.png)

On validation substructure enrichment (tabulated alongside test results in section 4.2), only benzimidazole ($n = 10$ qualifying molecules, enrichment 1.33, 1.20 to 1.47, versus null 1.00, 0.91 to 1.09) and the pooled `any pattern` row ($n = 22$, enrichment 1.38, 1.25 to 1.52, versus null 1.00, 0.93 to 1.07) met the 10-molecule sample-size threshold. Descriptively, validation compounds matching at least one listed motif were active 45.1% of the time (23 of 51), compared with 9.5% (54 of 567) among non-matching compounds.

**Counterfactual molecular edits (Stage 11B).** Starting from all 41 validation molecules predicted active ($\bar p \ge 0.5$, 27 true actives) and 60 sampled low-score molecules (drawn from 441 eligible with $\bar p \le 0.1$), our two-level search scored 101,053 valid candidates (median 858 per starting molecule; 5,309 unique valid single edits out of 7,827 attempts).

| Counterfactual metric                                    | Active $\to$ Inactive (41 molecules) | Inactive $\to$ Active (60 molecules) |
| -------------------------------------------------------- | ------------------------------------ | ------------------------------------ |
| Any valid flip ($\le 2$ edits)                           | 24.4%                                | 6.7%                                 |
| Flip achieved in 1 edit                                  | 2.4%                                 | 1.7%                                 |
| Flip achieved and plausible (similarity $\ge 0.371$)     | 17.1% (7 molecules)                  | 3.3% (2 molecules)                   |
| Winning counterfactual, median Tanimoto to start (range) | 0.47 (0.32 to 0.56)                  | 0.73 (0.68 to 0.78)                  |
| Winning counterfactual edit operations                   | 12 atom swaps, 1 group addition      | 2 atom swaps, 1 group addition       |
| Null rate: random valid single edit flips prediction     | 0.22%                                | 0.03%                                |

**Plausible flips are rare and structurally disruptive rather than minimal.** A single local edit almost never flips all five ensemble members across the conformal cutoff (succeeding for just 1 of 41 predicted actives). Winning `to_inactive` counterfactuals typically require two heteroatom swaps that alter the core functional group (such as converting a urea into a ketone) and drop Tanimoto similarity to a median of 0.47. Moreover, single edits targeting top-3 `XAI`-attributed atoms flipped 0.0% of cases versus 0.46% elsewhere (`-0.0046`, `-0.0139` to `0.0000`), showing no actionable link between linear gradient attributions and discrete flip sensitivity. While unweighted logistic regression agreed with all 7 `to_inactive` flips, the plain GNN ensemble agreed on only 3 of 7, and none of the 9 winning counterfactual structures existed in the Tox21 train or validation sets for empirical verification.

**Simulated lab-budget rehearsal on validation (Stage 9).** Mean active hits across 10,000 resampled libraries of 200 compounds (with 2.5th to 97.5th library percentiles):

| Selection strategy                               | $k = 10$ picks | $k = 20$ picks  |
| ------------------------------------------------ | -------------- | --------------- |
| 1. Random selection                              | 1.27 (0 to 4)  | 2.51 (0 to 6)   |
| 2. Top ensemble probability $\bar p$             | 7.19 (4 to 9)  | 11.73 (8 to 15) |
| 3. In-domain probability (similarity $\ge 0.40$) | 6.42 (4 to 9)  | 10.54 (7 to 14) |
| 4. Cautious LCB ($\bar p - 1\,\text{sd}$)        | 7.26 (5 to 9)  | 11.81 (8 to 15) |
| 5. Conformal `{positive}` filter                 | 7.19 (4 to 9)  | 11.73 (8 to 15) |
| 6. Cautious LCB, max 2 per scaffold              | 7.11 (4 to 9)  | 11.48 (8 to 15) |
| Reference: unweighted logistic regression        | 6.98 (4 to 9)  | 11.86 (8 to 15) |
| Reference: omniscient oracle                     | 10.00          | 19.84           |

Random selection matched theoretical expectation ($k$ times the 12.5% base rate: 1.27 vs 1.25 and 2.51 vs 2.50), and every learned ranking beat random by a wide margin (`-5.9` and `-9.2` hits for random versus strategy 2 at $k=10$ and $k=20$). However, **none of the uncertainty-, domain-, or scaffold-aware strategies (3 to 6) beat plain probability ranking** (for instance, strategy 3 differed from strategy 2 by `-0.77` and `-1.19` hits, with 95% intervals spanning zero), nor did the hybrid clearly beat unweighted logistic regression. Strategy 5 is mathematically degenerate with Strategy 2 whenever at least $k$ library members exceed $\bar p = 0.248$, and Skip Rule A (discarding conformal `{negative}` molecules, $\bar p < 0.071$) is likewise identical to discarding the lowest-scoring 65.9% (63.0% to 68.6%) of the library, which hid 7.8% (2.4% to 11.6%, 6 of 77) of validation actives.

---

### 4.2 Frozen test evaluation (619 molecules, 77 actives; opened once)

Pre-run integrity checks confirmed 619 test molecules, 77 actives, zero scaffold overlap with train or validation, median nearest-train Tanimoto similarity of 0.49 (with 29.6% of test molecules below 0.40, versus 31.7% on validation), and exact SHA-256 matches across all 13 frozen model and threshold files.

**Predictive accuracy and probability calibration.**

| Model                                | ROC-AUC                | PR-AUC                 | NLL                    | Brier                  | ECE                    |
| ------------------------------------ | ---------------------- | ---------------------- | ---------------------- | ---------------------- | ---------------------- |
| hybrid ensemble, test                | 0.872 (0.826 to 0.911) | 0.580 (0.471 to 0.684) | 0.270 (0.217 to 0.332) | 0.078 (0.064 to 0.095) | 0.034 (0.020 to 0.057) |
| hybrid ensemble, validation          | 0.908                  | 0.617                  | 0.231                  | 0.071                  | 0.013                  |
| plain GNN ensemble, test             | 0.876 (0.828 to 0.915) | 0.627 (0.517 to 0.724) | 0.256 (0.212 to 0.307) | 0.075 (0.062 to 0.090) | 0.028 (0.022 to 0.060) |
| unweighted logistic regression, test | 0.846 (0.791 to 0.894) | 0.560 (0.456 to 0.659) | 0.282 (0.224 to 0.346) | 0.079 (0.063 to 0.096) | 0.032 (0.020 to 0.059) |

Individual hybrid seeds achieved a mean test ROC-AUC of $0.869 \pm 0.004$ (compared with $0.905 \pm 0.003$ on validation).

Paired bootstrap differences on test (hybrid ensemble minus comparator, 95% interval):

| Comparator                     | ROC-AUC                           | PR-AUC                    | NLL                       | Brier                     | ECE                       |
| ------------------------------ | --------------------------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- |
| unweighted logistic regression | +0.026 (+0.002 to +0.052), better | +0.020 (-0.031 to +0.073) | -0.012 (-0.037 to +0.011) | -0.001 (-0.007 to +0.005) | +0.002 (-0.019 to +0.020) |
| plain GNN ensemble             | -0.004 (-0.027 to +0.019)         | -0.047 (-0.122 to +0.026) | +0.014 (-0.011 to +0.038) | +0.003 (-0.004 to +0.010) | +0.006 (-0.025 to +0.022) |

On test scaffolds, **the hybrid ensemble and the plain GNN are statistically indistinguishable on every metric** (with the plain GNN holding a slight point-estimate lead on PR-AUC, 0.627 vs 0.580). Against unweighted logistic regression, the hybrid showed a small advantage on ROC-AUC (`+0.026`), whose lower interval bound (`+0.002`) barely clears zero across five unadjusted metric comparisons, representing weak evidence of a genuine gain. As expected when moving out of the validation set used for early stopping, **test calibration degraded** (ECE rising from 0.013 to 0.034 and NLL from 0.231 to 0.270).

![ROC and precision-recall curves on test](reports/figures/11c_roc_pr.png)

![Reliability diagram on test](reports/figures/11c_calibration.png)

**Outcome of pre-test expectations.** (1) _Test ROC-AUC within ~0.04 of validation:_ **met** (`-0.036`). (2) _Active conformal coverage below 0.90:_ **met** on the point estimate (0.857), though the wide binomial interval still includes 0.90. (3) _Hybrid not clearly better than logistic regression:_ **not met** on ROC-AUC (`+0.002` lower bound), though met on the remaining four metrics.

**Uncertainty and selective classification on test.** At threshold 0.5, the hybrid ensemble misclassified 61 of 619 test molecules (error rate 0.099, versus 0.104 on validation).

| Uncertainty score                  | Error-detection ROC-AUC, test (val) | Error rate keeping 80% most confident, test (val) | AURC, test (val)                   |
| ---------------------------------- | ----------------------------------- | ------------------------------------------------- | ---------------------------------- |
| (a) $0.5 - \lvert p - 0.5 \rvert$  | 0.823 (0.772 to 0.870) (0.882)      | 0.057 (0.036 to 0.077) (0.038)                    | 0.0278 (0.0169 to 0.0413) (0.0194) |
| (c) epistemic uncertainty alone    | 0.793 (0.738 to 0.844) (0.806)      | 0.061 (0.040 to 0.083) (0.069)                    | 0.0322 (0.0200 to 0.0472) (0.0285) |
| (d) combined score (fitted on val) | 0.823 (0.772 to 0.870) (0.882)      | 0.057 (0.036 to 0.077) (0.038)                    | 0.0278 (0.0169 to 0.0413) (0.0194) |

Epistemic uncertainty scored 0.029 lower than plain probability confidence (`-0.068` to `+0.006`), adding no value, and the validation-fitted logistic combiner placed so little weight on epistemic uncertainty that its test molecular ranking collapsed identically onto $0.5 - |p - 0.5|$ (paired difference `0.000`; in the risk-coverage plot below, the blue curve lies directly beneath the green curve). Filtering out the 20% most uncertain compounds reduced test error from 0.099 to 0.057. Across low, middle, and high similarity terciles, test error rates were 0.135 (0.092 to 0.184), 0.087 (0.049 to 0.126), and 0.073 (0.039 to 0.112), trending downward with similarity but with overlapping intervals.

![Risk-coverage on test](reports/figures/11c_risk_coverage.png)

**Conformal prediction on test** (class-conditional, $\alpha = 0.1$, validation-frozen thresholds, 95% exact Clopper-Pearson intervals):

| Conformal quantity                                              | Test (out-of-sample)            | Validation (in-sample)          |
| --------------------------------------------------------------- | ------------------------------- | ------------------------------- |
| Overall coverage                                                | 0.872 (0.843 to 0.898), 540/619 | 0.905 (0.879 to 0.927), 559/618 |
| Active coverage (target 0.90)                                   | 0.857 (0.759 to 0.926), 66/77   | 0.922 (0.838 to 0.971), 71/77   |
| Inactive coverage (target 0.90)                                 | 0.875 (0.844 to 0.901), 474/542 | 0.902 (0.874 to 0.926), 488/541 |
| Set breakdown: `{negative}` / `{positive}` / `{both}` / `empty` | 66.9% / 18.7% / 14.4% / 0.0%    | 65.9% / 17.3% / 16.8% / 0.0%    |
| Mean set size                                                   | 1.14                            | 1.17                            |

Overall test coverage (0.872, upper bound 0.898) fell slightly short of the nominal 0.90 guarantee, and **coverage degraded most severely on scaffolds least similar to the training data**:

| Nearest-train similarity tercile | Molecules | Overall coverage                | Active coverage               | Inactive coverage               |
| -------------------------------- | --------- | ------------------------------- | ----------------------------- | ------------------------------- |
| Low (0.18 to 0.41)               | 207       | 0.826 (0.767 to 0.875), 171/207 | 0.862 (0.683 to 0.961), 25/29 | 0.820 (0.756 to 0.874), 146/178 |
| Middle (0.41 to 0.59)            | 206       | 0.864 (0.810 to 0.908), 178/206 | 0.897 (0.726 to 0.978), 26/29 | 0.859 (0.799 to 0.906), 152/177 |
| High (0.59 to 1.00)              | 206       | 0.927 (0.883 to 0.959), 191/206 | 0.789 (0.544 to 0.939), 15/19 | 0.941 (0.897 to 0.970), 176/187 |

Moving from familiar chemistry (0.927 coverage) to unfamiliar scaffolds (0.826) breaks the exchangeability assumption required by split conformal prediction. Per-bin active coverage is too sparse (19 to 29 actives per tercile) to resolve bin-level active trends independently.

**Lab-budget simulation on test** (identical Stage 9 settings; mean hits and 2.5th to 97.5th library percentiles, with validation rehearsal means in square brackets):

| Selection strategy                               | $k = 10$ picks        | $k = 20$ picks          |
| ------------------------------------------------ | --------------------- | ----------------------- |
| 1. Random selection                              | 1.24 (0 to 4) [1.27]  | 2.49 (0 to 6) [2.51]    |
| 2. Top ensemble probability $\bar p$             | 7.64 (5 to 10) [7.19] | 11.80 (7 to 16) [11.73] |
| 3. In-domain probability (similarity $\ge 0.40$) | 7.52 (5 to 10) [6.42] | 10.53 (6 to 15) [10.54] |
| 4. Cautious LCB ($\bar p - 1\,\text{sd}$)        | 7.62 (5 to 10) [7.26] | 11.57 (7 to 16) [11.81] |
| 5. Conformal `{positive}` (degenerate)           | 7.64 (5 to 10) [7.19] | 11.80 (7 to 16) [11.73] |
| 6. Cautious LCB, max 2 per scaffold              | 7.31 (5 to 10) [7.11] | 10.34 (6 to 14) [11.48] |
| Reference: unweighted logistic regression        | 7.44 (4 to 10) [6.98] | 11.35 (7 to 15) [11.86] |
| Reference: omniscient oracle                     | 10.00 (10 to 10)      | 19.85 (18 to 20)        |

Ranking by predicted probability discovered 7.64 actives in 10 tests and 11.80 in 20 tests, representing 6.11-fold and 4.72-fold enrichments over random picking (`-6.399`, `-7.600` to `-5.299` at $k=10$; `-9.316`, `-11.181` to `-7.415` at $k=20$). Unweighted logistic regression performed comparably (`-0.203` and `-0.451`), and strategies 3, 4, and 5 gave no improvement over plain probability ranking, while enforcing a 2-compound-per-scaffold cap (strategy 6) significantly **reduced** hits at $k=20$ (`-1.465`, `-2.522` to `-0.600`; `-0.336`, `-0.920` to `+0.161` at $k=10$). Crucially, skipping conformal `{negative}` molecules (66.9% of the pool, 63.9% to 69.9%) proved noticeably leakier on test than validation rehearsal had suggested, discarding **14.3% (9.3% to 20.4%) of true actives** versus 7.8% on validation.

![Hits per strategy on test](reports/figures/11c_budget.png)

**Explanations and substructure enrichment on test.**

| `XAI` check                         | Test                                      | Validation                              |
| ----------------------------------- | ----------------------------------------- | --------------------------------------- |
| Completeness, median relative error | 0.0015 to 0.0024 across 5 seeds; **PASS** | 0.16% to 0.29% across 5 seeds; **PASS** |
| Deletion test, qualifying molecules | 58                                        | 55                                      |
| Probability drop, top-$k$ atoms     | +0.127 (+0.112 to +0.142)                 | +0.119 (+0.105 to +0.133)               |
| Probability drop, random atoms      | +0.037 (+0.033 to +0.042)                 | +0.033 (+0.029 to +0.037)               |
| Probability drop, lowest-$k$ atoms  | -0.011 (-0.016 to -0.006)                 | -0.011 (-0.017 to -0.006)               |
| Paired top-$k$ minus random drop    | +0.089 (+0.078 to +0.102); **PASS**       | +0.086 (+0.074 to +0.097); **PASS**     |

Motif enrichment across qualifying predicted actives ($\bar p \ge 0.5$, minimum 10 molecules required for a statistical claim):

| Motif                     | Val qualifying | Val enrichment (null)                        | Test qualifying | Test enrichment (null)                       |
| ------------------------- | -------------- | -------------------------------------------- | --------------- | -------------------------------------------- |
| naphthalene               | 7              | no claim                                     | 4               | no claim                                     |
| indole                    | 3              | no claim                                     | 6               | no claim                                     |
| benzimidazole             | 10             | 1.33 (1.20 to 1.47) (1.00; 0.91 to 1.09)     | 1               | no claim                                     |
| benzothiazole             | 0              | none                                         | 4               | no claim                                     |
| quinoline                 | 1              | no claim                                     | 3               | no claim                                     |
| aromatic azo              | 0              | none                                         | 0               | none                                         |
| flavone                   | 0              | none                                         | 0               | none                                         |
| fused aromatic (3+ rings) | 6              | no claim                                     | 7               | no claim                                     |
| **any pattern (pooled)**  | **22**         | **1.38 (1.25 to 1.52)** (1.00; 0.93 to 1.07) | **18**          | **1.53 (1.37 to 1.68)** (1.00; 0.90 to 1.10) |

**No individual chemical motif reached sufficient sample size on test.** Benzimidazole, the sole individual pattern qualifying on validation, appeared in just one qualifying test molecule. Only the non-independent pooled `any pattern` row cleared $n \ge 10$ on test (18 molecules, enrichment 1.53 versus null 1.00, unadjusted for multiple comparisons). Descriptively, 59.5% (25 of 42) of motif-matching test molecules were true actives versus 9.0% across the rest of the test split.

**Post hoc control (not pre-registered).** Because every motif in Appendix A is aromatic, we tested whether `any pattern` enrichment simply reflects generic attribution to aromatic atoms. Across the 18 qualifying test compounds, paired bootstrap enrichment exceeded all aromatic atoms (control 1.42) by `+0.10` (`+0.03` to `+0.19`) and exceeded non-motif aromatic atoms ($n = 5$ molecules, control 0.71) by `+0.95` (`+0.86` to `+1.05`), echoing validation controls (`+0.15`, `+0.07` to `+0.23`; and `+0.91`, `+0.71` to `+1.12`). While motif atoms score slightly above generic aromatic atoms, the margin over all aromatic carbons and nitrogens is small.

**Validation versus test summary (hybrid ensemble).** Validation figures for conformal coverage, thresholds, and the combined uncertainty score are in-sample.

| Quantity                               | Validation | Test   | Test minus validation |
| -------------------------------------- | ---------- | ------ | --------------------- |
| ROC-AUC                                | 0.908      | 0.872  | -0.036                |
| PR-AUC                                 | 0.617      | 0.580  | -0.038                |
| NLL                                    | 0.231      | 0.270  | +0.039                |
| Brier                                  | 0.071      | 0.078  | +0.007                |
| ECE                                    | 0.013      | 0.034  | +0.021                |
| Error-detection ROC-AUC, plain score   | 0.882      | 0.823  | -0.060                |
| Error rate keeping 80% most confident  | 0.038      | 0.057  | +0.018                |
| AURC, plain score                      | 0.019      | 0.028  | +0.008                |
| Conformal coverage, actives            | 0.922      | 0.857  | -0.065                |
| Conformal coverage, inactives          | 0.902      | 0.875  | -0.027                |
| Budget hits, top probability, $k = 10$ | 7.190      | 7.643  | +0.452                |
| Budget hits, top probability, $k = 20$ | 11.726     | 11.804 | +0.078                |
| Deletion test, top minus random drop   | 0.086      | 0.089  | +0.004                |
| Motif enrichment, `any pattern`        | 1.380      | 1.530  | +0.150                |

---

## 5 Discussion

**Where the model is trustworthy.** Within chemical space resembling Tox21, ranking by ensemble probability works reliably: on unseen scaffolds the model achieved 0.872 ROC-AUC and enriched active discoveries more than sixfold in top-10 screening picks (7.64 actives versus 1.24 at random). Plain probability confidence $0.5 - |p - 0.5|$ also provides an effective, zero-cost filter against classification mistakes, nearly halving test error (0.099 to 0.057) when setting aside the 20% most ambiguous predictions, and Integrated Gradients attributions faithfully track the features driving the network's output logits.

**Where reliability breaks down.**

- _Probability calibration drifts on new scaffolds:_ Test ECE nearly tripled relative to validation (0.034 vs 0.013), meaning raw probabilities should be treated as ranking scores rather than exact hit rates.
- _Conformal guarantees fail under scaffold shift:_ Overall test coverage missed the 0.90 target (0.872) and dropped to 0.826 in the lowest similarity tercile, confirming that scaffold splits violate the exchangeability assumption underlying standard conformal validity.
- _Skipping confident negatives loses real hits:_ Discarding `{negative}` conformal sets eliminated two-thirds of screening effort but missed 14.3% of true test actives (roughly one active in seven, 95% interval 9.3% to 20.4%), nearly double the validation rehearsal estimate (7.8%).
- _Counterfactuals and atom heatmaps are not medicinal-chemistry rules:_ Plausible counterfactual flips occurred for only 7 of 41 predicted actives via core-altering two-atom swaps, individual `AhR` motifs lacked test sample size, and false positives produced atom heatmaps indistinguishable from true positives.

**Why extra uncertainty tools failed to beat plain probability.** Across every evaluation, epistemic mutual information, the heteroscedastic Gaussian head, cross-model disagreement, conformal singleton filtering, and attribution seed-stability failed to improve upon $0.5 - |p - 0.5|$. Two structural equivalences explain part of this: total binary entropy is a monotone transformation of $|\bar p - 0.5|$, and the conformal `{positive}` set simply slices $\bar p > 0.248$ (leaving top-$k$ picks unchanged). Beyond those identities, all five ensemble seeds share identical training molecules and architecture, producing very tight inter-seed agreement (mean epistemic uncertainty 0.0044) so that misclassifications concentrate near the 0.5 boundary where plain confidence is already minimal. Although median epistemic uncertainty did rise fourfold on shifted ChEMBL actives (0.0047 versus 0.0010 on Tox21 test; section 7.3), the absence of ground-truth inactive labels on ChEMBL prevents testing whether that spread selectively flags external errors.

**Impact of scaffold shift versus full domain shift.** Within Tox21, moving from validation to unseen test scaffolds reduced ROC-AUC modestly (`-0.036`) and steepened conformal under-coverage in the lowest similarity tercile, yet hard similarity filtering (strategy 3) did not improve top-$k$ hit discovery because genuine actives also reside at low Tanimoto similarity. By contrast, moving to external ChEMBL bioactivities (section 7) imposed a much sharper shift: **86.7% of ChEMBL actives (156 of 180; only 13.3% inside) lay outside the 0.40 Tanimoto domain**. Against size- and aromatic-ring-matched decoys, ROC-AUC fell to 0.613 for agonists and 0.739 for antagonists (versus 0.872 on Tox21 test and 0.908 on validation), and the 0.248 cutoff passed 71.7% of agonist decoys alongside 96.0% of agonist actives. Consequently, while probability ranking is effective inside Tox21-like environmental and industrial libraries, neither the score nor the 0.248 cutoff is suitable as a standalone filter for external drug-like collections.

Four plausible, untested factors could contribute to the weak ChEMBL separation: (i) matching decoys on aromatic ring count removes one of the strongest univariate cues identified in Stage 4; (ii) a model trained on Tox21 may assign elevated scores to flat, polyaromatic drug-like scaffolds broadly; (iii) ChEMBL aggregates heterogeneous reporter, binding, and yeast assays where antagonist readouts in particular can be confounded by cytotoxicity; and (iv) unscreened ChEMBL decoys may harbour true `AhR` ligands. Consistent with our pre-registration, no post hoc tuning or diagnostic re-analysis was run on Stage 10 data.

**Simplicity in model selection.** Finally, the 99,521-parameter hybrid network matched the plain GNN on all five test metrics and cleared unweighted logistic regression only narrowly on ROC-AUC (`+0.026`). For `NR-AhR` on this dataset size, a well-regularised linear model on 2D descriptors remains a strong, well-calibrated baseline.

---

## 6 Limitations

- **Small positive sample sizes:** With only 77 active molecules each in validation and test, confidence intervals remain wide and subtle method differences cannot be resolved.
- **Single biological endpoint:** All experiments target `NR-AhR`; conclusions do not automatically carry over to the remaining 11 Tox21 assays or unrelated targets.
- **Project scope:** An exploratory multi-task transfer learning experiment (pre-training on the other 11 Tox21 assays) showed no validation benefit and was excluded from the final repository scope, with working notes archived privately.
- **Single scaffold partition:** Opening the test set once on a single seed-42 scaffold split precludes estimating variance across alternative data partitions.
- **Optimistic validation estimates:** Because validation data governed model selection, early stopping, conformal calibration, and threshold choices, validation figures overstate out-of-sample performance; held-out test metrics are the primary internal estimates.
- **Organic chemistry domain:** Inorganics, organometallics, and silicon- or boron-containing molecules (231 dropped rows) lie outside the model's domain, and unseen atom types at screening time would be clamped into unused `"other"` feature slots.
- **Non-random label missingness:** Assay coverage in Tox21 reflects historical sub-library origin (e.g., 351 compounds tested exclusively in `SR-ARE` and `SR-HSE`), which may correlate with chemical series.
- **Unverified chemical motif list:** The eight `AhR` SMARTS patterns in Appendix A were compiled from general chemical knowledge prior to viewing attribution results and have not been validated against a specialist review.
- **Model-centric attributions:** Integrated Gradients relies on an unphysical zero baseline, cannot disentangle redundant graph versus descriptor features, and exhibited an unexplained negative correlation (`-0.57` median Spearman) under head-only weight randomisation.
- **Restricted counterfactual grammar:** Edits exclude ring modifications, expand only the top 20 Level-1 intermediates, and do not evaluate synthetic accessibility or chemical stability.
- **Overlapping simulation libraries:** Budget-decision intervals reflect resampling variation across overlapping 200-molecule draws from a single 619-molecule test set rather than independent external screening campaigns.
- **GPU floating-point non-determinism:** Non-deterministic CUDA scatter operations introduce minor third-decimal run-to-run variation, which can flip borderline interval bounds.
- **Approximate external benchmark:** ChEMBL lacks confirmed `AhR` inactives, draws decoys from a 40,000-activity random sample (22,892 usable compounds), mixes diverse assay formats, and relies on noisy keyword parsing (excluding 202 `"unclear"` activities).
- **Unverified drug sanity list:** The eight reference drugs in section 7.4 were listed from general knowledge without literature verification; `tranilast` was absent by name from ChEMBL `max_phase = 4`, leaving only four unseen sanity compounds.
- **Pre-scoring keyword refinement:** Word-boundary matching and antagonist precedence were corrected after inspecting assay descriptions on the initial Stage 10 download, prior to computing any model predictions (section 7.1).

---

## 7 External screening (Stage 10)

Stage 10 evaluates the completely frozen pipeline (`hybrid_final_seed0-4`, decision cutoff `0.248`, validation conformal quantiles, and similarity cutoff `0.40`) on external molecules from ChEMBL. The full protocol was committed at git tag `stage10-prereg` (`d3c5767`) before downloading external records, and no model setting was altered afterwards. Implementation resides in `src/screen.py`, `src/chembl.py`, `stages/10_external_screen.py`, and `notebooks/10_external_screen.ipynb`.

### 7.1 External screening methods

**Reusable screening module (10C).** Given any list or CSV of raw SMILES, `screen_smiles` applies `clean_smiles`, computes train-scaled RDKit descriptors and molecular graphs, and outputs the ensemble probability, all five seed probabilities, epistemic mutual information, the $\alpha = 0.1$ class-conditional conformal set, nearest-train Tanimoto similarity, an `in_domain` flag ($\ge 0.40$), the top three heavy atoms ranked by ensemble-mean Integrated Gradients (50 steps, zero baseline), and the cleaning status. Structures failing cleaning retain their failure reason with `NaN` scores.

**ChEMBL `AhR` actives versus matched decoys (10A).**

- _Target and release:_ Querying ChEMBL (`ChEMBL_37`, released 2026-05-01) identified `CHEMBL3201`, the human single-protein Aryl Hydrocarbon Receptor, matching the human cellular background of the Tox21 assay.
- _Activity filtering:_ We retained exact (`"="`) positive nanomolar measurements across `EC50`, `IC50`, `AC50`, and `Potency`, aggregating multiple records per compound by their median and defining actives as median potency $\le 10,000\text{ nM}$ (compounds above $10,000\text{ nM}$ were excluded from both actives and decoys).
- _Assay mode grouping:_ Assay descriptions were classified into **agonist** (`agonist`, `activation`, `induction`), **antagonist** (`antagonist`, `inhibition`, `inhibitor`), or **unclear** (excluded from primary metrics), with 20 random descriptions per group inspected manually.
- _Deduplication against Tox21:_ All structures were standardised via `clean_smiles`, and any molecule matching a cleaned Tox21 train, validation, or test compound was removed.
- _Matched decoys:_ From 40 randomly sampled pages of 1,000 ChEMBL bioactivities (`pchembl_value` present), we removed all `CHEMBL3201` records, all molecules with any recorded `AhR` activity, cleaning failures, and Tox21 overlaps. For each active, 5 unique decoys were sampled without replacement (seed 0) matching heavy-atom count within $\pm 3$ and aromatic ring count within $\pm 1$.
- _Evaluation:_ Agonist and antagonist sets were scored separately for ROC-AUC, recall and false-positive rate at `0.248`, in-domain shares, domain-stratified recall, and conformal set proportions, using 1,000-resample bootstrap 95% intervals (seed 42) alongside stored validation benchmarks.

**Implementation fix prior to scoring.** In the initial script draft, substring matching caused `"antagonist"` to match `"agonist"`, leaving zero usable antagonist actives after overlap removal. After inspecting assay text alone (before running any model predictions), keyword matching was updated to enforce word-start boundaries (`\b`) and assign assays containing antagonist terms (such as _"inhibition of TCDD-induced receptor activation"_) to the antagonist group. Keyword vocabularies, potency cutoffs, and decoy matching tolerances remained unchanged.

**Approved drugs screen (10B).** All ChEMBL `max_phase = 4` small molecules were cleaned, deduplicated by canonical SMILES, and partitioned into **seen** (present in the 6,185 labelled Tox21 `NR-AhR` splits) and **unseen** drugs. Seen drugs serve solely as an internal label-agreement check (since training-split drugs participated in model fitting), while headline screening statistics cover unseen drugs only.

**Pre-registered external expectations.** (1) Agonist actives would separate from decoys better than antagonist actives because Tox21 `NR-AhR` is an agonist-mode reporter assay. (2) Actives outside the 0.40 Tanimoto domain would show lower recall than in-domain actives.

### 7.2 Results: ChEMBL AhR actives versus matched decoys (10A)

**Activity and molecule filtering funnel.**

| Filtering step                                                 | Activity records |
| -------------------------------------------------------------- | ---------------- |
| All activities on `CHEMBL3201`                                 | 1393             |
| Standard type in `{EC50, IC50, AC50, Potency}`                 | 804              |
| Exact relation `"="`, units `nM`, value $> 0$, valid structure | 482              |
| Grouped as agonist assays                                      | 173              |
| Grouped as antagonist assays                                   | 107              |
| Grouped as unclear assays (excluded)                           | 202              |

| Assay mode         | Unique molecules | Active ($\le 10,000\text{ nM}$) | Survived cleaning | Removed (in Tox21) | Final external actives |
| ------------------ | ---------------- | ------------------------------- | ----------------- | ------------------ | ---------------------- |
| Agonist            | 129              | 107                             | 107               | 6                  | 101                    |
| Antagonist         | 104              | 80                              | 80                | 1                  | 79                     |
| Unclear (excluded) | 201              | 170                             | 169               | 2                  | 167                    |

Nine active compound rows overlapped with Tox21 (5 agonist, 1 antagonist, and 2 unclear in Tox21 train; 1 agonist in Tox21 test). The resulting 101 agonist and 79 antagonist actives share zero molecules in common (180 distinct external actives). From 40,000 sampled ChEMBL activities (39,999 non-`AhR`), filtering produced 23,244 `AhR`-free structures, 23,177 cleaned canonical molecules, and 22,892 Tox21-free decoy candidates, furnishing all 505 agonist decoys and 395 antagonist decoys with zero matching shortfall. Agonist assays spanned 26 distinct descriptions (reporter gene, EROD, nuclear translocation, TR-FRET, and yeast systems), whereas antagonist assays spanned 12 descriptions (predominantly inhibition of TCDD-induced activation).

**External discrimination and threshold performance at `0.248`** (95% bootstrap intervals):

| Metric                                        | Tox21 Validation (`NR-AhR`) | ChEMBL Agonists vs Decoys | ChEMBL Antagonists vs Decoys |
| --------------------------------------------- | --------------------------- | ------------------------- | ---------------------------- |
| Actives                                       | 77                          | 101                       | 79                           |
| Inactives or matched decoys                   | 541                         | 505                       | 395                          |
| **ROC-AUC**                                   | 0.908 (0.876 to 0.936)      | 0.613 (0.563 to 0.659)    | 0.739 (0.683 to 0.794)       |
| **Recall at 0.248**                           | 0.701 (0.600 to 0.805)      | 0.960 (0.921 to 0.990)    | 0.924 (0.862 to 0.976)       |
| **False-positive rate at 0.248**              | 0.100 (0.076 to 0.128)      | 0.717 (0.679 to 0.756)    | 0.668 (0.620 to 0.718)       |
| Actives inside similarity domain ($\ge 0.40$) | 59.7%                       | 19.8%                     | 5.1%                         |
| Inactives or decoys inside domain             | 69.5%                       | 23.6%                     | 11.1%                        |
| Recall inside domain                          | 0.739 ($n=46$)              | 0.950 ($n=20$)            | 1.000 ($n=4$)                |
| Recall outside domain                         | 0.645 ($n=31$)              | 0.963 ($n=81$)            | 0.920 ($n=75$)               |

Conformal prediction set distribution (fraction of group):

| Group                      | `{positive}` | `{both}` | `{negative}` |
| -------------------------- | ------------ | -------- | ------------ |
| Tox21 validation actives   | 0.701        | 0.221    | 0.078        |
| Tox21 validation inactives | 0.098        | 0.161    | 0.741        |
| ChEMBL agonist actives     | 0.960        | 0.040    | 0.000        |
| Matched agonist decoys     | 0.717        | 0.184    | 0.099        |
| ChEMBL antagonist actives  | 0.924        | 0.063    | 0.013        |
| Matched antagonist decoys  | 0.668        | 0.203    | 0.129        |

![ROC curves on ChEMBL actives against matched decoys](reports/figures/10a_roc.png)

**Interpretation of 10A results.**

- _High recall is accompanied by severe decoy false positives:_ Although 96.0% of ChEMBL agonists and 92.4% of antagonists cleared the 0.248 threshold, 71.7% and 66.8% of their matched decoys cleared it as well (compared with a 10.0% false-positive rate on Tox21 validation), and `{positive}` conformal sets showed the exact same inflation.
- _Weak overall ranking:_ External ROC-AUC reached only 0.613 (0.563 to 0.659) for agonists and 0.739 (0.683 to 0.794) for antagonists, far below Tox21 test (0.872) and validation (0.908).
- _Both pre-registered expectations failed:_ Antagonists separated significantly better than agonists (non-overlapping intervals), and out-of-domain recall (0.963 and 0.920) was no lower than in-domain recall (0.950 on $n=20$ and 1.000 on $n=4$), largely because the model assigned high scores across both out-of-domain actives and matched decoys alike.

### 7.3 Distribution shift summary (descriptive only)

| Quantity                                    | Tox21 Test | ChEMBL `AhR` Actives (distinct) | Unseen Approved Drugs |
| ------------------------------------------- | ---------- | ------------------------------- | --------------------- |
| Unique molecules                            | 619        | 180                             | 1103                  |
| Median nearest-train Tanimoto similarity    | 0.4865     | 0.2909                          | 0.4516                |
| Median epistemic uncertainty                | 0.0010     | 0.0047                          | 0.0035                |
| Share inside similarity domain ($\ge 0.40$) | 0.7044     | 0.1333                          | 0.5784                |

External ChEMBL `AhR` ligands sit much farther from the Tox21 training set (only 13.3% in domain) and elicit nearly fivefold higher median ensemble disagreement than Tox21 test compounds, though without paired active/inactive error labels we cannot test whether epistemic uncertainty discriminates external errors.

### 7.4 Results: approved drugs screen (10B)

**Filtering and overlap.** ChEMBL lists 3,475 `max_phase = 4` small molecules, of which 3,311 carry structures, 3,214 pass organic cleaning, and 2,165 represent distinct canonical SMILES: **1,062 seen** (present in the 6,185 labelled Tox21 `NR-AhR` table) and **1,103 unseen**.

| Tox21 partition of seen drugs | Drugs | True `NR-AhR` actives | Agreement at 0.248 | Recall | False-positive rate | ROC-AUC |
| ----------------------------- | ----- | --------------------- | ------------------ | ------ | ------------------- | ------- |
| Train                         | 833   | 78                    | 87.9%              | 0.77   | 0.11                | 0.934   |
| Validation                    | 117   | 10                    | 83.8%              | 0.40   | 0.12                | 0.891   |
| Test                          | 112   | 9                     | 73.2%              | 0.33   | 0.23                | 0.640   |
| All seen                      | 1062  | 97                    | 85.9%              | 0.69   | 0.12                | 0.899   |

Every seen drug carries an `NR-AhR` label by construction because overlap matching was performed against the 6,185 labelled `NR-AhR` splits (excluding the 1,225 `NR-AhR`-unlabelled cleaned Tox21 compounds). Because training drugs were fitted directly, only the 112 test drugs (containing just 9 actives, ROC-AUC 0.640) represent an out-of-sample sanity check.

**Unseen approved drugs (1,103 compounds).** In total, 245 unseen drugs (22.2%) scored $\ge 0.248$ (receiving `{positive}` conformal sets, alongside 247 `{both}` and 611 `{negative}`), and 95 (8.6%) scored $\ge 0.50$. Consistent with out-of-domain score inflation, only 16.9% of in-domain unseen drugs ($n = 638$, 57.8%) scored $\ge 0.248$, compared with 29.5% of out-of-domain unseen drugs ($n = 465$).

**Top 20 highest-scoring unseen drugs.** These entries represent untested model hypotheses rather than experimental findings. Fourteen of the 20 lie outside the 0.40 similarity domain, and four pairs are near-duplicates (parent drugs alongside $^{18}\text{F}$-labelled, salt-counter-ion, or single-enantiomer entries, since deduplication used canonical SMILES and our 2D graph features omit stereochemistry). Key atoms list the three heavy-atom indices and elements with highest ensemble-mean Integrated Gradients attribution.

| Rank | Drug                | Score | Similarity | Domain | Conformal set | Key atoms        |
| ---- | ------------------- | ----- | ---------- | ------ | ------------- | ---------------- |
| 1    | flutemetamol F 18   | 0.797 | 0.264      | out    | `{positive}`  | `14:C 8:C 13:C`  |
| 2    | flutemetamol        | 0.797 | 0.264      | out    | `{positive}`  | `14:C 8:C 13:C`  |
| 3    | flortaucipir F 18   | 0.789 | 0.231      | out    | `{positive}`  | `8:C 17:C 9:C`   |
| 4    | flortaucipir        | 0.788 | 0.231      | out    | `{positive}`  | `8:C 17:C 9:C`   |
| 5    | triclabendazole     | 0.764 | 0.275      | out    | `{positive}`  | `4:C 19:C 18:C`  |
| 6    | methylene blue      | 0.758 | 0.364      | out    | `{positive}`  | `18:C 6:C 19:C`  |
| 7    | phenazopyridine     | 0.740 | 1.000      | in     | `{positive}`  | `4:C 5:N 1:C`    |
| 8    | tivozanib           | 0.735 | 0.289      | out    | `{positive}`  | `27:C 4:C 28:C`  |
| 9    | axitinib            | 0.734 | 0.259      | out    | `{positive}`  | `14:C 26:C 15:C` |
| 10   | sertaconazole       | 0.714 | 0.684      | in     | `{positive}`  | `17:C 23:C 4:C`  |
| 11   | quizartinib         | 0.711 | 0.327      | out    | `{positive}`  | `35:C 21:C 34:C` |
| 12   | duvelisib           | 0.707 | 0.241      | out    | `{positive}`  | `14:C 20:C 13:C` |
| 13   | omeprazole          | 0.699 | 0.600      | in     | `{positive}`  | `22:C 5:C 7:C`   |
| 14   | dithiazanine        | 0.698 | 0.295      | out    | `{positive}`  | `11:C 16:C 12:C` |
| 15   | dithiazanine iodide | 0.698 | 0.295      | out    | `{positive}`  | `11:C 16:C 12:C` |
| 16   | pixantrone          | 0.697 | 0.326      | out    | `{positive}`  | `13:C 12:C 14:C` |
| 17   | esomeprazole        | 0.696 | 0.600      | in     | `{positive}`  | `22:C 5:C 7:C`   |
| 18   | fruquintinib        | 0.688 | 0.333      | out    | `{positive}`  | `25:C 28:C 16:C` |
| 19   | thioguanine         | 0.686 | 0.533      | in     | `{positive}`  | `7:C 3:C 8:C`    |
| 20   | amifampridine       | 0.681 | 0.450      | in     | `{positive}`  | `6:C 1:C 5:C`    |

![Top 20 unseen approved drugs with key atoms highlighted](reports/figures/10b_top_drugs.png)

**Unverified literature sanity set.** Eight drugs written down beforehand from general knowledge as reported `AhR` activators (not verified against a formal review) scored as follows:

| Drug         | Tox21 status                         | Score | Similarity | Conformal set | Rank among unseen drugs |
| ------------ | ------------------------------------ | ----- | ---------- | ------------- | ----------------------- |
| omeprazole   | unseen                               | 0.699 | 0.60       | `{positive}`  | 13 of 1103              |
| lansoprazole | unseen                               | 0.514 | 0.61       | `{positive}`  | 87 of 1103              |
| primaquine   | unseen                               | 0.653 | 0.62       | `{positive}`  | 31 of 1103              |
| carbidopa    | unseen                               | 0.203 | 0.65       | `{both}`      | 280 of 1103             |
| leflunomide  | seen (train, label 1)                | 0.277 | 1.00       | `{positive}`  | would be 227 of 1103    |
| flutamide    | seen (train, label 0)                | 0.109 | 1.00       | `{both}`      | would be 417 of 1103    |
| nimodipine   | seen (validation, label 1)           | 0.230 | 0.58       | `{both}`      | would be 259 of 1103    |
| tranilast    | not found in `max_phase = 4` by name |       |            |               |                         |

Three of the four unseen sanity drugs scored above `0.248` (versus a 22.2% background rate), while `nimodipine` (a true Tox21 validation active) fell slightly below `0.248`; four unseen compounds are far too few for statistical inference.

### 7.5 End-to-end screening reproduction check (10C)

Running `screen_smiles` directly on the 619 raw test SMILES in `data/raw/tox21.csv` dropped zero molecules and reproduced `reports/test_pred_hybrid.csv` to floating-point noise: maximum absolute differences were `6.99e-08` for ensemble probability, `8.95e-08` across individual members, `2.95e-08` for nearest-train similarity, and `1.39e-07` for epistemic uncertainty, well below the pre-registered `1e-3` tolerance (**PASS**).

### 7.6 Post-screening frozen file check

Re-computing SHA-256 hashes across all 13 frozen model and threshold files after Stage 10 matched `reports/frozen_hashes.txt` identically (**MATCH**), confirming that external screening left all trained artefacts untouched.

---

## 8 Conclusion

On a Bemis-Murcko scaffold split of the Tox21 `NR-AhR` assay, a five-seed hybrid graph-and-descriptor ensemble ranks unseen scaffolds effectively enough to guide compound prioritisation (test ROC-AUC 0.872; 7.64 active hits in top-10 picks out of 200 versus 1.24 at random). Yet architectural complexity buys very little: the hybrid model is indistinguishable from a plain GNN and beats unweighted logistic regression on 2D descriptors only marginally and on just one of five metrics. Even more strikingly, the model's plain probability distance from 0.5 catches classification errors just as effectively as ensemble mutual information, Monte Carlo dropout, or a heteroscedastic Gaussian logit head. Class-conditional conformal sets provide explicit per-class coverage targets, but empirical coverage slips under scaffold shift (0.826 in the least similar test tercile versus 0.90 target), while Integrated Gradients and counterfactual searches illuminate internal model sensitivity without establishing single-motif chemistry claims or minimal redesign edits.

External validation on ChEMBL underscores the limits of out-of-domain deployment. Across 180 human `AhR` actives (86.7% outside the Tox21 similarity domain), discrimination against size- and ring-matched decoys fell to ROC-AUC 0.613 (agonists) and 0.739 (antagonists), and the 0.248 threshold flagged 71.7% of agonist decoys (72%) alongside 22.2% of 1,103 unseen approved drugs. Practically, a wet lab should rank candidates by plain predicted probability and test the top $k$ **only within Tox21-like chemical space**, abstaining on low-confidence predictions near 0.5 while refusing to use the score or threshold as an out-of-domain filter or docking pre-screen. These conclusions rest on 77 internal test actives, 180 external actives, and a single biological assay; full fresh-clone retraining of GPU stages (Stages 06 onwards) and formal literature verification of the chemical motif list remain future work.

---

## 9 Reproducibility

**Environment pinning lessons.**

- _NumPy 1.x and PyPI RDKit requirement:_ Recomputing RDKit descriptors under NumPy 2.4 altered `BertzCT` on 609 of 618 validation molecules (`Ipc` and `AvgIpc` on 2), and conda-forge RDKit builds shifted `BertzCT`, `NumHAcceptors`, `Ipc`, and `AvgIpc`. Pinning `tox21-qsar` to `numpy 1.26.4`, `scipy 1.13.1`, `pandas 2.2.3`, and the PyPI wheel `rdkit==2025.9.4` reproduced stored descriptors within $5\times10^{-13}$ relative difference and reproduced stored validation ensemble probabilities via `predict_smiles` within $7\times10^{-8}$.
- _MKL threading guard:_ On Windows, matrix operations crashed silently when base Anaconda's `Library\bin` preceded the environment on `PATH`; `src/config.py` sets `MKL_THREADING_LAYER=SEQUENTIAL` prior to importing NumPy, and scripts should always run inside the activated `tox21-qsar` environment.
- _Scikit-learn pickle notice:_ Loading `preprocessor.joblib` (pickled under scikit-learn 1.5.0) in 1.9.1 emits an `InconsistentVersionWarning` without affecting transformed values.
- _Hardware and stack:_ Python 3.11, PyTorch 2.11.0 (CUDA 12.8 build), PyTorch Geometric 2.8.1, and Optuna 5.1.0 running on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, CUDA 13.3 driver).

**Execution order.** Every stage lives in `stages/` with `# %%` cell markers paired via `jupytext` to `notebooks/`, executed from the repository root: `00_download` (requires Kaggle credentials), `01_inspect`, `01_clean`, `02_eda`, `03_split`, `04_features`, `05_baseline`, `06a_graphs`, `06b_gnn`, `06b2_hetero_fix`, `06c_search` (~38 min), `06d_hybrid` (~15 min for final ensembles), `07a_uq`, `07b_conformal`, `08a_xai`, `08b_xai`, `09_decision`, `11b_counterfactual`, `11c_final_test` (opened test labels once at `pre-test-freeze`), and `10_external_screen` (~8 min ChEMBL REST download, cached in git-ignored `data/external/`). Because `data/` and `models/` are git-ignored, retraining neural models on GPU produces slightly different weights and third-decimal fluctuations.

**Fresh-clone verification (Stage 12, 2026-12-13).**

- _Reproduced (`PASS` on second run):_ Executing Stages `00` to `05` top-to-bottom in a fresh git clone and newly built conda environment (live Kaggle download, no pre-existing threshold files, no patches) matched cleaned datasets, splits, and Morgan fingerprints identically, matched descriptors within `2e-15` relative error, reproduced Logistic Regression and Random Forest baselines identically, and matched stored validation ensemble predictions via `predict_smiles` within `7.1e-08` (`reports/reproducibility_check.md`). Two defects uncovered by the first fresh-clone attempt (an import-time read of `conformal_thresholds.json` in `src/config.py` and a Jupyter image-save call in `02_eda.ipynb`) were fixed before the second run.
- _Not reproduced / not re-run:_ The LightGBM baseline row differed in the fresh environment (section 4.1) and was excluded from pass criteria after the first run; GPU stages (`06a` onwards) were not retrained from scratch.

---

## References

_Bibliographic details checked against publisher metadata; domain motif lists remain to be cross-checked against a specialist AhR review._

- Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M. (2019). Optuna: a next-generation hyperparameter optimization framework. _Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining_.
- Angelopoulos, A. N., Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv preprint arXiv:2107.07511.
- Bemis, G. W., Murcko, M. A. (1996). The properties of known drugs. 1. Molecular frameworks. _Journal of Medicinal Chemistry_ 39, 2887-2893.
- Clopper, C. J., Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. _Biometrika_ 26, 404-413.
- Fey, M., Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. _ICLR 2019 Workshop on Representation Learning on Graphs and Manifolds_.
- Gal, Y., Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. _Proceedings of the 33rd International Conference on Machine Learning_.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On calibration of modern neural networks. _Proceedings of the 34th International Conference on Machine Learning_.
- Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V., Leskovec, J. (2020). Strategies for pre-training graph neural networks. _International Conference on Learning Representations_.
- Huang, R., Xia, M., Nguyen, D.-T., et al. (2016). Tox21 Challenge to build predictive models of nuclear receptor and stress response pathways as mediated by exposure to environmental chemicals and drugs. _Frontiers in Environmental Science_ 3, 85.
- Kendall, A., Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision? _Advances in Neural Information Processing Systems_ 30.
- Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. _Advances in Neural Information Processing Systems_ 30.
- Landrum, G. (2025). RDKit: open-source cheminformatics, version 2025.9.4 (PyPI wheel, as pinned here). https://www.rdkit.org
- Rogers, D., Hahn, M. (2010). Extended-connectivity fingerprints. _Journal of Chemical Information and Modeling_ 50, 742-754.
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic attribution for deep networks. _Proceedings of the 34th International Conference on Machine Learning_.
- Vovk, V., Gammerman, A., Shafer, G. (2005). _Algorithmic Learning in a Random World_. Springer.
- Wu, Z., Ramsundar, B., Feinberg, E. N., et al. (2018). MoleculeNet: a benchmark for molecular machine learning. _Chemical Science_ 9, 513-530.
- Xu, K., Hu, W., Leskovec, J., Jegelka, S. (2019). How powerful are graph neural networks? _International Conference on Learning Representations_.

---

## Appendix A: AhR substructure list for the chemistry check

Locked in `PLAN.md` and `src/config.py` prior to running attribution experiments. Compiled from general chemical knowledge without verification against a specialist literature review; any subsequent additions are post hoc.

| Motif name            | SMARTS / definition                                                                                            |
| --------------------- | -------------------------------------------------------------------------------------------------------------- |
| naphthalene           | `c1ccc2ccccc2c1`                                                                                               |
| indole                | `c1ccc2c(c1)cc[nX3]2`                                                                                          |
| benzimidazole         | `c1ccc2c(c1)nc[nX3]2`                                                                                          |
| benzothiazole         | `c1ccc2c(c1)ncs2`                                                                                              |
| quinoline             | `c1ccc2ncccc2c1`                                                                                               |
| aromatic azo          | `cN=Nc`                                                                                                        |
| flavone               | `O=c1cc(-c2ccccc2)oc2ccccc12`                                                                                  |
| fused aromatic system | atoms belonging to a system of at least 3 fused all-aromatic rings (`fused_aromatic_atoms`, algorithmic check) |

---

## Appendix B: Hyperparameters and settings

| Setting                                             | Value                                                                                                                                                                        |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------ |
| Global random seed (split, search, simulations)     | 42                                                                                                                                                                           |
| Final ensemble member seeds                         | 0, 1, 2, 3, 4                                                                                                                                                                |
| Input dimensions (atom / bond / RDKit descriptors)  | 31 / 6 / 155                                                                                                                                                                 |
| Chosen GNN hidden size, depth, dropout              | 64, 5, 0.4                                                                                                                                                                   |
| Descriptor branch hidden size                       | 128                                                                                                                                                                          |
| Hybrid fusion mode, branch dropout                  | concatenation, 0                                                                                                                                                             |
| Trainable parameters (hybrid / plain GNN)           | 99,521 / 54,849                                                                                                                                                              |
| Optimiser                                           | AdamW, learning rate 0.00049, weight decay $10^{-5}$                                                                                                                         |
| Batch size, maximum epochs, early-stopping patience | 64, 80, 10                                                                                                                                                                   |
| Early-stopping objective                            | validation NLL                                                                                                                                                               |
| Optuna search                                       | TPE sampler, seed 42, 20 trials, 2 seeds per trial                                                                                                                           |
| Optuna search space                                 | hidden $\{64, 128, 256, 512\}$; depth 2 to 5; dropout 0 to 0.4 (step 0.1); learning rate $3\times10^{-4}$ to $3\times10^{-3}$ (log)                                          |
| Simplicity selection rule                           | fewest parameters among trials within 0.005 validation NLL of the best                                                                                                       |
| Logistic regression baseline                        | $C = 0.1$, max 2,000 iterations; balanced weights (Stage 5) or unweighted (Stage 6D onwards)                                                                                 |
| Descriptor preprocessing (train-fitted)             | drop $>5\%$ missing; drop variance $<10^{-8}$ or top-value share $>99\%$; drop $                                                                                             | \text{corr} | > 0.95$; median fill; clip to the 0.5th and 99.5th training percentiles; standardise |
| Fingerprint                                         | Morgan, radius 2, 2,048 bits                                                                                                                                                 |
| Bootstrap intervals                                 | 1,000 resamples, 2.5th to 97.5th percentile, seed 42                                                                                                                         |
| Heteroscedastic Gaussian head                       | $\nu = \text{softplus}(r) + 10^{-3}$; 20 MC samples in training; 100 MC samples at inference                                                                                 |
| Monte Carlo dropout                                 | 30 stochastic passes (seed-0 hybrid, BatchNorm in eval mode)                                                                                                                 |
| Expected Calibration Error (ECE)                    | 10 equal-count probability bins                                                                                                                                              |
| Conformal prediction                                | $\alpha \in \{0.05, 0.1, 0.2\}$ evaluated over 200 half-splits; $\alpha = 0.1$ frozen on full validation                                                                     |
| Integrated Gradients                                | zero baseline, joint atom-and-descriptor path, 50 steps, trapezoid rule                                                                                                      |
| Deletion faithfulness test                          | mask $k = \max(1, \text{round}(0.2\,n))$ heavy atoms; 20 random draws; molecules with $p \ge 0.5$ and $n \ge 6$                                                              |
| Motif enrichment                                    | 1,000 within-molecule permutations; minimum 10 qualifying molecules ($\bar p \ge 0.5$) for a claim                                                                           |
| Counterfactual search                               | Level 2 expands top 20 Level-1 candidates; cutoff $\tau = 0.248$; plausibility $\ge 25\text{th}$ val percentile (0.371); 60 random low-$p$ starts ($\bar p \le 0.1$, seed 0) |
| Lab-budget simulation                               | library size 200; $k \in \{10, 20\}$; 200 pool resamples $\times$ 50 libraries; similarity cut 0.40; max 2 per scaffold                                                      |
| Stage 10A ChEMBL actives                            | target `CHEMBL3201`; types `EC50, IC50, AC50, Potency`; relation `"="`; units `nM`; active if median $\le 10,000\text{ nM}$                                                  |
| Stage 10A matched decoys                            | 5 per active; heavy atoms $\pm 3$; aromatic rings $\pm 1$; seed 0; pool of 40 random pages of 1,000 ChEMBL activities                                                        |
| Stage 10B/10C key atoms & tolerance                 | top 3 heavy atoms by ensemble-mean IG (50 steps); reproduction check max abs difference $< 10^{-3}$                                                                          |

---

## Appendix C: Cleaning log counts

**Raw inspection (7,831 rows).** 8 unparseable SMILES (aluminium compounds); 245 multi-fragment records; 546 charged species; 80 carbon-free inorganic entries; 0 raw canonical SMILES duplicates.

**Cleaning outcomes.** `ok`: 7,386; `ok_fragment_stripped`: 206; `non_organic_element`: 206; `removed_metal_fragment`: 25; `invalid`: 8; `too_small`: 0 (239 rows dropped, 7,592 retained, collapsing to **7,410 unique molecules** across 139 post-cleaning duplicate groups with 72 conflicting `(group, assay)` labels set to missing).

**Excluded elements.** Non-organic drops: Si (64), Sn (19), Hg (14), As (9), B (8), Se (6), Au (5), and rarer elements. Removed metal-containing salts prior to the $\text{BF}_4^-$ exception (43 rows): B (18), Zn (6), Fe (4), Cu (3), Cr (2), Gd (2), Ba (2), Mn (2), Ag (1), Ni (1), Sr (1), Co (1). Permitting $\text{BF}_4^-$ restored 18 ionic-liquid rows that merged into already-present organic cations without altering the unique SMILES set, and alphabetical tie-breaking on equal-sized fragments changed 0 rows.

**Labelled actives and missing entries across all 12 assays after cleaning (7,410 molecules).**

| Assay         | Actives | Missing |
| ------------- | ------- | ------- |
| NR-AR         | 298     | 562     |
| NR-AR-LBD     | 223     | 1019    |
| NR-AhR        | 746     | 1225    |
| NR-Aromatase  | 278     | 1924    |
| NR-ER         | 754     | 1559    |
| NR-ER-LBD     | 321     | 830     |
| NR-PPAR-gamma | 163     | 1311    |
| SR-ARE        | 870     | 1894    |
| SR-ATAD5      | 247     | 715     |
| SR-HSE        | 327     | 1290    |
| SR-MMP        | 871     | 1918    |
| SR-p53        | 397     | 997     |

Row-level drop records are stored in `reports/cleaning_log.csv`.

---

## Appendix D: Chronological decisions and post hoc analyses

**Key methodological decisions** (summarised from `PLAN.md`, section 6):

- **2026-12-11:** Standardised structures with RDKit, retained largest heavy-atom fragments, neutralised ionisable charges, restricted scope to organic elements (allowing $\text{BF}_4^-$ as a removed counter-ion), and merged post-cleaning duplicates with conflicting assay labels set to missing.
- **2026-12-12:** Selected `NR-AhR` as target endpoint; implemented seed-42 balanced scaffold splitting with per-molecule acyclic groups; fitted descriptor filtering, percentile clipping, and scaling strictly on train; selected Logistic Regression ($C = 0.1$) as descriptor baseline; trained neural models with unweighted BCE and validation-NLL early stopping; replaced averaged BCE with Monte Carlo probability NLL for the heteroscedastic head; added unweighted Logistic Regression as a fair calibration comparator in Stage 6D; selected the 5-seed Hybrid ensemble as primary reliability testbed; pre-registered Stage 7A/7B uncertainty and conformal protocols, Stage 8A/8B `XAI` checks and motif SMARTS, and Stage 9 budget strategies; deferred test evaluation until all modelling stages froze.
- **2026-12-13:** Pinned `numpy 1.26.4`, `scipy 1.13.1`, `pandas 2.2.3`, and PyPI `rdkit==2025.9.4` to preserve descriptor reproducibility; recomputed original validation scores via `predict_smiles` in Stage 11B; locked SHA-256 hashes of all 13 model and threshold files before running the single Stage 11C test evaluation; pre-registered Stage 10 external ChEMBL and approved-drug screening at tag `stage10-prereg`; refined word-boundary keyword matching for ChEMBL assay descriptions prior to model scoring; verified Stage 10C reproduction and post-run frozen hashes.

**Catalogue of non-pre-registered, exploratory, and post hoc items.**

| Item                                                                    | Location                                             | Classification                                                     |
| ----------------------------------------------------------------------- | ---------------------------------------------------- | ------------------------------------------------------------------ |
| Generic aromatic-atom controls for `any pattern` enrichment             | Stage 8B addendum (val), Stage 11C section 7b (test) | Post hoc                                                           |
| Absolute-attribution correlation follow-up on head-only randomisation   | Stage 8B                                             | Not pre-registered                                                 |
| Attribution seed-instability as a misclassification detector            | Stage 8B                                             | Exploratory                                                        |
| Unweighted logistic regression added as calibration comparator          | Stage 6D                                             | Added after Stage 6C revealed class-weight NLL distortion          |
| Unweighted logistic regression and oracle reference rows                | Stage 9 / Stage 11C                                  | Reference baselines (not pre-registered)                           |
| Word-start matching and antagonist precedence for ChEMBL assay keywords | Stage 10A                                            | Pre-scoring implementation fix after inspecting assay descriptions |
| Post hoc diagnostic analyses on Stage 10 external results               | Stage 10                                             | None performed                                                     |
