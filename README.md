# Tox21 Reliable QSAR: Which Molecular Predictions Can We Trust?

When screening chemicals for biological activity, testing everything in a wet lab is too expensive. Deep learning models are often paired with uncertainty heads, ensembles, conformal prediction sets, atom heatmaps, and counterfactual edits to help scientists decide which predictions to trust. This study tests whether those tools genuinely add value over plain predicted probability on the **Tox21 Aryl Hydrocarbon Receptor (`NR-AhR`)** assay, and whether the model holds up on external drug-like chemistry.

> Full methods, equations, tables, reproducibility results, and limitations are in **[report.md](report.md)**. Throughout this project, *"active"* means activity in the Tox21 `NR-AhR` in vitro assay, not clinical or human toxicity.

---

## What We Tested

- **Strict anti-leakage data split:** `6,185` standardised organic molecules (`746` actives, `12.1%`) grouped into an `80/10/10` Bemis-Murcko **scaffold split** (`4,948` train, `618` validation, `619` test; `77` actives each in validation and test). All tuning and thresholds were frozen before opening the test set once (`pre-test-freeze`), followed by a pre-registered external screen on **ChEMBL** `AhR` ligands and approved drugs (`stage10-prereg`).
- **Models:** Classical baselines (Logistic Regression, Random Forest, LightGBM on `155` RDKit 2D descriptors), a `GINE` graph neural network, and a 5-seed **Hybrid (`GINE` + descriptors) ensemble**.
- **Reliability tools:** Deep-ensemble mutual information, MC dropout, a heteroscedastic Gaussian logit head, class-conditional conformal prediction (`90%` target), Integrated Gradients (`XAI`), 1- to 2-step counterfactual edits, and simulated wet-lab budget selection.

---

## Key Messages

1. **Simple 2D descriptors already capture most of the signal:** On unseen test scaffolds, all three model families performed in a narrow range: Logistic Regression (`0.846` ROC-AUC), the 5-seed Hybrid ensemble (`0.872`), and the plain `GINE` ensemble (`0.876`). Graph message passing added little over well-regularised descriptors.
2. **Plain probability catches errors as well as complex uncertainty methods:** Predictions near `0.5` are where mistakes happen. Using simple distance from `0.5` spotted wrong test predictions (`0.823` ROC-AUC) and cut classification error nearly in half (`0.099` to `0.057` when abstaining on the `20%` most uncertain molecules), matching or beating ensemble disagreement, MC dropout, and the heteroscedastic head.
3. **Conformal guarantees weaken under scaffold shift:** Class-conditional conformal sets calibrated to `90%` on validation covered `85.7%` of test actives, and overall coverage fell to `82.6%` on the third of test molecules least similar to the training set.
4. **Explanations reflect the model, not the biology:** Integrated Gradients passed mathematical faithfulness checks, yet highlighted flat aromatic cores identically in false positives and true positives, while plausible counterfactual flips succeeded for only `7` of `41` predicted actives via major core changes.

![Test ROC and Precision-Recall curves](reports/figures/11c_roc_pr.png)

---

## Can This Model Screen for New AhR Molecules?

- **Yes, for Tox21-like small molecules (industrial, environmental, or similar organic scaffolds):** Use predicted probability to **rank** candidates and test the top-$k$, checking Tanimoto similarity in [src/predict.py](src/predict.py) (`>= 0.40` is in-domain). Picking the top `10` compounds out of `200` found **`7.64` actives on average versus `1.24` at random** (over sixfold enrichment). Avoid using conformal `{negative}` labels to discard compounds if missing hits is costly (`14.3%` of real test actives were missed).
- **No, for discovering novel drug-like ligands:** On external ChEMBL medicinal chemistry (`86.7%` outside the `0.40` similarity domain), separation against size- and ring-matched decoys dropped to **`0.613` ROC-AUC** (agonists) and **`0.739`** (antagonists), and the `0.248` cutoff flagged **`67% to 72%` of decoys** as false positives. Discovering novel drug-like `AhR` modulators would require retraining on combined Tox21 and ChEMBL data with verified drug-like inactives.

![External ChEMBL ROC curves against matched decoys](reports/figures/10a_roc.png)

---

## Quick Start

```bash
conda env create -f environment.yml   # pins numpy 1.26.4 and PyPI rdkit==2025.9.4
conda activate tox21-qsar

python stages/00_download.py          # requires Kaggle login (kagglehub)
python stages/01_inspect.py
python stages/01_clean.py             # continue in stage order; see report.md section 9
```

Once trained weights are in `models/`, run [src/screen.py](src/screen.py) to score custom SMILES with cleaning, conformal sets, Tanimoto similarity flags, and top-3 attributed atoms.

## Repository Map

```text
README.md, report.md  Key overview (this page) and full technical paper
src/                  Core modules (cleaning, features, graphs, models, UQ, XAI, screen.py)
stages/, notebooks/   Executable stage scripts (# %%) and paired Jupyter notebooks
reports/figures/      Generated evaluation and screening plots
data/, models/        Datasets and model weights (git-ignored; generated by stages/)
```

## Licences

Source code is released under the MIT licence ([LICENSE](LICENSE)). Raw and derived datasets and model weights are not redistributed in git; scripts fetch data from Tox21 (MoleculeNet via `kagglehub`) and the ChEMBL REST API (**CC BY-SA 3.0**).
