# Reliable QSAR on Tox21 NR-AhR

This project looks at a practical question in molecular machine learning: if you only have budget to test 10 or 20 compounds in the wet lab, do extra "trust" methods (deep ensembles, MC dropout, heteroscedastic heads, conformal prediction, atom attributions, and counterfactual edits) actually help you pick better candidates than a model's plain predicted probability?

I tested this on the Aryl Hydrocarbon Receptor (`NR-AhR`) assay from Tox21 (6,185 organic molecules, 746 actives) using an 80/10/10 Bemis-Murcko scaffold split. All model selection and thresholds were locked on validation before running the held-out test set once, followed by an external check on human AhR ligands and approved drugs from ChEMBL. Throughout the repo, "active" refers strictly to activity in the Tox21 `NR-AhR` in vitro assay rather than clinical toxicity.

The full write-up, equations, and tables are in [report.md](report.md).

## Main findings

On unseen test scaffolds, all three model families landed in roughly the same range: Logistic Regression on 155 RDKit 2D descriptors reached 0.846 ROC-AUC, the 5-seed Hybrid (`GINE` + descriptors) ensemble reached 0.872, and the plain `GINE` graph network reached 0.876. Standard 2D descriptors already carry most of the `NR-AhR` signal on a dataset of this size.

Across the reliability experiments:
- Plain distance from the 0.5 boundary caught wrong test predictions (0.823 error-detection ROC-AUC) just as well as ensemble disagreement, MC dropout, and a heteroscedastic logit head. Setting aside the 20% most ambiguous predictions cut test error from 0.099 to 0.057.
- Class-conditional conformal sets calibrated to 90% on validation slipped to 85.7% coverage on test actives, and down to 82.6% overall on the third of test molecules least similar to the training set.
- Integrated Gradients passed completeness and atom-deletion checks, but highlighted flat aromatic rings identically in false positives and true positives. Plausible 1- to 2-step counterfactual flips only worked for 7 of 41 predicted actives and usually required changing the core functional group.

![Test ROC and Precision-Recall curves](reports/figures/11c_roc_pr.png)

## Can this model screen for new AhR molecules?

It depends on what your compound library looks like.

For industrial, environmental, or other small molecules chemically similar to Tox21 (Tanimoto similarity >= 0.40 to the training set, checked automatically in [src/predict.py](src/predict.py)), ranking by predicted probability works well. In simulated screening of 200-compound pools on unseen test scaffolds, testing the top 10 scored molecules found 7.64 true actives on average compared with 1.24 by random choice. Do not use conformal `{negative}` labels to discard compounds if missing hits matters, as that skipped 14.3% (about 1 in 7) of real test actives.

For discovering novel drug-like AhR ligands, this frozen Tox21 model is not reliable. When tested on external ChEMBL medicinal chemistry (where 86.7% of actives sat below 0.40 similarity), separation against size- and ring-matched decoys dropped to 0.613 ROC-AUC for agonists and 0.739 for antagonists, and the 0.248 cutoff flagged 67% to 72% of decoys as false positives. Screening drug-discovery libraries would require retraining on combined Tox21 and ChEMBL data with verified drug-like inactives.

![External ChEMBL ROC curves against matched decoys](reports/figures/10a_roc.png)

## Setup and usage

```bash
conda env create -f environment.yml   # pins numpy 1.26.4 and PyPI rdkit==2025.9.4
conda activate tox21-qsar

python stages/00_download.py          # requires Kaggle login (kagglehub)
python stages/01_inspect.py
python stages/01_clean.py             # run remaining stages in order; see report.md section 9
```

Once trained weights are saved under `models/`, [src/screen.py](src/screen.py) scores custom SMILES lists and outputs ensemble probabilities, conformal sets, nearest-train Tanimoto similarity, and top-3 attributed atoms.

## Project layout

```text
README.md, report.md   Overview and full technical report
src/                   Cleaning, descriptors, graphs, models, UQ, XAI, screen.py
stages/, notebooks/    Stage scripts (# %%) and paired Jupyter notebooks
reports/figures/       Evaluation and screening plots
data/, models/         Datasets and checkpoints (git-ignored)
```

## Licence

Code is MIT licensed ([LICENSE](LICENSE)). Datasets and model weights are not tracked in git; scripts pull data from MoleculeNet Tox21 (`kagglehub`) and the ChEMBL REST API (CC BY-SA 3.0).
