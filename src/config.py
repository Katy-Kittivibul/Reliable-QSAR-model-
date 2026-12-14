"""Paths and constants for the whole project."""
import os
from pathlib import Path

# numpy matrix operations crash in the tox21-qsar environment with the default MKL threading layer (set before numpy loads)
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

RAW_CSV = DATA_RAW / "tox21.csv"

SEED = 42

# The 12 Tox21 assays: 7 nuclear receptor (NR) and 5 stress response (SR)
TASKS = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]

# Stage 1B: cleaning
PROCESSED_CSV = DATA_PROCESSED / "tox21_clean.csv"
REPORTS = ROOT / "reports"
CLEANING_LOG = REPORTS / "cleaning_log.csv"

# Elements allowed in a removed fragment (salts, counter-ions)
SALT_ELEMENTS = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Na", "K", "Li", "Ca", "Mg"}
# Counter-ions allowed as removed fragments even though they hold other elements (BF4-)
ALLOWED_REMOVED_FRAGMENTS = {"F[B-](F)(F)F"}
# Elements allowed in the kept molecule (H covers explicit hydrogens and isotopes)
ORGANIC_ELEMENTS = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
MIN_HEAVY_ATOMS = 2

# Stage 2: EDA
TARGET = "NR-AhR"
TARGET_CSV = DATA_PROCESSED / "tox21_target.csv"
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
TARGET_TABLE = REPORTS / "target_table.csv"
LIPINSKI = {"MW": 500, "logP": 5, "HBD": 5, "HBA": 10}

# Stage 4: features
MODELS_DIR = ROOT / "models"
PREPROCESSOR = MODELS_DIR / "preprocessor.joblib"
DESCRIPTORS_RAW_CSV = DATA_PROCESSED / "descriptors_raw.csv"
DESCRIPTORS_SCALED_CSV = DATA_PROCESSED / "descriptors_scaled.csv"
MORGAN_NPZ = DATA_PROCESSED / "morgan.npz"
MAX_NAN_SHARE = 0.05
MIN_VARIANCE = 1e-8
MAX_SAME_VALUE_SHARE = 0.99
MAX_CORRELATION = 0.95
CLIP_PERCENTILES = (0.5, 99.5)

# Stage 3: split
SPLIT_CSV = DATA_PROCESSED / "split.csv"

# Stage 5: baseline (tuned on validation only)
TRIALS_CSV = REPORTS / "trials.csv"
BASELINE_TABLE = REPORTS / "baseline_table.csv"
BASELINE_MODEL = MODELS_DIR / "baseline_descriptors.joblib"
VAL_PRED_BASELINE = REPORTS / "val_pred_baseline.csv"
FINAL_SEEDS = [0, 1, 2, 3, 4]
N_BOOTSTRAP = 1000

# Stage 6A: graphs
def graphs_path(split):
    return DATA_PROCESSED / f"graphs_{split}.pt"

# Stage 6B: GNN (start values from PLAN section 3b, not tuned)
GNN_DEFAULTS = {"hidden": 256, "depth": 3, "dropout": 0.1}
TRAIN_DEFAULTS = {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 64, "max_epochs": 100, "patience": 15}
VAL_PRED_GNN = REPORTS / "val_pred_gnn.csv"
VAL_PRED_GNN_HETERO = REPORTS / "val_pred_gnn_hetero.csv"
GNN_WEIGHTS = MODELS_DIR / f"gnn_seed{SEED}.pt"

# Stage 6C: GNN search (rules fixed before results)
SEARCH_DB = REPORTS / "optuna_gnn.db"
N_TRIALS = 20
SEARCH_SEEDS = [0, 1]
SEARCH_TRAIN = {"batch_size": 64, "weight_decay": 1e-5, "max_epochs": 80, "patience": 10}
SIMPLICITY_MARGIN = 0.005  # NLL

# Stage 6D: hybrid (rules fixed before results)
GNN_CHOSEN = {"hidden": 64, "depth": 5, "dropout": 0.4, "lr": 0.00049}  # from the 6C simplicity rule
HYBRID_FUSIONS = ["concat", "gated"]  # simplicity order: first is simpler
HYBRID_BRANCH_DROPOUTS = [0.0, 0.1, 0.2]
HYBRID_DESC_HIDDEN = 128
VAL_PRED_BASELINE_UNWEIGHTED = REPORTS / "val_pred_baseline_unweighted.csv"
GNN_FINAL_PLAIN_PRED = REPORTS / "val_pred_gnn_final_plain_seed{seed}.csv"
HYBRID_WEIGHTS = MODELS_DIR / "hybrid_final_seed{seed}.pt"
HYBRID_PRED = REPORTS / "val_pred_hybrid_final_seed{seed}.csv"

# Stage 7A: uncertainty (validation only)
HYBRID_CHOSEN = {"fusion": "concat", "branch_dropout": 0.0}
GNN_FINAL_HETERO_PRED = REPORTS / "val_pred_gnn_final_hetero_seed{seed}.csv"
MC_PASSES = 30
UQ_CV_FOLDS = 5
SIMILARITY_BINS = 3

# Stage 7B: conformal prediction
CONFORMAL_ALPHAS = [0.05, 0.1, 0.2]
CONFORMAL_REPEATS = 200
CONFORMAL_THRESHOLDS = MODELS_DIR / "conformal_thresholds.json"

# Stage 8A: explainability (validation only, seed-0 hybrid)
XAI_SEED = 0
IG_STEPS = 50
IG_STEPS_RETRY = 200
COMPLETENESS_MAX_MEDIAN_ERROR = 0.05
DELETION_FRACTION = 0.2
DELETION_MIN_ATOMS = 6
DELETION_RANDOM_DRAWS = 20
XAI_ATOM_SCORES = REPORTS / "xai_atom_scores_seed0.csv"
# Top 15 descriptors by |AUC - 0.5| against NR-AhR, Stage 4 (train only)
STAGE4_TOP_DESCRIPTORS = ["FractionCSP3", "NumAromaticRings", "NumAromaticCarbocycles", "VSA_EState6", "SMR_VSA5",
                          "SlogP_VSA6", "SMR_VSA7", "HallKierAlpha", "RingCount", "VSA_EState4", "BertzCT",
                          "SMR_VSA10", "SlogP_VSA5", "Kappa3", "VSA_EState8"]

# Stage 8B: stability and chemistry check (pattern list pre-registered in PLAN, do not change after results)
AHR_PATTERNS = {
    "naphthalene": "c1ccc2ccccc2c1",
    "indole": "c1ccc2c(c1)cc[nX3]2",
    "benzimidazole": "c1ccc2c(c1)nc[nX3]2",
    "benzothiazole": "c1ccc2c(c1)ncs2",
    "quinoline": "c1ccc2ncccc2c1",
    "aromatic azo": "cN=Nc",
    "flavone": "O=c1cc(-c2ccccc2)oc2ccccc12",
}
FUSED_AROMATIC_NAME = "fused aromatic (3+ rings)"
FUSED_AROMATIC_MIN_RINGS = 3
STABILITY_MIN_ATOMS = 6
ENRICHMENT_PERMUTATIONS = 1000
MIN_QUALIFYING = 10
XAI_ATOM_SCORES_ENSEMBLE = REPORTS / "xai_atom_scores_ensemble.csv"

# Stage 9: lab decision simulation (all values pre-registered in PLAN, not tuned)
LIBRARY_SIZE = 200
BUDGETS = [10, 20]
DECISION_BOOTSTRAPS = 200
LIBRARIES_PER_BOOTSTRAP = 50
SIMILARITY_MIN = 0.40
MAX_PER_SCAFFOLD = 2
CONFORMAL_ALPHA_DECISION = 0.1
UNWEIGHTED_LR_C = 0.1

# Stage 11B: counterfactuals (validation only; settings pre-registered in PLAN, not tuned)
import json  # noqa: E402


def get_conformal_thresholds():
    """Saved conformal thresholds (written by Stage 7B). Read when called, not at import, so Stages 0 to 5 work without it."""
    if not CONFORMAL_THRESHOLDS.exists():
        raise FileNotFoundError(f"{CONFORMAL_THRESHOLDS} is missing. It is written by Stage 7B (stages/07b_conformal.py) "
                                "and is not tracked in git; copy it from the original models/ folder or re-run Stage 7B.")
    with open(CONFORMAL_THRESHOLDS) as f:
        return json.load(f)["thresholds"]


def get_decision_t():
    """Class-conditional conformal negative threshold, alpha 0.1 (0.248)."""
    return get_conformal_thresholds()["class-conditional_alpha0.1"]["negative"]


CF_LEVEL1_KEEP = 20
CF_N_RANDOM_NEGATIVES = 60
CF_NEGATIVE_MAX_P = 0.1
CF_ACTIVE_MIN_P = 0.5
CF_PLAUSIBLE_PERCENTILE = 25
CF_TOP_ATOMS = 3
CF_SWAPS = [("C", "N"), ("N", "C"), ("O", "S"), ("S", "O"), ("F", "Cl"), ("Cl", "F"), ("Cl", "Br"), ("Br", "Cl")]
CF_ADD_GROUPS = ["F", "Cl", "C", "O", "N"]  # F, Cl, CH3, OH, NH2 (hydrogens are implicit)
PREDICT_CHECK_TOLERANCE = 1e-3
COUNTERFACTUALS_CSV = REPORTS / "counterfactuals_val.csv"
CF_CANDIDATES_CSV = REPORTS / "counterfactual_candidates_val.csv"

# Stage 11C: final test evaluation (frozen; settings pre-registered in PLAN)
FROZEN_HASHES = REPORTS / "frozen_hashes.txt"
FROZEN_FILES = ([f"models/hybrid_final_seed{s}.pt" for s in FINAL_SEEDS] + [f"models/gnn_final_plain_seed{s}.pt" for s in FINAL_SEEDS]
                + ["models/baseline_descriptors.joblib", "models/preprocessor.joblib", "models/conformal_thresholds.json"])
TEST_PRED_HYBRID = REPORTS / "test_pred_hybrid.csv"
KEEP_CONFIDENT = 0.8

# Stage 10: external screening (all settings pre-registered in PLAN, tag stage10-prereg; nothing tuned on Stage 10 results)
DATA_EXTERNAL = ROOT / "data" / "external"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
AHR_TARGET_ID = "CHEMBL3201"  # human aryl hydrocarbon receptor (found by target search, Stage 10A)
CHEMBL_ACTIVITY_TYPES = ["EC50", "IC50", "AC50", "Potency"]
CHEMBL_ACTIVE_NM = 10000
AGONIST_KEYWORDS = ["agonist", "activation", "induction"]
ANTAGONIST_KEYWORDS = ["antagonist", "inhibition", "inhibitor"]
DECOYS_PER_ACTIVE = 5
DECOY_HEAVY_ATOM_TOLERANCE = 3
DECOY_AROMATIC_RING_TOLERANCE = 1
DECOY_SEED = 0
SANITY_DRUGS = ["omeprazole", "lansoprazole", "leflunomide", "flutamide", "tranilast", "carbidopa", "primaquine", "nimodipine"]
KEY_ATOMS = 3
SCREEN_CHECK_TOLERANCE = 1e-3
CHEMBL_AHR_SCREEN = REPORTS / "chembl_ahr_screen.csv"
DRUG_SCREEN = REPORTS / "drug_screen.csv"
DECOY_POOL_PAGES = 40  # random pages of 1000 ChEMBL activities (download size only; matching rules are those above)
# Keywords match at the start of a word (so "antagonist" does not count as "agonist"). A description with antagonist words is
# "antagonist" even if it also names an agonist word ("inhibition of TCDD-induced receptor activation"). No keyword: "unclear".
# Both clarifications were made after seeing assay descriptions only, before any model score (first version matched substrings).
