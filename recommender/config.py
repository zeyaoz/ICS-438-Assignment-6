import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ML25M_DIR = RAW_DIR / "ml-25m"

ML25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
ML25M_MD5 = "6b51fb2759a8657d3bfcbfc42b592ada"

SEED = 42
RATING_MIN = 0.5
RATING_MAX = 5.0
LIKE_THRESHOLD = 4.0
TOP_K = 10
N_VAL_USERS = 10_000
N_TEST_USERS = 10_000
HOLDOUT_FRAC = 0.2
SAMPLE_USERS = 6_000

BIAS_PARAMS = {"reg": 5.0}
MF_PARAMS = {"n_factors": 256, "lr": 0.02, "reg": 0.03}
RANKING_PARAMS = {"popularity_weight": 0.5, "min_support": 200}


def processed_dir(variant="full"):
    return ROOT / "data" / "processed" / variant


def artifacts_dir(variant="full"):
    return ROOT / "artifacts" / variant


def figures_dir(variant="full"):
    return ROOT / "report" / "figures" if variant == "full" else artifacts_dir(variant) / "figures"


def best_params(variant="full"):
    params = {"bias": BIAS_PARAMS, "mf": MF_PARAMS, "ranking": RANKING_PARAMS}
    path = artifacts_dir(variant) / "best_params.json"
    if path.exists():
        params.update(json.loads(path.read_text()))
    return params
