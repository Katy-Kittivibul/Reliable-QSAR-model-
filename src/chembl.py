"""ChEMBL REST API download with a cache in data/external/ (Stage 10)."""
import json
import re
import time

import numpy as np
import requests

from src import config


def _get(url, params=None, tries=4):
    for attempt in range(tries):
        try:
            response = requests.get(url, params=params, timeout=90)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def release():
    """ChEMBL release name and date."""
    status = _get(f"{config.CHEMBL_API}/status.json")
    return status["chembl_db_version"], status["chembl_release_date"]


def fetch_all(endpoint, params, cache_name, key):
    """All records of a ChEMBL list endpoint (pages of 1000), cached as JSON in data/external/."""
    path = config.DATA_EXTERNAL / f"{cache_name}.json"
    if path.exists():
        return json.load(open(path))
    config.DATA_EXTERNAL.mkdir(parents=True, exist_ok=True)
    records, url, query = [], f"{config.CHEMBL_API}/{endpoint}.json", {**params, "limit": 1000}
    while url:
        page = _get(url, query)
        records += page[key]
        url = "https://www.ebi.ac.uk" + page["page_meta"]["next"] if page["page_meta"]["next"] else None
        query = None
    json.dump(records, open(path, "w"))
    return records


def sample_activity_pool(n_pages, seed):
    """Random pages (1000 activities each) of ChEMBL activities with a measured potency (pchembl value), any target.
    Pages are cached one by one, so an interrupted download resumes. Returns a list of activity records."""
    total = _get(f"{config.CHEMBL_API}/activity.json", {"pchembl_value__isnull": "false", "limit": 1})["page_meta"]["total_count"]
    offsets = sorted(int(o) * 1000 for o in np.random.default_rng(seed).choice(total // 1000, n_pages, replace=False))
    folder, records = config.DATA_EXTERNAL / "decoy_pool", []
    folder.mkdir(parents=True, exist_ok=True)
    for offset in offsets:
        path = folder / f"page_{offset}.json"
        if not path.exists():
            page = _get(f"{config.CHEMBL_API}/activity.json", {"pchembl_value__isnull": "false", "limit": 1000, "offset": offset,
                                                                "only": "molecule_chembl_id,canonical_smiles,target_chembl_id"})
            json.dump(page["activities"], open(path, "w"))
        records += json.load(open(path))
    return records


def assay_group(description):
    """'agonist', 'antagonist' or 'unclear' from keywords (rules in config). Keywords match at the start of a word.
    Antagonist words win when both kinds appear (e.g. 'inhibition of TCDD-induced receptor activation')."""
    text = (description or "").lower()
    has = lambda words: any(re.search(r"\b" + re.escape(w), text) for w in words)
    return "antagonist" if has(config.ANTAGONIST_KEYWORDS) else "agonist" if has(config.AGONIST_KEYWORDS) else "unclear"
