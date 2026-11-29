"""Download the ICB single-cell atlas from CZ CELLxGENE and build a donor-level pseudobulk cache.

The atlas (Gondal et al., Scientific Data 2025) is one harmonized H5AD of
355,941 cells from 8 immune checkpoint blockade (ICB) studies. Patient data are
not redistributed here: `download()` fetches the file from CELLxGENE.

All analyses in this package work at the *donor* level (one value per donor,
timepoint and cell type), because cells from one patient are not independent.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

COLLECTION_ID = "61e422dd-c9cd-460e-9b91-72d9517348ef"
DATASET_ID = "7b20c613-9add-43d1-87e9-defd3d9b9f8c"
H5AD_URL = "https://datasets.cellxgene.cziscience.com/c1d02236-6709-4feb-b7d6-30e2a203e8d1.h5ad"

DATA_DIR = Path(os.environ.get("ICB_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
H5AD_PATH = DATA_DIR / "icb_atlas.h5ad"
CACHE_DIR = DATA_DIR / "cache"

# obs columns in the CELLxGENE object (see README "Data model")
COL_DONOR = "donor_id"
COL_TIME = "pre_post"                  # "Pre" / "Post"
COL_CELLTYPE = "author_cell_type_update"
COL_STUDY = "Study_name"
COL_CANCER = "Cancer_type_update"
COL_OUTCOME = "Combined_outcome"       # "Favourable" / "Unfavourable" / "UT" / "n/a"
COL_TREATMENT = "Treatment.or.Mode.of.Action"
GROUP_COLS = [COL_DONOR, COL_TIME, COL_CELLTYPE]
DONOR_COLS = [COL_DONOR, COL_STUDY, COL_CANCER, COL_OUTCOME, COL_TREATMENT]


def download(url: str = H5AD_URL, dest: Path = H5AD_PATH) -> Path:
    """Download the atlas H5AD (about 3 GB) unless it is already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already downloaded: {dest}")
        return dest
    tmp = dest.with_suffix(".part")

    def hook(blocks, bs, total):
        if total > 0:
            done = min(blocks * bs, total)
            sys.stdout.write(f"\rDownloading {done / 1e9:.2f} / {total / 1e9:.2f} GB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, hook)
    tmp.rename(dest)
    print(f"\nSaved {dest}")
    return dest


def _gene_symbols(var: pd.DataFrame) -> pd.Index:
    """CELLxGENE indexes genes by Ensembl ID; use `feature_name` symbols when present."""
    if "feature_name" in var.columns:
        names = var["feature_name"].astype(str)
    else:
        names = pd.Series(var.index.astype(str), index=var.index)
    return pd.Index(names.values)


def build_cache(h5ad: Path = H5AD_PATH, cache_dir: Path = CACHE_DIR, chunk: int = 20000) -> Path:
    """Average expression per (donor, timepoint, cell type) and write parquet files.

    Writes:
      pseudobulk.parquet  rows = groups, columns = gene symbols (mean of X)
      groups.parquet      group keys, n_cells and donor metadata
      donors.parquet      one row per donor: study, cancer type, outcome, treatment
    """
    import anndata as ad

    cache_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(h5ad, backed="r")
    obs = adata.obs
    missing = [c for c in GROUP_COLS + DONOR_COLS if c not in obs.columns]
    if missing:
        raise KeyError(f"Expected obs columns not found: {missing}. Available: {list(obs.columns)}")

    keys = obs[GROUP_COLS].astype(str)
    gid, uniques = pd.factorize(keys.apply(lambda r: "\x1f".join(r), axis=1))
    n_groups, n_genes = len(uniques), adata.n_vars
    sums = np.zeros((n_groups, n_genes), dtype=np.float64)
    counts = np.bincount(gid, minlength=n_groups)

    for start in range(0, adata.n_obs, chunk):
        stop = min(start + chunk, adata.n_obs)
        X = adata.X[start:stop]
        X = X if sp.issparse(X) else sp.csr_matrix(X)
        g = gid[start:stop]
        ind = sp.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(n_groups, len(g)))
        sums += (ind @ X).toarray()
        print(f"\rAggregated {stop:,}/{adata.n_obs:,} cells", end="")
    print()

    means = sums / counts[:, None]
    genes = _gene_symbols(adata.var)
    pb = pd.DataFrame(means.astype(np.float32), columns=genes)
    pb = pb.loc[:, ~pb.columns.duplicated()]

    groups = pd.DataFrame([u.split("\x1f") for u in uniques], columns=GROUP_COLS)
    groups["n_cells"] = counts
    donors = obs[DONOR_COLS].astype(str).drop_duplicates(COL_DONOR).reset_index(drop=True)
    groups = groups.merge(donors, on=COL_DONOR, how="left")

    pb.to_parquet(cache_dir / "pseudobulk.parquet")
    groups.to_parquet(cache_dir / "groups.parquet")
    donors.to_parquet(cache_dir / "donors.parquet")
    print(f"Cache written to {cache_dir} ({n_groups} groups x {pb.shape[1]} genes)")
    return cache_dir


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Download the ICB atlas and build the pseudobulk cache")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--h5ad", type=Path, default=H5AD_PATH)
    a = p.parse_args()
    if not a.skip_download:
        download(dest=a.h5ad)
    build_cache(a.h5ad)


if __name__ == "__main__":
    main()
