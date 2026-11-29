"""Synthetic atlas with the same obs/var schema as the CELLxGENE ICB dataset."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from icb_agent import data as D

GENES = ["B2M", "HLA-A", "HLA-B", "HLA-C", "CD274", "JAK1", "STAT1", "IRF1", "CXCL9", "CXCL10", "IDO1",
         "HLA-DRA", "CD8A", "GZMB", "MKI67", "ACTB"] + [f"GENE{i}" for i in range(20)]
STUDIES = {"Yost": ("BCC", "anti-PD-1"), "Bassez": ("BRCA", "anti-PD-1"), "SadeFeldman": ("SKCM", "anti-PD-1")}
CELLTYPES = ["Malignant", "CD8_T_cell", "B_cell", "Myeloid"]


@pytest.fixture(scope="session")
def cache_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    rows, X = [], []
    d = 0
    for study, (cancer, tx) in STUDIES.items():
        for k in range(10):
            donor = f"{study}_P{k}"
            fav = k % 2 == 0
            outcome = "Favourable" if fav else "Unfavourable"
            for time in ("Pre", "Post"):
                for ct in CELLTYPES:
                    n = int(rng.integers(5, 15)) + (8 if ct == "B_cell" and fav else 0)
                    for _ in range(n):
                        rows.append({D.COL_DONOR: donor, D.COL_TIME: time, D.COL_CELLTYPE: ct, D.COL_STUDY: study,
                                     D.COL_CANCER: cancer, D.COL_OUTCOME: outcome, D.COL_TREATMENT: tx})
                        x = rng.poisson(1.0, len(GENES)).astype(np.float32)
                        if ct == "Malignant" and fav:
                            x[:4] += 3  # MHC-I higher in responders
                        X.append(x)
            d += 1
    obs = pd.DataFrame(rows).astype("category")
    obs.index = [f"c{i}" for i in range(len(obs))]
    var = pd.DataFrame({"feature_name": GENES}, index=[f"ENSG{i:011d}" for i in range(len(GENES))])
    a = ad.AnnData(sp.csr_matrix(np.vstack(X)), obs=obs, var=var)
    tmp = tmp_path_factory.mktemp("atlas")
    a.write_h5ad(tmp / "toy.h5ad")
    D.build_cache(tmp / "toy.h5ad", tmp / "cache", chunk=500)
    return tmp / "cache"
