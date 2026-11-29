"""Analysis tools over the donor-level pseudobulk cache.

Every function returns plain JSON-serializable data so the same code backs the
MCP server (for Claude Desktop / Claude Code) and the benchmark runner.

Statistics are computed per study at the donor level. AUC is the probability
that a randomly chosen donor with a Favourable outcome has a higher value than
one with an Unfavourable outcome (0.5 = no separation). P values come from a
two-sided Mann-Whitney U test and are not corrected for multiple testing.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from . import data as D

FAV, UNFAV = "Favourable", "Unfavourable"
MASKED = "masked"


def _r(x, k=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


class Atlas:
    def __init__(self, cache_dir: Path | str | None = None, holdout: list[str] | None = None):
        cache = Path(cache_dir or os.environ.get("ICB_CACHE_DIR", D.CACHE_DIR))
        if not (cache / "pseudobulk.parquet").exists():
            raise FileNotFoundError(f"No cache in {cache}. Run `icb-agent-build` (or python -m icb_agent.data) first.")
        self.pb = pd.read_parquet(cache / "pseudobulk.parquet")
        self.groups = pd.read_parquet(cache / "groups.parquet")
        self.donors = pd.read_parquet(cache / "donors.parquet")
        env = os.environ.get("ICB_HOLDOUT_DONORS", "")
        self.holdout = set(holdout if holdout is not None else [d for d in env.split(",") if d])
        if self.holdout:  # hide outcomes of held-out donors from every tool
            for df in (self.groups, self.donors):
                df.loc[df[D.COL_DONOR].isin(self.holdout), D.COL_OUTCOME] = MASKED
        self._upper = {g.upper(): g for g in self.pb.columns}

    # ---------- helpers ----------
    def gene(self, name: str) -> str:
        g = self._upper.get(str(name).strip().upper())
        if g is None:
            raise ValueError(f"Gene '{name}' not found. Use search_genes to look up symbols.")
        return g

    def _sel(self, cell_type: str | None, timepoint: str | None, study: str | None) -> pd.Series:
        m = pd.Series(True, index=self.groups.index)
        if cell_type:
            m &= self.groups[D.COL_CELLTYPE].str.lower() == cell_type.lower()
        if timepoint:
            m &= self.groups[D.COL_TIME].str.lower() == timepoint.lower()
        if study:
            m &= self.groups[D.COL_STUDY].str.lower() == study.lower()
        return m

    @staticmethod
    def _compare(values: pd.Series, outcome: pd.Series) -> dict:
        f = values[outcome == FAV].dropna()
        u = values[outcome == UNFAV].dropna()
        out = {"n_favourable": int(len(f)), "n_unfavourable": int(len(u)),
               "mean_favourable": _r(f.mean()) if len(f) else None,
               "mean_unfavourable": _r(u.mean()) if len(u) else None, "auc": None, "p_value": None}
        if len(f) >= 2 and len(u) >= 2:
            stat, p = mannwhitneyu(f, u, alternative="two-sided")
            out["auc"] = _r(stat / (len(f) * len(u)), 3)
            out["p_value"] = _r(p, 5)
        return out

    def _per_study(self, frame: pd.DataFrame, value_col: str) -> dict:
        res = {}
        for study, sub in frame.groupby(D.COL_STUDY):
            r = self._compare(sub[value_col], sub[D.COL_OUTCOME])
            r["cancer_type"] = str(sub[D.COL_CANCER].iloc[0])
            res[str(study)] = r
        aucs = [r["auc"] for r in res.values() if r["auc"] is not None]
        return {"by_study": res, "mean_auc_across_studies": _r(np.mean(aucs), 3) if aucs else None,
                "n_studies_tested": len(aucs)}

    # ---------- tools ----------
    def list_cohorts(self) -> list[dict]:
        rows = []
        for study, d in self.donors.groupby(D.COL_STUDY):
            g = self.groups[self.groups[D.COL_STUDY] == study]
            rows.append({
                "study": str(study),
                "cancer_types": sorted(d[D.COL_CANCER].unique().tolist()),
                "n_donors": int(d[D.COL_DONOR].nunique()),
                "n_cells": int(g["n_cells"].sum()),
                "timepoints": sorted(g[D.COL_TIME].unique().tolist()),
                "outcomes": {k: int(v) for k, v in d[D.COL_OUTCOME].value_counts().items()},
                "treatments": sorted(d[D.COL_TREATMENT].unique().tolist()),
            })
        return rows

    def list_cell_types(self, study: str | None = None) -> list[dict]:
        g = self.groups[self._sel(None, None, study)]
        s = g.groupby(D.COL_CELLTYPE).agg(n_cells=("n_cells", "sum"), n_donors=(D.COL_DONOR, "nunique"))
        return [{"cell_type": k, "n_cells": int(r.n_cells), "n_donors": int(r.n_donors)}
                for k, r in s.sort_values("n_cells", ascending=False).iterrows()]

    def list_donors(self, study: str | None = None) -> list[dict]:
        d = self.donors if not study else self.donors[self.donors[D.COL_STUDY].str.lower() == study.lower()]
        cells = self.groups.groupby([D.COL_DONOR, D.COL_TIME])["n_cells"].sum().unstack(fill_value=0)
        out = []
        for _, r in d.iterrows():
            c = cells.loc[r[D.COL_DONOR]] if r[D.COL_DONOR] in cells.index else {}
            out.append({"donor_id": r[D.COL_DONOR], "study": r[D.COL_STUDY], "cancer_type": r[D.COL_CANCER],
                        "outcome": r[D.COL_OUTCOME], "treatment": r[D.COL_TREATMENT],
                        "cells_pre": int(c.get("Pre", 0)) if len(c) else 0,
                        "cells_post": int(c.get("Post", 0)) if len(c) else 0})
        return out

    def search_genes(self, query: str, limit: int = 20) -> list[str]:
        q = query.strip().upper()
        return [g for g in self.pb.columns if g.upper().startswith(q)][:limit]

    def gene_by_response(self, gene: str, cell_type: str = "Malignant", timepoint: str = "Pre",
                         study: str | None = None) -> dict:
        g = self.gene(gene)
        m = self._sel(cell_type, timepoint, study)
        frame = self.groups[m].copy()
        frame["value"] = self.pb.loc[m, g].values
        return {"gene": g, "cell_type": cell_type, "timepoint": timepoint, **self._per_study(frame, "value")}

    def score_signature(self, genes: list[str], cell_type: str = "Malignant", timepoint: str = "Pre",
                        study: str | None = None) -> dict:
        found, missing = [], []
        for x in genes:
            try:
                found.append(self.gene(x))
            except ValueError:
                missing.append(x)
        if not found:
            raise ValueError(f"None of the genes were found: {genes}")
        m = self._sel(cell_type, timepoint, study)
        frame = self.groups[m].copy()
        expr = self.pb.loc[m, found].copy()
        expr[D.COL_STUDY] = frame[D.COL_STUDY].values
        z = expr.groupby(D.COL_STUDY)[found].transform(lambda c: (c - c.mean()) / (c.std(ddof=0) or 1.0))
        frame["score"] = z.mean(axis=1).values
        return {"genes_used": found, "genes_missing": missing, "cell_type": cell_type, "timepoint": timepoint,
                **self._per_study(frame, "score")}

    def cell_type_composition(self, cell_type: str, timepoint: str = "Pre", study: str | None = None) -> dict:
        m = self._sel(None, timepoint, study)
        g = self.groups[m]
        tot = g.groupby(D.COL_DONOR)["n_cells"].sum()
        ct = g[g[D.COL_CELLTYPE].str.lower() == cell_type.lower()].groupby(D.COL_DONOR)["n_cells"].sum()
        frac = (ct.reindex(tot.index, fill_value=0) / tot).rename("fraction").reset_index()
        frame = frac.merge(self.donors, on=D.COL_DONOR, how="left")
        return {"cell_type": cell_type, "timepoint": timepoint, "value": "fraction of donor's cells",
                **self._per_study(frame, "fraction")}

    def rank_genes_by_response(self, cell_type: str = "Malignant", timepoint: str = "Pre",
                               study: str | None = None, top_n: int = 20, min_donors_per_arm: int = 3) -> dict:
        m = self._sel(cell_type, timepoint, study)
        frame = self.groups[m]
        expr = self.pb.loc[m]
        expr = expr.loc[:, (expr > 0).mean() >= 0.5]  # expressed in at least half of the groups
        aucs, used = [], []
        for st, idx in frame.groupby(D.COL_STUDY).groups.items():
            o = frame.loc[idx, D.COL_OUTCOME]
            f, u = (o == FAV).values, (o == UNFAV).values
            if f.sum() < min_donors_per_arm or u.sum() < min_donors_per_arm:
                continue
            ranks = expr.loc[idx].rank(axis=0).values
            auc = (ranks[f].sum(0) - f.sum() * (f.sum() + 1) / 2) / (f.sum() * u.sum())
            aucs.append(auc)
            used.append(str(st))
        if not aucs:
            return {"error": f"No study has >= {min_donors_per_arm} donors per outcome for this selection."}
        mean_auc = pd.Series(np.mean(aucs, axis=0), index=expr.columns)
        up = mean_auc.sort_values(ascending=False).head(top_n)
        down = mean_auc.sort_values().head(top_n)
        return {"cell_type": cell_type, "timepoint": timepoint, "studies_used": used,
                "higher_in_favourable": [{"gene": k, "mean_auc": _r(v, 3)} for k, v in up.items()],
                "higher_in_unfavourable": [{"gene": k, "mean_auc": _r(v, 3)} for k, v in down.items()]}

    def donor_profile(self, donor_id: str, genes: list[str], cell_type: str = "Malignant",
                      timepoint: str = "Pre") -> dict:
        found = [self.gene(x) for x in genes]
        m = self._sel(cell_type, timepoint, None) & (self.groups[D.COL_DONOR] == donor_id)
        if not m.any():
            return {"donor_id": donor_id, "error": "No cells for this donor, cell type and timepoint."}
        row = self.pb.loc[m, found].iloc[0]
        g = self.groups[m].iloc[0]
        return {"donor_id": donor_id, "study": g[D.COL_STUDY], "outcome": g[D.COL_OUTCOME],
                "n_cells": int(g["n_cells"]), "expression": {k: _r(v) for k, v in row.items()}}


@lru_cache(maxsize=1)
def get_atlas() -> Atlas:
    return Atlas()
