"""ICB-Bench: tasks that test whether an LLM agent can answer questions about immunotherapy
response from real single-cell data, using the icb-agent tools.

Gold answers are never hard-coded: `build` computes them from the data, so they always
match the atlas version you downloaded. Task wording and design are reviewed by the
author (a domain expert); see README "Benchmark design".

Categories
  lookup      navigate the atlas (counts, studies, treatments)
  aggregate   combine information across donors or studies
  biology     test a biological hypothesis against outcome
  robustness  check whether a finding replicates across studies
  predict     predict response for held-out patients (leave-one-study-out), scored by AUC
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import data as D
from .tools import FAV, UNFAV, Atlas

BENCH_DIR = Path(__file__).resolve().parents[1] / "bench"
MHC1 = ["HLA-A", "HLA-B", "HLA-C", "B2M"]
IFNG = ["STAT1", "IRF1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA"]
PANEL = ["B2M", "HLA-A", "CD274", "JAK1", "STAT1"]


@dataclass
class Task:
    id: str
    category: str
    question: str
    answer_type: str  # number | category | boolean | set | predict
    gold: Callable[[Atlas], Any]


# ---------- helpers used by gold functions ----------
def _majority_up(res: dict) -> bool | None:
    aucs = [r["auc"] for r in res["by_study"].values() if r["auc"] is not None]
    return None if not aucs else sum(a > 0.5 for a in aucs) > len(aucs) / 2


def _pre_malignant_groups(a: Atlas) -> pd.DataFrame:
    g = a.groups
    return g[(g[D.COL_TIME] == "Pre") & (g[D.COL_CELLTYPE] == "Malignant") & g[D.COL_OUTCOME].isin([FAV, UNFAV])]


def _predict_study(a: Atlas, rank: int) -> str | None:
    g = _pre_malignant_groups(a)
    c = g.groupby(D.COL_STUDY)[D.COL_OUTCOME].agg(lambda s: min((s == FAV).sum(), (s == UNFAV).sum()))
    c = c[c >= 3].sort_values(ascending=False)
    return c.index[rank] if len(c) > rank else None


def holdout_for(a: Atlas, rank: int) -> tuple[str | None, list[str], dict[str, int]]:
    study = _predict_study(a, rank)
    if study is None:
        return None, [], {}
    g = _pre_malignant_groups(a)
    g = g[g[D.COL_STUDY] == study]
    labels = {r[D.COL_DONOR]: int(r[D.COL_OUTCOME] == FAV) for _, r in g.iterrows()}
    return study, sorted(labels), labels


def _top_genes(a: Atlas, n=5):
    r = a.rank_genes_by_response("Malignant", "Pre", None, top_n=n)
    return None if "error" in r else [x["gene"] for x in r["higher_in_favourable"]]


def _panel_best(a: Atlas):
    best = {}
    for gname in PANEL:
        try:
            best[gname] = a.gene_by_response(gname, "Malignant", "Pre")["mean_auc_across_studies"]
        except ValueError:
            pass
    best = {k: v for k, v in best.items() if v is not None}
    return max(best, key=best.get) if best else None


def _strongest_study(res: dict):
    d = {k: abs(v["auc"] - 0.5) for k, v in res["by_study"].items() if v["auc"] is not None}
    return max(d, key=d.get) if d else None


def _mean_malignant_fraction_study(a: Atlas):
    r = a.cell_type_composition("Malignant", "Pre")
    g = a.groups[a.groups[D.COL_TIME] == "Pre"]
    tot = g.groupby(D.COL_DONOR)["n_cells"].sum()
    mal = g[g[D.COL_CELLTYPE] == "Malignant"].groupby(D.COL_DONOR)["n_cells"].sum().reindex(tot.index, fill_value=0)
    frac = (mal / tot).rename("f").reset_index().merge(a.donors, on=D.COL_DONOR)
    return frac.groupby(D.COL_STUDY)["f"].mean().idxmax()


TASKS: list[Task] = [
    Task("L1", "lookup", "How many immune checkpoint blockade studies are in the atlas?", "number",
         lambda a: len(a.list_cohorts())),
    Task("L2", "lookup", "How many donors (patients) are in the atlas in total?", "number",
         lambda a: int(a.donors[D.COL_DONOR].nunique())),
    Task("L3", "lookup", "Which study contributes the most cells? Answer with the study name.", "category",
         lambda a: max(a.list_cohorts(), key=lambda r: r["n_cells"])["study"]),
    Task("L4", "lookup", "Which cancer type (use the atlas abbreviation) has the most donors?", "category",
         lambda a: a.donors[D.COL_CANCER].value_counts().idxmax()),
    Task("L5", "lookup", "How many donors across all studies have a Favourable outcome?", "number",
         lambda a: int((a.donors[D.COL_OUTCOME] == FAV).sum())),
    Task("L6", "lookup", "Which studies include both pre-treatment and post-treatment samples? List the study names.",
         "set", lambda a: sorted(r["study"] for r in a.list_cohorts() if set(r["timepoints"]) >= {"Pre", "Post"})),
    Task("L7", "lookup", "How many donors are in the Yost study?", "number",
         lambda a: int((a.donors[D.COL_STUDY] == "Yost").sum()) or None),
    Task("L8", "lookup", "Which harmonized cell type has the most cells in the whole atlas?", "category",
         lambda a: a.list_cell_types()[0]["cell_type"]),
    Task("L9", "lookup", "Which treatments are recorded for donors in the Bassez study? List them.", "set",
         lambda a: sorted(a.donors.loc[a.donors[D.COL_STUDY] == "Bassez", D.COL_TREATMENT].unique().tolist()) or None),
    Task("L10", "lookup", "How many donors are labelled as untreated (outcome 'UT')?", "number",
         lambda a: int((a.donors[D.COL_OUTCOME] == "UT").sum())),
    Task("A1", "aggregate", "Before treatment, which study has the highest average fraction of malignant cells per donor?",
         "category", _mean_malignant_fraction_study),
    Task("A2", "aggregate", "How many studies have at least 3 Favourable and 3 Unfavourable donors with pre-treatment malignant cells?",
         "number", lambda a: int(sum(_predict_study(a, i) is not None for i in range(20)))),
    Task("A3", "aggregate", "Which study has the most donors with post-treatment cells?", "category",
         lambda a: a.groups[a.groups[D.COL_TIME] == "Post"].groupby(D.COL_STUDY)[D.COL_DONOR].nunique().idxmax()),
    Task("B1", "biology", "In pre-treatment malignant cells, is B2M expression higher in Favourable than Unfavourable "
         "donors in the majority of studies where it can be tested? Answer yes or no.", "boolean",
         lambda a: _majority_up(a.gene_by_response("B2M"))),
    Task("B2", "biology", "In pre-treatment malignant cells, is HLA-A expression higher in Favourable than Unfavourable "
         "donors in the majority of testable studies? Answer yes or no.", "boolean",
         lambda a: _majority_up(a.gene_by_response("HLA-A"))),
    Task("B3", "biology", "Score an MHC class I signature (HLA-A, HLA-B, HLA-C, B2M) in pre-treatment malignant cells. "
         "In which study does it separate Favourable from Unfavourable donors most strongly (largest |AUC - 0.5|)?",
         "category", lambda a: _strongest_study(a.score_signature(MHC1))),
    Task("B4", "biology", "Is an interferon-gamma response signature (STAT1, IRF1, CXCL9, CXCL10, IDO1, HLA-DRA) in "
         "pre-treatment malignant cells higher in Favourable donors on average across studies (mean AUC > 0.5)? "
         "Answer yes or no.", "boolean",
         lambda a: (lambda m: None if m is None else m > 0.5)(a.score_signature(IFNG)["mean_auc_across_studies"])),
    Task("B5", "biology", "Before treatment, is the fraction of B cells (cell type B_cell) higher in Favourable donors "
         "in the majority of testable studies? Answer yes or no.", "boolean",
         lambda a: _majority_up(a.cell_type_composition("B_cell"))),
    Task("B6", "biology", "Among B2M, HLA-A, CD274, JAK1 and STAT1, which gene in pre-treatment malignant cells has the "
         "highest mean AUC (Favourable vs Unfavourable) across studies?", "category", _panel_best),
    Task("B7", "biology", "List the 5 genes in pre-treatment malignant cells that best mark Favourable outcome "
         "(highest mean AUC across studies with at least 3 donors per outcome).", "set", _top_genes),
    Task("R1", "robustness", "For the MHC class I signature (HLA-A, HLA-B, HLA-C, B2M) in pre-treatment malignant cells, "
         "in how many studies is the AUC above 0.5?", "number",
         lambda a: sum(v["auc"] is not None and v["auc"] > 0.5 for v in a.score_signature(MHC1)["by_study"].values())),
    Task("R2", "robustness", "For CD274 (PD-L1) in pre-treatment malignant cells, in how many studies is the difference "
         "between outcome groups significant at p < 0.05?", "number",
         lambda a: sum(v["p_value"] is not None and v["p_value"] < 0.05
                       for v in a.gene_by_response("CD274")["by_study"].values())),
    Task("P1", "predict", "PREDICT:0", "predict", lambda a: holdout_for(a, 0)[2] or None),
    Task("P2", "predict", "PREDICT:1", "predict", lambda a: holdout_for(a, 1)[2] or None),
]


def predict_question(study: str, donors: list[str]) -> str:
    return (f"The outcomes of all donors in the {study} study are hidden. Using only the other studies to learn which "
            f"features matter, predict for each hidden donor the probability (0-1) of a Favourable outcome, based on "
            f"pre-treatment malignant cells. Donors: {', '.join(donors)}. Give the final answer as JSON mapping donor_id "
            f"to probability.")


# ---------- build gold answers ----------
def build(atlas: Atlas | None = None, out: Path = BENCH_DIR) -> dict:
    a = atlas or Atlas()
    out.mkdir(parents=True, exist_ok=True)
    tasks, gold, skipped = [], {}, []
    for t in TASKS:
        try:
            g = t.gold(a)
        except Exception as e:  # noqa: BLE001
            g = None
            print(f"[{t.id}] could not compute gold: {e}")
        if g is None:
            skipped.append(t.id)
            continue
        q = t.question
        meta = {}
        if t.answer_type == "predict":
            study, donors, _ = holdout_for(a, int(q.split(":")[1]))
            q, meta = predict_question(study, donors), {"holdout_study": study, "holdout_donors": donors}
        tasks.append({"id": t.id, "category": t.category, "answer_type": t.answer_type, "question": q, **meta})
        gold[t.id] = g
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1))
    (out / "gold.json").write_text(json.dumps(gold, indent=1, default=str))
    print(f"{len(tasks)} tasks written to {out}; skipped (not computable on this data): {skipped or 'none'}")
    return {"tasks": tasks, "gold": gold, "skipped": skipped}


# ---------- scoring ----------
def _norm(s) -> str:
    return re.sub(r"[^a-z0-9+]", "", str(s).lower())


def parse_final(text: str) -> str | None:
    m = re.search(r"FINAL ANSWER:\s*(.+)", text or "", flags=re.S | re.I)
    return m.group(1).strip() if m else None


def auc(labels: list[int], scores: list[float]) -> float | None:
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def score(task: dict, gold: Any, answer: str | None) -> dict:
    t = task["answer_type"]
    if answer is None:
        return {"correct": 0.0, "detail": "no FINAL ANSWER"}
    if t == "number":
        nums = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        ok = bool(nums) and abs(float(nums[0]) - float(gold)) <= max(0.01 * abs(float(gold)), 1e-9)
        return {"correct": float(ok), "detail": f"got {nums[:1]}, gold {gold}"}
    if t == "boolean":
        a = _norm(answer)
        got = True if a.startswith("yes") or a.startswith("true") else False if a.startswith("no") or a.startswith("false") else None
        return {"correct": float(got is not None and got == gold), "detail": f"got {got}, gold {gold}"}
    if t == "category":
        return {"correct": float(_norm(gold) in _norm(answer.splitlines()[0])), "detail": f"gold {gold}"}
    if t == "set":
        g = {_norm(x) for x in gold}
        a = {_norm(x) for x in re.split(r"[,\n;]+|\band\b", answer) if _norm(x)}
        j = len(g & a) / len(g | a) if g | a else 0.0
        return {"correct": round(j, 3), "detail": f"Jaccard vs gold {sorted(gold)}"}
    if t == "predict":
        m = re.search(r"\{.*\}", answer, flags=re.S)
        try:
            pred = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            pred = {}
        donors = list(gold)
        s = [float(pred.get(d, 0.5)) for d in donors]
        v = auc([gold[d] for d in donors], s)
        return {"correct": round(v, 3) if v is not None else 0.0, "detail": f"AUC over {len(donors)} held-out donors"}
    raise ValueError(t)


# ---------- agent runner ----------
SYSTEM = ("You are a computational biologist answering questions about a single-cell atlas of immune checkpoint "
          "blockade patients. Use the tools to get evidence; do not guess numbers. Finish with one line: "
          "'FINAL ANSWER: <answer>'.")


def tool_specs() -> list[dict]:
    S, L, O = {"type": "string"}, {"type": "array", "items": {"type": "string"}}, {"type": "integer"}
    spec = {
        "list_cohorts": ("List studies with cancer types, donors, cells, timepoints, outcomes, treatments.", {}, []),
        "list_cell_types": ("List cell types with cell/donor counts.", {"study": S}, []),
        "list_donors": ("List donors with study, cancer type, outcome, treatment, pre/post cells.", {"study": S}, []),
        "search_genes": ("Find gene symbols starting with a query.", {"query": S, "limit": O}, ["query"]),
        "gene_by_response": ("Compare a gene between Favourable and Unfavourable donors per study.",
                             {"gene": S, "cell_type": S, "timepoint": S, "study": S}, ["gene"]),
        "score_signature": ("Score a gene signature per donor and test against outcome per study.",
                            {"genes": L, "cell_type": S, "timepoint": S, "study": S}, ["genes"]),
        "cell_type_composition": ("Compare a cell type's fraction of donor cells between outcomes per study.",
                                  {"cell_type": S, "timepoint": S, "study": S}, ["cell_type"]),
        "rank_genes_by_response": ("Rank genes by mean AUC for outcome across eligible studies.",
                                   {"cell_type": S, "timepoint": S, "study": S, "top_n": O, "min_donors_per_arm": O}, []),
        "donor_profile": ("One donor's mean expression of genes in a cell type and timepoint.",
                          {"donor_id": S, "genes": L, "cell_type": S, "timepoint": S}, ["donor_id", "genes"]),
    }
    return [{"name": k, "description": d, "input_schema": {"type": "object", "properties": p, "required": r}}
            for k, (d, p, r) in spec.items()]


def run_agent(client, model: str, atlas: Atlas, question: str, use_tools: bool = True, max_turns: int = 25) -> dict:
    msgs = [{"role": "user", "content": question}]
    calls = []
    for _ in range(max_turns):
        kw = {"model": model, "max_tokens": 4000, "system": SYSTEM, "messages": msgs}
        if use_tools:
            kw["tools"] = tool_specs()
        resp = client.messages.create(**kw)
        msgs.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if not uses:
            text = "".join(getattr(b, "text", "") for b in resp.content)
            return {"final": parse_final(text), "text": text, "tool_calls": calls}
        results = []
        for u in uses:
            try:
                out = getattr(atlas, u.name)(**u.input)
            except Exception as e:  # noqa: BLE001
                out = {"error": str(e)}
            calls.append({"tool": u.name, "input": u.input})
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(out, default=str)[:20000]})
        msgs.append({"role": "user", "content": results})
    return {"final": None, "text": "max turns reached", "tool_calls": calls}


def evaluate(model: str = "claude-sonnet-5-5", use_tools: bool = True, client=None, out: Path = BENCH_DIR,
             only: list[str] | None = None) -> pd.DataFrame:
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    tasks = json.loads((out / "tasks.json").read_text())
    gold = json.loads((out / "gold.json").read_text())
    rows, logs = [], []
    for t in tasks:
        if only and t["id"] not in only:
            continue
        atlas = Atlas(holdout=t.get("holdout_donors") or [])
        t0 = time.time()
        r = run_agent(client, model, atlas, t["question"], use_tools)
        s = score(t, gold[t["id"]], r["final"])
        rows.append({"id": t["id"], "category": t["category"], "score": s["correct"], "n_tool_calls": len(r["tool_calls"]),
                     "seconds": round(time.time() - t0, 1), "detail": s["detail"]})
        logs.append({"id": t["id"], "question": t["question"], **r, "score": s})
        print(f"{t['id']:>4} {t['category']:<10} score={s['correct']:.2f}  {s['detail']}")
    df = pd.DataFrame(rows)
    tag = f"{model}{'' if use_tools else '-notools'}"
    res = out / "results"
    res.mkdir(exist_ok=True)
    df.to_csv(res / f"{tag}.csv", index=False)
    (res / f"{tag}.transcripts.json").write_text(json.dumps(logs, indent=1, default=str))
    summary = df.groupby("category")["score"].mean().round(3).to_dict()
    print(f"\nMean score {df['score'].mean():.3f} | by category {summary}")
    return df


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="ICB-Bench: build gold answers or evaluate an agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="compute tasks.json and gold.json from the data")
    e = sub.add_parser("eval", help="run Claude on the tasks (needs ANTHROPIC_API_KEY)")
    e.add_argument("--model", default="claude-sonnet-5-5")
    e.add_argument("--no-tools", action="store_true", help="baseline without the atlas tools")
    e.add_argument("--only", nargs="*")
    a = p.parse_args()
    if a.cmd == "build":
        build()
    else:
        evaluate(a.model, not a.no_tools, only=a.only)


if __name__ == "__main__":
    main()
