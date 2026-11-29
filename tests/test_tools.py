import json
from types import SimpleNamespace

from icb_agent import bench as B
from icb_agent.tools import Atlas


def test_cohorts(cache_dir):
    a = Atlas(cache_dir)
    c = {r["study"]: r for r in a.list_cohorts()}
    assert set(c) == {"Yost", "Bassez", "SadeFeldman"}
    assert c["Yost"]["n_donors"] == 10 and c["Yost"]["outcomes"]["Favourable"] == 5


def test_gene_signal(cache_dir):
    a = Atlas(cache_dir)
    r = a.gene_by_response("b2m")  # case-insensitive
    assert r["mean_auc_across_studies"] > 0.9
    s = a.score_signature(["HLA-A", "HLA-B", "HLA-C", "B2M", "NOTAGENE"])
    assert s["genes_missing"] == ["NOTAGENE"] and s["mean_auc_across_studies"] > 0.9
    top = a.rank_genes_by_response(top_n=4)
    assert {x["gene"] for x in top["higher_in_favourable"]} == {"B2M", "HLA-A", "HLA-B", "HLA-C"}
    assert a.cell_type_composition("B_cell")["mean_auc_across_studies"] > 0.7


def test_holdout_masks_outcomes(cache_dir):
    a = Atlas(cache_dir, holdout=["Yost_P0"])
    d = {x["donor_id"]: x for x in a.list_donors("Yost")}
    assert d["Yost_P0"]["outcome"] == "masked"
    assert a.donor_profile("Yost_P0", ["B2M"])["outcome"] == "masked"


def test_build_and_score(cache_dir, tmp_path):
    out = B.build(Atlas(cache_dir), out=tmp_path)
    gold = out["gold"]
    assert gold["L1"] == 3 and gold["L2"] == 30 and gold["B1"] is True
    assert "P1" in gold and len(gold["P1"]) == 10
    t = {x["id"]: x for x in out["tasks"]}
    assert B.score(t["L2"], 30, "30 donors")["correct"] == 1
    assert B.score(t["B1"], True, "Yes, in all three")["correct"] == 1
    perfect = json.dumps({k: float(v) for k, v in gold["P1"].items()})
    assert B.score(t["P1"], gold["P1"], perfect)["correct"] == 1.0


class FakeClient:
    """Calls one tool, then answers; exercises the agent loop without an API key."""

    def __init__(self):
        self.messages = self
        self.n = 0

    def create(self, **kw):
        self.n += 1
        if self.n % 2 == 1:
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t1", name="list_cohorts", input={})])
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="FINAL ANSWER: 3")])


def test_eval_loop(cache_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("ICB_CACHE_DIR", str(cache_dir))
    B.build(Atlas(cache_dir), out=tmp_path)
    df = B.evaluate("fake", client=FakeClient(), out=tmp_path, only=["L1", "L2"])
    assert df.set_index("id").loc["L1", "score"] == 1 and df.set_index("id").loc["L2", "score"] == 0
    assert (tmp_path / "results" / "fake.csv").exists()


def test_server_registers_tools():
    import asyncio
    from icb_agent import server
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert {"list_cohorts", "gene_by_response", "score_signature", "rank_genes_by_response"} <= names
