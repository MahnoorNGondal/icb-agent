"""MCP server exposing the ICB atlas tools to Claude (Desktop, Code, or any MCP client)."""
from __future__ import annotations

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

from .tools import get_atlas

mcp = FastMCP(
    "icb-agent",
    instructions=(
        "Tools over a harmonized single-cell atlas of 167 patients from 8 immune checkpoint blockade "
        "(ICB) studies (Gondal et al., Scientific Data 2025). Outcomes are 'Favourable' or 'Unfavourable'; "
        "timepoints are 'Pre' or 'Post' treatment. Statistics are per study at the donor level. "
        "Call list_cohorts first, and treat any finding as a hypothesis unless it holds across studies."
    ),
)


@mcp.tool()
def list_cohorts() -> list[dict]:
    """List the ICB studies: cancer types, donors, cells, timepoints, outcome counts and treatments."""
    return get_atlas().list_cohorts()


@mcp.tool()
def list_cell_types(study: str | None = None) -> list[dict]:
    """List harmonized cell types with cell and donor counts, optionally for one study."""
    return get_atlas().list_cell_types(study)


@mcp.tool()
def list_donors(study: str | None = None) -> list[dict]:
    """List donors with study, cancer type, outcome, treatment and pre/post cell counts."""
    return get_atlas().list_donors(study)


@mcp.tool()
def search_genes(query: str, limit: int = 20) -> list[str]:
    """Find gene symbols that start with the query (case-insensitive)."""
    return get_atlas().search_genes(query, limit)


@mcp.tool()
def gene_by_response(gene: str, cell_type: str = "Malignant", timepoint: str = "Pre",
                     study: str | None = None) -> dict:
    """Compare a gene's mean expression in one cell type between Favourable and Unfavourable donors, per study."""
    return get_atlas().gene_by_response(gene, cell_type, timepoint, study)


@mcp.tool()
def score_signature(genes: list[str], cell_type: str = "Malignant", timepoint: str = "Pre",
                    study: str | None = None) -> dict:
    """Score a gene signature (mean within-study z-score) per donor and test it against outcome, per study."""
    return get_atlas().score_signature(genes, cell_type, timepoint, study)


@mcp.tool()
def cell_type_composition(cell_type: str, timepoint: str = "Pre", study: str | None = None) -> dict:
    """Compare the fraction of a donor's cells that belong to a cell type between outcome groups, per study."""
    return get_atlas().cell_type_composition(cell_type, timepoint, study)


@mcp.tool()
def rank_genes_by_response(cell_type: str = "Malignant", timepoint: str = "Pre", study: str | None = None,
                           top_n: int = 20, min_donors_per_arm: int = 3) -> dict:
    """Rank genes by how well they separate outcomes (mean AUC across eligible studies)."""
    return get_atlas().rank_genes_by_response(cell_type, timepoint, study, top_n, min_donors_per_arm)


@mcp.tool()
def donor_profile(donor_id: str, genes: list[str], cell_type: str = "Malignant", timepoint: str = "Pre") -> dict:
    """Return one donor's mean expression of the given genes in one cell type and timepoint."""
    return get_atlas().donor_profile(donor_id, genes, cell_type, timepoint)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
