"""
Multiperspective Node Influence Analyzer
=========================================
Implements the TPN (Total Power of Node) algorithm from:

  "Most Powerful Node Identification in Complex Network Using a
   Multiperspective Approach"
  Auwal Tijjani Amshi — IEEE ICCC 2019
  DOI: 10.1109/ICCC47050.2019.9064208

The algorithm combines three complementary centrality measures:

  ┌─────────────────────────────────────────────────────────────────┐
  │  TC  — Tr-Centrality    (triangle neighborhood structure)       │
  │  PI  — Graph Entropy    (information-theoretic centrality)      │
  │  CC  — Constraint Coeff (structural holes / Burt's constraint)  │
  │                                                                 │
  │  TPN = 0.4·TC + 0.3·PI + 0.3·CC                               │
  └─────────────────────────────────────────────────────────────────┘

Only nodes participating in more than one triangle are considered,
via a selection constraint that filters structurally significant nodes.
"""

import math
import operator
import warnings
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Triangle Neighbourhood Construction
# ─────────────────────────────────────────────────────────────────────────────

def triangle_neighbors(G: nx.Graph, node) -> set:
    """
    Return the set of nodes (including `node` itself) that form triangles
    with `node`.  Definition 4.2 from the paper:

        For each pair (j, k) in N(i): if edge(j,k) exists → add j, k.
    """
    tri_nodes = {node}
    for n1, n2 in combinations(G.neighbors(node), 2):
        if G.has_edge(n1, n2):
            tri_nodes.add(n1)
            tri_nodes.add(n2)
    return tri_nodes


def subgraph_of(G: nx.Graph, node) -> nx.Graph:
    """Return the induced subgraph of node's triangle neighbourhood."""
    return G.subgraph(triangle_neighbors(G, node))


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Selection Constraint  (Equation 4.1 in the paper)
# ─────────────────────────────────────────────────────────────────────────────

def selection_constraint(G: nx.Graph, node) -> float | None:
    """
    Filter: only nodes with NT_i > 1 (participating in >1 triangle) proceed.
    Returns TR_i = N_i - ((sum_sdeg_j - N_i) / 2), or None if not eligible.
    """
    NT_i = nx.triangles(G, node)
    if NT_i <= 1:
        return None

    sg      = subgraph_of(G, node)
    N_i     = sg.number_of_nodes()
    edges   = sg.number_of_edges()     # = sum_sdeg_j (half-degree sum)
    TR_i    = N_i - ((edges - N_i) / 2)
    return TR_i


def selected_nodes(G: nx.Graph) -> list:
    """Return list of nodes that pass the selection constraint."""
    return [n for n in G.nodes() if nx.triangles(G, n) > 1]


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — TC (Tr-Centrality)   Equation 4.3
# ─────────────────────────────────────────────────────────────────────────────

def tc_of(G: nx.Graph, node) -> float:
    """
    Tr-Centrality of `node`:

        TC_i = 3·(sdeg_i − 1) − (2·N_i + NT_i) + sum_sdeg_i + TR_i

    where:
        sdeg_i     = degree within triangle subgraph  (N_i − 1)
        N_i        = number of nodes in subgraph
        NT_i       = number of triangles at node
        sum_sdeg_i = 2 × number of edges in subgraph
        TR_i       = selection constraint value
    """
    sg         = subgraph_of(G, node)
    N_i        = sg.number_of_nodes()
    NT_i       = nx.triangles(G, node)
    sdeg_i     = N_i - 1
    sum_sdeg_i = sg.number_of_edges() * 2
    TR_i       = selection_constraint(G, node)

    if TR_i is None:
        return None

    TC_i = 3 * (sdeg_i - 1) - (2 * N_i + NT_i) + sum_sdeg_i + TR_i
    return round(TC_i, 4)


def rank_tc(G: nx.Graph) -> list[tuple]:
    """Rank all eligible nodes by TC (descending)."""
    results = []
    for node in G.nodes():
        tc = tc_of(G, node)
        if tc is not None:
            results.append((node, tc))
    results.sort(key=lambda x: x[1], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — PI (Graph Entropy)   Equation 4.4
# ─────────────────────────────────────────────────────────────────────────────

def _prob(sg: nx.Graph, j, sum_deg: float) -> float:
    """Probability term: -(deg_j / sum_deg)."""
    return -(sg.degree[j] / sum_deg)


def _entropy_sum(sg: nx.Graph) -> float:
    """
    Shannon entropy contribution:
        ∑_j [ -(deg_j / Σdeg) · log10(deg_j) ]
    """
    total = sg.number_of_edges() * 2
    if total == 0:
        return 0.0
    entropy = 0.0
    for j in sg.nodes():
        dj = sg.degree[j]
        if dj > 0:
            entropy += _prob(sg, j, total) * math.log10(dj)
    return entropy


def pi_of(G: nx.Graph, node) -> float | None:
    """
    Graph entropy centrality:

        PI_i = (log10(sum_sdeg_i) + NT_i) − Σ_j [prob_j · log10(deg_j)]
    """
    if nx.triangles(G, node) <= 1:
        return None

    sg         = subgraph_of(G, node)
    sum_sdeg_i = sg.number_of_edges() * 2
    NT_i       = nx.triangles(G, node)

    if sum_sdeg_i <= 0:
        return None

    PI_i = (math.log10(sum_sdeg_i) + NT_i) - _entropy_sum(sg)
    return round(PI_i, 4)


def rank_pi(G: nx.Graph) -> list[tuple]:
    """Rank all eligible nodes by PI (descending), making negatives positive."""
    results = []
    for node in G.nodes():
        pi = pi_of(G, node)
        if pi is not None:
            results.append((node, pi))

    # Shift negative values: add √2 to all negatives (as in original code)
    shift = math.sqrt(2)
    results = [(n, v + shift if v < 0 else v) for n, v in results]
    results.sort(key=lambda x: x[1], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — CC (Constraint Coefficient)   Equation 4.7 (Burt's constraint)
# ─────────────────────────────────────────────────────────────────────────────

def _mutual_weight(G: nx.Graph, u, v) -> float:
    a_uv = G[u][v].get("weight", 1) if G.has_edge(u, v) else 0
    a_vu = G[v][u].get("weight", 1) if G.has_edge(v, u) else 0
    return a_uv + a_vu


def _norm_mutual_weight(G: nx.Graph, u, v) -> float:
    neighbors = set(nx.all_neighbors(G, u))
    total = sum(_mutual_weight(G, u, w) for w in neighbors)
    if total == 0:
        return 0.0
    return _mutual_weight(G, u, v) / total


def _local_constraint(G: nx.Graph, u, v) -> float:
    """Local constraint of u with respect to v."""
    direct   = _norm_mutual_weight(G, u, v)
    indirect = sum(
        _norm_mutual_weight(G, u, w) * _norm_mutual_weight(G, w, v)
        for w in set(nx.all_neighbors(G, u))
    )
    return (direct + indirect) ** 2


def rank_cc(G: nx.Graph) -> list[tuple]:
    """
    Compute Burt's constraint for all selected nodes.
    Lower CC = more structural holes = more influential.
    Returns sorted ascending (most influential first).
    """
    sel = selected_nodes(G)
    results = []
    for v in sel:
        if len(G[v]) == 0:
            continue
        cc = sum(_local_constraint(G, v, n) for n in set(nx.all_neighbors(G, v)))
        results.append((v, round(cc, 4)))
    results.sort(key=lambda x: x[1])   # ascending: lower = more influential
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — TPN (Total Power of Node)   Final aggregation
# ─────────────────────────────────────────────────────────────────────────────

def compute_tpn(G: nx.Graph) -> pd.DataFrame:
    """
    Compute TPN for all eligible nodes and return a ranked DataFrame.

        TPN_i = 0.4·TC_i + 0.3·PI_i + 0.3·CC_i

    Weights from original paper: TC contributes most (triangle structure
    is the primary innovation), PI and CC each contribute equally.
    """
    tc_ranks = dict(rank_tc(G))
    pi_ranks = dict(rank_pi(G))
    cc_dict  = {n: v for n, v in rank_cc(G)}

    # Candidate nodes: appear in top results of at least two measures
    # (mirrors original: unique nodes from top-5 of each measure)
    tc_df = pd.DataFrame(list(tc_ranks.items()), columns=["node", "TC"])
    pi_df = pd.DataFrame(list(pi_ranks.items()), columns=["node", "PI"])
    cc_df = pd.DataFrame(list(cc_dict.items()),  columns=["node", "CC"])

    # All nodes eligible for TPN = intersection of all three
    common = set(tc_ranks) & set(pi_ranks) & set(cc_dict)

    rows = []
    for node in common:
        tc  = tc_ranks[node]
        pi  = pi_ranks.get(node, 0)
        cc  = cc_dict.get(node, 0)
        tpn = round(0.4 * tc + 0.3 * pi + 0.3 * cc, 4)
        rows.append({"Node": node, "TC": tc, "PI": pi, "CC": cc, "TPN": tpn})

    if not rows:
        return pd.DataFrame(columns=["Node","TC","PI","CC","TPN"])

    df = pd.DataFrame(rows).sort_values("TPN", ascending=False).reset_index(drop=True)
    df.index += 1
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Classical centrality baselines (for comparison)
# ─────────────────────────────────────────────────────────────────────────────

def classical_centralities(G: nx.Graph) -> pd.DataFrame:
    """
    Compute four classical centrality measures for comparison:
        TR  — Triangle Ranking
        BC  — Betweenness Centrality
        CNC — Closeness Centrality
        PR  — PageRank
    """
    triangles   = sorted(nx.triangles(G).items(),         key=lambda x: x[1], reverse=True)
    betweenness = sorted(nx.betweenness_centrality(G).items(), key=lambda x: x[1], reverse=True)
    closeness   = sorted(nx.closeness_centrality(G).items(),   key=lambda x: x[1], reverse=True)
    pagerank    = sorted(nx.pagerank(G, alpha=0.3).items(),    key=lambda x: x[1], reverse=True)

    tr_df  = pd.DataFrame(triangles,   columns=["TR",  "TR_score"])
    bc_df  = pd.DataFrame(betweenness, columns=["BC",  "BC_score"])
    cnc_df = pd.DataFrame(closeness,   columns=["CNC", "CNC_score"])
    pr_df  = pd.DataFrame(pagerank,    columns=["PR",  "PR_score"])

    return pd.concat([tr_df, bc_df, cnc_df, pr_df], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Density-based evaluation
# ─────────────────────────────────────────────────────────────────────────────

def density_impact(G: nx.Graph, tpn_df: pd.DataFrame,
                   classical_df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """
    Remove top-k nodes identified by each method and measure the drop
    in network density.  Higher drop = better identification of
    influential nodes.

    Returns a DataFrame with columns [Method, k, Density_After, Density_Drop].
    """
    orig_density = nx.density(G)
    results = []

    methods = {
        "TPN (Proposed)": list(tpn_df["Node"].head(k)),
        "TR":  list(classical_df["TR"].head(k)),
        "BC":  list(classical_df["BC"].head(k)),
        "CNC": list(classical_df["CNC"].head(k)),
        "PR":  list(classical_df["PR"].head(k)),
    }

    for method, nodes in methods.items():
        H = G.copy()
        valid = [n for n in nodes if n in H]
        H.remove_nodes_from(valid)
        d_after = nx.density(H)
        results.append({
            "Method":        method,
            "Top-k Removed": k,
            "Density After": round(d_after, 6),
            "Density Drop":  round(orig_density - d_after, 6),
        })

    return pd.DataFrame(results).sort_values("Density Drop", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Built-in demo networks
# ─────────────────────────────────────────────────────────────────────────────

DEMO_NETWORKS = {
    "Zachary's Karate Club": nx.karate_club_graph,
    "Les Misérables":        nx.les_miserables_graph,
    "Florentine Families":   nx.florentine_families_graph,
    "Davis Southern Women":  nx.davis_southern_women_graph,
}


def load_demo(name: str) -> nx.Graph:
    G = DEMO_NETWORKS[name]()
    # Ensure undirected
    if G.is_directed():
        G = G.to_undirected()
    return G


def load_edgelist(content: str) -> nx.Graph:
    """
    Parse a plain-text edge list (one edge per line: 'u v' or 'u v weight').
    Returns a networkx Graph.
    """
    import io
    G = nx.read_weighted_edgelist(io.StringIO(content), nodetype=int)
    if G.is_directed():
        G = G.to_undirected()
    return G
