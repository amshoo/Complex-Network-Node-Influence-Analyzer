"""
Visualization helpers for the Complex Network Node Influence Analyzer.
All functions return matplotlib Figure objects ready for st.pyplot().
"""

import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import networkx as nx
import numpy as np
import pandas as pd

PALETTE = {
    "teal":       "#1A3C4D",
    "blue":       "#2980B9",
    "light_blue": "#D6EAF8",
    "orange":     "#E67E22",
    "green":      "#27AE60",
    "red":        "#E74C3C",
    "gray":       "#95A5A6",
    "bg":         "#F8FAFC",
}


def plot_network(G: nx.Graph, tpn_df: pd.DataFrame,
                 top_k: int = 5, title: str = "") -> plt.Figure:
    """
    Draw the network graph with nodes coloured by TPN rank.
    Top-k influential nodes are highlighted in orange/red.
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    # Build influence score map for colouring
    score_map = dict(zip(tpn_df["Node"], tpn_df["TPN"]))
    top_nodes = set(tpn_df["Node"].head(top_k).tolist())

    # Layout
    try:
        pos = nx.kamada_kawai_layout(G)
    except Exception:
        pos = nx.spring_layout(G, seed=42)

    # Node colours: normalised TPN score
    scores = [score_map.get(n, 0) for n in G.nodes()]
    vmax   = max(scores) if scores else 1
    cmap   = cm.YlOrRd
    node_colors = [cmap(s / vmax) if s > 0 else "#D5DBDB" for s in scores]
    node_sizes  = [500 if n in top_nodes else 150 for n in G.nodes()]
    edge_colors = [PALETTE["gray"]] * G.number_of_edges()

    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35,
                           edge_color=edge_colors, width=0.8)
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors,
                           node_size=node_sizes,
                           edgecolors="white", linewidths=1.2)

    # Label only top-k
    labels = {n: str(n) for n in G.nodes() if n in top_nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=9, font_color="white",
                            font_weight="bold")

    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=mcolors.Normalize(vmin=0, vmax=vmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("TPN Score", fontsize=10, color=PALETTE["teal"])
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(
        title or f"Network Graph — Top-{top_k} nodes highlighted",
        fontsize=13, fontweight="bold", color=PALETTE["teal"], pad=14
    )
    ax.axis("off")
    plt.tight_layout()
    return fig


def plot_tpn_bar(tpn_df: pd.DataFrame, top_k: int = 10) -> plt.Figure:
    """Bar chart of TPN scores for the top-k nodes."""
    df = tpn_df.head(top_k).copy()
    df["Node"] = df["Node"].astype(str)

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    cmap   = cm.YlOrRd
    colors = [cmap(i / len(df)) for i in range(len(df) - 1, -1, -1)]

    bars = ax.barh(df["Node"][::-1], df["TPN"][::-1],
                   color=colors[::-1], edgecolor="white", linewidth=0.6)

    for bar, val in zip(bars, df["TPN"][::-1]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", ha="left",
                fontsize=9, color=PALETTE["teal"])

    ax.set_xlabel("TPN Score", fontsize=10, color=PALETTE["teal"])
    ax.set_ylabel("Node", fontsize=10, color=PALETTE["teal"])
    ax.set_title(f"Top-{top_k} Nodes by TPN (Total Power of Node)",
                 fontsize=12, fontweight="bold", color=PALETTE["teal"])
    ax.tick_params(colors=PALETTE["teal"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    return fig


def plot_component_scores(tpn_df: pd.DataFrame, top_k: int = 10) -> plt.Figure:
    """
    Grouped bar chart showing TC, PI, CC breakdown for each top-k node.
    Illustrates how each perspective contributes to the final TPN score.
    """
    df = tpn_df.head(top_k).copy()
    df["Node"] = df["Node"].astype(str)

    x    = np.arange(len(df))
    w    = 0.25
    fig, ax = plt.subplots(figsize=(11, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    # Normalise each column to [0,1] for fair visual comparison
    for col in ["TC", "PI", "CC"]:
        mn, mx = df[col].min(), df[col].max()
        df[f"{col}_norm"] = (df[col] - mn) / (mx - mn + 1e-9)

    ax.bar(x - w,   df["TC_norm"], w, label="TC — Tr-Centrality",
           color=PALETTE["blue"],   alpha=0.85, edgecolor="white")
    ax.bar(x,       df["PI_norm"], w, label="PI — Graph Entropy",
           color=PALETTE["orange"], alpha=0.85, edgecolor="white")
    ax.bar(x + w,   df["CC_norm"], w, label="CC — Constraint Coeff.",
           color=PALETTE["green"],  alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(df["Node"], fontsize=9)
    ax.set_ylabel("Normalised Score", fontsize=10, color=PALETTE["teal"])
    ax.set_xlabel("Node", fontsize=10, color=PALETTE["teal"])
    ax.set_title("Component Score Breakdown per Node (TC · PI · CC)",
                 fontsize=12, fontweight="bold", color=PALETTE["teal"])
    ax.legend(fontsize=9, framealpha=0.8)
    ax.tick_params(colors=PALETTE["teal"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    return fig


def plot_ranking_comparison(tpn_df: pd.DataFrame,
                            classical_df: pd.DataFrame,
                            top_k: int = 10) -> plt.Figure:
    """
    Line/scatter chart comparing rankings from TPN, TR, BC, CNC, PR.
    """
    # Clamp top_k to available data
    top_k = min(top_k, len(tpn_df), len(classical_df))
    if top_k < 2:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Not enough eligible nodes for comparison.",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    tpn_nodes = list(tpn_df["Node"].head(top_k))
    k_range   = range(1, top_k + 1)

    styles = {
        "TPN (Proposed)": (PALETTE["red"],    "o-",  2.2),
        "TR":             (PALETTE["blue"],   "^--", 1.4),
        "BC":             (PALETTE["orange"], "s--", 1.4),
        "CNC":            (PALETTE["green"],  "d--", 1.4),
        "PR":             (PALETTE["teal"],   "x--", 1.4),
    }

    all_series = {
        "TPN (Proposed)": tpn_nodes,
        "TR":  list(classical_df["TR"].head(top_k)),
        "BC":  list(classical_df["BC"].head(top_k)),
        "CNC": list(classical_df["CNC"].head(top_k)),
        "PR":  list(classical_df["PR"].head(top_k)),
    }

    for method, (color, style, lw) in styles.items():
        series = all_series[method][:top_k]
        ax.plot(list(k_range)[:len(series)], series,
                style, label=method, color=color,
                linewidth=lw, markersize=6, alpha=0.9)

    ax.set_xlabel("Rank Position (top-k)", fontsize=10, color=PALETTE["teal"])
    ax.set_ylabel("Node ID", fontsize=10, color=PALETTE["teal"])
    ax.set_title("Ranking Comparison: TPN vs Classical Centrality Measures",
                 fontsize=12, fontweight="bold", color=PALETTE["teal"])
    ax.legend(fontsize=9, framealpha=0.85, loc="best")
    ax.set_xticks(list(k_range))
    ax.tick_params(colors=PALETTE["teal"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(alpha=0.25, linestyle="--")
    plt.tight_layout()
    return fig


def plot_density_impact(density_df: pd.DataFrame) -> plt.Figure:
    """
    Bar chart: density drop after removing top-k nodes per method.
    Higher drop = better at identifying truly influential nodes.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    methods = density_df["Method"].tolist()
    drops   = density_df["Density Drop"].tolist()
    colors  = [PALETTE["red"] if "Proposed" in m else PALETTE["blue"]
               for m in methods]

    bars = ax.bar(methods, drops, color=colors, edgecolor="white",
                  linewidth=0.6, width=0.55)

    for bar, val in zip(bars, drops):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                f"{val:.4f}", ha="center", va="bottom",
                fontsize=9, color=PALETTE["teal"], fontweight="bold")

    ax.set_ylabel("Network Density Drop", fontsize=10, color=PALETTE["teal"])
    ax.set_title("Evaluation: Density Drop After Removing Top-k Nodes\n"
                 "(Higher = better identification of influential nodes)",
                 fontsize=11, fontweight="bold", color=PALETTE["teal"])
    ax.tick_params(colors=PALETTE["teal"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    return fig


def plot_degree_distribution(G: nx.Graph) -> plt.Figure:
    """Degree histogram to check for scale-free characteristics."""
    import collections
    degree_seq = sorted([d for _, d in G.degree()], reverse=True)
    deg_count  = collections.Counter(degree_seq)
    deg, cnt   = zip(*sorted(deg_count.items()))

    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    ax.bar(deg, cnt, color=PALETTE["blue"], alpha=0.8,
           edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Degree", fontsize=10, color=PALETTE["teal"])
    ax.set_ylabel("Count", fontsize=10, color=PALETTE["teal"])
    ax.set_title("Degree Distribution",
                 fontsize=11, fontweight="bold", color=PALETTE["teal"])
    ax.tick_params(colors=PALETTE["teal"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    return fig
