"""
Complex Network Node Influence Analyzer
=========================================
Web app implementing the Multiperspective TPN algorithm from:

  "Most Powerful Node Identification in Complex Network Using a
   Multiperspective Approach"
  Auwal Tijjani Amshi — IEEE ICCC 2019
  DOI: 10.1109/ICCC47050.2019.9064208

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import streamlit as st
import networkx as nx
import pandas as pd

from analyzer   import (compute_tpn, classical_centralities,
                        density_impact, load_demo, load_edgelist, DEMO_NETWORKS)
from visualizer import (plot_network, plot_tpn_bar, plot_component_scores,
                        plot_ranking_comparison, plot_density_impact,
                        plot_degree_distribution)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Network Influence Analyzer",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background: #F8FAFC; }
    h1, h2, h3 { color: #1A3C4D; }

    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        border-left: 4px solid #2980B9;
        text-align: center;
    }
    .metric-value { font-size: 1.8rem; font-weight: 800; color: #1A3C4D; }
    .metric-label { font-size: 0.75rem; color: #5D6D7E;
                    text-transform: uppercase; letter-spacing: 1px; }

    .algo-box {
        background: #EBF5FB;
        border: 1px solid #AED6F1;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        font-size: 0.88rem;
        color: #1A3C4D;
        margin-bottom: 1rem;
    }
    .top-node {
        display: inline-block;
        background: #E74C3C;
        color: white;
        border-radius: 20px;
        padding: 2px 12px;
        font-weight: 700;
        margin: 2px;
        font-size: 0.85rem;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🕸️ Network Influence Analyzer")
    st.markdown("---")

    # Algorithm box
    st.markdown("""
    <div class="algo-box">
    <b>Algorithm: TPN (Total Power of Node)</b><br><br>
    Combines three complementary perspectives:<br><br>
    &nbsp;• <b>TC</b> — Tr-Centrality (triangles)<br>
    &nbsp;• <b>PI</b> — Graph Entropy (information)<br>
    &nbsp;• <b>CC</b> — Constraint Coefficient (holes)<br><br>
    <b>TPN = 0.4·TC + 0.3·PI + 0.3·CC</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Network Source")
    source = st.radio("Network Source", ["Demo Network", "Upload Edge List"], label_visibility="collapsed")

    G = None
    net_name = ""

    if source == "Demo Network":
        net_name = st.selectbox("Choose network", list(DEMO_NETWORKS.keys()))
        G = load_demo(net_name)
    else:
        st.markdown("Upload a plain-text edge list (one edge per line):")
        st.code("0 1\n0 2\n1 3\n...")
        uploaded = st.file_uploader("Edge list (.txt)", type=["txt", "csv"])
        if uploaded:
            try:
                content = uploaded.read().decode("utf-8")
                G = load_edgelist(content)
                net_name = uploaded.name
                st.success(f"Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            except Exception as e:
                st.error(f"Could not parse file: {e}")

    st.markdown("---")
    top_k = st.slider("Top-k influential nodes", min_value=1, max_value=15, value=5)

    run_btn = st.button("🚀 Run Analysis", width="stretch", type="primary")

    st.markdown("---")
    st.markdown("""
    <small>
    Based on:<br>
    <i>Most Powerful Node Identification in Complex Networks Using a Multiperspective Approach</i><br>
    <b>Auwal Tijjani Amshi</b> — IEEE ICCC 2019<br>
    <a href="https://doi.org/10.1109/ICCC47050.2019.9064208">DOI: 10.1109/ICCC47050.2019.9064208</a>
    </small>
    """, unsafe_allow_html=True)

# ── Main panel ────────────────────────────────────────────────────────────────
st.markdown("# 🕸️ Complex Network Node Influence Analyzer")
st.markdown(
    "Identifies the most influential nodes using the **multiperspective TPN algorithm** — "
    "combining Tr-Centrality, Graph Entropy, and Constraint Coefficient."
)
st.markdown("---")

if G is None and not run_btn:
    st.info("👈 Select a network and click **Run Analysis** to begin.")
    st.stop()

if G is None:
    st.warning("No network loaded. Please select a demo network or upload an edge list.")
    st.stop()

# ── Run analysis ──────────────────────────────────────────────────────────────
if run_btn or "tpn_df" not in st.session_state:
    with st.spinner("Computing TPN scores across all perspectives..."):
        st.session_state.tpn_df       = compute_tpn(G)
        st.session_state.classical_df = classical_centralities(G)
        st.session_state.density_df   = density_impact(
            G, st.session_state.tpn_df, st.session_state.classical_df, k=top_k
        )
        st.session_state.G            = G
        st.session_state.net_name     = net_name
        st.session_state.top_k        = top_k

tpn_df       = st.session_state.tpn_df
classical_df = st.session_state.classical_df
density_df   = st.session_state.density_df
G            = st.session_state.G
net_name     = st.session_state.net_name

# ── Network metrics ───────────────────────────────────────────────────────────
n_nodes     = G.number_of_nodes()
n_edges     = G.number_of_edges()
density     = round(nx.density(G), 4)
avg_degree  = round(sum(d for _, d in G.degree()) / n_nodes, 2)
eligible    = len(tpn_df)

col1, col2, col3, col4, col5 = st.columns(5)
for col, label, val in zip(
    [col1, col2, col3, col4, col5],
    ["Nodes", "Edges", "Density", "Avg Degree", "Eligible Nodes"],
    [n_nodes, n_edges, density, avg_degree, eligible]
):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{val}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("")

# ── Top-k result ──────────────────────────────────────────────────────────────
top_nodes_html = " ".join(
    f'<span class="top-node">#{i+1} — Node {row.Node}</span>'
    for i, row in tpn_df.head(top_k).iterrows()
)
st.markdown(f"""
<div style="background:white; border-radius:10px; padding:1rem 1.4rem;
            box-shadow:0 2px 8px rgba(0,0,0,0.07); margin-bottom:1rem;">
    <div style="font-size:0.75rem; font-weight:700; text-transform:uppercase;
                letter-spacing:1px; color:#2E6A8E; margin-bottom:0.6rem;">
        🏆 Top-{top_k} Most Influential Nodes ({net_name})
    </div>
    {top_nodes_html}
</div>""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Network Graph",
    "📊 TPN Rankings",
    "🔬 Component Breakdown",
    "⚖️ Method Comparison",
    "📉 Evaluation",
])

with tab1:
    st.markdown("#### Network Visualisation")
    st.markdown(
        "Nodes are coloured by TPN score (darker = more influential). "
        "Top-k nodes are enlarged and labelled."
    )
    col_g, col_dd = st.columns([1.6, 1])
    with col_g:
        fig = plot_network(G, tpn_df, top_k=top_k, title=net_name)
        st.pyplot(fig, width="stretch")
    with col_dd:
        st.markdown("#### Degree Distribution")
        fig2 = plot_degree_distribution(G)
        st.pyplot(fig2, width="stretch")
        # Quick stats
        degrees = [d for _, d in G.degree()]
        st.markdown(f"""
        | Metric | Value |
        |--------|-------|
        | Max degree | {max(degrees)} |
        | Min degree | {min(degrees)} |
        | Avg degree | {avg_degree} |
        | Network density | {density} |
        """)

with tab2:
    st.markdown("#### TPN Ranking Table")
    st.markdown(
        "**TPN = 0.4·TC + 0.3·PI + 0.3·CC** — only nodes with >1 triangle are eligible."
    )
    col_t, col_b = st.columns([1, 1.4])
    with col_t:
        st.dataframe(
            tpn_df.style.background_gradient(subset=["TPN"], cmap="YlOrRd"),
            width="stretch"
        )
    with col_b:
        fig = plot_tpn_bar(tpn_df, top_k=min(10, len(tpn_df)))
        st.pyplot(fig, width="stretch")

with tab3:
    st.markdown("#### Component Score Breakdown")
    st.markdown(
        "Shows how each perspective (TC, PI, CC) contributes to the final TPN score, "
        "normalised for visual comparison. Different methods provide complementary views — "
        "this is the key insight of the multiperspective approach."
    )
    fig = plot_component_scores(tpn_df, top_k=min(10, len(tpn_df)))
    st.pyplot(fig, width="stretch")

    st.markdown("---")
    st.markdown("#### Individual Measure Rankings")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**TC — Tr-Centrality**")
        tc_df = tpn_df[["Node","TC"]].sort_values("TC", ascending=False)
        st.dataframe(tc_df.reset_index(drop=True), width="stretch")
    with c2:
        st.markdown("**PI — Graph Entropy**")
        pi_df = tpn_df[["Node","PI"]].sort_values("PI", ascending=False)
        st.dataframe(pi_df.reset_index(drop=True), width="stretch")
    with c3:
        st.markdown("**CC — Constraint Coefficient** *(lower = more influential)*")
        cc_df = tpn_df[["Node","CC"]].sort_values("CC", ascending=True)
        st.dataframe(cc_df.reset_index(drop=True), width="stretch")

with tab4:
    st.markdown("#### Ranking Comparison: TPN vs Classical Centrality Measures")
    st.markdown(
        "Demonstrates that different centrality methods rank nodes differently — "
        "justifying the multiperspective approach. TPN aggregates these views into one robust score."
    )
    fig = plot_ranking_comparison(tpn_df, classical_df, top_k=min(top_k, len(tpn_df)))
    st.pyplot(fig, width="stretch")

    st.markdown("#### Classical Centrality Rankings")
    st.dataframe(
        classical_df[["TR","BC","CNC","PR"]].head(min(15, len(classical_df))),
        width="stretch"
    )

with tab5:
    st.markdown("#### Evaluation: Network Density Drop")
    st.markdown(
        "Removes the top-k nodes identified by each method and measures the resulting "
        "drop in network density. **A higher drop means the method better identifies "
        "the truly influential nodes** that hold the network together."
    )
    fig = plot_density_impact(density_df)
    st.pyplot(fig, width="stretch")
    st.dataframe(density_df, width="stretch", hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#adb5bd; font-size:0.8rem;">
    Complex Network Node Influence Analyzer ·
    Based on IEEE ICCC 2019 paper by <b>Auwal Tijjani Amshi</b> ·
    <a href="https://github.com/amshoo" style="color:#2980B9;">github.com/amshoo</a>
</div>""", unsafe_allow_html=True)
