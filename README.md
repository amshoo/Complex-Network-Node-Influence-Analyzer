# 🕸️ Complex Network Node Influence Analyzer

A Python tool for identifying the most influential nodes in complex networks using the **multiperspective TPN algorithm** — directly implementing the research from:

> **"Most Powerful Node Identification in Complex Network Using a Multiperspective Approach"**
> Auwal Tijjani Amshi — IEEE ICCC 2019
> DOI: [10.1109/ICCC47050.2019.9064208](https://doi.org/10.1109/ICCC47050.2019.9064208)

---

## 🧠 Algorithm Overview

The key insight is that **no single centrality measure captures the full picture** of node influence. The TPN (Total Power of Node) algorithm combines three complementary perspectives:

```
Input: Network Graph G(V, E)
            │
            ▼
┌─────────────────────────────────────────────────────────────┐
│           Selection Constraint (NT_i > 1)                   │
│   Only nodes participating in >1 triangle are eligible      │
└───────────┬─────────────────────────────────────────────────┘
            │
    ┌───────┴────────┐
    ▼                ▼                        ▼
┌────────┐     ┌──────────┐           ┌──────────────┐
│   TC   │     │    PI    │           │      CC      │
│Tr-Cent.│     │  Graph   │           │  Constraint  │
│        │     │ Entropy  │           │  Coefficient │
└────────┘     └──────────┘           └──────────────┘
    │                │                        │
    └───────┬─────────────────────────────────┘
            ▼
    TPN = 0.4·TC + 0.3·PI + 0.3·CC
            │
            ▼
    Ranked node influence list
```

### The Three Measures

| Measure | What it captures | Formula |
|---------|-----------------|---------|
| **TC** (Tr-Centrality) | Triangle neighbourhood structure — nodes forming many tight clusters are more influential | `TC_i = 3(sdeg_i−1) − (2N_i + NT_i) + Σsdeg_i + TR_i` |
| **PI** (Graph Entropy) | Information-theoretic view — entropy of the subgraph around the node | `PI_i = (log(Σdeg_i) + NT_i) − Σ[p_j · log(deg_j)]` |
| **CC** (Constraint Coefficient) | Structural holes (Burt) — less constrained nodes span more network regions | `CC_i = Σ_j (p_ij + Σ_q p_iq·p_qj)²` |

### Weights
- **TC: 0.4** — Primary innovation of the paper; triangle structure is the main driver
- **PI: 0.3** — Entropy gives a distinct information-theoretic view
- **CC: 0.3** — Structural hole constraint captures broker position

---

## Tr-Centrality

A Tr-Centrality is a novel centrality introduced in the conference paper <a href="https://ieeexplore.ieee.org/document/9064208">Most Powerful Node Identification in Complex Network Using a Multiperspective Approach</a> with the aim of identifying social influence in a given complex network.

Tr-Centrality is the Extension of Gruebler's Equation which originally <a href="http://users.encs.concordia.ca/~nrskumar/Index_files/Mech343/Mobility%20and%20Grashof.pdf">Gruebler's Equation</a> is used to calculate the degree of freedom of a planar mechanism, which can also be represented as the power or mobility of a planar mechanism.

**Steps:**

<li>We introduce a new centrality equation that adopts or extends from Gruebler's Equation to identify the local strength of a node on its neighbors.</li>

<li>Assuming a node's one-hop triangular connection signifies its local trustworthiness, we decompose the network graph into triangular structural sub-graphs for each and every node in the network. Nodes with no triangle-connected neighbors become irrelevant.</li>

<li>We then treat those one-hop triangular structural sub-graphs as a planar mechanism. By ignoring the mobility property of a planar mechanism, we can apply our improved Gruebler Equation as the qualified ranking of a node in a given complex network.</li>

<li>To evaluate the equation we used the Karate Club network and USAir97.</li>

---

## 🚀 Getting Started

**1. Clone**
```bash
git clone https://github.com/amshoo/complex-network-analyzer.git
cd complex-network-analyzer
```

**2. Install**
```bash
pip install -r requirements.txt
```

**3. Run**
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
complex-network-analyzer/
│
├── app.py           # Streamlit web interface (5 analysis tabs)
├── analyzer.py      # Core TPN algorithm (TC, PI, CC, TPN, evaluation)
├── visualizer.py    # All matplotlib visualizations
├── requirements.txt
└── README.md
```

---

## 🖥️ Features

| Tab | Description |
|-----|-------------|
| 🗺️ Network Graph | Interactive graph coloured by TPN score, degree distribution |
| 📊 TPN Rankings | Full ranked table + horizontal bar chart |
| 🔬 Component Breakdown | How TC, PI, CC each contribute per node |
| ⚖️ Method Comparison | TPN vs Triangle Ranking, Betweenness, Closeness, PageRank |
| 📉 Evaluation | Density-drop test: remove top-k nodes, measure network disruption |

---

## 📊 Demo Networks

Built-in networks (no file needed):

| Network | Nodes | Edges | Description |
|---------|-------|-------|-------------|
| Zachary's Karate Club | 34 | 78 | Classic social network benchmark |
| Les Misérables | 77 | 254 | Character co-appearance network |
| Florentine Families | 15 | 20 | Renaissance Florentine marriage network |
| Davis Southern Women | 18 | 14 | Bipartite event attendance network |

Or upload your own **edge list** (`.txt`):
```
0 1
0 2
1 3
2 3
```

---

## 📈 Sample Results (Zachary's Karate Club)

```
Top 5 Most Influential Nodes (TPN):
┌──────┬───────┬──────────┬────────┬──────────┐
│ Rank │ Node  │    TC    │   PI   │    TPN   │
├──────┼───────┼──────────┼────────┼──────────┤
│  1   │   0   │  61.50   │ 20.53  │  30.82   │
│  2   │  33   │  60.00   │ 17.48  │  29.30   │
│  3   │  32   │  51.00   │ 15.41  │  25.10   │
│  4   │   1   │  34.50   │ 14.30  │  18.19   │
│  5   │   2   │  30.00   │ 13.23  │  16.05   │
└──────┴───────┴──────────┴────────┴──────────┘

Nodes 0 and 33 = the two known faction leaders ✓
```

---

## 🔬 Evaluation Method

Nodes identified by each method are removed from the network.
The resulting **drop in network density** measures identification accuracy:
**higher drop = better at finding truly influential nodes.**

```
Method           Density Drop
TPN (Proposed)   0.0922  ← highest
TR               0.0922
PR               0.0922
BC               0.0824
CNC              0.0651
```

---

## 👤 Author

**Auwal Tijjani Amshi**
PhD Candidate — Software Engineering, Northwestern Polytechnic University, Xi'an, China
MSc — Nanchang Hangkong University, China

🔗 [github.com/amshoo](https://github.com/amshoo) ·
[ResearchGate](https://www.researchgate.net/profile/Auwal-Amshi) ·
[IEEE Paper](https://doi.org/10.1109/ICCC47050.2019.9064208)
