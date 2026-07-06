## §1 · Core Claim and Narrative
_Written by: outline-agent, Step 1_

**Core claim:** LightGCN is a practical applied graph collaborative filtering baseline across movie and e-commerce recommendation datasets when evaluated under one RecBole full-ranking protocol.

**Narrative tension:** The project previously contained strong single-system results, but a research paper needs a reproducible benchmark flow rather than a one-off service configuration. The paper therefore focuses on controlled evaluation across dataset scale, domain, and sparsity.

**Key novelty framing:** The contribution is applied evaluation and artifact clarity, not a new recommendation architecture.

**Outline decisions:**
- Plotting plan: 2 figures, both driven by `experimental_log.md`.
- Related Work clusters: collaborative filtering and implicit ranking; graph collaborative filtering; benchmark frameworks and datasets.
- Section structure: Introduction; Related Work; Methodology; Experimental Setup; Results and Discussion; Threats to Validity; Conclusion.

**Potential weaknesses identified at outline stage:**
- No epoch-level learning curves are available for all three datasets.
- No non-LightGCN baseline is included in the current benchmark.
- The original LightGCN paper uses different datasets, so comparison must remain contextual.

## §3 · Figure Insights
_Written by: plotting-agent, Step 2_

**Figures produced:**
| figure_id | type | key insight the figure communicates |
|---|---|---|
| fig_ranking_quality | plot | MovieLens 100K and MovieLens 1M have similar Recall@20, while MovieLens 1M has the strongest NDCG@20 and Amazon Beauty is lower. |
| fig_graph_statistics | plot | Amazon Beauty remains much sparser than the movie datasets after processing, which supports the interpretation that it is the harder graph. |

**Surprising patterns in the data:**
- ML-1M has more interactions than ML-100K-positive but slightly lower Recall@20, while NDCG@20 is higher.
- Amazon Beauty has fewer processed interactions than ML-1M and much higher sparsity.

**Section writing implications:**
- `fig_ranking_quality` should be discussed in Results because it summarizes the primary metrics.
- `fig_graph_statistics` should be discussed in Results and Threats to Validity because it explains the role of sparsity.

## §2 · Literature Landscape
_Written by: literature-review-agent, Step 3_

**What the literature says about the core claim:**
LightGCN is grounded in graph collaborative filtering and BPR-style implicit recommendation. The verified pool supports a paper framed as an applied benchmark rather than a new model contribution.

**Strongest prior work (must address in the paper):**
- `he2020lightgcn`: primary model reference and contextual comparison source.
- `zhao2021recbole`: benchmark framework reference.
- `wang2019neural`: graph collaborative filtering predecessor.
- `rendle2009bpr`: pairwise implicit-feedback objective.

**Gaps confirmed by the literature:**
- This paper does not reproduce the original LightGCN dataset suite and must describe its comparison as contextual.
- Metrics depend on preprocessing and evaluation protocol, so the paper must avoid direct SOTA claims.

**Baseline comparisons — verification status:**
| Baseline | In citation_pool? | Confidence tier |
|---|---|---|
| LightGCN | yes | high |
| NGCF | yes | high |
| BPR | yes | medium |
| RecBole | yes | high |

**Related Work cluster coverage:**
| Cluster | Papers found | Notes |
|---|---:|---|
| Collaborative filtering and implicit ranking | 4 | Matrix factorization, BPR, NCF, and LightGCN are covered. |
| Graph collaborative filtering | 2 | NGCF and LightGCN are covered. |
| Benchmark frameworks and datasets | 3 | RecBole, MovieLens, and Amazon review data are covered. |

**Anything the section-writing agent should know:**
- Semantic Scholar public search was rate-limited during the run. The pool was checked with Crossref/OpenAlex and has no low/conflict entries.
- Do not cite papers outside `refs.bib`.
