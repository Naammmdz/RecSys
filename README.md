# RecSys · Movie recommendations with LightGCN

RecSys ranks **which unseen movies to show next**, not how many stars a viewer will give a film. A PyTorch model learns from watch and rating events; a FastAPI service uses its exported embeddings to rank movies. A first-time viewer gets trending titles instead of a prediction from an embedding that does not exist.

Two parts of this project answer different questions:

| | Question | Where to look |
|---|---|---|
| **Movie application** | How do you train a recommender on platform events, deploy a new version and still serve users it cannot score? | [Model](recommendation_backend/app/model_serving_service/lightgcn_model.py) · [Home feed](recommendation_backend/app/recommendation_service/service.py) |
| **Research benchmark** | With the trained model held fixed, does reranking by metadata improve relevance, diversity, or both? | [Experiment and reproduction notes][benchmark] · [Results by dataset and variant][results] |

## From a watch event to a ranked list

```mermaid
flowchart LR
    A["Watch, rating and favorite events"] --> B["Positive user–movie pairs"]
    B --> C["Chronological split"]
    C --> D["Train LightGCN on train edges"]
    D --> E["Versioned embeddings + evaluation"]
    E --> F["Operator promotes and reloads"]
    F --> G["FastAPI home feed"]
    H["Trending and catalog candidates"] --> G
    G --> I["Filter and diversify the list"]
```

### 1. Build the graph

The [dataset builder](recommendation_backend/app/training_pipeline/build_dataset.py) keeps the latest rating for each user–movie pair, respects rating removals and combines it with other activity. For example, a completed watch contributes **+5** and a dislike **−3**. After optional time decay, a pair becomes an edge only if its total is positive. **Event weights decide whether an edge exists; the model does not treat a +5 edge as five copies of a +1 edge.**

Pairs are [sorted by their last event time](recommendation_backend/app/training_pipeline/split.py) and divided globally into approximately **80% train / 10% validation / 10% test**. Only training rows define the user and movie ID mappings and graph. A user or movie first seen later has no learned embedding.

### 2. Learn a ranking, then select an artifact

LightGCN starts with a vector per user and movie. Each layer aggregates neighboring vectors on the degree-normalized user–movie graph. The model averages the initial and propagated vectors, then scores a pair by their dot product. This lets two viewers who watched similar films influence each other's rankings without requiring genre labels. Defaults are **64 dimensions and 3 propagation layers**.

The [trainer](recommendation_backend/app/training_pipeline/train_lightgcn.py) uses Bayesian Personalized Ranking (BPR): it rewards the model for ranking a positive film above a sampled alternative, normally one outside the viewer's train history. An unobserved film is **not** a confirmed dislike. With eligible validation rows and early stopping enabled, **validation NDCG@10** selects the embeddings to export. Serving reads the exported `.npy` files; `model.pt` stores the final training state, which need not be the selected epoch.

A [candidate build](recommendation_backend/scripts/train_candidate.sh) writes versioned embeddings, ID maps, a manifest and evaluation. It does **not** make a model active. The [registry](recommendation_backend/app/model_serving_service/registry_cli.py) supports promotion checks, a smoke inference and rollback; the serving process reloads the active artifact separately.

### 3. Serve a viewer, including a first-time viewer

| Viewer history | What the [home endpoint](recommendation_backend/app/recommendation_service/service.py) does |
|---|---|
| No positive events | Use recent event-based trending; fill from the latest catalog titles when needed. |
| Some history, below the configured threshold (default **5** positive events) | Find movies related to the viewer's history by genre or country; fill gaps with recent titles. |
| Enough history | Generate candidates from history, co-visitation, trending and recent titles. For a mapped viewer, also score the trained catalog using precomputed embeddings. If the model has no usable scores, fall back to the non-model pool. |

The home route removes seen, blocked and unavailable titles before diversifying the list. Optional metadata-graph reranking is a **post-processing** step, not another LightGCN layer. A response trace records candidate sources, model version and fallback use. See the [candidate generators](recommendation_backend/app/recommendation_service/candidate_generators.py), [filters](recommendation_backend/app/recommendation_service/filters.py) and [scorer](recommendation_backend/app/model_serving_service/service.py).

## What the measurements show

**Application evaluation.** The [evaluator](recommendation_backend/app/training_pipeline/evaluate.py) reports held-out hit rate, NDCG, recall and precision at 10, plus coverage and popularity bias. Only users and movies known at train time contribute to these ranking metrics: they do not measure the cold-start experience. LightGCN excludes each user's train-seen films; the popularity and random baselines reuse one list for all users without that mask. Apply the same per-user candidate rules before claiming lift over either baseline.

**Controlled experiment.** The team's *Improving Original LightGCN with Metadata-Graph Evidence and Diversity Reranking* studies a separate RecBole implementation. Across MovieLens 100K, MovieLens 1M, Amazon Beauty and Amazon Digital Music, the experiment reuses the same checkpoint and top-500 candidates **within each dataset and seed**. It compares five lists: original ranking, MMR, history–metadata overlap, a diversity term, and both terms together. NDCG@20 measures relevance near the top; ILD@20 measures how different the recommended items' attributes are from one another.

| Result from the [three-seed ablation][results] | Interpretation |
|---|---|
| **MovieLens 1M:** both terms changed NDCG@20 by **+0.13% ± 0.17%** relative to original LightGCN. | The mean gain was smaller than the variation across seeds; this is not evidence of a dependable movie-ranking improvement. |
| **Amazon Digital Music:** evidence alone changed NDCG@20 by **+5.93% ± 1.67%**, but mean ILD fell from **0.5770 to 0.5488**. Adding diversity kept **+4.58% ± 1.71%** relative NDCG and raised ILD to **0.5900**. | Category evidence helped relevance here, but also made the list more repetitive. Adding diversity preserved most of the relevance gain while exceeding the baseline's diversity. |

Deltas are mean relative changes ± standard deviation across seeds 42, 43 and 44, not percentage-point changes. These are **offline research results**, not measured gains in the application or in user engagement. [Full results][results] · [Experiment runner][runner] · [Public research manuscript][manuscript].

## Run and inspect

From the repository root, with Docker Compose installed:

```bash
cp .env.example .env   # first checkout only; configure local credentials before starting
docker compose up -d --build
docker compose ps
curl -fsS http://localhost:8000/health
```

Open the recommendation API at <http://localhost:8000/docs> or the Java gateway at <http://localhost:8080/swagger-ui.html>. A healthy service does not mean a trained artifact is active. Model weights and training data are not shipped on `main`.

With sufficient events in the local database, build and evaluate a candidate **without promoting it**:

```bash
docker compose exec -T recommendation-service bash scripts/train_candidate.sh
docker compose exec -T recommendation-service cat artifacts/models/lightgcn/latest/evaluation.json
```

Use the [MovieLens import and offline-training guide](docs/MOVIELENS_RUNBOOK.md) for a dataset-backed example. Use local demo or synthetic data to check wiring, not to report model quality. To run the controlled research experiment instead, follow the [benchmark instructions][benchmark] on the research branch.

**Platform reference:** the [local service runbook](docs/LOCAL_SERVICE_RUNBOOK.md) covers Docker vs. IDE startup, ports and health checks; [frontend integration](docs/FE_API_CONTRACT.md) describes the client contract. The application includes a Spring Boot gateway, catalog and identity services, Eureka, Keycloak, PostgreSQL and Redis alongside the Python recommender. See the [recommendation service guide](recommendation_backend/README.md) for endpoints, dependencies and staging limitations. Example credentials are for local development only.

**Provenance.** This repository is a sanitized snapshot of the [original team backend at `b7c63ac`][upstream]. Contributor history remains [upstream](https://github.com/LGL-aml/MSS301-MovieRecomendSystem). The independent [research branch](https://github.com/Naammmdz/RecSys/tree/research/lightgcn-benchmark) preserves the experiment code, configuration and result tables.

[upstream]: https://github.com/LGL-aml/MSS301-MovieRecomendSystem/tree/b7c63ace86dfb88ec882a705134ea339235563cd
[benchmark]: https://github.com/Naammmdz/RecSys/tree/81fd29f469f2bf881a49ea7870ae37ea81a9032c/benchmarks/recbole_lightgcn
[results]: https://github.com/Naammmdz/RecSys/blob/81fd29f469f2bf881a49ea7870ae37ea81a9032c/benchmarks/recbole_lightgcn/results/lightgcn_hybrid_ablation.md
[runner]: https://github.com/Naammmdz/RecSys/blob/81fd29f469f2bf881a49ea7870ae37ea81a9032c/benchmarks/recbole_lightgcn/run_ablation_multiseed.sh
[manuscript]: https://github.com/Naammmdz/RecSys/blob/81fd29f469f2bf881a49ea7870ae37ea81a9032c/paper_orchestra_workspace_v2/final/paper.pdf
