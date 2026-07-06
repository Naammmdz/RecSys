# PaperOrchestra Inputs

After running experiments, provide PaperOrchestra with these files:

```text
docs/research_plan.md
docs/tool_workflow.md
docs/seed_papers.md
experiments/latest/metrics.json
experiments/latest/metrics_table.md
experiments/latest/experimental_log.md
reports/paper/main.tex
reports/paper/references.bib
```

Requested manuscript structure:

1. Abstract
2. Introduction
3. Related Work
4. Methodology
5. Experimental Setup
6. Results and Discussion
7. Threats to Validity
8. Conclusion

Style requirements:

- Keep the paper academic but understandable for an undergraduate research
  project.
- Explain LightGCN and KG reranking with equations or pseudocode where useful.
- Include the metric table from `experiments/latest/metrics_table.md`.
- Do not claim production readiness. Frame the system as a research prototype
  connected to a microservices movie platform.
