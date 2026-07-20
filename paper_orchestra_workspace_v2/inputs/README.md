# PaperOrchestra v2 workspace

Comparative LightGCN / graph-variant / hybrid-rerank study.

Initialize remaining folders (if needed):

```bash
python external/PaperOrchestra/skills/paper-orchestra/scripts/init_workspace.py \
  --out paper_orchestra_workspace_v2
```

Then ensure `inputs/{idea,experimental_log,template,conference_guidelines}` are present
(already seeded) and run the paper-orchestra pipeline on this workspace after
`benchmarks/recbole_lightgcn/run_all_batches.sh` finishes and
`experimental_log.md` is filled with final numbers.
