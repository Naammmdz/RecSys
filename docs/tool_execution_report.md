# Tool Execution Report

## User Constraint

Use the GitHub research tools that can run without an API key.

## Tool Status

| Tool | Local repo | API key required for automatic run | Used in this repo |
|---|---|---:|---|
| AgentLaboratory | `external/AgentLaboratory` | Yes | Not executed; kept for later run with `OPENAI_API_KEY` or `DEEPSEEK_API_KEY`. |
| LitLLM | `external/LitLLM` | Yes for CLI generation/ranking | Not executed; related work was produced through PaperOrchestra no-key literature workflow. |
| PaperOrchestra | `external/PaperOrchestra` | No | Executed directly. |

## PaperOrchestra Steps Executed

1. Preflight validation:
   - `validate_inputs.py`
   - `check_idea_density.py`
   - `validate_consistency.py`
   - `check_tex_packages.py`

2. Outline Agent:
   - Created `paper_orchestra_workspace/outline.json`
   - Validated with `outline-agent/scripts/validate_outline.py`

3. Plotting Agent:
   - Rendered `paper_orchestra_workspace/figures/method_pipeline.png`
   - Rendered `paper_orchestra_workspace/figures/metrics_comparison.png`
   - Updated `metrics_comparison.png` and `ml32m_metrics_comparison.png` to the
     MovieLens 32M Config D epoch-90 ablation comparison after the all-user
     recomputation pass.
   - Used `plotting-agent/scripts/render_diagram.py`
   - Used `plotting-agent/scripts/render_matplotlib.py`

4. Literature Review Agent:
   - Created `paper_orchestra_workspace/raw_candidates.json`
   - Verified candidates with `literature-review-agent/scripts/openalex_client.py`
   - Deduplicated with `pre_dedup_candidates.py` and `dedupe_by_id.py`
   - Validated with `validate_pool.py`
   - Generated BibTeX with `bibtex_format.py`
   - Checked citation coverage with `citation_coverage.py`

5. Section Writing Agent:
   - Extracted metrics with `section-writing-agent/scripts/extract_metrics.py`
   - Created `paper_orchestra_workspace/drafts/paper.tex`
   - Final package written to `paper_orchestra_workspace/final/`
   - Updated `paper_orchestra_workspace/metrics.json`,
     `paper_orchestra_workspace/inputs/experimental_log.md`, and
     `paper_orchestra_workspace/claim_evidence_report.json` so the main final
     table uses only Config D epoch-90 LightGCN-family ablation metrics.

6. Quality gates:
   - `orphan_cite_gate.py`: pass
   - `latex_sanity.py`: pass with non-blocking warnings
   - `anti_leakage_check.py`: pass
   - `claim_evidence_gate.py`: pass
   - `citation_coverage.py`: pass, 11/11 citations covered

## Output

- Main manuscript: `reports/paper/main.tex`
- Bibliography: `reports/paper/refs.bib`
- Figures: `reports/figures/`
- PaperOrchestra final package: `paper_orchestra_workspace/final/`

## Remaining External Dependency

`pdflatex` is available through the extracted BasicTeX user-space path
`/tmp/basictex-root/usr/local/texlive/2026basic/bin/universal-darwin/pdflatex`.
The paper is compiled with the `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`
sequence, producing `reports/paper/main.pdf`.
