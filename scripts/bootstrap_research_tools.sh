#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="$ROOT/external"
mkdir -p "$EXTERNAL_DIR"

clone_or_update() {
  local name="$1"
  local url="$2"
  local target="$EXTERNAL_DIR/$name"
  if [[ -d "$target/.git" ]]; then
    echo "Updating $name"
    git -C "$target" pull --ff-only
  else
    echo "Cloning $name"
    git clone "$url" "$target"
  fi
}

clone_or_update "AgentLaboratory" "https://github.com/SamuelSchmidgall/AgentLaboratory.git"
clone_or_update "LitLLM" "https://github.com/LitLLM/LitLLM.git"
clone_or_update "PaperOrchestra" "https://github.com/Ar9av/PaperOrchestra.git"

cat <<'MSG'

Research tools are available under external/.

Recommended next steps:
1. Read docs/tool_workflow.md.
2. Install each tool in its own environment.
3. Use experiments/latest/experimental_log.md and reports/paper/main.tex as
   inputs for PaperOrchestra.

MSG
