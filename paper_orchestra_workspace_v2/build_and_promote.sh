#!/usr/bin/env bash
# Build comparative paper PDF with tectonic and promote to reports/paper/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
DRAFT="$ROOT/drafts"
FINAL="$ROOT/final"
DEST="$REPO/reports/paper"

mkdir -p "$FINAL/figures" "$DEST/figures"
cp -f "$DRAFT/paper.tex" "$FINAL/paper.tex"
cp -f "$DRAFT/intro_relwork.tex" "$FINAL/intro_relwork.tex"
cp -f "$ROOT/refs.bib" "$FINAL/refs.bib"
cp -f "$ROOT/figures/"*.png "$FINAL/figures/" 2>/dev/null || true
cp -f "$REPO/reports/paper/figures/"*.png "$FINAL/figures/" 2>/dev/null || true

cd "$FINAL"
tectonic -X compile paper.tex || tectonic paper.tex

cp -f "$FINAL/paper.tex" "$DEST/main.tex"
cp -f "$FINAL/paper.pdf" "$DEST/main.pdf"
cp -f "$FINAL/refs.bib" "$DEST/refs.bib"
cp -f "$FINAL/intro_relwork.tex" "$DEST/intro_relwork.tex"
cp -f "$FINAL/figures/"*.png "$DEST/figures/" 2>/dev/null || true
echo "Promoted PDF to $DEST/main.pdf"
