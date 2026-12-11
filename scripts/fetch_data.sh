#!/usr/bin/env bash
# Fetch the E0 reliability anchors. ~80MB, public, no auth.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/dices
BASE="https://raw.githubusercontent.com/google-research-datasets/dices-dataset/main"
echo "fetching DICES-350 (31MB)..."
curl -fsSL -o data/raw/dices/dices_350.csv "$BASE/350/diverse_safety_adversarial_dialog_350.csv"
echo "fetching DICES-990 (50MB)..."
curl -fsSL -o data/raw/dices/dices_990.csv "$BASE/990/diverse_safety_adversarial_dialog_990.csv"
echo "fetching HANNA (13MB)..."
mkdir -p data/raw/hanna
curl -fsSL -o data/raw/hanna/hanna_stories_annotations.csv \
  "https://raw.githubusercontent.com/dig-team/hanna-benchmark-asg/main/hanna_stories_annotations.csv"

echo "fetching SummEval (8.8MB)..."
# The canonical host (storage.googleapis.com) now requires auth. This is a byte-identical
# mirror of the already-paired release: 1,600 rows, 3 experts + 5 crowdworkers kept
# separate, integer 1-5, and the CNN/DM source article included.
mkdir -p data/raw/summeval
curl -fsSL -o data/raw/summeval/model_annotations.aligned.paired.jsonl \
  "https://raw.githubusercontent.com/cambridgeltl/PairS/main/data/SummEval/model_annotations.aligned.paired.jsonl"

ls -lh data/raw/dices/ data/raw/hanna/ data/raw/summeval/
echo "done."
