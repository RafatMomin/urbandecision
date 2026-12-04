#!/usr/bin/env bash
# Resume whatever is unfinished. Safe to run any number of times:
# finished data shards, training runs (final.pt) and evaluations (results/raw/*.json) are skipped,
# interrupted training runs continue from checkpoints/<method>/seed<k>/last.pt.
#
# Polite by default: the Python process lowers its own priority (nice 19 / IDLE on Windows)
# and caps itself at 25% of GPU memory if another job is on the GPU (<2 GB free -> CPU).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python; fi
NICE=""
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) ;;  # Windows: the Python code lowers its own priority instead
  *) command -v nice >/dev/null 2>&1 && NICE="nice -n 19" ;;
esac

$PY -c "import json;s=json.load(open('progress.json'));[print(f'{k:22s} {v[\"status\"]}') for k,v in s['phases'].items()]" 2>/dev/null || true
$NICE $PY scripts/run_pipeline.py --config "${1:-configs/default.yaml}"
