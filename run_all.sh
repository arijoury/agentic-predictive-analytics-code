#!/usr/bin/env bash
# Regenerate the data and run every chapter example (offline replay by default).
# Usage: ./run_all.sh            (APA_PROVIDER=anthropic ./run_all.sh for live runs)
set -euo pipefail
cd "$(dirname "$0")"
python -m apa.data.synth_retention
for f in chapters/ch0*/[0-9]*.py; do
  case "$f" in *05_repeat_runs.py) [ "${APA_PROVIDER:-replay}" = replay ] && continue;; esac
  echo; echo "################ $f"; python "$f"
done
