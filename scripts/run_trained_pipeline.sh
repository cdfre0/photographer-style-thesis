#!/usr/bin/env bash
# Full pipeline without LLM calls, after both downloads have finished.
# Usage (Git Bash, from the project folder): bash scripts/run_trained_pipeline.sh
# Every step is resumable; the log of each step goes to logs/pipeline.log.
set -euo pipefail
cd "$(dirname "$0")/.."
P=".venv/Scripts/python.exe -W ignore -m pstyle"
step() { echo; echo "=== $(date +%T) $*"; $P "$@"; }
{
  step loc-download          # nothing left to fetch: rebuilds the manifest rows for 'loc'
  step commons-download      # same for 'commons' (cached API answers, no requests)
  step preprocess
  step embed --backbone clip_b16
  step split
  step dataset-stats
  step embed --backbone siglip_b16
  step embed --backbone dinov2_b14
  step embed --backbone clip_b16 --gray
  step embed --backbone clip_b16 --center 0.7
  step topics                # subject scores + per-photographer subject profiles
  for pool in archive modern; do
    for bb in clip_b16 siglip_b16 dinov2_b14; do
      step probe --pool $pool --backbone $bb
    done
    step probe  --pool $pool --backbone clip_b16 --gray
    step probe  --pool $pool --backbone clip_b16 --center 0.7
    step probe  --pool $pool --backbone clip_b16 --topics          # subject-only control
    step probe  --pool $pool --backbone clip_b16 --random-split    # leakage control
    step metric --pool $pool --backbone clip_b16
    step metric --pool $pool --backbone dinov2_b14
    step finetune --pool $pool
  done
  step report
  step compare --pool archive
  step compare --pool modern
  echo "=== $(date +%T) done"
} 2>&1 | tr '\r' '\n' | grep --line-buffered -v -E "[0-9]+/[0-9]+ \[[0-9:]+<" >> logs/pipeline.log
