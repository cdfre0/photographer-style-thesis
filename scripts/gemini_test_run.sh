#!/usr/bin/env bash
# Gemini test run (~40 zl): archive pool, the 50 pilot test images, 4 conditions + memorization.
# Usage (Git Bash, from the project folder): bash scripts/gemini_test_run.sh
# Needs: GEMINI_API_KEY in .env (or the environment) and billing set up for the key's project.
# Hard limit: llm.budget_usd in config.yaml (9 USD). Every answer is cached, so the script can
# be stopped and run again without paying twice. Log: logs/gemini-test-run.log
set -euo pipefail
cd "$(dirname "$0")/.."
P=".venv/Scripts/python.exe -W ignore -m pstyle"
step() { echo; echo "=== $(date +%T) $*"; $P "$@"; }
CONDS="fewshot_k1 fewshot_k5 describe closed_zero"
{
  step llm-check                                   # free: key valid, model available
  # 1. Warm-up, ~0.13 USD: proves billing works and measures real token use per call.
  step llm --pool archive --pilot 5 --conditions fewshot_k1
  # 2. Price the rest with the measured costs; stops here if it would exceed the budget.
  step llm --pool archive --pilot --conditions $CONDS --estimate
  step memorization --pool archive --pilot --estimate
  # 3. The test run itself (~7 USD estimated before measuring).
  step llm --pool archive --pilot --conditions $CONDS
  step memorization --pool archive --pilot
  step llm-cost
  step report
} 2>&1 | tee -a logs/gemini-test-run.log
