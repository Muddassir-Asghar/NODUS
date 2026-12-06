#!/usr/bin/env bash
# Session 2: the frozen v2 test run, in three batches on one output (plan §8 D5).
source <scratch dir>/s2_env.sh
SP=<scratch dir>
echo "commit $(git rev-parse HEAD)"; git status --short -- src data/eval/agent_cases_v2.json data/eval/agent_cases_v2.freeze.json

run() {   # run <conditions> <phases>, then require every job of it to be recorded (one resume allowed)
  for try in 1 2; do
    echo "=== BATCH $1 phases $2 try $try $(date '+%F %T')"
    venv/bin/python src/evaluation/agent_benchmark.py --design v2 --conditions "$1" --phases "$2" --seeds 0 --concurrency 8
    echo "=== exit $? $(date '+%F %T')"
    if venv/bin/python $SP/batch_complete.py "$1" "$2"; then echo "=== COMPLETE $1 phases $2"; return 0; fi
  done
  echo "=== INCOMPLETE $1 phases $2: stopping"; exit 1
}
run S-v2,M-v2 1
run M-v2-same 1
run SN-v2 2
run M-v2-K1,M-v2-nodiag 1
run S-v2,M-v2 3
echo "=== ALL DONE $(date '+%F %T')"
