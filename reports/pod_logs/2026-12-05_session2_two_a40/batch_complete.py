"""Exit 0 if every job of (conditions, phases) on the v2 test set has a record; prints the counts."""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.evaluation import agent_benchmark as AB
from src.evaluation import agent_cases as AC

conds, phases = sys.argv[1].split(","), [int(p) for p in sys.argv[2].split(",")]
cases, _ = AC.load_cases(AB.V2_TEST_CASES)
paths = AB.Paths(AB.PROJECT_ROOT / "reports" / "agent_benchmark_v2.json")
keys = set()
if paths.records.exists():
    for line in paths.records.read_text(encoding="utf-8").splitlines():
        try:
            keys.add(json.loads(line)["key"])
        except ValueError:
            pass
need = set()
for ph in phases:
    need |= {AB.job_key(*j) for j in AB.phase_jobs(cases, ph, conds, [0] if ph != 3 else AB.REPEAT_SEEDS, "v2")}
missing = need - keys
print(f"batch {sys.argv[1]} phases {sys.argv[2]}: {len(need) - len(missing)}/{len(need)} recorded")
sys.exit(1 if missing else 0)
