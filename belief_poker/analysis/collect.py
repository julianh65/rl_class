"""Collect every eval file and the every-10-round training log lines of one launch into one JSON.

Runs on Torch (reads the Slurm logs): $BP_ROOT/.venv/bin/python belief_poker/analysis/collect.py [launch=v1]
Writes $BP_ROOT/results_<launch>.json; the copies in results/v1, results/v2 and results/v3
of this repo were made this way (v1 and v3 also had runs that are not in the paper, left out here).
"""
import glob
import json
import os
import re
import sys

ROOT = os.environ.get("BP_ROOT", "/scratch/jdh566/belief-poker")
KEEP = ["chips", "br", "frac_of_br", "card_benefit", "exploitability", "raise_rate", "fold_rate", "regret_total",
        "regret_belief", "regret_action", "belief_tv", "belief_logscore", "belief_logscore_oracle", "oracle_chips",
        "oracle_gain", "uniform_chips", "sensitivity", "raise_gap", "fold_gap"]


def main():
    launch = sys.argv[1] if len(sys.argv) > 1 else "v1"
    out = f"{ROOT}/runs/{launch}"
    jobs = {}
    with open(f"{out}/jobs.txt") as f:
        for line in f:
            for m in re.finditer(r"([\w]+)=(\d+)", line):
                if m.group(1) != "dep":
                    jobs[m.group(1)] = m.group(2)
    data = {}
    for d in sorted(glob.glob(f"{out}/*/")):
        name = os.path.basename(d.rstrip("/"))
        run = {"evals": {}, "train": [], "done": os.path.exists(d + "done.json") or os.path.exists(d + "sft_done.json")}
        for path in glob.glob(d + "eval_*.json"):
            with open(path) as f:
                ev = json.load(f)
            run["evals"][os.path.basename(path)[5:-5]] = {
                "step": ev.get("step"), "K": ev.get("K"), "train_names": ev.get("train_names"),
                "metrics": {o: {k: m.get(k) for k in KEEP} for o, m in ev["metrics"].items()},
                "snippets": ev.get("snippets", [])[:6]}
        jid = jobs.get(name)
        logs = glob.glob(f"{ROOT}/logs/bp-{name}-{jid}.out") if jid else []
        for lf in logs:
            with open(lf, errors="ignore") as f:
                for line in f:
                    if line.startswith('{"round"'):
                        try:
                            run["train"].append(json.loads(line))
                        except Exception:
                            pass
        data[name] = run
    with open(f"{ROOT}/results_{launch}.json", "w") as f:
        json.dump(data, f)
    print(len(data), "runs;", sum(len(r["train"]) for r in data.values()), "train rows")


if __name__ == "__main__":
    main()
