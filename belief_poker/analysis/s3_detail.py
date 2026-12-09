"""Stage-3 (opponent switch) detail: seed means vs Y, X and trapper, and per-seed trajectories vs Y.

Usage: python3 belief_poker/analysis/s3_detail.py [runs_dir]   (default: results/v1/runs in this repo)
"""
import json
import os
import statistics as st
import sys

KEYS = ["chips", "frac_of_br", "belief_tv", "belief_logscore", "belief_logscore_oracle", "oracle_gain",
        "sensitivity", "regret_belief", "regret_action", "raise_rate", "fold_rate", "card_benefit"]


def load(runs_dir, run, tag="final"):
    path = os.path.join(runs_dir, run, f"eval_{tag}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def row(runs_dir, name, runs, opp):
    vals = {k: [] for k in KEYS}
    for r in runs:
        d = load(runs_dir, r)
        if not d or opp not in d["metrics"]:
            continue
        for k in KEYS:
            v = d["metrics"][opp].get(k)
            if v is not None:
                vals[k].append(v)
    out = [name.ljust(22)]
    for k in KEYS:
        xs = vals[k]
        out.append((f"{st.mean(xs):+.3f}" if xs else "   -  ").rjust(7))
    return " ".join(out)


def main():
    runs_dir = (sys.argv[1] if len(sys.argv) > 1
                else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/v1/runs"))
    groups = [("sft_belief", ["sft_belief"]), ("sft_action", ["sft_action"])]
    for s in ("s1", "s2"):
        for c in "ABC":
            groups.append((f"{s}_{c}", [f"{s}_{c}_seed{i}" for i in (1, 2, 3)]))
    for c in ("A_chips", "B_chips", "C_chips", "C_belief_only"):
        groups.append((f"s3_{c}", [f"s3_{c}_seed{i}" for i in (1, 2, 3)]))
    for opp in ("bluffer", "honest_caller", "trapper"):
        print(f"\n### vs {opp} (seed means)")
        print(" ".join(["group".ljust(22)] + [k[:7].rjust(7) for k in KEYS]))
        for name, runs in groups:
            print(row(runs_dir, name, runs, opp))
    print("\n### Y %BR trajectory per seed (round0 -> 12 -> 22 -> 32 -> final), and Y belief_tv")
    for c in ("A_chips", "B_chips", "C_chips", "C_belief_only"):
        for i in (1, 2, 3):
            r = f"s3_{c}_seed{i}"
            tr, tv, ls = [], [], []
            for tag in ("round0", "round12", "round22", "round32", "final"):
                d = load(runs_dir, r, tag)
                m = d["metrics"]["bluffer"] if d else None
                tr.append(f"{m['frac_of_br']:+.2f}" if m else "  -  ")
                tv.append(f"{m['belief_tv']:.3f}" if m and m.get("belief_tv") is not None else "  -  ")
                ls.append(f"{m['belief_logscore']:+.3f}" if m and m.get("belief_logscore") is not None else "  -  ")
            print(f"{r:24s} Y%BR {' '.join(tr)} | Y TV {' '.join(tv)} | Y logscore {' '.join(ls)}")


if __name__ == "__main__":
    main()
