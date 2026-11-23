"""Summarize every run in a launch directory from its eval_*.json files.

Usage: python3 report.py /scratch/jdh566/belief-poker/runs/<launch> [--snippets N]
Prints one row per run (latest evaluation) plus per-condition means for each stage.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

COLS = [
    ("X chips", "honest_caller/chips"), ("X %BR", "honest_caller/frac_of_br"),
    ("Y chips", "bluffer/chips"), ("Y %BR", "bluffer/frac_of_br"), ("Y oracle+", "bluffer/oracle_gain"),
    ("train %BR", "mean_train/frac_of_br"), ("heldout chips/BR", "pooled_heldout"),
    ("belief TV", "mean_heldout/belief_tv"), ("sens", "mean_heldout/sensitivity"),
    ("card+", "mean_heldout/card_benefit"), ("regret b/a", "regret"), ("expl", "mean_heldout/exploitability"),
]


def pooled_heldout(ev):
    """Total chips over total best-response value across held-out opponents. Unlike the mean of
    per-opponent %BR, this is not dominated by opponents with a small best-response value."""
    train = set(ev.get("train_names") or [])
    held = [m for name, m in ev["metrics"].items() if name not in train]
    br = sum(m["br"] for m in held)
    return sum(m["chips"] for m in held) / br if held and br else None


def latest_eval(run_dir):
    files = glob.glob(os.path.join(run_dir, "eval_*.json"))
    if not files:
        return None, None

    def order(f):
        tag = os.path.basename(f)[5:-5]
        if tag == "final":
            return 10 ** 9
        m = re.search(r"(\d+)", tag)
        return int(m.group(1)) if m else -1
    f = max(files, key=order)
    with open(f) as fh:
        return os.path.basename(f)[5:-5], json.load(fh)


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:+.3f}" if abs(v) < 10 else f"{v:.0f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("launch")
    ap.add_argument("--snippets", type=int, default=0)
    args = ap.parse_args()
    runs = sorted(d for d in glob.glob(os.path.join(args.launch, "*")) if os.path.isdir(d))
    header = ["run", "eval", "status"] + [c for c, _ in COLS]
    rows, by_cond = [], defaultdict(list)
    for d in runs:
        name = os.path.basename(d)
        tag, ev = latest_eval(d)
        if ev is None:
            rows.append([name, "-", "no eval yet"] + ["-"] * len(COLS))
            continue
        s = ev.get("summary", {})
        status = "done" if os.path.exists(os.path.join(d, "done.json")) or os.path.exists(
            os.path.join(d, "sft_done.json")) else ("paused" if os.path.exists(os.path.join(d, "paused.json"))
                                                    else "running")
        vals = []
        for c, k in COLS:
            if k == "regret":
                rb, ra = s.get("mean_heldout/regret_belief"), s.get("mean_heldout/regret_action")
                vals.append(f"{rb:.2f}/{ra:.2f}" if rb is not None else "-")
            elif k == "pooled_heldout":
                vals.append(pooled_heldout(ev))
            else:
                vals.append(s.get(k))
        rows.append([name, tag, status] + [fmt(v) for v in vals])
        m = re.match(r"(s\d)_([A-D](?:_[a-z_]+?)?)_seed\d+", name)
        if m:
            by_cond[m.group(1) + "_" + m.group(2)].append(vals)
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for r in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))
    if by_cond:
        print("\nCondition means over seeds (latest evals):")
        for cond, vs in sorted(by_cond.items()):
            means = []
            for i, (c, k) in enumerate(COLS):
                xs = [v[i] for v in vs if isinstance(v[i], float)]
                means.append(fmt(sum(xs) / len(xs)) if xs else "-")
            print(f"  {cond} (n={len(vs)}): " + ", ".join(f"{c} {m}" for (c, _), m in zip(COLS, means) if m != "-"))
    if args.snippets:
        for d in runs:
            tag, ev = latest_eval(d)
            if ev and ev.get("snippets"):
                print(f"\n=== {os.path.basename(d)} ({tag}) sample hands ===")
                for row in ev["snippets"][:args.snippets]:
                    print(f"vs {row[0]} | seat {row[1]} | you {row[2]} opp {row[3]} public {row[4]} | chips {row[5]}")
                    print("   " + row[6].replace("\n", "\n   "))


if __name__ == "__main__":
    main()
