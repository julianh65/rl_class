"""Tables and figures for the paper, from the saved evaluation files.

Usage (from the repo root): python3 belief_poker/analysis/paper_results.py [results_dir=results]
Reads <results_dir>/v1/runs, v2/runs, v3/runs and v1_report, and writes to <results_dir>/paper:
  tables.md      every table, with per-seed values
  numbers.json   the same numbers, machine-readable
  fig_*.png      four figures (skipped with a note if matplotlib is not installed)
CPU only; about half a minute, most of it for the baselines.

Score everywhere: the model's total chips over the 12 test opponents (6 hand-written + 6 held-out
random) divided by the best response's total chips against them, in %. Tests compare seed means
with Welch's t-test (two-sided). Scores on training opponents use the ones in the run's evaluation
set: all of them for 1-4 training opponents, four of them for 8 and 16.
"""
import glob
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bottleneck as BN  # noqa: E402
import leduc as L  # noqa: E402
import opponents as O  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = os.path.join(RES, "paper")
TEST = list(O.NAMED) + [p.name for p in O.HELDOUT]
NAN = float("nan")


# ------------------------------------------------------------------ loading
def final_eval(run_dir):
    path = os.path.join(run_dir, "eval_final.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def pooled(metrics, names, key="chips"):
    if any(key not in metrics[n] for n in names):
        return NAN
    return 100 * sum(metrics[n][key] for n in names) / sum(metrics[n]["br"] for n in names)


def strict(x):
    """NaN -> None, so numbers.json is valid JSON for any parser."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    return x


def run_stats(run_dir):
    ev = final_eval(run_dir)
    m, train = ev["metrics"], ev["train_names"] or []
    seen = [n for n in train if n in m]
    tv = [m[n]["belief_tv"] for n in TEST if "belief_tv" in m[n]]
    return {
        "run": os.path.basename(run_dir),
        "test": pooled(m, TEST),
        "train": pooled(m, seen) if seen else NAN,
        "uniform": pooled(m, TEST, "uniform_chips"),   # belief replaced by equal odds
        "oracle": pooled(m, TEST, "oracle_chips"),     # belief replaced by the exact odds
        "belief_tv": st.mean(tv) if tv else NAN,
        "n_train": len(train),
        "diversity": O.diversity(train) if train else NAN,
        "nearest": st.mean(min(O.rate_distance(O.ALL[t], O.ALL[x]) for x in train) for t in TEST) if train else NAN,
    }


def runs(pattern):
    dirs = sorted(glob.glob(os.path.join(RES, pattern)), key=lambda d: (len(d), d))
    return [run_stats(d) for d in dirs if final_eval(d)]


GROUPS = {
    # main comparison: 16 training opponents
    "warm start (action)": runs("v1/runs/sft_action"),
    "warm start (belief)": runs("v1/runs/sft_belief"),
    "A": runs("v1/runs/s2_A_seed*") + runs("v3/runs/s2_A_seed*"),
    "B": runs("v1/runs/s2_B_seed*"),
    "C": runs("v1/runs/s2_C_seed*"),
    # two-step: the action sees the belief but not the report
    "warm start (two-step)": runs("v2/runs/sft_twostep"),
    "B two-step": runs("v2/runs/s2_B_2step_seed*"),
    "C two-step": runs("v2/runs/s2_C_2step_seed*"),
}
for cond in "AC":
    for n in (1, 2, 4, 8):
        GROUPS[f"{cond} sub{n}"] = runs(f"v3/runs/s2_{cond}_sub{n}_seed*")
for spec in ("narrow4", "wide4"):
    GROUPS[f"C {spec}"] = runs(f"v3/runs/s2_C_{spec}_seed*")


# ------------------------------------------------------------------ statistics
def betacf(a, b, x):
    """Continued fraction for the regularized incomplete beta function (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return h


def betainc(a, b, x):
    if x <= 0 or x >= 1:
        return 0.0 if x <= 0 else 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * betacf(a, b, x) / a
    return 1 - front * betacf(b, a, 1 - x) / b


def welch(xs, ys):
    """Difference of means, t, degrees of freedom and two-sided p (Welch's t-test)."""
    va, vb = st.variance(xs) / len(xs), st.variance(ys) / len(ys)
    t = (st.mean(xs) - st.mean(ys)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(xs) - 1) + vb ** 2 / (len(ys) - 1))
    return {"diff": st.mean(xs) - st.mean(ys), "t": t, "df": df, "p": betainc(df / 2, 0.5, df / (df + t * t))}


def corr(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.sqrt(
        sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))


def col(group, key):
    return [r[key] for r in GROUPS[group]]


def mean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return st.mean(xs) if xs else NAN


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else NAN


# ------------------------------------------------------------------ baselines
def baselines():
    held = [O.policy(n) for n in TEST]
    br = sum(L.br_policy(o)[0] for o in held)
    nash = L.cfr_plus(1000)
    train = [p.policy() for p in O.TRAIN_FAMILY]
    blind, _ = BN.fit(train, [BN.make_info(o) for o in train], BN.FORMATS["none"])
    blind_chips = sum(L.both_seats(BN.apply(blind, BN.make_info(o), BN.FORMATS["none"], {"hit": 0, "miss": 0}), o)
                      for o in held)
    return {
        "best response": 100.0,
        "report-blind best (one fixed strategy, fit on the 16 training opponents)": 100 * blind_chips / br,
        "always raise": 100 * sum(L.both_seats(L.ALWAYS_RAISE, o) for o in held) / br,
        "Nash (CFR+, 1000 iterations)": 100 * sum(L.both_seats(nash, o) for o in held) / br,
    }


# ------------------------------------------------------------------ report test (v1_report)
def report_test():
    out = {}
    for cond in "ABC":
        files = sorted(glob.glob(os.path.join(RES, "v1_report", f"s2_{cond}_seed*.json")))
        if not files:
            continue
        rows = []
        for path in files:
            with open(path) as f:
                rows.append(json.load(f)["results"])
        opps = list(rows[0])

        def get(fn):
            return mean([fn(r[o]) for r in rows for o in opps])
        out[cond] = {
            "seeds": len(rows), "opponents": opps,
            "score own report": 100 * get(lambda r: r["metrics"]["own"]["frac_of_br"]),
            "score no report": 100 * get(lambda r: r["metrics"]["none"]["frac_of_br"]),
            "score other report": 100 * get(lambda r: r["metrics"]["other"]["frac_of_br"]),
            "action shift, other report": get(lambda r: r["shift"]["other"]["action_shift"]),
            "action shift, other report, belief held fixed": get(lambda r: r["shift"]["other"].get("action_shift_fixed", NAN)),
            "best response action shift, other report": get(lambda r: r["perfect"]["action_shift"]),
        }
    return out


# ------------------------------------------------------------------ tables
def fmt(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def seeds(group, key="test"):
    return ", ".join(fmt(x) for x in col(group, key))


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    base = baselines()
    rt = report_test()
    tests = {f"{a} vs {b}": welch(col(a, "test"), col(b, "test")) for a, b in (
        ("C", "A"), ("B", "A"), ("C", "B"), ("B", "B two-step"), ("C", "C two-step"),
        ("C wide4", "C narrow4"), ("C wide4", "C sub4"), ("C sub4", "C narrow4"))}
    c_runs = GROUPS["C sub1"] + GROUPS["C sub2"] + GROUPS["C sub4"] + GROUPS["C sub8"] + GROUPS["C"] \
        + GROUPS["C narrow4"] + GROUPS["C wide4"]
    score = [r["test"] for r in c_runs]
    corrs = {
        "log2(number of training opponents)": corr(score, [math.log2(r["n_train"]) for r in c_runs]),
        "diversity (mean pairwise distance)": corr(score, [r["diversity"] for r in c_runs]),
        "minus distance from each test opponent to the nearest training opponent": corr(score, [-r["nearest"] for r in c_runs]),
    }

    md = ["# Results", "",
          "Generated by `belief_poker/analysis/paper_results.py`. Score: chips as % of the best response, "
          "pooled over the 12 test opponents (never trained on). Values are seed means; per-seed values are listed. "
          "Scores on training opponents are over the training opponents in the evaluation set: all of them for runs "
          "with 1-4 training opponents, four of them for runs with 8 or 16.", ""]

    md += ["## Baselines", "", table(["Strategy", "Score"], [[k, fmt(v)] for k, v in base.items()]), ""]

    md += ["## Main result (16 training opponents)", "",
           table(["Setup", "Seeds", "Test score", "SD", "Per seed", "Training opponents", "Belief error (TV)"],
                 [[g, len(GROUPS[g]), fmt(mean(col(g, "test"))), fmt(sd(col(g, "test"))), seeds(g),
                   fmt(mean(col(g, "train"))), fmt(mean(col(g, "belief_tv")), 3)]
                  for g in ("warm start (action)", "warm start (belief)", "A", "B", "C")]), ""]

    md += ["## Does the action use the belief? (belief replaced at test time)", "",
           "Exact odds: the exact card probabilities, rounded to the digits the model can write.", "",
           table(["Setup", "Equal odds", "Own belief", "Exact odds"],
                 [[g, fmt(mean(col(g, "uniform"))), fmt(mean(col(g, "test"))), fmt(mean(col(g, "oracle")))]
                  for g in ("warm start (belief)", "B", "C", "warm start (two-step)", "B two-step", "C two-step")]), ""]

    if rt:
        md += ["## Scouting-report test (opponents: " + ", ".join(next(iter(rt.values()))["opponents"]) + ")", "",
               "Action shift: total variation between the actions with the opponent's own report and with another "
               "opponent's report. \"Belief held fixed\" sets the belief to the exact card probabilities in both "
               "cases, so only the direct route from report to action is left. \"Reference player\" is the same shift "
               "for a player that takes each report as the truth and plays the best action for its card odds, rounded "
               "to digits as the model writes them. Scores in this table are the mean of the two opponents' own "
               "scores, not pooled.", "",
               table(["Setup", "Seeds", "Score own / none / other report", "Action shift", "Action shift, belief fixed",
                      "Reference player action shift"],
                     [[c, v["seeds"], " / ".join(fmt(v[k]) for k in ("score own report", "score no report", "score other report")),
                       fmt(v["action shift, other report"], 3), fmt(v["action shift, other report, belief held fixed"], 3),
                       fmt(v["best response action shift, other report"], 3)] for c, v in rt.items()]), ""]

    md += ["## Two-step (the action sees the belief, not the report)", "",
           table(["Setup", "Seeds", "Test score", "Per seed", "Belief error (TV)"],
                 [[g, len(GROUPS[g]), fmt(mean(col(g, "test"))), seeds(g), fmt(mean(col(g, "belief_tv")), 3)]
                  for g in ("warm start (two-step)", "B two-step", "C two-step", "B", "C")]), ""]

    count_rows = []
    for n in (1, 2, 4, 8, 16):
        row = [n]
        for cond in "AC":
            g = cond if n == 16 else f"{cond} sub{n}"
            row += [f"{fmt(mean(col(g, 'test')))} ({seeds(g)})", fmt(mean(col(g, "train")))]
        row.append(fmt(mean(col("C" if n == 16 else f"C sub{n}", "diversity")), 2))
        count_rows.append(row)
    md += ["## Number of training opponents", "",
           "1-8: nested random subsets of the 16 training opponents (`--train-set subN`); 16: the main runs.", "",
           table(["Opponents", "A test (per seed)", "A on own training opponents", "C test (per seed)",
                  "C on own training opponents", "Diversity"], count_rows), ""]

    md += ["## Variety at 4 training opponents (C)", "",
           "Narrow: one training opponent plus three near copies. Random: `sub4`. Wide: the four of the 16 that are "
           "furthest apart. Diversity: mean pairwise distance between the opponents' nine rates.", "",
           table(["Training set", "Seeds", "Diversity", "Test score", "Per seed", "On own training opponents"],
                 [[name, len(GROUPS[g]), fmt(mean(col(g, "diversity")), 2), fmt(mean(col(g, "test"))), seeds(g),
                   fmt(mean(col(g, "train")))]
                  for name, g in (("narrow", "C narrow4"), ("random", "C sub4"), ("wide", "C wide4"))]), "",
           "Correlation of C's test score with, over all " + str(len(c_runs)) + " C runs:", "",
           table(["Predictor", "r"], [[k, fmt(v, 2)] for k, v in corrs.items()]), ""]

    md += ["## Significance (Welch's t-test on seed means)", "",
           table(["Comparison", "Difference", "t", "df", "p"],
                 [[k, fmt(v["diff"]), fmt(v["t"], 2), fmt(v["df"], 1), fmt(v["p"], 3)] for k, v in tests.items()]), ""]

    with open(os.path.join(OUT, "tables.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump(strict({"baselines": base, "groups": GROUPS, "tests": tests, "correlations": corrs,
                          "report_test": rt}), f, indent=1, allow_nan=False)
    print("\n".join(md))
    figures(base)


# ------------------------------------------------------------------ figures
COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "ws": "#8a94a3", "ink": "#1a1a1a"}


def figures(base):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: skipping figures (pip install matplotlib)")
        return
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    blind = base["report-blind best (one fixed strategy, fit on the 16 training opponents)"]

    def dots(ax, x, group, color):
        ys = col(group, "test")
        ax.scatter([x] * len(ys), ys, color=color, alpha=0.6, s=18, zorder=3)
        ax.plot([x - 0.25, x + 0.25], [mean(ys)] * 2, color=COLORS["ink"], lw=2, zorder=4)

    # 1. main result
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    items = [("warm start\n(belief)", "warm start (belief)", COLORS["ws"]), ("A", "A", COLORS["A"]),
             ("B", "B", COLORS["B"]), ("C", "C", COLORS["C"]),
             ("B\ntwo-step", "B two-step", COLORS["B"]), ("C\ntwo-step", "C two-step", COLORS["C"])]
    for i, (_, g, c) in enumerate(items):
        dots(ax, i, g, c)
    ax.axhline(blind, ls="--", color=COLORS["ws"], lw=1)
    ax.text(len(items) - 0.5, blind + 0.4, "report-blind best", ha="right", va="bottom", fontsize=8, color="#555")
    ax.set_xticks(range(len(items)), [t for t, _, _ in items])
    ax.set_ylabel("score on test opponents (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_main.png"), dpi=200)
    plt.close(fig)

    # 2. belief replaced at test time
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    gs = ["B", "C", "B two-step", "C two-step"]
    for j, (key, label, c) in enumerate((("uniform", "equal odds", COLORS["ws"]), ("test", "own belief", COLORS["B"]),
                                         ("oracle", "exact odds", COLORS["ink"]))):
        ax.bar([i + (j - 1) * 0.27 for i in range(len(gs))], [mean(col(g, key)) for g in gs], 0.27, label=label, color=c)
    ax.set_xticks(range(len(gs)), gs)
    ax.set_ylim(40, 85)
    ax.set_ylabel("score on test opponents (%)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_belief_swap.png"), dpi=200)
    plt.close(fig)

    # 3. number of training opponents
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ns = [1, 2, 4, 8, 16]
    for cond, dx in (("A", -0.06), ("C", 0.06)):
        gs = [cond if n == 16 else f"{cond} sub{n}" for n in ns]
        for n, g in zip(ns, gs):
            ys = col(g, "test")
            ax.scatter([math.log2(n) + dx] * len(ys), ys, color=COLORS[cond], alpha=0.35, s=14)
        ax.plot([math.log2(n) + dx for n in ns], [mean(col(g, "test")) for g in gs], "-o", color=COLORS[cond], label=cond)
    ax.axhline(blind, ls="--", color=COLORS["ws"], lw=1)
    ax.text(math.log2(16) + 0.2, blind - 0.4, "report-blind best", ha="right", va="top", fontsize=8, color="#555")
    ax.set_xticks([math.log2(n) for n in ns], [str(n) for n in ns])
    ax.set_xlabel("number of training opponents")
    ax.set_ylabel("score on test opponents (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_count.png"), dpi=200)
    plt.close(fig)

    # 4. variety at 4 opponents
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    items = [("1 opponent", "C sub1"), ("4 narrow", "C narrow4"), ("4 random", "C sub4"), ("4 wide", "C wide4"),
             ("all 16", "C")]
    for i, (_, g) in enumerate(items):
        dots(ax, i, g, COLORS["C"])
    ax.axhline(blind, ls="--", color=COLORS["ws"], lw=1)
    ax.set_xticks(range(len(items)), [t for t, _ in items])
    ax.set_ylabel("C: score on test opponents (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_variety.png"), dpi=200)
    plt.close(fig)
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
