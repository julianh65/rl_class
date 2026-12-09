"""Scouting-report test: how much do the model's beliefs and actions follow the scouting report,
compared with how much the actions follow its own stated belief?

For each opponent T (default X and Y) the model is evaluated three times against the real T,
changing only the report in the prompt:
  own    T's own report (the normal evaluation)
  none   no report
  other  another opponent's report (X and Y swap; any other T gets X's)
Each variant is a full evaluate.evaluate_opponent run (chips, belief_tv, sensitivity, oracle_chips, ...).
Against the own-report run, reach-weighted with the own-report infoset weights:
  belief_shift        TV between the mean stated beliefs
  action_shift        TV between the action tables (the report can act through the belief or around it)
  action_shift_fixed  TV between the action tables when the belief line is forced to T's exact
                      posterior in both, so only the direct route from report to action is left
The own-report 'sensitivity' (actions under 'surely J' vs 'surely K') is the route through the
belief, for comparison.
'perfect' holds the same quantities for a player that takes the report as the truth: it states the
report profile's posterior and best-responds to that profile given its stated belief (weights from
the best response to T).

Run (GPU), one model load for several runs; finished runs are skipped:
  python report_test.py --runs-dir ../runs/v1 --out-dir ../runs/v1_report --runs sft_belief s1_C_seed1
"""
import argparse
import json
import os
import time

import evaluate as E
import leduc as L
import opponents as O
import prompts as P

VARIANTS = ("own", "none", "other")


def other_report(name):
    return {O.X: O.Y, O.Y: O.X}.get(name, O.X)


def shown(variant, name):
    return {"own": name, "none": P.NO_REPORT, "other": other_report(name)}[variant]


def _row(table, k):
    return [table[k].get(a, 0.0) for a in range(3)]


def shifts(base, alt):
    """base, alt: extras from evaluate_opponent for the own report and another variant."""
    w = base["weights"]
    ws = sum(w.values())
    out = {"action_shift": sum(w[k] * E.tv(_row(base["table"], k), _row(alt["table"], k)) for k in w) / ws}
    if "mean_belief" in base:
        out["belief_shift"] = sum(w[k] * E.tv(base["mean_belief"][k], alt["mean_belief"][k]) for k in w) / ws
    if "forced_tables" in base:
        fb, fa = base["forced_tables"]["oracle"], alt["forced_tables"]["oracle"]
        out["action_shift_fixed"] = sum(w[k] * E.tv(_row(fb, k), _row(fa, k)) for k in w) / ws
    return out


def _best(k, cardq, b, fallback):
    cs = [c for c in range(3) if c in cardq[k]]
    s = sum(b[c] for c in cs)
    if s <= 0:
        b, s = fallback, sum(fallback[c] for c in cs) or 1.0
    return max(L.LEGAL[k], key=lambda a: sum(b[c] / s * cardq[k][c][a] for c in cs))


def perfect(name, rep):
    """Reference values for a player that takes report `rep` as the truth while facing `name`."""
    ex, er = E.exact(name), E.exact(rep)
    w = L.infoset_weights(ex["br_pol"], ex["opp"])
    ws = sum(w.values())
    post, cq, cqr = ex["post"], ex["cardq"], er["cardq"]
    # beliefs as the model sees and states them: rounded to digits
    bt = {k: E.norm_belief(L.round_belief(post[k])) for k in w}
    br = {k: E.norm_belief(L.round_belief(er["post"][k])) for k in w}
    own = {k: _best(k, cq, bt[k], post[k]) for k in w}
    alt = {k: _best(k, cqr, br[k], post[k]) for k in w}
    fixed = {k: _best(k, cqr, bt[k], post[k]) for k in w}
    cj = {k: _best(k, cq, [1, 0, 0], post[k]) for k in w}
    ck = {k: _best(k, cq, [0, 0, 1], post[k]) for k in w}
    return {"belief_shift": sum(w[k] * E.tv(bt[k], br[k]) for k in w) / ws,
            "action_shift": sum(w[k] for k in w if own[k] != alt[k]) / ws,
            "action_shift_fixed": sum(w[k] for k in w if own[k] != fixed[k]) / ws,
            "sensitivity": sum(w[k] for k in w if cj[k] != ck[k]) / ws}


def run(lm, names, K=12, batch=256):
    res = {}
    for name in names:
        met, ext = {}, {}
        for v in VARIANTS:
            met[v], ext[v] = E.evaluate_opponent(lm, name, K=K, batch=batch, report=shown(v, name))
        res[name] = {"reports": {v: shown(v, name) for v in VARIANTS}, "metrics": met,
                     "shift": {v: shifts(ext["own"], ext[v]) for v in VARIANTS if v != "own"},
                     "perfect": perfect(name, other_report(name))}
    return res


def adapter_dir(runs_dir, run_name):
    d = os.path.join(runs_dir, run_name)
    return os.path.join(d, "adapter_final" if os.path.isdir(os.path.join(d, "adapter_final")) else "adapter")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--mode", default="belief")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--opps", nargs="+", default=[O.X, O.Y])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    todo = [r for r in args.runs if not os.path.exists(os.path.join(args.out_dir, r + ".json"))]
    from policy import LMPolicy
    lm = None
    for r in todo:
        t = time.time()
        path = adapter_dir(args.runs_dir, r)
        if lm is None:
            lm = LMPolicy(args.mode, init_adapter=path, grad_ckpt=False)
        else:
            lm.load_adapter_weights(path)
        res = run(lm, args.opps, args.K)
        out = {"run": r, "adapter": path, "K": args.K, "seconds": time.time() - t, "results": res}
        tmp = os.path.join(args.out_dir, r + ".tmp")
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, os.path.join(args.out_dir, r + ".json"))
        print(r, f"{time.time() - t:.0f}s",
              {n: {v: round(x["shift"][v].get("action_shift_fixed", float("nan")), 3) for v in x["shift"]}
               for n, x in res.items()}, flush=True)
