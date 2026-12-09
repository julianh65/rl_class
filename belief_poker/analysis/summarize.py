"""Per-condition numbers behind the slides and write-up.

Usage: python3 belief_poker/analysis/summarize.py results/v1
Reads <dir>/results_v1.json (made by collect.py on Torch), writes <dir>/summary.json and prints seed
means [min, max]: %BR vs X and Y, pooled held-out chips/BR, belief error, sensitivity; plus the
perfect-player references and the CFR / always-raise baselines.
"""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import leduc as L  # noqa: E402
import opponents as O  # noqa: E402


def pooled(ev, train=None):
    train = set(ev["train_names"] or []) if train is None else set(train)
    held = [m for n, m in ev["metrics"].items() if n not in train]
    return sum(m["chips"] for m in held) / sum(m["br"] for m in held)


def mean_over(ev, key, names):
    xs = [ev["metrics"][n][key] for n in names if ev["metrics"][n].get(key) is not None]
    return st.mean(xs) if xs else None


def perfect_ref(name):
    """Perfect-player reference for the belief intervention (actions under 'surely J' vs 'surely K')."""
    opp = O.policy(name)
    cardq = L.card_q_values(opp)
    post = L.posteriors(opp)
    br, br_pol, _ = L.br_policy(opp)
    w = L.infoset_weights(br_pol, opp)

    def best(k, b):
        cs = [c for c in range(3) if c in cardq[k]]
        s = sum(b[c] for c in cs)
        if s <= 0:
            b, s = post[k], 1.0
        return max(L.LEGAL[k], key=lambda a: sum(b[c] / s * cardq[k][c][a] for c in cs))

    sens = rg = rgw = fg = fgw = 0.0
    ws = sum(w.values())
    for k in L.KEYS:
        aJ, aK = best(k, [1, 0, 0]), best(k, [0, 0, 1])
        sens += w[k] * (aJ != aK)
        if L.RAISE in L.LEGAL[k]:
            rg += w[k] * ((aJ == L.RAISE) - (aK == L.RAISE))
            rgw += w[k]
        if L.FOLD in L.LEGAL[k]:
            fg += w[k] * ((aK == L.FOLD) - (aJ == L.FOLD))
            fgw += w[k]
    return {"sensitivity": sens / ws, "raise_gap": rg / rgw, "fold_gap": fg / fgw, "br": br}


def ms(xs):
    xs = [x for x in xs if x is not None]
    return f"{st.mean(xs):+.3f} [{min(xs):+.3f},{max(xs):+.3f}]" if xs else "-"


def main():
    sp = sys.argv[1]
    with open(os.path.join(sp, "results_v1.json")) as f:
        data = json.load(f)

    def final(r):
        return data[r]["evals"].get("final")

    out = {}
    groups = {"sft_belief": ["sft_belief"], "sft_action": ["sft_action"]}
    for s in ("s1", "s2"):
        for c in "ABC":
            groups[f"{s}_{c}"] = [f"{s}_{c}_seed{i}" for i in (1, 2, 3)]
    for c in ("A_chips", "B_chips", "C_chips", "C_belief_only"):
        groups[f"s3_{c}"] = [f"s3_{c}_seed{i}" for i in (1, 2, 3)]

    for g, runs in groups.items():
        rows = []
        for r in runs:
            ev = final(r)
            if not ev:
                continue
            train_set = set(ev["train_names"] or [])
            held = [n for n in ev["metrics"] if n not in train_set]
            row = {"run": r, "pooled_heldout": pooled(ev)}
            for opp in ("honest_caller", "bluffer", "trapper", "rock"):
                if opp in ev["metrics"]:
                    for k in ("frac_of_br", "chips", "belief_tv", "belief_logscore", "belief_logscore_oracle",
                              "oracle_gain", "oracle_chips", "sensitivity", "raise_gap", "fold_gap",
                              "regret_belief", "regret_action", "regret_total", "br"):
                        row[f"{opp}/{k}"] = ev["metrics"][opp].get(k)
            for k in ("belief_tv", "sensitivity", "oracle_gain", "regret_belief", "regret_action",
                      "exploitability", "card_benefit", "raise_gap", "fold_gap"):
                row[f"held/{k}"] = mean_over(ev, k, held)
            tr = [n for n in ev["metrics"] if n in train_set]
            row["train_frac"] = (
                sum(ev["metrics"][n]["chips"] for n in tr) / sum(ev["metrics"][n]["br"] for n in tr)
            ) if tr else None
            row["held_names"] = held
            rows.append(row)
        out[g] = rows

    s1_held = [n for n in O.EVAL_STAGE1 if n != O.X]
    for g in ("sft_belief", "sft_action"):
        ev = final(g)
        out[g][0]["pooled_s1_held"] = pooled(ev, [O.X]) if all(n in ev["metrics"] for n in s1_held) else None
        print(g, "eval opps:", sorted(ev["metrics"])[:30], "train_names:", ev["train_names"][:3] if ev["train_names"] else None)

    ref = {n: perfect_ref(n) for n in (O.X, O.Y, "trapper")}
    nash = L.cfr_plus(1000)
    base = {}
    for n in list(data["s2_A_seed1"]["evals"]["final"]["metrics"]):
        opp = O.policy(n)
        base[n] = {"br": L.br_policy(opp)[0], "nash": L.both_seats(nash, opp),
                   "always_raise": L.both_seats(L.ALWAYS_RAISE, opp)}
    out["_perfect_ref"] = ref
    out["_baselines"] = base
    with open(os.path.join(sp, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)

    for g, rows in out.items():
        if g.startswith("_"):
            continue
        print(f"{g:18s} X%BR {ms([r.get('honest_caller/frac_of_br') for r in rows])}  "
              f"Y%BR {ms([r.get('bluffer/frac_of_br') for r in rows])}  "
              f"pooledHeld {ms([r['pooled_heldout'] for r in rows])}  train {ms([r['train_frac'] for r in rows])}  "
              f"heldTV {ms([r['held/belief_tv'] for r in rows])}  sens {ms([r['held/sensitivity'] for r in rows])} "
              f"Ysens {ms([r.get('bluffer/sensitivity') for r in rows])} Xsens {ms([r.get('honest_caller/sensitivity') for r in rows])}")
    print("perfect ref", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in ref.items()}))
    print("nash vs X/Y/pooled family", round(base[O.X]["nash"], 3), round(base[O.Y]["nash"], 3))
    held2 = [n for n in base if n not in set(O.TRAIN_SETS["family"])]
    print("stage2 held-out nash pooled", round(sum(base[n]["nash"] for n in held2) / sum(base[n]["br"] for n in held2), 3),
          "always-raise pooled", round(sum(base[n]["always_raise"] for n in held2) / sum(base[n]["br"] for n in held2), 3))
    print("s1 held names", s1_held)


if __name__ == "__main__":
    main()
