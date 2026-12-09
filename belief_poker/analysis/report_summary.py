"""Summarize the scouting-report test (report_test.py): per-condition means over seeds.

Usage: python3 report_summary.py <dir with one <run>.json per run>
For each opponent: chips (% of best response) with the own report, no report and the other
opponent's report; belief error; the belief route (sensitivity, own report) and the report
routes (belief_shift, action_shift, action_shift_fixed); and the perfect-player references.
"""
import glob
import json
import os
import re
import sys


def group(run):
    return re.sub(r"_seed\d+$", "", run)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    rows = {}
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
        with open(path) as f:
            d = json.load(f)
        rows.setdefault(group(d["run"]), []).append(d)

    order = ["sft_belief", "s1_B", "s1_C", "s1_D", "s2_B", "s2_C"]
    groups = [g for g in order if g in rows] + [g for g in rows if g not in order]
    first_res = next(iter(rows.values()))[0]["results"]
    opps = list(first_res)
    for opp in opps:
        print(f"\n== facing {opp} (other report: {first_res[opp]['reports']['other']})")
        print(f"{'run':12s} n  %BR own/none/other    belief err own/none/other  sens   "
              f"| belief shift none/other  action shift none/other  fixed-belief action shift none/other")
        for g in groups:
            rs = [d["results"][opp] for d in rows[g]]

            # action-only runs (condition A) have no belief metrics: those print as nan
            def m(v, k):
                return mean([r["metrics"][v].get(k, float("nan")) for r in rs])

            def s(v, k):
                return mean([r["shift"][v].get(k, float("nan")) for r in rs])

            print(f"{g:12s} {len(rs)}  " + "/".join(f"{100 * m(v, 'frac_of_br'):4.1f}" for v in ("own", "none", "other"))
                  + "   " + "/".join(f"{m(v, 'belief_tv'):.3f}" for v in ("own", "none", "other"))
                  + f"     {m('own', 'sensitivity'):.3f}  |   "
                  + "/".join(f"{s(v, 'belief_shift'):.3f}" for v in ("none", "other")) + "            "
                  + "/".join(f"{s(v, 'action_shift'):.3f}" for v in ("none", "other")) + "            "
                  + "/".join(f"{s(v, 'action_shift_fixed'):.3f}" for v in ("none", "other")))
        p = first_res[opp]["perfect"]
        print(f"{'perfect':12s}    (other report only)                         {p['sensitivity']:.3f}  |   "
              f"  -  /{p['belief_shift']:.3f}              -  /{p['action_shift']:.3f}              "
              f"-  /{p['action_shift_fixed']:.3f}")


if __name__ == "__main__":
    main()
