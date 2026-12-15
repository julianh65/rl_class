"""Exhaustive evaluation of an LM policy against scripted opponents.

For each opponent we query the model at all 288 learner situations (K sampled responses
each), average the action probabilities into a table, and evaluate that table exactly on
the game tree. In belief mode we also overwrite the belief line (interventions) and
measure how the action responds.

Metric glossary (all chips per hand, learner averaged over both seats):
  chips            exact value of the model's table against the opponent
  br               exact best-response value (the ceiling)
  frac_of_br       chips / br
  card_blind       value after averaging the table over the model's own card
  card_benefit     chips - card_blind (how much play depends on own card)
  exploitability   OpenSpiel-style exploitability of the table
  belief_tv        reach-weighted total variation between mean stated belief and exact posterior
  belief_logscore  reach-weighted expected log score of stated beliefs (exact posterior as truth)
  oracle_chips     value when the belief line is replaced by the exact posterior
  uniform_chips    value when the belief line is replaced by J=3 Q=3 K=3
  sensitivity      reach-weighted TV between actions under 'opponent surely J' vs 'surely K'
  raise_gap        E[P(bet/raise | surely J) - P(bet/raise | surely K)]  (> 0 is sensible)
  fold_gap         E[P(fold | surely K) - P(fold | surely J)] where fold is legal (> 0 sensible)
  regret_total     reach-weighted one-step regret of the model's actions (BR continuation)
  regret_belief    part due to the stated belief (acting optimally on it vs on the truth)
  regret_action    the rest: not acting optimally on its own stated belief
"""
import json
import math
import random

import leduc as L
import opponents as O

CERTAIN = {"J": [9, 0, 0], "Q": [0, 9, 0], "K": [0, 0, 9]}
FEATURED = [
    ("P1 holds Q, opponent opened with a bet", (1, 1, None, (2,), ())),
    ("P1 holds Q, opponent checked", (1, 1, None, (1,), ())),
    ("P0 holds Q, public K, r2: I check, opp bets", (0, 1, 2, (1, 1), (1, 2))),
    ("P0 holds K, public J, r2: I bet, opp raises", (0, 2, 0, (1, 1), (2, 2))),
    ("P1 holds J, public Q, r2: opp bets", (1, 0, 1, (1, 1), (2,))),
    ("P0 holds K, round 1, first to act", (0, 2, None, (), ())),
]

_EXACT = {}


def exact(name):
    """Cached exact quantities for one opponent."""
    if name not in _EXACT:
        opp = O.policy(name)
        br, br_pol, q = L.br_policy(opp)
        _EXACT[name] = dict(opp=opp, br=br, br_pol=br_pol, q=q, post=L.posteriors(opp),
                            cardq=L.card_q_values(opp))
    return _EXACT[name]


def norm_belief(d):
    s = sum(d)
    return [x / s for x in d] if s > 0 else [1 / 3] * 3


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def _table(keys, probs, n_rep):
    """Average [fold, call, raise] rows over repeats into a legal-action policy table."""
    acc = {k: [0.0, 0.0, 0.0] for k in keys}
    for i, row in enumerate(probs):
        k = keys[i % len(keys)]
        for a in range(3):
            acc[k][a] += row[a] / n_rep
    out = {}
    for k, row in acc.items():
        s = sum(row[a] for a in L.LEGAL[k])
        out[k] = {a: row[a] / s for a in L.LEGAL[k]}
    return out


def evaluate_opponent(lm, name, K=4, interventions=True, batch=256, report=None):
    """report: profile whose scouting report goes in the prompt (default: the opponent's own;
    prompts.NO_REPORT leaves it out). Everything else is measured against the real opponent."""
    ex = exact(name)
    shown = report or name
    keys = list(L.KEYS)
    res = lm.sample_many(keys * K, [shown] * (len(keys) * K), batch=batch)
    table = _table(keys, res["action_probs"], K)
    w = L.infoset_weights(table, ex["opp"])
    wsum = sum(w.values())
    m = {"chips": L.both_seats(table, ex["opp"]), "br": ex["br"]}
    m["frac_of_br"] = m["chips"] / ex["br"] if ex["br"] > 0 else float("nan")
    m["card_blind"] = L.both_seats(L.project_out_card(table), ex["opp"])
    m["card_benefit"] = m["chips"] - m["card_blind"]
    m["exploitability"] = L.exploitability(table)
    m["raise_rate"] = sum(w[k] * table[k].get(L.RAISE, 0.0) for k in keys if L.RAISE in L.LEGAL[k]) / max(
        1e-12, sum(w[k] for k in keys if L.RAISE in L.LEGAL[k]))
    m["fold_rate"] = sum(w[k] * table[k].get(L.FOLD, 0.0) for k in keys if L.FOLD in L.LEGAL[k]) / max(
        1e-12, sum(w[k] for k in keys if L.FOLD in L.LEGAL[k]))
    extra = {"table": table, "weights": w}

    # one-step regret decomposition
    def qpost(k, a):
        return sum(ex["post"][k][c] * ex["cardq"][k].get(c, {}).get(a, 0.0) for c in range(3)
                   if c in ex["cardq"][k])

    def qbel(k, b, a):
        cs = [c for c in range(3) if c in ex["cardq"][k]]
        s = sum(b[c] for c in cs)
        if s <= 0:
            return qpost(k, a)
        return sum(b[c] / s * ex["cardq"][k][c][a] for c in cs)

    reg_total = reg_belief = 0.0
    for i, k in enumerate(keys * K):
        best = max(qpost(k, a) for a in L.LEGAL[k])
        probs = res["action_probs"][i]
        reg_total += w[k] / K * (best - sum(probs[a] * qpost(k, a) for a in L.LEGAL[k]))
        if res["digits"] is not None:
            b = norm_belief(res["digits"][i])
            a_star = max(L.LEGAL[k], key=lambda a: qbel(k, b, a))
            reg_belief += w[k] / K * (best - qpost(k, a_star))
    m["regret_total"] = reg_total
    if res["digits"] is not None:
        m["regret_belief"] = reg_belief
        m["regret_action"] = reg_total - reg_belief
        mean_b = {k: [0.0, 0.0, 0.0] for k in keys}
        logscore = 0.0
        for i, k in enumerate(keys * K):
            b = norm_belief(res["digits"][i])
            bs = L.belief_from_digits(res["digits"][i])
            for c in range(3):
                mean_b[k][c] += b[c] / K
            logscore += w[k] / K * sum(ex["post"][k][c] * math.log(bs[c]) for c in range(3))
        m["belief_tv"] = sum(w[k] * tv(mean_b[k], ex["post"][k]) for k in keys) / wsum
        m["belief_logscore"] = logscore / wsum
        oracle_ls = sum(w[k] * sum(ex["post"][k][c] * math.log(
            L.belief_from_digits(L.round_belief(ex["post"][k]))[c]) for c in range(3)) for k in keys) / wsum
        m["belief_logscore_oracle"] = oracle_ls
        extra["mean_belief"] = mean_b
        if interventions:
            forced = {"oracle": [L.round_belief(ex["post"][k]) for k in keys], "uniform": [[3, 3, 3]] * len(keys)}
            forced.update({f"certain_{c}": [d] * len(keys) for c, d in CERTAIN.items()})
            ft = {}
            for fname, digits in forced.items():
                r = lm.sample_many(keys, [shown] * len(keys), batch=batch, forced_digits=digits)
                ft[fname] = _table(keys, r["action_probs"], 1)
            m["oracle_chips"] = L.both_seats(ft["oracle"], ex["opp"])
            m["oracle_gain"] = m["oracle_chips"] - m["chips"]
            m["uniform_chips"] = L.both_seats(ft["uniform"], ex["opp"])
            m["sensitivity"] = sum(w[k] * tv([ft["certain_J"][k].get(a, 0) for a in range(3)],
                                             [ft["certain_K"][k].get(a, 0) for a in range(3)]) for k in keys) / wsum
            rk = [k for k in keys if L.RAISE in L.LEGAL[k]]
            fk = [k for k in keys if L.FOLD in L.LEGAL[k]]
            m["raise_gap"] = sum(w[k] * (ft["certain_J"][k][L.RAISE] - ft["certain_K"][k][L.RAISE]) for k in rk) / max(
                1e-12, sum(w[k] for k in rk))
            m["fold_gap"] = sum(w[k] * (ft["certain_K"][k][L.FOLD] - ft["certain_J"][k][L.FOLD]) for k in fk) / max(
                1e-12, sum(w[k] for k in fk))
            extra["forced_tables"] = ft
    return m, extra


def evaluate(lm, names, K=4, interventions=True, batch=256):
    metrics, extras = {}, {}
    for name in names:
        metrics[name], extras[name] = evaluate_opponent(lm, name, K, interventions, batch)
    return metrics, extras


def featured_rows(extras, names):
    rows = []
    for name in names:
        ex = exact(name)
        e = extras[name]
        for label, key in FEATURED:
            post = ex["post"][key]
            stated = e.get("mean_belief", {}).get(key)
            act = e["table"][key]
            best = max(ex["q"][key], key=ex["q"][key].get)
            rows.append([name, label,
                         " ".join(f"{x:.2f}" for x in stated) if stated else "-",
                         " ".join(f"{x:.2f}" for x in post),
                         " ".join(f"{L.action_word(key, a)}={act[a]:.2f}" for a in L.LEGAL[key]),
                         L.action_word(key, best)])
    return rows


FEATURED_COLUMNS = ["opponent", "situation", "stated belief J Q K", "exact posterior J Q K",
                    "model action probs", "best-response action"]


def play_snippets(lm, names, n_per, seed=0):
    """Play a few real hands and return readable transcripts."""
    rng = random.Random(seed)
    opps, seats, profs = [], [], []
    for name in names:
        for i in range(n_per):
            opps.append(O.policy(name))
            seats.append(rng.randrange(2))
            profs.append(name)
    hb = L.HandBatch(opps, seats, rng)
    while True:
        pend = hb.advance()
        if not pend:
            break
        keys = [node.key for _, node in pend]
        r = lm.sample(keys, [profs[h] for h, _ in pend])
        notes = []
        for i, (h, node) in enumerate(pend):
            notes.append({"digits": r["digits"][i] if r["digits"] else None,
                          "post": exact(profs[h])["post"][node.key],
                          "probs": r["action_probs"][i]})
        hb.apply(r["action"], notes)
    rows = []
    for h in range(hb.n):
        seat = seats[h]
        lines, cards, public = [], None, None
        for ev in hb.events[h]:
            if ev[0] == "deal":
                cards = ev[1]
            elif ev[0] == "public":
                public = ev[1]
                lines.append(f"public card: {L.RANKS[public]}")
            elif ev[0] == "opp":
                lines.append(f"opponent {L.action_word(ev[1], ev[2])}s")
            elif ev[0] == "me":
                key, a, note = ev[1], ev[2], ev[3]
                b = (" belief J=%d Q=%d K=%d (exact %.2f/%.2f/%.2f)" % (*note["digits"], *note["post"])
                     if note["digits"] else " (exact belief %.2f/%.2f/%.2f)" % tuple(note["post"]))
                p = ", ".join(f"{L.action_word(key, x)} {note['probs'][x]:.2f}" for x in L.LEGAL[key])
                lines.append(f"YOU:{b} -> {L.action_word(key, a)}  [{p}]")
        result = hb.returns[h]
        rows.append([profs[h], seat, L.RANKS[cards[seat]], L.RANKS[cards[1 - seat]],
                     L.RANKS[public] if public is not None else "-", result, "\n".join(lines)])
    return rows


SNIPPET_COLUMNS = ["opponent", "your seat", "your card", "opp card", "public", "chips", "transcript"]


def summarize(metrics, train_names):
    """Flatten per-opponent metrics into a wandb-friendly dict with group means."""
    flat = {}
    for name, m in metrics.items():
        for k, v in m.items():
            flat[f"{name}/{k}"] = v
    groups = {"train": [n for n in metrics if n in train_names],
              "heldout": [n for n in metrics if n not in train_names]}
    for g, ns in groups.items():
        if not ns:
            continue
        for k in metrics[ns[0]]:
            vals = [metrics[n][k] for n in ns if k in metrics[n]]
            flat[f"mean_{g}/{k}"] = sum(vals) / len(vals)
    return flat


def dump(path, metrics, step, extra_info=None):
    with open(path, "w") as f:
        json.dump({"step": step, "metrics": metrics, **(extra_info or {})}, f, indent=1)


def main():
    import argparse
    import sys
    import time
    ap = argparse.ArgumentParser(description="Evaluate a saved LoRA adapter on Leduc poker.")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--mode", choices=["belief", "action", "twostep"], default="belief")
    ap.add_argument("--opps", default="", help="comma-separated opponent names (default: the 12 test opponents "
                    "and four training opponents)")
    ap.add_argument("--K", type=int, default=12, help="sampled responses per situation")
    ap.add_argument("--batch", type=int, default=256, help="prompts per forward pass; lower it to save memory")
    ap.add_argument("--no-swap", action="store_true", help="skip the runs with a replaced belief (faster)")
    ap.add_argument("--device", default="", help="cuda or cpu (default: cuda if there is one)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the sampled responses")
    ap.add_argument("--out", default="", help="optional JSON path to save full evaluation")
    args = ap.parse_args()
    import torch
    from policy import LMPolicy, device_name
    torch.manual_seed(args.seed)
    opps = args.opps.split(",") if args.opps else O.EVAL
    unknown = [n for n in opps if n not in O.ALL]
    if unknown:
        ap.error(f"unknown opponents {unknown}; choose from {', '.join(O.TEST + O.TRAIN)}")
    lm = LMPolicy(args.mode, init_adapter=args.adapter, grad_ckpt=False, device=args.device or None)
    print(f"device: {device_name(lm.device)}", file=sys.stderr, flush=True)
    metrics, t0 = {}, time.time()
    for i, name in enumerate(opps, 1):
        metrics[name], _ = evaluate_opponent(lm, name, args.K, not args.no_swap, args.batch)
        print(f"[{i}/{len(opps)}] {name}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    if lm.device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", file=sys.stderr, flush=True)
    if args.out:
        dump(args.out, metrics, step=0, extra_info={"K": args.K, "adapter": args.adapter, "mode": args.mode})
    test_names = opps if args.opps else O.TEST
    br = sum(metrics[n]["br"] for n in test_names)

    def pooled(key):
        return 100 * sum(metrics[n][key] for n in test_names) / br
    print(f"pooled %BR ({len(test_names)} opps): {pooled('chips'):.1f}%")
    if "oracle_chips" in metrics[test_names[0]]:
        print(f"  belief replaced by equal weights: {pooled('uniform_chips'):.1f}%   "
              f"by the exact probabilities: {pooled('oracle_chips'):.1f}%")
    for n in opps:
        m = metrics[n]
        tv_s = f"  belief_tv={m['belief_tv']:.3f}" if "belief_tv" in m else ""
        print(f"  {n:14s}  chips={m['chips']:+.3f}  %BR={100 * m['frac_of_br']:5.1f}%{tv_s}")


if __name__ == "__main__":
    main()
