"""Exact tools for two-step play: the action sees the game state and a message, not the report.

In two-step play (train_ppo.py --two-step) step 1 reads the scouting report and writes the
guess; step 2 sees only the game state and that guess. A message format maps (opponent,
infoset) to what step 2 is told; by default it is the rounded card odds the guess should hold.

fit(opps, infos, fmt) fits a deterministic step-2 rule (infoset, message) -> action against a
uniform mix of opponents: one pass of backward induction with the learner's infosets grouped by
(key, message). With the empty message ("none", the report-blind baseline) every opponent is in
the same group at every infoset and the rule is the exact best response to the mix. With a
message that changes from one infoset to the next, opponents grouped together now may have been
played differently earlier, and the pass does not correct the group's weights for that. The rule
is then a strong strategy and its score is one a two-step player can reach, but it is not proven
to be the highest possible. fit also returns each group's action values, which give the step-2
warm-start targets (sft.py --mode twostep). analysis/bottleneck_ceiling.py scores the rule for
each message format.
"""
import leduc as L

G = L.GAME


def _reply(opp, key, reach, a):
    """The opponent's next-action distribution right after the learner plays a at key
    (None if the opponent does not act next)."""
    w, dist = 0.0, [0.0, 0.0, 0.0]
    for n in G.infosets[key]:
        c = n.children[a]
        if c.kind != "decision":
            return None
        r = reach[n.idx]
        w += r
        for b, p in opp[c.key].items():
            dist[b] += r * p
    return [x / w for x in dist] if w > 0 else None


def _digits(p):
    return None if p is None else tuple(L.round_belief(p))


def make_info(opp):
    """Per infoset: rounded card odds and the rounded reply to a raise / a call."""
    reach = {s: L.reach_excluding(s, opp) for s in (0, 1)}
    post = L.posteriors(opp)
    info = {}
    for key in G.infosets:
        r = reach[key[0]]
        info[key] = {"post": _digits(post[key]),
                     "r_raise": _digits(_reply(opp, key, r, L.RAISE)) if L.RAISE in L.LEGAL[key] else None,
                     "r_call": _digits(_reply(opp, key, r, L.CALL))}
    return info


FORMATS = {
    "none": lambda i: (),
    "odds": lambda i: (i["post"],),
    "odds+fold": lambda i: (i["post"], None if i["r_raise"] is None else i["r_raise"][0]),
    "odds+raise_reply": lambda i: (i["post"], i["r_raise"]),
    "odds+replies": lambda i: (i["post"], i["r_raise"], i["r_call"]),
}


def _flat(m):
    out = []
    for x in m:
        if x is not None:
            out.extend(x if isinstance(x, tuple) else (x,))
    return out


def fit(opps, infos, fmt):
    """Deterministic rule (key, message) -> action against a uniform mix of `opps`, by one pass of
    backward induction (exact for the "none" format; see the module docstring for the others).

    Returns (choice, q): choice[(key, msg)] = action; q[(key, msg)] = {action: value}, the
    reach-weighted mean value of each action in that group with the rule played afterwards.
    """
    choice, qv = {}, {}
    for seat in (0, 1):
        sign = 1 if seat == 0 else -1
        reach = [L.reach_excluding(seat, o) for o in opps]
        val = [[0.0] * len(G.nodes) for _ in opps]
        groups = {}
        for i, info in enumerate(infos):
            for n in G.decisions:
                if n.player == seat:
                    groups.setdefault((n.depth, n.key, fmt(info[n.key])), []).append((i, n))
        by_depth = {}
        for (d, k, m), members in groups.items():
            by_depth.setdefault(d, []).append(((k, m), members))
        for d in range(G.max_depth, -1, -1):
            for i, opp in enumerate(opps):
                v = val[i]
                for n in G.by_depth[d]:
                    if n.kind == "terminal":
                        v[n.idx] = sign * n.ret0
                    elif n.kind == "chance":
                        v[n.idx] = sum(p * v[c.idx] for p, c in zip(n.probs, n.children))
                    elif n.player != seat:
                        v[n.idx] = sum(opp[n.key][a] * v[c.idx] for a, c in n.children.items())
            for gk, members in by_depth.get(d, []):
                legal = members[0][1].legal
                total = sum(reach[i][n.idx] for i, n in members)
                q = {a: sum(reach[i][n.idx] * val[i][n.children[a].idx] for i, n in members) for a in legal}
                best = max(legal, key=lambda a: q[a])
                choice[gk] = best
                qv[gk] = {a: (q[a] / total if total > 0 else 0.0) for a in legal}
                for i, n in members:
                    val[i][n.idx] = val[i][n.children[best].idx]
    return choice, qv


def lookup(choice):
    """(key, msg) -> action for the rule `choice`; an unseen message uses the nearest seen
    message at that key (L1 over its numbers). Returns (action, seen?)."""
    seen = {}
    for (k, m) in choice:
        seen.setdefault(k, []).append(m)

    def act(key, m):
        if (key, m) in choice:
            return choice[(key, m)], True
        fm = _flat(m)
        near = min(seen[key], key=lambda s: sum(abs(x - y) for x, y in zip(_flat(s), fm)))
        return choice[(key, near)], False
    return act


def apply(choice, info, fmt, stats=None):
    """The rule as a policy against an opponent with `info` (nearest message when unseen)."""
    act = lookup(choice)
    out = {}
    for key in L.LEGAL:
        out[key], hit = act(key, fmt(info[key]))
        if stats is not None:
            stats["hit" if hit else "miss"] += 1
    return L.deterministic(out)


def step2_values(profiles, fmt_name="odds"):
    """Step-2 warm-start values: {(profile name, key): {action: value}} for the
    (key, message) rule fit on `profiles` (O.Profile objects)."""
    fmt = FORMATS[fmt_name]
    opps = [p.policy() for p in profiles]
    infos = [make_info(o) for o in opps]
    _, qv = fit(opps, infos, fmt)
    return {(p.name, key): qv[(key, fmt(info[key]))] for p, info in zip(profiles, infos) for key in L.KEYS}
