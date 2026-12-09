"""Scripted Leduc opponents described by a short 'scouting report'.

A profile acts on its hand-strength tier:
  before the public card: K strong, Q medium, J weak;
  after it: a pair with the public card strong, an unpaired K medium, else weak.
Parameters (one value per tier weak/medium/strong):
  bet   - P(bet) when no bet is owed
  cont  - P(continue = call or raise) when facing a bet
  rais  - P(raise | continuing and a raise is legal)
Every profile also plays uniformly at random `noise` of the time.

Opponent sets (fixed, seeded):
  NAMED          six hand-written archetypes; honest_caller is X, bluffer is Y
  SFT_FAMILY     32 random profiles used only for the supervised warm start
  TRAIN_FAMILY   16 random profiles used for stage-2 RL training
  HELDOUT        6 random profiles never trained on
  NEAR           near copies of one training opponent, for the 'narrow' training sets
"""
import itertools
import json
import math
import os
import random
from dataclasses import dataclass

import leduc as L

GRID = (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)


@dataclass(frozen=True)
class Profile:
    name: str
    bet: tuple
    cont: tuple
    rais: tuple
    noise: float = 0.05

    def vector(self):
        return self.bet + self.cont + self.rais

    def policy(self):
        def fn(key, legal):
            s = strength(key[1], key[2])
            if L.FOLD not in legal:
                b = self.bet[s] if L.RAISE in legal else 0.0
                return {L.RAISE: b, L.CALL: 1 - b}
            c = self.cont[s]
            r = self.rais[s] if L.RAISE in legal else 0.0
            return {L.FOLD: 1 - c, L.CALL: c * (1 - r), L.RAISE: c * r}
        return L.mix(L.tabulate(fn), L.UNIFORM, self.noise)


def strength(card, public):
    if public is None:
        return card
    if card == public:
        return 2
    return 1 if card == 2 else 0


def pct(x):
    return f"{int(round(x * 20)) * 5}%"


def describe(p):
    """The scouting report shown to the model (percentages rounded to 5%)."""
    return (
        "Opponent scouting report (hand strength: before the public card K is strong, Q medium, "
        "J weak; after it, a pair with the public card is strong, an unpaired K medium, anything "
        "else weak).\n"
        f"- When no bet is owed it bets with weak {pct(p.bet[0])}, medium {pct(p.bet[1])}, "
        f"strong {pct(p.bet[2])}.\n"
        f"- When facing a bet it continues (calls or raises) with weak {pct(p.cont[0])}, "
        f"medium {pct(p.cont[1])}, strong {pct(p.cont[2])}.\n"
        f"- When it continues and may raise, it raises with weak {pct(p.rais[0])}, "
        f"medium {pct(p.rais[1])}, strong {pct(p.rais[2])}.\n"
        f"- About {pct(p.noise)} of its decisions are random."
    )


NAMED = {
    "honest_caller": Profile("honest_caller", (.05, .5, .9), (.8, .6, 1.), (0., 0., .8)),
    "bluffer": Profile("bluffer", (.6, .2, .9), (.2, .9, 1.), (0., .2, .8)),
    "trapper": Profile("trapper", (.6, .3, .15), (.2, .8, 1.), (0., 0., .8)),
    "rock": Profile("rock", (0., .15, .9), (.1, .7, 1.), (0., 0., .7)),
    "station": Profile("station", (.05, .2, .5), (.8, .9, 1.), (0., 0., .3)),
    "maniac": Profile("maniac", (.9, .9, .9), (.9, 1., 1.), (.3, .3, .5)),
}
X, Y = "honest_caller", "bluffer"


def _distance(a, b):
    return sum(abs(x - y) for x, y in zip(a.vector(), b.vector()))


def _random_family(prefix, n, seed, avoid, min_dist=1.0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        p = Profile(
            f"{prefix}{len(out):02d}",
            tuple(rng.choice(GRID) for _ in range(3)),
            (rng.choice(GRID), rng.choice(GRID), rng.choice((0.8, 0.95, 1.0))),
            (rng.choice((0.0, 0.05, 0.2)), rng.choice((0.0, 0.2, 0.4)), rng.choice((0.4, 0.6, 0.8, 0.95))),
        )
        if all(_distance(p, q) >= min_dist for q in avoid + out):
            out.append(p)
    return out


def _generate_families():
    """How the three random sets were drawn. The result depends on the Python version (sum() of
    floats changed in 3.12, which moves profiles at exactly min_dist), so the sets used in all
    runs are stored in families.json; under Python 3.12 this function reproduces that file."""
    heldout = _random_family("heldout_", 6, 303, list(NAMED.values()))
    train = _random_family("train_", 16, 202, list(NAMED.values()) + heldout)
    sft = _random_family("sft_", 32, 101, list(NAMED.values()) + heldout + train)
    return {"HELDOUT": heldout, "TRAIN_FAMILY": train, "SFT_FAMILY": sft}


def _load_families():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "families.json")) as f:
        data = json.load(f)
    return {k: [Profile(n, tuple(b), tuple(c), tuple(r)) for n, b, c, r in v] for k, v in data.items()}


_FAMILIES = _load_families()
HELDOUT, TRAIN_FAMILY, SFT_FAMILY = (_FAMILIES[k] for k in ("HELDOUT", "TRAIN_FAMILY", "SFT_FAMILY"))

ALL = {p.name: p for p in list(NAMED.values()) + HELDOUT + TRAIN_FAMILY + SFT_FAMILY}

# Evaluation sets
EVAL_STAGE1 = [X, Y, "trapper", "rock", "station", "maniac"] + [p.name for p in HELDOUT[:2]]
EVAL_STAGE2 = list(NAMED) + [p.name for p in HELDOUT] + [p.name for p in TRAIN_FAMILY[:4]]
TRAIN_SETS = {
    "x": [X],
    "family": [p.name for p in TRAIN_FAMILY],
}


# ---- Training sets for the opponent-count and variety experiments (stage 2, --train-set) ----
#   subN     the first N of a seeded shuffle of the 16 training opponents (nested as N grows)
#   wideN    sub1 plus the N-1 others of the 16 that give the largest mean pairwise distance
#   narrowN  sub1 plus N-1 near copies of it (three rates each moved by 10 points)
# The seed is the run's seed, so A and C runs with the same seed train on the same opponents.
VARIANT_SEEDS = range(1, 9)
N_NEAR = 7


def rate_distance(a, b):
    """Sum of the absolute differences of the nine rates, rounded so it is the same on every
    Python version."""
    return round(math.fsum(abs(x - y) for x, y in zip(a.vector(), b.vector())), 6)


def _train_order(seed):
    """The 16 training opponents in a seeded order. Seeds 1-16 start from different opponents."""
    names = [p.name for p in TRAIN_FAMILY]
    first = random.Random(4000).sample(names, len(names))[(seed - 1) % len(names)]
    rest = [n for n in names if n != first]
    return [first] + random.Random(4000 + seed).sample(rest, len(rest))


def _near_copies(center, seed, n=N_NEAR, step=0.1, n_rates=3):
    rng = random.Random(5000 + seed)
    out = []
    while len(out) < n:
        v = list(center.vector())
        for i in rng.sample(range(9), n_rates):
            d = rng.choice((-step, step))
            if not 0.0 <= v[i] + d <= 1.0:
                d = -d
            v[i] = round(v[i] + d, 2)
        p = Profile(f"near{seed}_{len(out)}", tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9]))
        if all(rate_distance(p, q) > 0 for q in [center] + out):
            out.append(p)
    return out


NEAR = {seed: _near_copies(ALL[_train_order(seed)[0]], seed) for seed in VARIANT_SEEDS}
for _ps in NEAR.values():
    ALL.update({p.name: p for p in _ps})


def train_set(spec, seed):
    """Names of the training opponents for a --train-set spec such as 'sub4', 'wide4' or 'narrow4'."""
    if spec in ("", "family"):
        return list(TRAIN_SETS["family"])
    kind = spec.rstrip("0123456789")
    num = spec[len(kind):]
    if not num:
        raise ValueError(spec)
    n = int(num)
    order = _train_order(seed)
    assert 1 <= n <= len(order), spec
    if kind == "sub":
        return order[:n]
    if kind == "wide":
        best = max(itertools.combinations(order[1:], n - 1), key=lambda c: round(diversity([order[0], *c]), 6))
        return [order[0], *best]
    if kind == "narrow":
        assert n - 1 <= N_NEAR, spec
        if seed not in NEAR:
            NEAR[seed] = _near_copies(ALL[order[0]], seed)
            ALL.update({p.name: p for p in NEAR[seed]})
        return [order[0]] + [p.name for p in NEAR[seed][:n - 1]]
    raise ValueError(spec)


def diversity(names):
    """Mean pairwise distance between the opponents' nine rates (0 for a single opponent)."""
    ps = [ALL[n] for n in names]
    d = [rate_distance(a, b) for i, a in enumerate(ps) for b in ps[i + 1:]]
    return math.fsum(d) / len(d) if d else 0.0


_POLICY_CACHE = {}


def policy(name):
    if name not in _POLICY_CACHE:
        _POLICY_CACHE[name] = ALL[name].policy()
    return _POLICY_CACHE[name]
