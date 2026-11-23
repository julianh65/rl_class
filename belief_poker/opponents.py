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
"""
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


HELDOUT = _random_family("heldout_", 6, 303, list(NAMED.values()))
TRAIN_FAMILY = _random_family("train_", 16, 202, list(NAMED.values()) + HELDOUT)
SFT_FAMILY = _random_family("sft_", 32, 101, list(NAMED.values()) + HELDOUT + TRAIN_FAMILY)

ALL = {p.name: p for p in list(NAMED.values()) + HELDOUT + TRAIN_FAMILY + SFT_FAMILY}

# Evaluation sets
EVAL_STAGE1 = [X, Y, "trapper", "rock", "station", "maniac"] + [p.name for p in HELDOUT[:2]]
EVAL_STAGE2 = list(NAMED) + [p.name for p in HELDOUT] + [p.name for p in TRAIN_FAMILY[:4]]
TRAIN_SETS = {
    "x": [X],
    "family": [p.name for p in TRAIN_FAMILY],
}

_POLICY_CACHE = {}


def policy(name):
    if name not in _POLICY_CACHE:
        _POLICY_CACHE[name] = ALL[name].policy()
    return _POLICY_CACHE[name]
