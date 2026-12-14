"""Reference scores for two-step play: pooled held-out chips / BR of a fitted rule whose action
sees only (game state, message), for each message format in bottleneck.FORMATS.

The step-2 rule is fit (bottleneck.fit) on one set of opponents and applied to the 12 stage-2
held-out opponents; unseen messages use the nearest seen one. Assumes step 1 writes the exact
message (e.g. the rounded card odds). The "none" row is exact: the best single strategy that
ignores the opponent. The other rows are scores a two-step player can reach, not proven maxima
(see bottleneck.py). CPU only, about a minute for 1000 opponents.

Usage: python3 analysis/bottleneck_ceiling.py [n_random_opponents=1000]
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bottleneck as BN  # noqa: E402
import leduc as L  # noqa: E402
import opponents as O  # noqa: E402


def sample_profiles(n, seed):
    """Random profiles from the same generator as the opponent families (no distance filter)."""
    rng = random.Random(seed)
    return [O.Profile(
        f"pop_{j}",
        tuple(rng.choice(O.GRID) for _ in range(3)),
        (rng.choice(O.GRID), rng.choice(O.GRID), rng.choice((0.8, 0.95, 1.0))),
        (rng.choice((0.0, 0.05, 0.2)), rng.choice((0.0, 0.2, 0.4)), rng.choice((0.4, 0.6, 0.8, 0.95))),
    ) for j in range(n)]


def main():
    n_pop = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    held = [O.ALL[n] for n in O.NAMED] + O.HELDOUT
    sets = {"32 warm-start (SFT) opponents": O.SFT_FAMILY, "16 training opponents": O.TRAIN_FAMILY,
            f"{n_pop} random opponents": sample_profiles(n_pop, 999), "held-out set itself": held}
    held_opps = [p.policy() for p in held]
    held_info = [BN.make_info(o) for o in held_opps]
    held_br = sum(L.br_policy(o)[0] for o in held_opps)
    fitted = {}
    for sname, profs in sets.items():
        opps = [p.policy() for p in profs]
        fitted[sname] = (opps, [BN.make_info(o) for o in opps])
    print(f"pooled held-out chips / BR over {len(held)} opponents (best response = 100%); "
          f"in brackets: share of held-out messages never seen in the fitting set")
    print(f"{'message':18s}" + "".join(f"{s:>36s}" for s in sets))
    for fname, fmt in BN.FORMATS.items():
        row = []
        for sname in sets:
            choice, _ = BN.fit(*fitted[sname], fmt)
            stats = {"hit": 0, "miss": 0}
            chips = sum(L.both_seats(BN.apply(choice, inf, fmt, stats), o) for o, inf in zip(held_opps, held_info))
            row.append(f"{100 * chips / held_br:5.1f}%  ({100 * stats['miss'] / (stats['hit'] + stats['miss']):4.1f}%)")
        print(f"{fname:18s}" + "".join(f"{x:>36s}" for x in row), flush=True)


if __name__ == "__main__":
    main()
