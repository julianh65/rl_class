"""CPU checks for the exact game code. Run: python3 tests/test_leduc.py"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.setrecursionlimit(10000)

import leduc as L  # noqa: E402
import opponents as O  # noqa: E402
import prompts as P  # noqa: E402


def close(a, b, tol=1e-4):
    assert abs(a - b) < tol, (a, b)


def test_tree():
    assert len(L.GAME.nodes) == 1936, len(L.GAME.nodes)
    assert len(L.KEYS) == 288
    close(sum(L.GAME.root.probs), 1.0, 1e-12)


def test_matches_openspiel_numbers_from_pilot():
    fold_else_check = L.tabulate(lambda k, legal: {L.FOLD: 1.0} if L.FOLD in legal else {L.CALL: 1.0})
    close(L.both_seats(fold_else_check, L.UNIFORM), -0.75)
    close(L.both_seats(L.ALWAYS_RAISE, L.UNIFORM), 1.8993055555555554)
    close(L.exploitability(L.ALWAYS_RAISE), 2.3666666666666663)
    close(L.exploitability(L.ALWAYS_CALL), 1.4666666666666668)


def test_nash():
    nash = L.cfr_plus(300)
    assert L.exploitability(nash) < 0.06
    close(L.value0(nash, nash), -0.0856, 0.01)


def test_posteriors_and_br():
    opp = O.policy(O.X)
    post = L.posteriors(opp)
    for k, p in post.items():
        close(sum(p), 1.0, 1e-9)
    v, pol, q = L.br_policy(opp)
    close(L.both_seats(pol, opp), v, 1e-9)
    close(v, 1.128, 0.01)
    # BR q-values pick the BR action
    for k in L.KEYS:
        best = max(q[k], key=q[k].get)
        assert pol[k][best] == 1.0


def test_sampled_hands_match_exact():
    rng = random.Random(0)
    learner = O.policy("rock")
    opp = O.policy(O.Y)
    n = 40000
    hb = L.HandBatch([opp] * n, [i % 2 for i in range(n)], rng)
    while True:
        pend = hb.advance()
        if not pend:
            break
        acts = []
        for _, node in pend:
            probs = learner[node.key]
            acts.append(rng.choices(list(probs), weights=list(probs.values()))[0])
        hb.apply(acts)
    assert hb.done
    mean = sum(hb.returns) / n
    exact = L.both_seats(learner, opp)
    assert abs(mean - exact) < 0.06, (mean, exact)


def test_counterfactual_swap():
    """Swapping the opponent's card at a learner decision gives returns that match the exact
    per-card action values, and never breaks the deck (at most two cards of a rank)."""
    rng = random.Random(1)
    opp = O.policy(O.X)
    post = L.posteriors(opp)
    cardq = L.card_q_values(opp)
    _, br, _ = L.br_policy(opp)
    n = 30000
    hb = L.HandBatch([opp] * n, [i % 2 for i in range(n)], rng)
    predicted, swapped, to_card = [0.0] * n, set(), [None] * n
    while True:
        pend = hb.advance()
        if not pend:
            break
        acts = []
        for i, (h, node) in enumerate(pend):
            if h not in swapped:
                digits, card = L.counterfactual_belief(node.key, post[node.key], rng)
                assert all(digits[c] == 0 for c in range(3) if post[node.key][c] == 0), (node.key, digits)
                assert 9 <= sum(digits) <= 10 and digits[card] > 0, digits
                # swap to a uniformly random possible card, far from the real card distribution,
                # so a swap that did nothing would fail the value check below
                card = rng.choice([c for c in range(3) if post[node.key][c] > 0])
                new = hb.swap_opponent_card(i, card)
                assert new.key == node.key and new.cards[1 - hb.seats[h]] == card
                a = rng.choice(new.legal)
                predicted[h] = cardq[node.key][card][a]
                swapped.add(h)
                to_card[h] = card
            else:
                a = max(br[node.key], key=br[node.key].get)
            acts.append(a)
        hb.apply(acts)
    assert hb.done
    for c in range(3):  # per swapped-to card, so errors in opposite directions cannot cancel
        hs = [h for h in range(n) if to_card[h] == c]
        gap = sum(hb.returns[h] - predicted[h] for h in hs) / len(hs)
        assert abs(gap) < 0.12, (c, gap)
    for h in range(n):
        node = hb.nodes[h]
        ranks = list(node.cards) + ([node.public] if node.public is not None else [])
        assert all(ranks.count(r) <= 2 for r in range(3)), ranks


def test_helpers():
    assert L.round_belief([0.07, 0.3, 0.63]) == [1, 3, 6]
    assert L.round_belief([0.0, 0.0, 1.0]) == [0, 0, 9]
    b = L.belief_from_digits([0, 0, 9])
    close(sum(b), 1.0, 1e-12)
    proj = L.project_out_card(O.policy(O.X))
    close(sum(proj[L.KEYS[5]].values()), 1.0, 1e-9)


def test_families_and_prompts():
    names = set(O.ALL)
    assert len(names) == 6 + 6 + 16 + 32 + len(O.VARIANT_SEEDS) * O.N_NEAR
    assert not (set(p.name for p in O.SFT_FAMILY) & set(O.EVAL_STAGE1 + O.EVAL_STAGE2))
    key = (1, 1, None, (2,), ())
    text = P.user_message(key, O.X, "belief")
    assert "Legal actions: fold, call, raise." in text and "Your private card: Q." in text
    assert P.response_text(key, "belief", [1, 2, 7], L.CALL) == "Belief: J=1 Q=2 K=7\nAction: call"
    key2 = (0, 2, 0, (1, 1), (2, 2))
    assert "Round 2 betting: you bet, opponent raised." in P.state_text(key2)
    assert P.legal_words(key2) == ["fold", "call"]  # two raises already made


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("\nExample prompt:\n" + P.user_message((1, 1, None, (2,), ()), O.X, "belief"))
    print("\nNamed opponents, exact best-response value / always-raise / Nash:")
    nash = L.cfr_plus(300)
    for n in O.NAMED:
        opp = O.policy(n)
        print(f"  {n:14s} BR {L.br_policy(opp)[0]:+.3f}  always-raise {L.both_seats(L.ALWAYS_RAISE, opp):+.3f}"
              f"  nash {L.both_seats(nash, opp):+.3f}")
