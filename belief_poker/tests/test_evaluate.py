"""CPU test of the evaluator using a fake 'model' that plays the exact best response and
states the exact posterior. Run: python3 tests/test_evaluate.py"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.setrecursionlimit(10000)

import evaluate as E  # noqa: E402
import leduc as L  # noqa: E402
import opponents as O  # noqa: E402


class FakeLM:
    """Belief = rounded exact posterior; action = best action given the stated belief."""

    def __init__(self, mode="belief", belief_noise=0.0):
        self.mode, self.noise, self.rng = mode, belief_noise, random.Random(0)

    def sample(self, keys, profiles, forced_digits=None, temperature=1.0):
        out = {"digits": [] if self.mode == "belief" else None, "digit_logp": None, "action": [],
               "action_logp": [], "action_probs": []}
        for i, (k, p) in enumerate(zip(keys, profiles)):
            ex = E.exact(p)
            if forced_digits is not None:
                d = forced_digits[i]
            else:
                post = ex["post"][k]
                if self.noise and self.rng.random() < self.noise:
                    post = [1 / 3] * 3
                d = L.round_belief(post)
            b = E.norm_belief(d)
            cs = [c for c in range(3) if c in ex["cardq"][k]]
            s = sum(b[c] for c in cs) or 1.0
            q = {a: sum(b[c] / s * ex["cardq"][k][c][a] for c in cs) for a in L.LEGAL[k]}
            a = max(q, key=q.get)
            if self.mode == "belief":
                out["digits"].append(d)
            out["action"].append(a)
            out["action_logp"].append(0.0)
            out["action_probs"].append([1.0 if x == a else 0.0 for x in range(3)])
        return out

    def sample_many(self, keys, profiles, batch=256, **kw):
        return self.sample(keys, profiles, **kw)


def test_perfect_fake_model():
    lm = FakeLM()
    m, extra = E.evaluate_opponent(lm, O.X, K=1)
    assert m["frac_of_br"] > 0.97, m
    assert m["belief_tv"] < 0.06, m
    assert abs(m["oracle_gain"]) < 0.02, m
    assert m["regret_total"] < 0.02, m
    assert m["sensitivity"] > 0.1 and m["fold_gap"] > 0, m
    print({k: round(v, 3) for k, v in m.items()})


def test_noisy_beliefs_hurt():
    m_good, _ = E.evaluate_opponent(FakeLM(), O.Y, K=2)
    m_bad, _ = E.evaluate_opponent(FakeLM(belief_noise=0.6), O.Y, K=2)
    assert m_bad["belief_tv"] > m_good["belief_tv"] + 0.05
    assert m_bad["chips"] < m_good["chips"]
    assert m_bad["regret_belief"] > m_good["regret_belief"]
    assert m_bad["oracle_gain"] > 0.05
    print("noisy:", {k: round(v, 3) for k, v in m_bad.items()})


def test_featured_snippets_summary():
    lm = FakeLM()
    metrics, extras = E.evaluate(lm, [O.X, O.Y], K=1)
    rows = E.featured_rows(extras, [O.X, O.Y])
    assert len(rows) == 2 * len(E.FEATURED) and len(rows[0]) == len(E.FEATURED_COLUMNS)
    snips = E.play_snippets(lm, [O.X, O.Y], 2)
    assert len(snips) == 4 and len(snips[0]) == len(E.SNIPPET_COLUMNS)
    print(snips[0][-1])
    flat = E.summarize(metrics, [O.X])
    assert "mean_train/chips" in flat and "mean_heldout/chips" in flat
    am, _ = E.evaluate_opponent(FakeLM("action"), O.X, K=1)
    assert "belief_tv" not in am and am["frac_of_br"] > 0.97


def test_q_consistency():
    ex = E.exact(O.Y)
    for k in L.KEYS[:100]:
        for a in L.LEGAL[k]:
            qp = sum(ex["post"][k][c] * ex["cardq"][k][c][a] for c in ex["cardq"][k])
            assert abs(qp - ex["q"][k][a]) < 1e-9, (k, a, qp, ex["q"][k][a])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
