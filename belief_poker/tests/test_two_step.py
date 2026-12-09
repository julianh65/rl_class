"""CPU tests of two-step play: the grouped best response (bottleneck.py), the step-2 warm-start
targets, and the evaluator / report test on a fake two-step model whose action sees only the
stated belief. Run: python3 tests/test_two_step.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.setrecursionlimit(10000)

import bottleneck as BN  # noqa: E402
import evaluate as E  # noqa: E402
import leduc as L  # noqa: E402
import opponents as O  # noqa: E402
import prompts as P  # noqa: E402
import report_test as R  # noqa: E402

TRAIN = O.TRAIN_FAMILY[:6]
_ODDS = {}


def odds_rule():
    if not _ODDS:
        opps = [p.policy() for p in O.TRAIN_FAMILY]
        choice, _ = BN.fit(opps, [BN.make_info(o) for o in opps], BN.FORMATS["odds"])
        _ODDS["act"] = BN.lookup(choice)
    return _ODDS["act"]


class FakeTwoStep:
    """Step 1 states the rounded exact posterior of the profile in its prompt (uniform with no
    report); step 2 acts by the best (situation, odds) rule fit on the training family."""

    mode = "twostep"

    def sample(self, keys, profiles, forced_digits=None, temperature=1.0):
        act = odds_rule()
        out = {"digits": [], "digit_logp": [], "action": [], "action_logp": [], "action_probs": []}
        for i, (k, p) in enumerate(zip(keys, profiles)):
            if forced_digits is not None:
                d = list(forced_digits[i])
            elif p == P.NO_REPORT:
                d = L.round_belief([1 / 3] * 3)
            else:
                d = L.round_belief(E.exact(p)["post"][k])
            a, _ = act(k, (tuple(d),))
            out["digits"].append(d)
            out["digit_logp"].append([0.0] * 3)
            out["action"].append(a)
            out["action_logp"].append(0.0)
            out["action_probs"].append([1.0 if x == a else 0.0 for x in range(3)])
        return out

    def sample_many(self, keys, profiles, batch=256, **kw):
        return self.sample(keys, profiles, **kw)


def test_fit_with_opponent_id_is_best_response():
    opps = [p.policy() for p in TRAIN]
    infos = [{k: {"id": i} for k in L.KEYS} for i in range(len(opps))]
    fmt = lambda inf: (inf["id"],)  # noqa: E731
    choice, _ = BN.fit(opps, infos, fmt)
    for o, inf in zip(opps, infos):
        assert abs(L.both_seats(BN.apply(choice, inf, fmt), o) - L.br_policy(o)[0]) < 1e-9


def test_fit_beats_any_single_best_response():
    opps = [p.policy() for p in TRAIN]
    infos = [BN.make_info(o) for o in opps]
    for name in ("none", "odds"):
        fmt = BN.FORMATS[name]
        choice, _ = BN.fit(opps, infos, fmt)
        mine = sum(L.both_seats(BN.apply(choice, inf, fmt), o) for o, inf in zip(opps, infos))
        for o_br in opps:
            pol = L.br_policy(o_br)[1]
            assert mine >= sum(L.both_seats(pol, o) for o in opps) - 1e-9, name
    # the odds message can only help on the fitting set
    vals = {}
    for name in ("none", "odds", "odds+replies"):
        choice, _ = BN.fit(opps, infos, BN.FORMATS[name])
        vals[name] = sum(L.both_seats(BN.apply(choice, inf, BN.FORMATS[name]), o) for o, inf in zip(opps, infos))
    assert vals["none"] <= vals["odds"] + 1e-9 <= vals["odds+replies"] + 2e-9, vals


def test_step2_values():
    q2 = BN.step2_values(TRAIN)
    opps = [p.policy() for p in TRAIN]
    infos = [BN.make_info(o) for o in opps]
    choice, _ = BN.fit(opps, infos, BN.FORMATS["odds"])
    for p, inf in zip(TRAIN, infos):
        for key in L.KEYS:
            q = q2[(p.name, key)]
            assert sorted(q) == sorted(L.LEGAL[key])
            best = choice[(key, BN.FORMATS["odds"](inf[key]))]
            assert q[best] >= max(q.values()) - 1e-12


def test_eval_and_report_test_on_two_step_model():
    lm = FakeTwoStep()
    res = R.run(lm, [O.X, O.Y], K=1)
    for name, r in res.items():
        m = r["metrics"]["own"]
        # own digits are the exact odds, so forcing them changes nothing
        assert abs(m["oracle_gain"]) < 1e-9, m
        # the report reaches the action only through the belief
        assert r["shift"]["other"]["action_shift_fixed"] == 0.0, r["shift"]
        assert r["shift"]["other"]["belief_shift"] > 0.05 and r["shift"]["other"]["action_shift"] > 0.0
        assert m["sensitivity"] > 0.1, m
        direct = L.both_seats(_rule_policy(name),
                              E.exact(name)["opp"])
        assert abs(m["chips"] - direct) < 1e-9, (m["chips"], direct)
        print(name, {k: round(m[k], 3) for k in ("frac_of_br", "belief_tv", "sensitivity", "oracle_gain")},
              {k: round(v, 3) for k, v in r["shift"]["other"].items()})


def _rule_policy(name):
    act = odds_rule()
    post = E.exact(name)["post"]
    return L.deterministic({k: act(k, (tuple(L.round_belief(post[k])),))[0] for k in L.KEYS})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
