"""CPU test of the scouting-report test (report_test.py) with the fake model from test_evaluate,
which takes the report in its prompt as the truth. Run: python3 tests/test_report.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.setrecursionlimit(10000)

import opponents as O  # noqa: E402
import prompts as P  # noqa: E402
import report_test as R  # noqa: E402
from test_evaluate import FakeLM  # noqa: E402


class ReportReader(FakeLM):
    """With no report it assumes X."""

    def sample(self, keys, profiles, **kw):
        return super().sample(keys, [O.X if p == P.NO_REPORT else p for p in profiles], **kw)


def test_prompt_without_report():
    key = (0, 2, None, (), ())
    assert "scouting report" in P.user_message(key, O.Y, "belief")
    text = P.user_message(key, P.NO_REPORT, "belief")
    assert "scouting report" not in text and "Your private card: K" in text


def test_shifts_match_perfect_reader():
    res = R.run(ReportReader(), [O.X, O.Y], K=1)
    for name, r in res.items():
        assert r["reports"] == {"own": name, "none": P.NO_REPORT, "other": R.other_report(name)}
        got, ref = r["shift"]["other"], r["perfect"]
        print(name, {k: round(v, 3) for k, v in got.items()}, {k: round(v, 3) for k, v in ref.items()})
        assert got["action_shift_fixed"] > 0.05, got
        for k in ("belief_shift", "action_shift", "action_shift_fixed"):
            assert abs(got[k] - ref[k]) < 0.06, (name, k, got[k], ref[k])
        assert abs(r["metrics"]["own"]["sensitivity"] - ref["sensitivity"]) < 0.06
        # with no report the fake reader assumes X, so facing X nothing moves
        if name == O.X:
            assert max(r["shift"]["none"].values()) < 1e-9, r["shift"]["none"]
        assert r["metrics"]["own"]["frac_of_br"] > 0.97


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
