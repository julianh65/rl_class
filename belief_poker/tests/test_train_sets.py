"""CPU tests of the stage-2 training-set variants (--train-set). Run: python3 tests/test_train_sets.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import opponents as O  # noqa: E402

FAMILY = [p.name for p in O.TRAIN_FAMILY]
TEST = set(O.NAMED) | {p.name for p in O.HELDOUT}


def test_default_is_the_family():
    assert O.train_set("", 1) == FAMILY == O.train_set("family", 3)


def test_subsets_are_nested_and_differ_by_seed():
    for seed in O.VARIANT_SEEDS:
        sets = [O.train_set(f"sub{n}", seed) for n in (1, 2, 4, 8, 16)]
        for small, big in zip(sets, sets[1:]):
            assert big[:len(small)] == small
        assert sorted(sets[-1]) == sorted(FAMILY)
        assert all(len(set(s)) == len(s) for s in sets)
    firsts = [O.train_set("sub1", seed)[0] for seed in O.VARIANT_SEEDS]
    assert len(set(firsts)) == len(firsts)


def test_narrow_and_wide():
    for seed in O.VARIANT_SEEDS:
        center = O.train_set("sub1", seed)[0]
        narrow, wide, sub = (O.train_set(k, seed) for k in ("narrow4", "wide4", "sub4"))
        assert narrow[0] == wide[0] == center and len(set(narrow)) == len(set(wide)) == 4
        assert set(wide) <= set(FAMILY)
        assert O.diversity(narrow) < 1.0 < O.diversity(sub) <= O.diversity(wide) + 1e-9
        for name in narrow[1:]:
            p = O.ALL[name]
            assert O.rate_distance(p, O.ALL[center]) == 0.3
            assert all(0.0 <= x <= 1.0 and abs(x * 20 - round(x * 20)) < 1e-9 for x in p.vector())
            # the report shows the rates exactly
            assert all(O.pct(x) == f"{round(x * 100)}%" for x in p.vector())
            assert min(O.rate_distance(p, O.ALL[t]) for t in TEST) >= 0.5
    assert O.diversity(["train_00"]) == 0.0


def test_families_are_frozen():
    """families.json holds the sets every run used; Python 3.12+ regenerates them exactly."""
    assert [len(O.HELDOUT), len(O.TRAIN_FAMILY), len(O.SFT_FAMILY)] == [6, 16, 32]
    assert O.ALL["train_07"].vector() == (0.2, 0.4, 0.4, 0.4, 0.6, 0.8, 0.05, 0.0, 0.6)
    if sys.version_info >= (3, 12):
        gen = O._generate_families()
        assert all(gen[k] == getattr(O, k) for k in gen)


def test_no_test_opponent_is_trained_on():
    for seed in O.VARIANT_SEEDS:
        for spec in ("sub1", "sub2", "sub4", "sub8", "narrow4", "wide4", "family"):
            assert not (set(O.train_set(spec, seed)) & TEST)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL_OK")
