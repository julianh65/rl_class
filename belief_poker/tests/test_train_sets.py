"""CPU tests of the training sets (--train-set). Run: python3 tests/test_train_sets.py"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import opponents as O  # noqa: E402

SEEDS = range(1, 9)


def test_default_is_all_sixteen():
    assert O.train_set("", 1) == O.TRAIN == O.train_set("", 3)
    assert len(O.TRAIN) == 16 and len(O.TEST) == 12


def test_bad_names_are_rejected():
    for spec in ("sub0", "sub17", "sub", "wide4"):
        try:
            O.train_set(spec, 1)
        except ValueError:
            continue
        raise AssertionError(spec)


def test_saved_runs_used_these_sets():
    """The subsets match the ones recorded in the saved evaluations."""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "v3", "runs")
    paths = glob.glob(os.path.join(root, "s2_*_sub*_seed*", "eval_final.json"))
    for path in paths:
        spec, seed = re.search(r"_(sub\d+)_seed(\d+)", path).groups()
        with open(path) as f:
            assert json.load(f)["train_names"] == O.train_set(spec, int(seed)), path
    print(len(paths), "saved runs checked")


def test_subsets_are_nested_and_differ_by_seed():
    for seed in SEEDS:
        sets = [O.train_set(f"sub{n}", seed) for n in (1, 2, 4, 8, 16)]
        for small, big in zip(sets, sets[1:]):
            assert big[:len(small)] == small
        assert sorted(sets[-1]) == sorted(O.TRAIN)
        assert all(len(set(s)) == len(s) for s in sets)
    firsts = [O.train_set("sub1", seed)[0] for seed in SEEDS]
    assert len(set(firsts)) == len(firsts)


def test_families_are_frozen():
    """families.json holds the sets every run used; Python 3.12+ regenerates them exactly."""
    assert [len(O.HELDOUT), len(O.TRAIN_FAMILY), len(O.SFT_FAMILY)] == [6, 16, 32]
    assert O.ALL["train_07"].vector() == (0.2, 0.4, 0.4, 0.4, 0.6, 0.8, 0.05, 0.0, 0.6)
    if sys.version_info >= (3, 12):
        gen = O._generate_families()
        assert all(gen[k] == getattr(O, k) for k in gen)


def test_no_test_opponent_is_trained_on():
    for seed in SEEDS:
        for spec in ("sub1", "sub2", "sub4", "sub8", ""):
            assert not (set(O.train_set(spec, seed)) & set(O.TEST))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL_OK")
