"""The statistics of the stage 3 comparison, on made-up results."""

import sys

import numpy as np
import pytest

from panda_pp import ROOT
from panda_pp.task import TaskResult

sys.path.insert(0, str(ROOT / "scripts"))
from compare_methods import (change, main_result, median_interval,  # noqa: E402
                             optimiser_alone, paired)


def fake_runs(differences, blocked, failed=()):
    """A takes 3 s and A+ 2 s in every scene, B differs from A+ by `differences`."""
    def result(seed, duration, n, ok):
        keys = ("compared_smoothness", "compared_length", "compared_planning_time", "place_error_mm")
        return TaskResult(seed, ok, "", "", {"compared_duration": duration, "compared_blocked": n,
                                             "grasp": "g", "fallbacks": "",
                                             "optimised": 2, **dict.fromkeys(keys, 1.0)})
    return [{"A": result(s, 3.0, n, True), "A+": result(s, 2.0, n, True),
             "B": result(s, 2.0 + c, n, s not in failed)}
            for s, (c, n) in enumerate(zip(differences, blocked))]


def test_median_interval_has_the_right_coverage():
    """In 400 samples from a known distribution about 95 % of the intervals contain its median."""
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(400):
        low, high = median_interval(rng.normal(3.0, 1.0, 60), samples=500)
        hits += low <= 3.0 <= high
    assert 0.91 < hits / 400 < 0.99


def test_groups_and_signs():
    differences = [-0.2] * 12 + [0.1] * 3
    res = main_result(fake_runs(differences, [1] * 12 + [2] * 3))
    assert [res[k]["scenes"] for k in ("all", "0 blocked", "1 blocked", "2 blocked")] == [15, 0, 12, 3]
    assert res["1 blocked"]["difference [s]"].startswith("-0.200")
    assert res["1 blocked"]["difference [%]"].startswith("-10.0")
    assert res["2 blocked"]["difference [%]"].startswith("+5.0")
    assert res["all"]["faster / slower"] == "12 / 3"
    assert "95 % CI [s]" in res["1 blocked"] and "95 % CI [s]" not in res["2 blocked"]


def test_scenes_with_a_fallback_count_as_zero_and_stay_in():
    runs = fake_runs([-0.2, -0.2, -0.4], [1, 1, 1])
    runs[2]["B"].metrics.update(optimised=1, fallbacks="TRANSPORT: too close (hand-obstacle0)")
    np.testing.assert_allclose(change(runs, "compared_duration", "A+", "B")[0], [-0.2, -0.2, 0])
    np.testing.assert_allclose(change(runs, "compared_duration", "A", "B")[0], [-1.2, -1.2, -1.4])
    assert main_result(runs)["all"]["scenes"] == 3
    alone = optimiser_alone(runs)
    assert (alone["motions_solved"], alone["motions_with_fallback"], alone["motions"]) == (5, 1, 6)
    assert alone["executed_difference_s"] == {2: -0.4}


def test_only_scenes_in_which_all_methods_succeeded_are_paired():
    runs = fake_runs([-0.2, -0.2, 5.0], [1, 1, 1], failed=(2,))
    n, pairs = paired(runs)
    assert n == 2 and main_result(runs)["all"]["scenes"] == 2
    assert pairs["motion time [s], A+ → B"]["worse_scenes"] == {}


@pytest.mark.parametrize("difference, worse", [(0.1, {0: 5.0}), (-0.1, {}), (0.0001, {})])
def test_worse_scenes(difference, worse):
    assert paired(fake_runs([difference], [1]))[1]["motion time [s], A+ → B"]["worse_scenes"] == worse
