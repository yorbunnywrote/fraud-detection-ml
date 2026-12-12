"""Оптимизатор двух порогов против полного перебора."""

import numpy as np
import pytest

from fraudscore.numpy_impl.thresholds import (
    brute_force_thresholds, optimize_thresholds, threshold_loss,
)


def _data(n=300, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.08).astype(int)
    score = 1 / (1 + np.exp(-(2.5 * y + rng.normal(0, 1, n) - 3)))
    if ties:
        score = np.round(score, 2)
    amount = rng.lognormal(4, 1, n)
    return score, y, amount


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("c_ctrl,c_fp,q,d", [(3, 15, 0.05, None), (10, 100, 0.03, None), (1, 2, 0.10, None),
                                             (50, 5, 0.05, None), (3, 15, 0.0, None), (1, 2, 0.05, 0.01),
                                             (50, 5, 0.05, 0.02), (3, 15, 0.03, 0.0)])
def test_matches_brute_force(seed, ties, c_ctrl, c_fp, q, d):
    score, y, amount = _data(seed=seed, ties=ties)
    fast = optimize_thresholds(score, y, amount, c_ctrl, c_fp, q, d)
    slow = brute_force_thresholds(score, y, amount, c_ctrl, c_fp, q, d)
    assert fast["loss"] == pytest.approx(slow["loss"], rel=1e-9, abs=1e-9)
    # найденные пороги дают ровно заявленные потери и соблюдают квоту
    check = threshold_loss(score, y, amount, fast["t_control"], fast["t_deny"], c_ctrl, c_fp)
    assert check["loss"] == pytest.approx(fast["loss"], rel=1e-9, abs=1e-9)
    assert check["control_share"] <= q + 1e-12
    assert d is None or check["deny_share"] <= d + 1e-12
    assert fast["t_control"] <= fast["t_deny"]


def test_expensive_review_and_cheap_deny_gives_no_control():
    score, y, amount = _data(n=500, seed=1)
    r = optimize_thresholds(score, y, amount, c_ctrl=1e6, c_fp=0.01, max_control_share=0.05)
    assert r["n_control"] == 0


def test_expensive_false_deny_denies_no_legit():
    """Отклонять фрод бесплатно, поэтому deny может остаться (верхушка без легитимных),
    но ни одного легитимного платежа при огромном C_FP отклонено быть не должно."""
    score, y, amount = _data(n=500, seed=2)
    r = optimize_thresholds(score, y, amount, c_ctrl=1, c_fp=1e9, max_control_share=0.05)
    check = threshold_loss(score, y, amount, r["t_control"], r["t_deny"], 1, 1e9)
    assert check["legit_denied"] == 0
    assert r["n_control"] > 0


def test_ties_never_split():
    score = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1])
    y = np.array([1, 1, 0, 1, 0, 0])
    amount = np.full(6, 100.0)
    r = optimize_thresholds(score, y, amount, c_ctrl=1, c_fp=50, max_control_share=0.5)
    assert r["n_control"] in (0, 3) and r["n_deny"] in (0, 1, 4, 6)


def test_scales_to_val_cal_size():
    """O(n) после сортировки: 40 тыс. платежей (размер val_cal) — доли секунды."""
    import time
    score, y, amount = _data(n=40_000, seed=3)
    t0 = time.perf_counter()
    optimize_thresholds(score, y, amount, 3, 15, 0.03)
    assert time.perf_counter() - t0 < 2.0
