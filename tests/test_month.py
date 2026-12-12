"""Тестовый месяц как поток: выгрузка (Kaggle), тела запросов, сверка с сервисом, отчёт по дням."""

import json

import numpy as np
import pytest

from fraudscore.artifacts import load_samples, load_spec
from fraudscore.config import ID_COL, TIME_COL
from fraudscore.data import split_by_time
from fraudscore.month import MONTH_FILE, SCORE_TRAINING, daily_report, export_month, iter_requests, load_month

pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def month(dataset, bundle, tmp_path_factory):
    path = tmp_path_factory.mktemp("month") / MONTH_FILE
    export_month(dataset.copy(), bundle, str(path))
    return load_month(str(path))


def test_month_is_whole_test_in_time_order(dataset, month):
    test = split_by_time(dataset, verbose=False)["test"]
    assert len(month) == len(test)
    assert month[TIME_COL].is_monotonic_increasing
    assert set(month[ID_COL]) == set(test[ID_COL])


def test_requests_equal_bundle_samples(bundle, month):
    """Запросы из файла месяца — те же тела, что в samples.jsonl (to_request), после JSON."""
    spec = load_spec(bundle)
    reqs = [r for chunk in iter_requests(month, spec["raw_columns"], chunk=37) for r in chunk]
    assert len(reqs) == len(month)
    by_id = {r["transaction"][ID_COL]: r for r in reqs}
    samples = load_samples(bundle)
    for s in samples:
        r = json.loads(json.dumps(by_id[s["transaction"][ID_COL]]))
        assert r == {"transaction": s["transaction"], "identity": s["identity"]}


def test_service_scores_month_like_training(bundle, month):
    pytest.importorskip("onnxruntime")
    from fraudscore.serving import Scorer

    scorer = Scorer(bundle)
    part = month.iloc[:300]
    reqs = next(iter_requests(part, scorer.spec["raw_columns"], chunk=300))
    got = np.array([r["score"] for r in scorer.score(json.loads(json.dumps(reqs)))])
    np.testing.assert_allclose(got, part[SCORE_TRAINING].to_numpy(), atol=1e-5)


def test_daily_report(bundle, month):
    pytest.importorskip("onnxruntime")
    from fraudscore.serving import Scorer

    scorer = Scorer(bundle)
    score = month[SCORE_TRAINING].to_numpy()
    rep = daily_report(month, score, scorer.thresholds, scorer.decision.thr_info["costs"])
    days, total = rep.iloc[:-1], rep.iloc[-1]
    assert total["day"] == "месяц" and total["n"] == len(month) == days["n"].sum()
    verdicts = np.array([scorer.verdict(s) for s in score])
    assert total["control_share"] == pytest.approx((verdicts == "control").mean())
    assert total["deny_share"] == pytest.approx((verdicts == "deny").mean())
    assert ((days["control_share"] >= 0) & (days["control_share"] <= 1)).all()


def test_daily_report_from_verdicts_equals_thresholds(bundle, month):
    """Отчёт по готовым вердиктам (политика ML1) совпадает с отчётом по порогам, если вердикты — те же пороги."""
    pytest.importorskip("onnxruntime")
    from fraudscore.serving import Scorer

    scorer = Scorer(bundle)
    score = month[SCORE_TRAINING].to_numpy()
    costs = scorer.decision.thr_info["costs"]
    verdicts = np.array([scorer.verdict(s) for s in score])
    a = daily_report(month, score, scorer.thresholds, costs)
    b = daily_report(month, score, scorer.thresholds, costs, verdicts=verdicts)
    num = a.columns.drop("day")
    np.testing.assert_allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True)


def test_capacity_report_reviews_by_priority_and_releases_rest():
    """D1: за сутки проверяется не больше ёмкости, по убыванию приоритета; остальное проводится или ждёт сутки."""
    from fraudscore.month import capacity_report

    day = np.array([0, 0, 0, 0, 1, 1])
    v = np.array(["control", "control", "control", "deny", "control", "allow"])
    prio = np.array([5.0, 4.0, 3.0, 9.0, 10.0, 0.1])
    y = np.array([0, 0, 1, 1, 1, 1])
    amt = np.array([10.0, 10.0, 30.0, 50.0, 20.0, 40.0])

    s, d = capacity_report(day, y, amt, v, prio, capacity=2)
    assert d["reviewed"].tolist() == [2, 1] and d["released"].tolist() == [1, 0]
    assert s["released_fraud"] == 1 and s["released_fraud_amount"] == 30.0 and s["days_over_capacity"] == 1
    assert s["fraud_amount_stopped"] == pytest.approx((50 + 20) / 140)   # deny + проверенный control

    s, d = capacity_report(day, y, amt, v, prio, capacity=2, carry=True)   # платёж с приоритетом 3 ждёт до дня 1
    assert d["carried"].tolist() == [1, 0] and s["released"] == 0
    assert s["fraud_amount_stopped"] == pytest.approx((50 + 30 + 20) / 140)

    s, _ = capacity_report(day, y, amt, v, prio, capacity=None)   # без ограничения = вердикты как есть
    assert s["released"] == 0 and s["fraud_recall"] == pytest.approx(3 / 4)
