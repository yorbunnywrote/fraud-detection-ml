"""ML1: очередь по приоритету «вероятность × сумма^λ» — выгрузка, порядок, правило выбора, порог сервиса."""

import numpy as np
import pandas as pd
import pytest

from fraudscore.config import AMOUNT_COL, TARGET, UID_COL
from fraudscore.metrics import top_share_mask
from fraudscore.policy import (
    ML, POLICY_FILE, choose, final_tables, fit_priority_threshold, pick, policy_grid, priority,
    queue_mask, zone_report, zones,
)
from fraudscore.stage3 import tiebreak_by_amount


def test_lambda_zero_is_current_queue():
    rng = np.random.default_rng(0)
    p, amt = rng.random(1000), rng.lognormal(4, 1, 1000)
    for q in (0.01, 0.03, 0.05):
        assert (queue_mask(p, amt, 0.0, q) == top_share_mask(p, q)).all()


def test_rule_queue_matches_stage3_ties():
    """У правил при λ = 0 очередь та же, что в этапе 3: уровень скора, затем сумма."""
    rng = np.random.default_rng(1)
    raw = rng.integers(0, 4, 2000).astype(float)            # грубые уровни, много ничьих
    amt = rng.lognormal(4, 1, 2000)
    p = np.array([0.01, 0.05, 0.05, 0.2])[raw.astype(int)]  # PAV склеил уровни 1 и 2
    stage3 = top_share_mask(tiebreak_by_amount(raw, amt), 0.03)
    assert (queue_mask(p, amt, 0.0, 0.03, raw) == stage3).all()


def test_priority_prefers_large_amounts():
    p = np.array([0.5, 0.3])
    amt = np.array([10.0, 1000.0])
    assert priority(p, amt, 0.0).argmax() == 0
    assert priority(p, amt, 1.0).argmax() == 1


def test_pick_smallest_lambda_within_tolerance():
    cand = pd.DataFrame({"side": ML, "lambda": [0, 0.25, 0.5, 0.75, 1.0],
                         "amount_recall": [0.40, 0.50, 0.555, 0.56, 0.565]})
    assert pick(cand, 0.01)["lambda"] == 0.5
    assert pick(cand, 0.0)["lambda"] == 1.0


def _frame(n=6000, seed=2):
    """Синтетика, где крупный фрод виден только по сумме: политика с λ > 0 должна помочь."""
    rng = np.random.default_rng(seed)
    amt = rng.lognormal(4, 1.2, n)
    y = (rng.random(n) < 0.04).astype(int)
    big = amt > np.quantile(amt, 0.9)
    y[big] = (rng.random(big.sum()) < 0.15).astype(int)
    score = np.clip(0.3 * y + rng.normal(0.2, 0.15, n), 0, 1)
    frame = pd.DataFrame({TARGET: y, AMOUNT_COL: amt, UID_COL: (np.arange(n) // 3).astype(str), "score": score})
    for v, noise in (("v0", 0.4), ("v1", 0.3), ("v2", 0.5)):
        raw = np.round(np.clip(0.3 * y + rng.normal(0.2, noise, n), 0, 1), 1)
        frame[f"rule_raw_{v}"] = raw
        frame[f"rule_p_{v}"] = raw / 2
    return frame


def test_choose_and_final_tables():
    frame = _frame()
    prob = frame["score"].to_numpy()
    grid = policy_grid(frame, prob)
    assert len(grid) == 4 * 5 * 3
    ch = choose(frame, prob, grid, n_boot=200)
    c3 = ch["3%"]
    assert c3[ML]["current"]["lambda"] == 0
    # если кандидат принят, его доля суммы не меньше нынешней
    for kind in (ML, "rules"):
        e = c3[kind]
        if e["accepted"]:
            assert e["chosen"]["amount_recall"] >= e["current"]["amount_recall"]
    queues, boot = final_tables(frame, prob, ch, n_boot=200)
    assert {"ML − правила, этап 3", "ML − правила, с политикой"} <= set(boot["comparison"])
    assert queues["alert_share"].between(0, 0.06).all()


def test_priority_threshold_keeps_analyst_load():
    rng = np.random.default_rng(3)
    n = 5000
    score = rng.random(n)
    amt = rng.lognormal(4, 1, n)
    prob = score / 2
    pol = fit_priority_threshold(score, prob, amt, t_control=0.95, t_deny=0.99, lam=0.5)
    old = zones(score, prob, amt, 0.95, 0.99)
    new = zones(score, prob, amt, 0.95, 0.99, pol)
    assert (new == "control").sum() == (old == "control").sum() == pol["n_control_val_cal"]
    assert ((new == "deny") == (old == "deny")).all()          # deny не меняется
    y = (rng.random(n) < 0.05).astype(int)
    rep = zone_report(y, amt, new)
    assert 0 <= rep["amount_stopped"] <= 1 and rep["legit_denied"] >= 0


def test_export_policy_inputs(dataset, bundle, tmp_path):
    pytest.importorskip("lightgbm")
    from fraudscore.policy import export_policy_inputs

    out = export_policy_inputs(dataset.copy(), bundle, str(tmp_path / POLICY_FILE))
    assert set(out["split"]) == {"val_cal", "test"}
    for v in ("v0", "v1", "v2"):
        # калибровка правил монотонна: порядок уровней сырого скора сохраняется
        s = out.sort_values(f"rule_raw_{v}")
        assert s[f"rule_p_{v}"].is_monotonic_increasing
        assert out[f"rule_p_{v}"].between(0, 1).all()
    assert out[UID_COL].notna().any()      # пустой uid — один кластер, как в этапе 3


# ---------------------------------------------------------------------------
# Политика в сервисе: thresholds.json -> Scorer -> /score -> журнал
# ---------------------------------------------------------------------------
def _bundle_with_policy(bundle, tmp_path, lam=0.5):
    """Копия бандла с политикой: порог приоритета — по скорам примеров, карточка пересобрана."""
    import json
    import shutil

    from fraudscore.artifacts import load_samples
    from fraudscore.decision import THRESHOLDS_FILE, attach_policy
    from fraudscore.model_card import write_model_card

    out = tmp_path / "bundle_policy"
    shutil.copytree(bundle, out)
    thr = json.load(open(out / THRESHOLDS_FILE, encoding="utf-8"))
    samples = load_samples(str(out))
    amt = np.array([s["transaction"][AMOUNT_COL] for s in samples], float)
    score = np.array([s["score_training"] for s in samples], float)
    pol = {"lambda": lam, "t_priority": float(np.median(score * amt ** lam)),   # грубо: половина выше
           "model_version": thr["model_version"], "control_share_val_cal": 0.03, "rule": "тест", "choice": "тест"}
    attach_policy(str(out), pol)
    write_model_card(str(out))
    return str(out)


def test_attach_policy_checks_model_version(bundle, tmp_path):
    import shutil

    from fraudscore.decision import attach_policy

    shutil.copytree(bundle, tmp_path / "b")
    with pytest.raises(ValueError, match="модели"):
        attach_policy(str(tmp_path / "b"), {"lambda": 0.5, "t_priority": 1.0, "model_version": "чужая"})


def test_scorer_uses_priority_for_control(bundle, tmp_path):
    pytest.importorskip("onnxruntime")
    import json

    from fraudscore.artifacts import load_samples
    from fraudscore.serving import Scorer

    b = _bundle_with_policy(bundle, tmp_path)
    scorer = Scorer(b)                                   # карточка согласована с новым thresholds.json
    assert scorer.policy["lambda"] == 0.5
    samples = load_samples(b)[:40]
    res = scorer.score(json.loads(json.dumps([{"transaction": s["transaction"], "identity": s["identity"]}
                                              for s in samples])))
    amt = np.array([s["transaction"][AMOUNT_COL] for s in samples], float)
    score = np.array([r["score"] for r in res])
    prob = np.array([r["probability"] for r in res])
    expected = zones(score, prob, amt, scorer.thresholds["control"], scorer.thresholds["deny"], scorer.policy)
    assert [r["verdict"] for r in res] == list(expected)
    np.testing.assert_allclose([r["priority"] for r in res], prob * amt ** 0.5, rtol=1e-9)
    # без вероятности вердикт при политике не выносится: control решает приоритет
    with pytest.raises(ValueError, match="политика"):
        scorer.verdict(float(score[0]))


def test_api_writes_priority_to_journal(bundle, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from fraudscore.artifacts import load_samples

    b = _bundle_with_policy(bundle, tmp_path)
    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", b)
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from service.main import app, state

    s = load_samples(b)[0]
    with TestClient(app) as client:
        assert client.get("/model-info").json()["queue_policy"]["lambda"] == 0.5
        body = client.post("/score", json={"transaction": s["transaction"], "identity": s["identity"]}).json()
        assert body["priority"] == pytest.approx(body["probability"] * s["transaction"][AMOUNT_COL] ** 0.5)
        assert state["journal"].get(body["decision_id"])["priority"] == pytest.approx(body["priority"])
