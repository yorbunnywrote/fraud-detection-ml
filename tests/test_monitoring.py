"""Мониторинг (S2, S3): эталон, PSI, качество входа, состояние модели, экран."""

import copy
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from fraudscore.monitoring import (
    EXPECTED_DRIFT, MIN_ROWS, PSI_ALARM, PSI_WARN, REFERENCE_FILE, age_status, build_reference,
    calibration_status, column_reference, column_shares, feature_reference, health, input_quality, psi, zones_status,
)


# ---------------------------------------------------------------------------
# Бины и PSI
# ---------------------------------------------------------------------------
def test_psi_near_zero_on_same_distribution_and_large_on_shift():
    rng = np.random.default_rng(0)
    ref = column_reference(rng.normal(size=20_000), "num")
    assert len(ref["shares"]) == len(ref["edges"]) + 2 and ref["missing"] == 0
    assert psi(column_shares(rng.normal(size=5_000), ref), ref["shares"]) < 0.01
    assert psi(column_shares(rng.normal(1.0, size=5_000), ref), ref["shares"]) > PSI_ALARM
    # пропуски — отдельный бин: поле перестало приходить -> большой PSI
    gone = np.full(1_000, np.nan)
    assert column_shares(gone, ref)[-1] == 1.0
    assert psi(column_shares(gone, ref), ref["shares"]) > PSI_ALARM


def test_categorical_bins_keep_other_and_missing():
    vals = ["visa"] * 60 + ["mastercard"] * 30 + [None] * 10
    ref = column_reference(pd.Series(vals, dtype="category"), "cat")
    assert ref["values"] == ["visa", "mastercard"]
    assert ref["shares"] == pytest.approx([0.6, 0.3, 0.0, 0.1])
    # объект из сервиса (str / None) и новая категория -> бин «другое»
    shares = column_shares(np.array(["visa", "mir", None, "mastercard"], dtype=object), ref)
    assert shares == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_feature_reference_and_binding_checks(dataset, bundle):
    ref = feature_reference(dataset, train_end_day=120)
    assert ref["train_days"] == [0, 120] and ref["rows"]["val_cal"] > 0
    assert ref["features"]["ProductCD"]["kind"] == "cat" and ref["features"]["TransactionAmt"]["kind"] == "num"
    assert ref["train_missing"]["TransactionAmt"] == 0.0
    with pytest.raises(ValueError, match="заходит в val_cal"):
        feature_reference(dataset, train_end_day=140)
    scores = np.zeros(ref["rows"]["val_cal"])
    with pytest.raises(ValueError, match="окно обучения"):
        build_reference(bundle, feature_reference(dataset, train_end_day=100), scores)
    with pytest.raises(ValueError, match="скоров val_cal"):
        build_reference(bundle, ref, scores[:-1])


def test_bundle_reference_is_bound_to_model(bundle, tmp_path):
    from fraudscore.serving import Scorer

    with open(os.path.join(bundle, REFERENCE_FILE), encoding="utf-8") as f:
        ref = json.load(f)
    assert len(ref["top_features"]) == 20 and set(ref["features"]) == {t["name"] for t in ref["top_features"]}
    assert ref["score"]["shares"][:-1] == pytest.approx([0.1] * 10, abs=0.02)
    # чужой эталон: сервис не стартует (карточка не сходится, а без карточки — версия модели)
    b = tmp_path / "b"
    shutil.copytree(bundle, b)
    ref["model_version"] = "другая"
    with open(b / REFERENCE_FILE, "w", encoding="utf-8") as f:
        json.dump(ref, f)
    with pytest.raises(ValueError):
        Scorer(str(b))


# ---------------------------------------------------------------------------
# S2: качество входа
# ---------------------------------------------------------------------------
def _sample(bundle, i=0):
    from fraudscore.artifacts import load_samples
    s = load_samples(bundle)[i]
    return {"transaction": dict(s["transaction"]), "identity": copy.deepcopy(s["identity"])}


def test_input_quality_clean_request(bundle):
    from fraudscore.serving import Scorer

    q = Scorer(bundle).score([_sample(bundle)])[0]["quality"]
    assert q["n_unknown_fields"] == 0 and q["n_unparsed"] == 0 and q["n_unknown_cat"] == 0
    assert q["n_missing"] >= 0 and q["n_missing_rare"] is not None


def test_renamed_field_is_visible(bundle):
    """Переименованное поле: сервис отвечает, но вход показывает и новое имя, и опустевший признак."""
    from fraudscore.serving import Scorer

    scorer = Scorer(bundle)
    good = _sample(bundle)
    bad = _sample(bundle)
    bad["transaction"]["card_1"] = bad["transaction"].pop("card1")
    bad["transaction"]["dist1"] = "12,5"
    bad["transaction"]["card4"] = "mir"
    qg, qb = (r["quality"] for r in scorer.score([good, bad]))
    assert qb["unknown_fields"] == ["card_1"]
    assert "card1" in qb["missing_rare"]
    assert qb["unparsed"] == {"dist1": "12,5"} and qb["unknown_cat"] == {"card4": "mir"}
    assert qb["n_missing"] >= qg["n_missing"] + 2


def test_input_quality_without_reference():
    q = input_quality([{"transaction": {"a": 1, "x": 2}, "identity": None}], {"a"}, {}, {},
                      np.array([[True, False]]), None, ["f1", "f2"])[0]
    assert q["n_missing_rare"] is None and q["unknown_fields"] == ["x"] and q["n_missing"] == 1


# ---------------------------------------------------------------------------
# S3: части состояния модели
# ---------------------------------------------------------------------------
def test_zone_calibration_and_age_statuses():
    ref = {"zones": {"max_control_share": 0.03, "max_deny_share": 0.01, "control_val_cal": 0.03, "deny_val_cal": 0.01}}
    n = 1_000
    ok = np.array(["allow"] * (n - 40) + ["control"] * 30 + ["deny"] * 10)
    assert zones_status(ok, ref)["status"] == "ok"
    over = np.array(["allow"] * (n - 70) + ["control"] * 60 + ["deny"] * 10)   # control 6% при квоте 3%
    assert zones_status(over, ref)["control"]["status"] == "alarm"
    assert zones_status(ok[:100], ref)["status"] == "no_data"

    rng = np.random.default_rng(1)
    p = rng.uniform(0.2, 0.9, 400)
    y = (rng.uniform(size=400) < p).astype(float)
    assert calibration_status(p, y)["status"] == "ok"
    assert calibration_status(p, np.zeros(400))["status"] == "alarm"
    assert calibration_status(p[:10], y[:10])["status"] == "no_data"
    labels = np.where(np.arange(400) % 2 == 0, y, np.nan)    # неразмеченные не считаются
    assert calibration_status(p, labels)["n_labeled"] == 200

    assert age_status(150, 135)["status"] == "ok"
    assert age_status(170, 135)["status"] == "warn"
    assert age_status(185, 135)["status"] == "alarm"


def test_health_on_validation_like_window(dataset, bundle):
    """Окно из val_cal против эталона val_cal: скор и признаки без сдвига, D*n в статус не входят."""
    from fraudscore.artifacts import load_samples
    from fraudscore.serving import Scorer

    scorer = Scorer(bundle)
    reqs = [{"transaction": s["transaction"], "identity": s["identity"]} for s in load_samples(bundle)]
    frame, X, quality = scorer.prepare(reqs)
    res = scorer.score(reqs)
    rows = pd.DataFrame([{"score": r["score"], "probability": r["probability"], "verdict": r["verdict"],
                          "analyst_label": None, **{k: q[k] for k in ("n_missing", "n_unknown_fields",
                                                                        "n_unparsed", "n_unknown_cat")}}
                         for r, q in zip(res, quality)])
    h = health(rows, frame, dict(zip(scorer.features, np.isnan(X).mean(axis=0))), scorer.reference)
    assert h["n"] == len(reqs) < MIN_ROWS
    assert h["score"]["status"] == "no_data" and h["input"]["status"] == "ok"
    assert {r["feature"] for r in h["features"]["rows"] if r["expected_drift"]} <= EXPECTED_DRIFT
    assert h["age"]["age_days"] == int(frame["day"].max()) - 120
    json.dumps(h)   # ответ API — чистый JSON


# ---------------------------------------------------------------------------
# API и экран
# ---------------------------------------------------------------------------
def test_api_monitoring_shows_renamed_field(bundle, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", bundle)
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from app.officer import health_table, input_alert_text, quality_caption
    from service.main import app, state

    with TestClient(app) as client:
        assert client.get("/monitoring").json()["n"] == 0
        for i in range(20):
            assert client.post("/score", json=_sample(bundle, i)).status_code == 200
        mon = client.get("/monitoring").json()
        assert mon["available"] and mon["input"]["status"] == "ok" and input_alert_text(mon) is None

        for i in range(5):
            bad = _sample(bundle, 20 + i)
            bad["transaction"]["card_1"] = bad["transaction"].pop("card1")
            body = client.post("/score", json=bad).json()
            assert body["quality"]["unknown_fields"] == ["card_1"]
        row = state["journal"].get(body["decision_id"])
        assert row["n_unknown_fields"] == 1 and row["quality"]["unknown_fields"] == ["card_1"]
        assert "card1" in quality_caption(row["quality"])

        mon = client.get("/monitoring", params={"last": 100}).json()
        assert mon["window"]["n"] == 25
        assert mon["input"]["status"] == "alarm" and mon["status"] == "alarm"
        assert mon["input"]["top_names"]["unknown_fields"] == [{"name": "card_1", "count": 5}]
        assert "card_1 (×5)" in input_alert_text(mon)
        assert len(health_table(mon)) >= 5

        state["journal"].clear()
        assert state["journal"].count() == 0
        r = client.post("/score", json=_sample(bundle)).json()
        assert r["decision_id"] == 1     # после очистки нумерация с начала


def test_api_monitoring_without_reference(bundle, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from fraudscore.model_card import write_model_card

    b = tmp_path / "b"
    shutil.copytree(bundle, b)
    os.remove(b / REFERENCE_FILE)
    write_model_card(str(b))
    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", str(b))
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from service.main import app

    with TestClient(app) as client:
        body = client.post("/score", json=_sample(str(b))).json()
        assert body["quality"]["n_missing_rare"] is None
        assert client.get("/monitoring").json()["available"] is False


def test_psi_thresholds_are_ordered():
    assert 0 < PSI_WARN < PSI_ALARM
