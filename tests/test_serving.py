"""
Ходячий скелет: бандл -> Scorer -> FastAPI /score -> журнал.

Главная проверка (риск R2, training–serving skew): платёж, пришедший в сервис как JSON,
даёт ту же матрицу признаков и тот же скор, что та же строка в пакетном режиме обучения.
"""

import json
import os

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxmltools")

from fraudscore.artifacts import SAMPLES_FILE, load_spec, raw_columns, to_request  # noqa: E402
from fraudscore.data import split_by_time  # noqa: E402
from fraudscore.export import onnx_predict, to_numeric_codes  # noqa: E402
from fraudscore.serving import Scorer  # noqa: E402

# фикстура bundle (полный бандл набора продукта с ONNX и model_card.json) — в conftest.py


def test_bundle_uses_product_feature_set(bundle):
    from fraudscore.config import FEATURE_SETS, PRODUCT_FEATURE_SET, TXN_VESTA

    spec = load_spec(bundle)
    assert spec["feature_set"] == PRODUCT_FEATURE_SET
    assert spec["features"] == FEATURE_SETS[PRODUCT_FEATURE_SET]
    assert set(TXN_VESTA) <= set(spec["raw_columns"])
    assert 0 <= spec["metrics_val_cal"]["PR-AUC"] <= 1


def test_bundle_files_and_spec(bundle):
    for name in ["model.onnx", "model.txt", "feature_spec.json", SAMPLES_FILE]:
        assert os.path.exists(os.path.join(bundle, name))
    spec = load_spec(bundle)
    assert spec["onnx_vs_training_max_abs_diff"] < 1e-4      # JSON -> сервис == скор обучения
    assert 0 <= spec["metrics_test"]["PR-AUC"] <= 1
    assert spec["thresholds"]["deny"] >= spec["thresholds"]["control"]
    assert "ProductCD" in spec["categories"] and spec["raw_dtypes"]["ProductCD"] == "category"


def test_online_features_match_batch(dataset, bundle):
    """JSON-платёж -> сервис == та же строка в пакетном режиме (признаки и скор)."""
    scorer = Scorer(bundle)
    spec = scorer.spec
    test = split_by_time(dataset, verbose=False)["test"].head(200)
    raw_cols = raw_columns(spec["features"])
    # через JSON, как по сети: numpy-типы, NaN -> null
    requests = [json.loads(json.dumps(to_request(row, raw_cols))) for _, row in test.iterrows()]

    X_online = scorer.features_matrix(requests)
    X_batch = to_numeric_codes(test[spec["features"]], spec["categories"])[0].to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(X_online, X_batch)

    p_online = np.array([r["score"] for r in scorer.score(requests)])
    np.testing.assert_allclose(p_online, onnx_predict(scorer.session, X_batch), atol=1e-7)


def test_unknown_category_and_missing_fields_do_not_break(bundle):
    scorer = Scorer(bundle)
    req = {"transaction": {"TransactionID": 1, "TransactionDT": 15_000_000, "TransactionAmt": 10.0,
                           "ProductCD": "никогда-не-было", "card1": 1234},
           "identity": None}
    res = scorer.score([req])[0]
    assert 0.0 <= res["score"] <= 1.0
    assert res["verdict"] in ("allow", "control", "deny")


def test_api_scores_and_writes_journal(bundle, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", bundle)
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from service.main import app, state
    from service.simulator import load_samples

    samples = load_samples(os.path.join(bundle, SAMPLES_FILE))[:5]
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        info = client.get("/model-info").json()
        assert info["n_features"] == len(load_spec(bundle)["features"])
        assert info["model_card"]["model_version"] == info["model_version"]
        assert info["env_mismatch"] == []
        for s in samples:
            r = client.post("/score", json={"transaction": s["transaction"], "identity": s["identity"]})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["verdict"] in ("allow", "control", "deny")
            assert body["transaction_id"] == s["transaction"]["TransactionID"]
        assert state["journal"].count() == len(samples)

        bad = client.post("/score", json={"transaction": {"TransactionID": 1, "TransactionDT": 1}})
        assert bad.status_code == 422


# ---------------------------------------------------------------------------
# Объяснение решения
# ---------------------------------------------------------------------------
def test_score_has_percentile_and_rule(bundle):
    from fraudscore.artifacts import load_samples

    scorer = Scorer(bundle)
    res = scorer.score([{k: s[k] for k in ("transaction", "identity")} for s in load_samples(bundle)[:20]])
    for r in res:
        assert 0.0 <= r["percentile"] <= 100.0
        assert r["rule_v2"]["rule"] and 0.0 <= r["rule_v2"]["fraud_rate_train"] <= 1.0
    # пороги из слоя решений: на val_cal зоны не больше квот (control ≤ 3%, deny ≤ 1%)
    from fraudscore.config import COSTS
    fit = scorer.decision.thr_info["val_cal"]
    assert fit["control_share"] <= COSTS["max_control_share"] + 1e-9
    assert fit["deny_share"] <= COSTS["max_deny_share"] + 1e-9
    for r in res:
        assert r["verdict"] == scorer.verdict(r["score"])
        assert 0.0 <= r["probability"] <= 1.0


def test_explanation_adds_up_to_model_log_odds(bundle):
    from fraudscore.artifacts import load_samples

    scorer = Scorer(bundle)
    sample = load_samples(bundle)[0]
    x = scorer.features_matrix([sample])[0]
    exp = scorer.explain(x)
    raw = scorer.booster.predict(x.reshape(1, -1), raw_score=True)[0]
    assert exp["session"] + exp["transaction"] + exp["bias"] == pytest.approx(raw, abs=1e-3)
    contribs = [f["contribution"] for f in exp["factors"]]
    assert contribs == sorted(contribs, reverse=True) and all(c > 0 for c in contribs)
    assert all(f["label"] and f["value"] for f in exp["factors"] + exp["against"])


def test_vesta_features_in_one_separate_line():
    """X2: V* не входят в топ факторов, а идут одной строкой vesta; вклад группы — сумма вкладов."""
    from fraudscore.explain import VESTA_GROUP, explain_row

    features = ["TransactionAmt", "C1", "V1", "V2", "V3", "id_01"]
    contrib = np.array([0.5, -0.2, 0.4, 0.3, -0.1, 0.05, -3.0])     # последний — смещение
    x = np.array([100.0, 1.0, 1.0, 2.0, 3.0, 0.0])
    exp = explain_row(contrib, x, features, {})
    assert [f["feature"] for f in exp["factors"]] == ["TransactionAmt", "id_01"]   # только читаемые
    assert [f["feature"] for f in exp["against"]] == ["C1"]
    group = exp["vesta"]
    assert group["feature"] == VESTA_GROUP and group["contribution"] == pytest.approx(0.6)
    assert [m["feature"] for m in group["members"]] == ["V1", "V2", "V3"]
    assert exp["session"] + exp["transaction"] + exp["bias"] == pytest.approx(contrib.sum())

    ranked = explain_row(contrib, x, features, {}, vesta="ranked")      # группа внутри топа
    assert [f["feature"] for f in ranked["factors"]] == [VESTA_GROUP, "TransactionAmt", "id_01"]
    assert "vesta" not in ranked
    each = explain_row(contrib, x, features, {}, vesta="each")          # как до X2
    assert [f["feature"] for f in each["factors"]] == ["TransactionAmt", "V1", "V2"]
    with pytest.raises(ValueError):
        explain_row(contrib, x, features, {}, vesta="?")


def test_display_value_and_labels():
    from fraudscore.explain import display_value, feature_label, score_percentile

    cats = {"ProductCD": ["C", "H", "W"]}
    assert display_value("ProductCD", 2.0, cats) == "W"
    assert display_value("ProductCD", float("nan"), cats) == "пусто"
    assert display_value("TransactionAmt", 1234.5, cats) == "1 234.5"
    assert display_value("has_identity", 1.0, cats) == "да"
    assert feature_label("C13") == "Счётчик связей C13" and feature_label("D4n") == "День события D4"
    assert display_value("D11n", -314.0, cats) == "314 дн. до начала данных"
    assert score_percentile(0.5, [0.0, 0.25, 0.5, 0.75, 1.0]) == 50.0
    assert score_percentile(0.5, None) is None


def test_api_explains_queue_in_background(bundle, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", bundle)
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from service.main import app, state
    from service.simulator import load_samples

    s = load_samples(os.path.join(bundle, SAMPLES_FILE))[0]
    with TestClient(app) as client:
        state["scorer"].thresholds = {"control": 0.0, "deny": 2.0}   # всё в очередь
        r = client.post("/score", json={"transaction": s["transaction"], "identity": s["identity"]}).json()
        assert r["verdict"] == "control" and r["explanation_pending"]
        row = client.get(f"/decisions/{r['decision_id']}").json()   # TestClient дожидается фоновых задач
        assert row["explanation"]["factors"] or row["explanation"]["against"]
        assert row["payload"]["transaction"]["TransactionID"] == s["transaction"]["TransactionID"]
        assert row["rule_v2"]["rule"] == r["rule_v2"]["rule"]

        state["scorer"].thresholds = {"control": 2.0, "deny": 3.0}   # всё allow: фоновой задачи нет
        txn = dict(s["transaction"], TransactionID=s["transaction"]["TransactionID"] + 10**9)   # не повтор (S4)
        r = client.post("/score", json={"transaction": txn, "identity": s["identity"]}).json()
        assert not r["explanation_pending"] and not r["replay"]
        assert state["journal"].get(r["decision_id"])["explanation"] is None
        # S5: при чтении решения объяснение считается и дописывается в журнал
        assert client.get(f"/decisions/{r['decision_id']}").json()["explanation"] is not None
        assert client.get("/decisions/999999").status_code == 404


def test_api_analyst_label(bundle, tmp_path, monkeypatch):
    """Разметка аналитика: PUT /decisions/{id}/label -> журнал; снять разметку; ошибки."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", bundle)
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from service.main import app
    from service.simulator import load_samples

    s = load_samples(os.path.join(bundle, SAMPLES_FILE))[0]
    with TestClient(app) as client:
        did = client.post("/score", json={"transaction": s["transaction"], "identity": s["identity"]}).json()["decision_id"]
        assert client.get(f"/decisions/{did}").json()["analyst_label"] is None

        r = client.put(f"/decisions/{did}/label", json={"label": 1, "analyst": "аналитик 1"})
        assert r.status_code == 200, r.text
        assert r.json()["analyst_label"] == 1 and r.json()["label_ts_utc"] and r.json()["label_by"] == "аналитик 1"
        row = client.get(f"/decisions/{did}").json()
        assert row["analyst_label"] == 1 and row["label_ts_utc"] == r.json()["label_ts_utc"]
        assert row["label_by"] == "аналитик 1"     # S6: кто разметил — в журнале

        relabel = client.put(f"/decisions/{did}/label", json={"label": 0}).json()   # без имени: автор не указан
        assert relabel["analyst_label"] == 0 and relabel["label_by"] is None
        cleared = client.put(f"/decisions/{did}/label", json={"label": None, "analyst": "аналитик 2"}).json()
        assert cleared["analyst_label"] is None and cleared["label_ts_utc"] is None and cleared["label_by"] is None
        assert client.get(f"/decisions/{did}").json()["label_ts_utc"] is None

        assert client.put(f"/decisions/{did}/label", json={"label": 2}).status_code == 422
        assert client.put(f"/decisions/{did}/label", json={"label": 1, "analyst": ""}).status_code == 422
        assert client.put(f"/decisions/{did}/label", json={"label": 1, "analyst": "x" * 65}).status_code == 422
        assert client.put(f"/decisions/{did}/label", json={}).status_code == 422
        assert client.put("/decisions/999999/label", json={"label": 1}).status_code == 404


def test_journal_migrates_old_schema(tmp_path):
    import sqlite3

    from service.journal import Journal

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as con:   # схема первой версии скелета
        con.execute("CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_utc TEXT NOT NULL, "
                    "transaction_id INTEGER, amount REAL, product TEXT, has_identity INTEGER, "
                    "score REAL NOT NULL, verdict TEXT NOT NULL, latency_ms REAL, model_version TEXT, "
                    "analyst_label INTEGER)")
        con.execute("INSERT INTO decisions (ts_utc, score, verdict) VALUES ('t', 0.1, 'allow')")
    j = Journal(str(path))
    new_id = j.write(score=0.9, verdict="deny", payload={"transaction": {"a": 1}, "identity": None})
    assert j.get(1)["explanation"] is None
    assert j.set_label(1, 1)["analyst_label"] == 1 and j.get(1)["label_ts_utc"]   # колонка добавлена миграцией
    assert j.set_label(1, 0, "аналитик")["label_by"] == "аналитик" and j.get(1)["label_by"] == "аналитик"
    assert j.set_label(999, 1) is None
    assert j.get(new_id)["payload"]["transaction"]["a"] == 1


def test_api_with_scoring_slots_and_parallel_clients(bundle, tmp_path, monkeypatch):
    """FRAUDSCORE_SCORE_SLOTS=1: параллельные запросы ждут очереди, но все получают ответ и попадают в журнал."""
    pytest.importorskip("fastapi")
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", bundle)
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    monkeypatch.setenv("FRAUDSCORE_SCORE_SLOTS", "1")
    from service.main import app, state
    from service.simulator import load_samples

    samples = load_samples(os.path.join(bundle, SAMPLES_FILE))[:16]
    with TestClient(app) as client:
        def post(s):
            return client.post("/score", json={"transaction": s["transaction"], "identity": s["identity"]})
        with ThreadPoolExecutor(8) as pool:
            codes = [r.status_code for r in pool.map(post, samples)]
        assert codes == [200] * len(samples)
        assert state["journal"].count() == len(samples)


# ---------------------------------------------------------------------------
# S1: быстрый путь признаков без DataFrame
# ---------------------------------------------------------------------------
def _odd_requests(samples: list[dict]) -> list[dict]:
    """Обычные платежи и испорченный вход: всё это быстрый путь должен собирать так же, как DataFrame."""
    base = [{"transaction": dict(s["transaction"]), "identity": s["identity"]} for s in samples]
    odd = []
    for i, src in enumerate(base[:12]):
        r = {"transaction": dict(src["transaction"]), "identity": dict(src["identity"]) if src["identity"] else None}
        t = r["transaction"]
        kind = i % 6
        if kind == 0:
            t["card_1"] = t.pop("card1")                  # переименованное поле
        elif kind == 1:
            t["dist1"], t["C1"] = "12,5", "7"             # не число и число строкой
        elif kind == 2:
            t["card4"], t["ProductCD"] = "mir", 5         # неизвестная категория, число в категории
        elif kind == 3:
            t.pop("D1", None)                             # нет D1 -> D1n пуст
            r["identity"] = {}                            # пустая сессия = нет сессии
        elif kind == 4:
            t["card1"] = float(t["card1"])                # целое пришло как float
            t["TransactionAmt"] = str(t["TransactionAmt"])
        else:
            t = {k: v for k, v in t.items() if not k.startswith("V")}   # V* не пришли
            r["transaction"] = t
        odd.append(r)
    return base + odd


def test_fast_path_matches_dataframe_path(bundle):
    fast, frame = Scorer(bundle, fast=True), Scorer(bundle, fast=False)
    assert fast.fast is not None and frame.fast is None
    from fraudscore.artifacts import load_samples
    reqs = json.loads(json.dumps(_odd_requests(load_samples(bundle))))
    np.testing.assert_array_equal(fast.features_matrix(reqs), frame.features_matrix(reqs))
    keys = ("score", "probability", "priority", "verdict", "percentile", "rule_v2", "quality")
    for one in (reqs, [reqs[0]], [reqs[-1]]):          # пачкой и по одному
        for a, b in zip(fast.score(one), frame.score(one)):
            assert {k: a[k] for k in keys} == {k: b[k] for k in keys}


def test_fast_path_falls_back_for_unknown_features(bundle):
    from fraudscore.serving import FastFeatures

    s = Scorer(bundle)
    assert FastFeatures.plan(s.spec, s.features + ["hour"], s._codes, s.rules) is None
    req = {"transaction": {"TransactionID": 1, "TransactionAmt": 10.0}, "identity": None}
    with pytest.raises(ValueError):                    # без TransactionDT нет дня: ошибка на обоих путях
        s.score([req])
    with pytest.raises(ValueError):
        Scorer(bundle, fast=False).score([req])
