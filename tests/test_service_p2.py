"""Сервис, пункты P2 блока 3: идемпотентность /score (S4) и объяснение при первом чтении решения (S5)."""

import copy
from concurrent.futures import ThreadPoolExecutor

import pytest

from fraudscore.artifacts import load_samples
from service.journal import Journal


def _body(bundle, i=0):
    s = load_samples(bundle)[i]
    return {"transaction": copy.deepcopy(s["transaction"]), "identity": copy.deepcopy(s["identity"])}


@pytest.fixture
def api(bundle, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", bundle)
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from service.main import app, state

    with TestClient(app) as client:
        yield client, state


def test_repeat_returns_previous_decision(api, bundle):
    client, state = api
    body = _body(bundle)
    first = client.post("/score", json=body).json()
    again = client.post("/score", json=body).json()
    assert not first["replay"] and again["replay"]
    for k in ("decision_id", "verdict", "score", "probability", "priority", "quality", "rule_v2", "model_version"):
        assert again[k] == first[k], k
    assert state["journal"].count() == 1

    other = copy.deepcopy(body)
    other["transaction"]["TransactionAmt"] += 1
    r = client.post("/score", json=other)
    assert r.status_code == 409 and "другими данными" in r.json()["detail"]
    assert state["journal"].count() == 1

    no_id = copy.deepcopy(body)
    del no_id["transaction"]["TransactionID"]
    ids = {client.post("/score", json=no_id).json()["decision_id"] for _ in range(2)}
    assert len(ids) == 2 and state["journal"].count() == 3   # без TransactionID повтор не распознать


def test_write_once_is_atomic(tmp_path):
    """Одновременные повторы — одна запись, в том числе через два соединения (как два процесса uvicorn)."""
    path = str(tmp_path / "j.sqlite")
    journals = [Journal(path), Journal(path)]

    def write(i):
        return journals[i % 2].write_once(transaction_id=7, model_version="m", score=0.1, verdict="allow")

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(write, range(32)))
    assert len({r[0] for r in res}) == 1 and sum(r[1] for r in res) == 1
    assert journals[0].count() == 1
    assert journals[0].write_once(transaction_id=7, model_version="m2", score=0.2, verdict="allow")[1]
    assert journals[0].find(7, "m")["score"] == 0.1 and journals[0].find(8, "m") is None
    for j in journals:
        j.close()


def test_explanation_computed_on_first_read(api, bundle):
    client, state = api
    pytest.importorskip("lightgbm")
    for i in range(len(load_samples(bundle))):
        r = client.post("/score", json=_body(bundle, i)).json()
        if r["verdict"] == "allow":       # для allow фоновой задачи нет: объяснения в журнале нет
            break
    did = r["decision_id"]
    assert state["journal"].get(did)["explanation"] is None
    row = client.get(f"/decisions/{did}").json()
    assert row["explanation"]["factors"] and "explanation_note" not in row
    assert state["journal"].get(did)["explanation"] == row["explanation"]     # дописано в журнал

    state["journal"].update(did, explanation=None, model_version="другая-модель")
    row = client.get(f"/decisions/{did}").json()
    assert row["explanation"] is None and "другая-модель" in row["explanation_note"]


def test_officer_fetches_explanation(monkeypatch):
    import httpx

    from app import officer

    def fake_get(url, timeout):
        return httpx.Response(200, json={"explanation": {"factors": [1]}, "explanation_note": None},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(officer.httpx, "get", fake_get)
    assert officer.fetch_explanation("http://x", 5) == ({"factors": [1]}, None)


def test_officer_sends_analyst_with_label(monkeypatch):
    """S6: экран передаёт имя аналитика вместе с разметкой; пустое имя не отправляется."""
    import httpx

    from app import officer

    sent = []

    def fake_put(url, json, timeout):
        sent.append(json)
        return httpx.Response(200, json={}, request=httpx.Request("PUT", url))

    monkeypatch.setattr(officer.httpx, "put", fake_put)
    assert officer.put_label("http://x", 5, 1, "  аналитик 1 ") == (True, "")
    assert officer.put_label("http://x", 5, 0, "   ") == (True, "")
    assert sent == [{"label": 1, "analyst": "аналитик 1"}, {"label": 0}]
