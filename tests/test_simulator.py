"""Симулятор потока: темп по расписанию и по времени платежей, сводка задержек — на подставном сервере."""

import json
import time

import httpx
import pytest

from service.simulator import Item, run, summarize


def _server(delay: float = 0.0, fail_every: int = 0):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if delay:
            time.sleep(delay)
        if fail_every and calls["n"] % fail_every == 0:
            return httpx.Response(500, text="boom")
        body = json.loads(request.content)
        score = body["transaction"]["TransactionAmt"] / 1000
        return httpx.Response(200, json={"decision_id": calls["n"], "verdict": "control" if score > 0.5 else "allow",
                                         "score": score, "probability": score, "latency_ms": 1.0})

    return httpx.MockTransport(handler), calls


def _items(n: int, step_dt: float = 10.0):
    return [Item({"transaction": {"TransactionID": i, "TransactionAmt": float(i * 100 % 1000)}, "identity": None},
                 i % 2, 1000.0 + i * step_dt) for i in range(n)]


def test_rps_schedule_and_summary():
    transport, calls = _server()
    t0 = time.perf_counter()
    res = run(_items(20), "http://test", rps=40, concurrency=2, transport=transport)
    wall = time.perf_counter() - t0
    assert calls["n"] == 20 and len(res) == 20
    assert wall >= 19 / 40 * 0.9                     # расписание: 20 запросов при 40 rps ≈ 0.5 с
    s = summarize(res, wall)
    assert s["errors"] == 0 and s["allow"] + s["control"] == 20
    assert s["client_p50_ms"] <= s["client_p95_ms"] <= s["client_p99_ms"]
    assert {r["label"] for r in res} == {0, 1}       # метка остаётся у симулятора


def test_speed_follows_transaction_time():
    transport, _ = _server()
    t0 = time.perf_counter()
    run(_items(5, step_dt=100.0), "http://test", speed=1000, transport=transport)   # 400 с потока за 0.4 с
    assert time.perf_counter() - t0 == pytest.approx(0.4, abs=0.2)


def test_errors_and_lag_under_overload():
    transport, _ = _server(delay=0.05, fail_every=5)
    res = run(_items(10), "http://test", rps=200, concurrency=1, transport=transport)
    s = summarize(res)
    assert s["errors"] == 2 and s["n"] == 10
    assert max(r["lag_ms"] for r in res) > 100       # сервис не успевает — расписание отстаёт
