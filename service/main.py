"""
ML scoring service (ходячий скелет).

Запуск из корня репозитория:
    uvicorn service.main:app --port 8001
Переменные окружения: FRAUDSCORE_ARTIFACTS (по умолчанию artifacts),
FRAUDSCORE_JOURNAL (по умолчанию var/journal.sqlite),
FRAUDSCORE_SCORE_SLOTS — сколько запросов процесса считают скор одновременно (0 — без ограничения),
FRAUDSCORE_ORT_THREADS — потоков onnxruntime на вызов (0 — все ядра); замеры — reports/latency.csv.

Путь ответа: признаки (быстрый путь без pandas, S1) -> ONNX -> вердикт + положение в потоке + правило v2 (~5 мс).
Вклады признаков для control / deny (~0.2 с) считаются фоновой задачей после ответа
и дописываются в журнал; их читает экран аналитика и GET /decisions/{id}.
Разметку аналитика («фрод / легитимно») экран ставит через PUT /decisions/{id}/label:
в журнал пишет только сервис, экран читает его в режиме только для чтения.

Идемпотентность (S4): повтор /score с тем же TransactionID для той же версии модели возвращает
прежнее решение из журнала (replay = true) и нового не создаёт. Платёжный шлюз при таймауте
повторяет запрос, без этого в очереди аналитика появился бы дубль. Тот же TransactionID с другими
данными — 409. Без TransactionID каждый запрос — новое решение.

Объяснение (S5): если фоновая задача не успела или не выполнилась (например, сервис перезапустили),
GET /decisions/{id} считает вклады признаков при первом обращении и дописывает их в журнал.

Качество входа (S2) считается для каждого запроса и пишется в журнал. GET /monitoring
показывает состояние модели по последним решениям журнала (S3, fraudscore.monitoring):
PSI скора и главных признаков против эталона из бандла, качество входа, доли зон против квот,
калибровку по разметке и возраст модели.
"""

import json
import os
import threading
import time
from contextlib import asynccontextmanager, nullcontext

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query

from fraudscore.monitoring import has_issues
from fraudscore.monitoring import health as model_health   # имя health занято эндпоинтом /health
from fraudscore.serving import Scorer
from service.journal import QUALITY_COUNTS, Journal
from service.schemas import InputQuality, LabelRequest, LabelResponse, ScoreRequest, ScoreResponse

state: dict = {}
MONITOR_WINDOW = 2_000      # решений в окне мониторинга по умолчанию (примерно день потока)
MONITOR_MAX = 20_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["scorer"] = Scorer(os.environ.get("FRAUDSCORE_ARTIFACTS", "artifacts"))
    state["journal"] = Journal(os.environ.get("FRAUDSCORE_JOURNAL", "var/journal.sqlite"))
    # Ограничение одновременного счёта внутри процесса. Признаки на pandas держат GIL, и десятки
    # потоков пула uvicorn, делящие его, теряют время на переключения; очередь перед счётом дешевле.
    slots = int(os.environ.get("FRAUDSCORE_SCORE_SLOTS", "0"))
    state["slots"] = threading.BoundedSemaphore(slots) if slots > 0 else nullcontext()
    yield
    state["journal"].close()
    state.clear()


app = FastAPI(title="fraud-scoring", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": state["scorer"].model_version}


@app.get("/model-info")
def model_info() -> dict:
    scorer: Scorer = state["scorer"]
    spec = scorer.spec
    keys = ("model_version", "created_utc", "data_source", "feature_set", "n_trees",
            "metrics_test", "onnx_vs_training_max_abs_diff")
    dl = scorer.decision
    return {k: spec.get(k) for k in keys} | {
        "thresholds": scorer.thresholds,
        "queue_policy": None if dl is None else dl.thr_info.get("policy"),
        "decision_layer": None if dl is None else {
            "calibrator": dl.calib_info["method"],
            "p_control": dl.thr_info.get("p_control"), "p_deny": dl.thr_info.get("p_deny"),
            "costs": dl.thr_info["costs"], "max_control_share": dl.thr_info["max_control_share"],
            "val_cal": dl.thr_info["val_cal"]},
        "threshold_shares": None if dl else spec.get("threshold_shares"),
        "n_features": len(spec["features"]),
        "explanations": scorer.booster is not None,
        "model_card": scorer.card,
        "env_mismatch": scorer.env_mismatch,
        "rules_v2": scorer.rules.table().to_dict("records") if scorer.rules is not None else None,
    }


def explain_and_store(decision_id: int, x: np.ndarray) -> None:
    """Фоновая задача: вклады признаков -> журнал."""
    explanation = state["scorer"].explain(x)
    if explanation is not None:
        state["journal"].update(decision_id, explanation=explanation)


def _canonical(body: dict) -> str:
    return json.dumps(body, sort_keys=True, ensure_ascii=False)


def _replay(row: dict, body: dict, t0: float) -> ScoreResponse:
    """Ответ на повтор запроса: прежнее решение из журнала (S4)."""
    if row.get("payload") is not None and _canonical(row["payload"]) != _canonical(body):
        raise HTTPException(409, f"TransactionID {row['transaction_id']} уже оценён моделью {row['model_version']} "
                                 f"с другими данными (решение № {row['id']})")
    q = row.get("quality") or {}
    quality = None if row.get("n_missing") is None else InputQuality(
        **{k: row[k] for k in QUALITY_COUNTS},
        **{k: q.get(k) or default for k, default in
           (("unknown_fields", []), ("missing_rare", []), ("unknown_cat", {}), ("unparsed", {}))})
    pending = row.get("explanation") is None and row["verdict"] != "allow" and state["scorer"].booster is not None
    return ScoreResponse(
        decision_id=row["id"], transaction_id=row["transaction_id"], score=row["score"],
        probability=row.get("probability"), priority=row.get("priority"), verdict=row["verdict"],
        percentile=row.get("percentile"), rule_v2=row.get("rule_v2"), quality=quality,
        explanation_pending=pending, model_version=row["model_version"], replay=True,
        latency_ms=(time.perf_counter() - t0) * 1000, features_ms=0.0, model_ms=0.0)


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest, background: BackgroundTasks) -> ScoreResponse:
    t0 = time.perf_counter()
    scorer: Scorer = state["scorer"]
    body = req.model_dump()
    txn = body["transaction"]
    for field in ("TransactionDT", "TransactionAmt"):
        if txn.get(field) is None:
            raise HTTPException(422, f"transaction.{field} обязателен")
    journal: Journal = state["journal"]
    prev = journal.find(txn.get("TransactionID"), scorer.model_version)
    if prev is not None:
        return _replay(prev, body, t0)
    with state["slots"]:
        results, X = scorer.score([body], with_matrix=True)
    res = results[0]
    latency = (time.perf_counter() - t0) * 1000
    decision_id, created = journal.write_once(
        transaction_id=txn.get("TransactionID"), amount=txn.get("TransactionAmt"),
        product=txn.get("ProductCD"), has_identity=int(body["identity"] is not None),
        score=res["score"], probability=res["probability"], priority=res["priority"],
        verdict=res["verdict"], latency_ms=latency,
        model_version=scorer.model_version, percentile=res["percentile"],
        rule_v2=res["rule_v2"], payload=body,
        **{k: res["quality"][k] for k in QUALITY_COUNTS},
        quality={k: res["quality"][k] for k in ("unknown_fields", "missing_rare", "unknown_cat", "unparsed")}
        if has_issues(res["quality"]) else None,
    )
    if not created:     # одновременный повтор успел записать решение раньше
        return _replay(journal.get(decision_id), body, t0)
    pending = res["verdict"] != "allow" and scorer.booster is not None
    if pending:
        background.add_task(explain_and_store, decision_id, X[0])
    return ScoreResponse(decision_id=decision_id, transaction_id=txn.get("TransactionID"),
                         model_version=scorer.model_version, latency_ms=latency,
                         explanation_pending=pending, **res)


@app.get("/monitoring")
def monitoring(last: int = Query(MONITOR_WINDOW, ge=1, le=MONITOR_MAX)) -> dict:
    """Состояние модели по последним `last` решениям этой версии модели (протокол — fraudscore.monitoring)."""
    scorer: Scorer = state["scorer"]
    if scorer.reference is None:
        return {"available": False, "model_version": scorer.model_version,
                "reason": "в бандле нет эталона reference_stats.json (scripts/export_bundle.py --reference)"}
    t0 = time.perf_counter()
    rows = [r for r in state["journal"].recent(last, scorer.model_version) if r.get("payload")]
    requests = [r.pop("payload") for r in rows]
    if requests:
        frame, X, _ = scorer.prepare(requests)
        missing = dict(zip(scorer.features, np.isnan(X).mean(axis=0).tolist()))
    else:
        frame, missing = pd.DataFrame(), {}
    res = model_health(pd.DataFrame(rows), frame, missing, scorer.reference)
    return {"available": True, "model_version": scorer.model_version,
            "window": {"last": last, "n": len(rows), "first_id": rows[-1]["id"] if rows else None,
                       "last_id": rows[0]["id"] if rows else None},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1), **res}


def _explain_on_demand(row: dict) -> tuple[dict | None, str | None]:
    """Вклады признаков для решения, у которого их ещё нет (S5): (объяснение, причина, если его нет)."""
    scorer: Scorer = state["scorer"]
    if scorer.booster is None:
        return None, "в бандле нет model.txt: объяснения не считаются"
    if row.get("model_version") != scorer.model_version:
        return None, f"решение принято моделью {row.get('model_version')}, а в сервисе {scorer.model_version}"
    if not row.get("payload"):
        return None, "в журнале нет исходного запроса"
    explanation = scorer.explain(scorer.features_matrix([row["payload"]])[0])
    if explanation is not None:
        state["journal"].update(row["id"], explanation=explanation)
    return explanation, None


@app.get("/decisions/{decision_id}")
def decision(decision_id: int) -> dict:
    """Решение из журнала с объяснением. Если фоновая задача его не посчитала, оно считается сейчас
    (~0.4 с) и дописывается в журнал; если посчитать нельзя, причина — в поле explanation_note."""
    row = state["journal"].get(decision_id)
    if row is None:
        raise HTTPException(404, "решение не найдено")
    if row.get("explanation") is None:
        row["explanation"], note = _explain_on_demand(row)
        if note:
            row["explanation_note"] = note
    return row


@app.put("/decisions/{decision_id}/label", response_model=LabelResponse)
def set_label(decision_id: int, req: LabelRequest) -> LabelResponse:
    """Разметка аналитика: 1 — фрод, 0 — легитимно, null — снять (для оценки очереди и дообучения)."""
    res = state["journal"].set_label(decision_id, req.label, req.analyst)
    if res is None:
        raise HTTPException(404, "решение не найдено")
    return LabelResponse(**res)
