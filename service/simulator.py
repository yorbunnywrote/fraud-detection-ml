"""
Симулятор потока платежей в /score.

Источник: artifacts/samples.jsonl (500 платежей test) или весь тестовый месяц (--month,
94 636 платежей по времени; файл даёт ноутбук 06_month, `kaggle_run.py output 06_month`).

Темп:
  --rps R      R запросов в секунду по расписанию: расписание не ждёт ответов (открытая нагрузка);
  --speed X    по времени платежей, X секунд потока за секунду: 1440 — день за минуту;
  без них      так быстро, как отвечает сервис.
--concurrency N — сколько запросов одновременно в полёте. Если сервис не успевает, расписание
отстаёт; отставание пишется в lag_ms.

    python -m service.simulator --n 100 --rps 20
    python -m service.simulator --month --day 150 --days 1 --speed 1440      # день месяца за минуту
    python -m service.simulator --month --concurrency 4 --out var/month_http.csv --quiet   # весь месяц

Метка isFraud в сервис не уходит: симулятор держит её рядом с ответом (для отчёта и наглядности).
"""

import argparse
import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MONTH_PATH = ROOT / "reports/kaggle/06_month/month/test_month.parquet"
RESULT_FIELDS = ("i", "t_s", "transaction_id", "decision_id", "verdict", "score", "probability", "label",
                 "client_ms", "server_ms", "lag_ms", "status", "error")


@dataclass
class Item:
    body: dict           # тело запроса /score: transaction + identity
    label: int | None    # isFraud — только для отчёта
    dt: float | None     # TransactionDT — для темпа --speed


def load_samples(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_items(samples: list[dict]) -> list[Item]:
    return [Item({"transaction": s["transaction"], "identity": s.get("identity")}, s.get("label"),
                 s["transaction"].get("TransactionDT")) for s in samples]


def month_items(path: str | Path = MONTH_PATH, day: int | None = None, days: int | None = None,
                n: int | None = None):
    """Платежи тестового месяца по времени, лениво (весь месяц словарями — гигабайты)."""
    from fraudscore.config import HAS_IDENTITY_COL, TARGET, TIME_COL
    from fraudscore.month import DAY_SECONDS, SCORE_TRAINING, iter_requests, load_month

    month = load_month(str(path))
    if day is not None:
        lo = day * DAY_SECONDS
        hi = lo + (days or 1) * DAY_SECONDS
        month = month[(month[TIME_COL] >= lo) & (month[TIME_COL] < hi)]
    if n is not None:
        month = month.iloc[:n]
    raw_cols = [c for c in month.columns if c not in (HAS_IDENTITY_COL, TARGET, SCORE_TRAINING)]
    labels, dts = month[TARGET].tolist(), month[TIME_COL].tolist()
    i = 0
    for chunk in iter_requests(month, raw_cols, chunk=1_000):
        for body in chunk:
            yield Item(body, int(labels[i]), float(dts[i]))
            i += 1


def run(items, url: str, rps: float = 0.0, speed: float = 0.0, concurrency: int = 1,
        timeout: float = 30.0, progress_sec: float = 0.0, transport: httpx.BaseTransport | None = None) -> list[dict]:
    """Отправить поток, вернуть результат по каждому запросу (в порядке завершения).

    transport — подмена сети в тестах (httpx.MockTransport)."""
    results: list[dict] = []
    lock = threading.Lock()
    slots = threading.BoundedSemaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    t0 = time.perf_counter()
    next_report = t0 + progress_sec

    def one(i: int, item: Item, due: float, client: httpx.Client) -> None:
        sent = time.perf_counter()
        row = {"i": i, "t_s": sent - t0, "label": item.label, "lag_ms": (sent - due) * 1000,
               "transaction_id": item.body["transaction"].get("TransactionID")}
        try:
            r = client.post(f"{url}/score", json=item.body)
            row["client_ms"] = (time.perf_counter() - sent) * 1000
            row["status"] = r.status_code
            if r.status_code == 200:
                res = r.json()
                row |= {"decision_id": res["decision_id"], "verdict": res["verdict"], "score": res["score"],
                        "probability": res.get("probability"), "server_ms": res["latency_ms"]}
            else:
                row["error"] = r.text[:200]
        except httpx.HTTPError as exc:
            row |= {"client_ms": (time.perf_counter() - sent) * 1000, "status": 0, "error": repr(exc)[:200]}
        finally:
            slots.release()
        with lock:
            results.append(row)

    with httpx.Client(timeout=timeout, limits=limits, transport=transport) as client,             ThreadPoolExecutor(concurrency) as pool:
        dt0 = None
        for i, item in enumerate(items):
            if rps > 0:
                due = t0 + i / rps
            elif speed > 0 and item.dt is not None:
                dt0 = item.dt if dt0 is None else dt0
                due = t0 + (item.dt - dt0) / speed
            else:
                due = time.perf_counter()
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            slots.acquire()            # все N в полёте — ждём; отставание попадёт в lag_ms
            pool.submit(one, i, item, due, client)
            if progress_sec and time.perf_counter() >= next_report:
                with lock:
                    print(progress_line(results, time.perf_counter() - t0), flush=True)
                next_report += progress_sec
    return results


def _pct(values, q) -> float:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return float(np.percentile(v, q)) if len(v) else float("nan")


def summarize(results: list[dict], wall_s: float | None = None) -> dict:
    ok = [r for r in results if r.get("status") == 200]
    if wall_s is None:
        wall_s = max((r["t_s"] + r["client_ms"] / 1000 for r in results), default=0.0)
    out = {"n": len(results), "errors": len(results) - len(ok),
           "achieved_rps": len(ok) / wall_s if wall_s > 0 else float("nan"), "wall_s": wall_s}
    for name, key in (("client", "client_ms"), ("server", "server_ms"), ("lag", "lag_ms")):
        vals = [r.get(key) for r in ok]
        for q in (50, 95, 99):
            out[f"{name}_p{q}_ms"] = _pct(vals, q)
    out["client_max_ms"] = max((r["client_ms"] for r in ok), default=float("nan"))
    for v in ("allow", "control", "deny"):
        out[v] = sum(r.get("verdict") == v for r in ok)
    return out


def progress_line(results: list[dict], elapsed: float) -> str:
    s = summarize(results, elapsed)
    return (f"[{elapsed:6.0f} с] {s['n']:>7,} запросов, {s['achieved_rps']:.1f} rps, "
            f"p95 {s['client_p95_ms']:.0f} мс, ошибок {s['errors']}, "
            f"control {s['control']}, deny {s['deny']}")


def write_results(results: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(results, key=lambda r: r["i"]))


def send(samples: list[dict], url: str, rps: float = 0.0, quiet: bool = False) -> list[dict]:
    """Последовательная отправка платежей из samples.jsonl (кнопка на экране аналитика)."""
    out = []
    with httpx.Client(timeout=10) as client:
        for s in samples:
            body = {"transaction": s["transaction"], "identity": s.get("identity")}
            r = client.post(f"{url}/score", json=body)
            r.raise_for_status()
            res = r.json() | {"label": s.get("label")}
            out.append(res)
            if not quiet:
                print(f"{res['transaction_id']}: {res['verdict']:<7} score={res['score']:.4f} "
                      f"label={res['label']} {res['latency_ms']:.1f} мс")
            if rps > 0:
                time.sleep(1 / rps)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--samples", default="artifacts/samples.jsonl")
    ap.add_argument("--month", nargs="?", const=str(MONTH_PATH), help="весь тестовый месяц (parquet из 06_month)")
    ap.add_argument("--day", type=int, help="--month: первый день (150…182)")
    ap.add_argument("--days", type=int, help="--month: сколько дней, по умолчанию 1 (если задан --day)")
    ap.add_argument("--n", type=int, help="не больше N платежей (samples: по умолчанию 50)")
    ap.add_argument("--rps", type=float, help="запросов в секунду (samples: по умолчанию 10)")
    ap.add_argument("--speed", type=float, default=0.0, help="секунд потока за секунду, по TransactionDT")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out", help="CSV с результатом по каждому запросу")
    ap.add_argument("--quiet", action="store_true", help="без строки на каждый платёж")
    args = ap.parse_args()

    if args.month:
        items = month_items(args.month, args.day, args.days, args.n)
        rps = args.rps or 0.0
    else:
        items = sample_items(load_samples(args.samples)[: args.n or 50])
        rps = 10.0 if args.rps is None and not args.speed else (args.rps or 0.0)

    legacy = not (args.month or args.quiet or args.out or args.speed or args.concurrency > 1)
    if legacy:   # по строке на платёж, последовательно — как в скелете недели 1
        res = send([{"transaction": it.body["transaction"], "identity": it.body["identity"], "label": it.label}
                    for it in items], args.url, rps)
        by = {v: sum(r["verdict"] == v for r in res) for v in ("allow", "control", "deny")}
        print(f"[INFO] Отправлено {len(res)}: {by}")
        return

    t0 = time.perf_counter()
    res = run(items, args.url, rps=rps, speed=args.speed, concurrency=args.concurrency,
              progress_sec=10 if args.month else 0)
    s = summarize(res, time.perf_counter() - t0)
    print(f"[INFO] {s['n']:,} запросов за {s['wall_s']:.0f} с ({s['achieved_rps']:.1f} rps), ошибок {s['errors']}; "
          f"allow {s['allow']}, control {s['control']}, deny {s['deny']}; задержка у клиента "
          f"p50 {s['client_p50_ms']:.0f} / p95 {s['client_p95_ms']:.0f} / p99 {s['client_p99_ms']:.0f} мс, "
          f"в сервисе p50 {s['server_p50_ms']:.0f} мс")
    if args.out:
        write_results(res, args.out)
        print(f"[INFO] -> {args.out}")


if __name__ == "__main__":
    main()
