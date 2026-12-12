"""
Нагрузочный замер ML scoring service: задержка p50 / p95 / p99 при разной нагрузке -> reports/latency.csv.

Замер идёт на отдельном экземпляре API (профиль load в docker-compose.yml, порт 8002). У него свой
журнал внутри контейнера, поэтому демо-журнал не засоряется:

    ORT_THREADS=0 SCORE_SLOTS=0 docker compose --profile load up -d api-load
    python scripts/load_test.py --config "1 воркер, ORT по умолчанию"
    API_WORKERS=4 docker compose --profile load up -d --force-recreate api-load
    python scripts/load_test.py --config "4 воркера, ORT 1 поток, 1 слот"

Переменные: API_WORKERS — воркеры uvicorn, ORT_THREADS — потоки onnxruntime на вызов,
SCORE_SLOTS — сколько запросов процесса считают скор одновременно (0 — без ограничения).

Нагрузка открытая: запросы идут по расписанию (R в секунду) и не ждут ответов, как настоящий
поток платежей. При перегрузке поэтому растут очередь и задержка у клиента, а темп не падает.
Платежи — 5 000 случайных из тестового месяца (если его нет — из samples.jsonl).
Новый прогон конфигурации заменяет её прежние строки в CSV. График — reports/latency.png.
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from itertools import cycle, islice
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from service.simulator import MONTH_PATH, Item, load_samples, run, sample_items, summarize  # noqa: E402


def payment_pool(n: int, seed: int = 0) -> tuple[list[Item], str]:
    if MONTH_PATH.exists():
        from fraudscore.config import HAS_IDENTITY_COL, TARGET, TIME_COL
        from fraudscore.month import SCORE_TRAINING, iter_requests, load_month

        month = load_month(str(MONTH_PATH))
        part = month.sample(min(n, len(month)), random_state=seed)
        raw_cols = [c for c in month.columns if c not in (HAS_IDENTITY_COL, TARGET, SCORE_TRAINING)]
        bodies = [b for chunk in iter_requests(part, raw_cols) for b in chunk]
        items = [Item(b, int(y), float(t)) for b, y, t in zip(bodies, part[TARGET], part[TIME_COL])]
        return items, f"{len(items)} случайных платежей тестового месяца"
    items = sample_items(load_samples(str(ROOT / "artifacts/samples.jsonl")))
    return items, f"{len(items)} платежей samples.jsonl"


def unique_ids(stream, start: int):
    for i, it in enumerate(stream):
        body = {"transaction": {**it.body["transaction"], "TransactionID": start + i}, "identity": it.body["identity"]}
        yield Item(body, it.label, it.dt)


def plot(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for config, g in df.groupby("config", sort=False):
        g = g.sort_values("offered_rps")
        line, = ax1.plot(g["offered_rps"], g["client_p95_ms"], "o-", label=f"{config}: p95")
        ax1.plot(g["offered_rps"], g["client_p50_ms"], "o--", color=line.get_color(), alpha=0.5,
                 label=f"{config}: p50")
        ax2.plot(g["offered_rps"], g["achieved_rps"], "o-", color=line.get_color(), label=config)
    top = df["offered_rps"].max()
    ax2.plot([0, top], [0, top], ":", color="grey", label="сколько подано")
    ax1.set(xlabel="подано запросов в секунду", ylabel="задержка у клиента, мс", yscale="log",
            title="Задержка ответа /score")
    ax2.set(xlabel="подано запросов в секунду", ylabel="обработано в секунду", title="Пропускная способность")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument("--config", required=True, help="подпись конфигурации в CSV и на графике")
    ap.add_argument("--rates", type=float, nargs="+", default=[5, 10, 20, 30, 40, 60, 80])
    ap.add_argument("--duration", type=float, default=30.0, help="секунд на каждый уровень")
    ap.add_argument("--concurrency", type=int, default=64, help="запросов в полёте не больше")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--stop-p95", type=float, default=3000.0, help="дальше не повышать, если p95 выше, мс")
    ap.add_argument("--out", default=str(ROOT / "reports/latency.csv"))
    args = ap.parse_args()

    health = httpx.get(f"{args.url}/health", timeout=5).json()
    items, source = payment_pool(5_000)
    print(f"[INFO] {args.url}: {health['model_version']}; {source}; конфигурация «{args.config}»")
    # у каждого запроса свой TransactionID: иначе повтор платежа из пула вернул бы прежнее решение
    # из журнала без расчёта (идемпотентность /score, S4) и замер стал бы быстрее, чем на самом деле
    stream = unique_ids(cycle(items), start=int(time.time()) * 1_000_000)
    run(islice(stream, args.warmup), args.url, concurrency=4)   # прогрев: соединения, кеши

    rows = []
    for rate in args.rates:
        n = int(rate * args.duration)
        t0 = time.perf_counter()
        res = run(islice(stream, n), args.url, rps=rate, concurrency=args.concurrency)
        s = summarize(res, time.perf_counter() - t0)
        rows.append({"config": args.config, "offered_rps": rate, "duration_s": args.duration} | s
                    | {"control_share": s["control"] / max(s["n"], 1), "deny_share": s["deny"] / max(s["n"], 1),
                       "model_version": health["model_version"], "source": source,
                       "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        print(f"  {rate:>5.0f} rps подано -> {s['achieved_rps']:5.1f} обработано; у клиента p50 {s['client_p50_ms']:6.0f} "
              f"/ p95 {s['client_p95_ms']:6.0f} / p99 {s['client_p99_ms']:6.0f} мс; в сервисе p50 {s['server_p50_ms']:5.0f} мс; "
              f"ошибок {s['errors']}", flush=True)
        # выше насыщения очередь переходит с уровня на уровень и цифры перестают что-то значить
        if (s["client_p95_ms"] > args.stop_p95 or s["errors"] > 0.01 * s["n"]
                or s["achieved_rps"] < 0.9 * rate):
            print("  сервис перегружен (обработано < 90% поданного, p95 выше порога или ошибок > 1%), "
                  "дальше не повышаем")
            break
        time.sleep(3)   # дать сервису доделать фоновые объяснения

    out = Path(args.out)
    new = pd.DataFrame(rows).drop(columns=["allow", "control", "deny"])
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[old["config"] != args.config], new], ignore_index=True)
    new.to_csv(out, index=False)
    plot(new, out.with_suffix(".png"))
    print(f"[INFO] -> {out}, {out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
