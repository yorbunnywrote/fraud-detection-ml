"""
Весь тестовый месяц (94 636 платежей) через код сервиса: тот же Scorer, что за /score.

    python scripts/replay_month.py

Каждый платёж проходит путь сервиса «JSON -> features.py -> ONNX -> слой решений», только
пачками и без HTTP. Скрипт сверяет скор каждого платежа со скором, посчитанным в Kaggle
(раньше сверка была на 500 платежах), считает вердикты и показывает, как пороги, подобранные
на val_cal, держатся по дням месяца.
Результат: reports/month_replay.csv (по дням и итог), reports/month_replay.png,
reports/month_replay.json (сводка), var/month_verdicts.parquet (вердикт каждого платежа —
для сверки с прогоном через HTTP, в git не попадает).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from fraudscore.config import AMOUNT_COL, ID_COL, TARGET  # noqa: E402
from fraudscore.month import SCORE_TRAINING, daily_report, iter_requests, load_month, save_json  # noqa: E402
from fraudscore.serving import Scorer  # noqa: E402
from service.simulator import MONTH_PATH  # noqa: E402


def plot(rep: pd.DataFrame, quotas: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = rep[rep["day"] != "месяц"]
    d = days["day"].astype(int)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    ax1.plot(d, days["control_share"] * 100, "o-", label="control")
    ax1.plot(d, days["deny_share"] * 100, "s-", label="deny")
    ax1.axhline(quotas["control"] * 100, ls="--", color="C0", alpha=0.6, label="квота control (val_cal)")
    if quotas.get("deny"):
        ax1.axhline(quotas["deny"] * 100, ls="--", color="C1", alpha=0.6, label="потолок deny (val_cal)")
    ax1.set(ylabel="% платежей дня", title="Зоны светофора по дням тестового месяца (пороги бандла)")
    ax2.plot(d, days["fraud_amount_stopped"] * 100, "o-", color="C2", label="доля суммы фрода в control + deny")
    ax2.plot(d, days["fraud_rate"] * 100 * 10, ":", color="grey", label="доля фрода в потоке × 10")
    ax2.set(xlabel="день от начала данных", ylabel="%", ylim=(0, 100))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", default=str(MONTH_PATH))
    ap.add_argument("--bundle", default=str(ROOT / "artifacts"))
    ap.add_argument("--batch", type=int, default=2_000)
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    ap.add_argument("--name", default="month_replay",
                    help="имя файлов отчёта: <name>.csv / .png / .json (другое имя — чтобы не затереть прежний прогон)")
    args = ap.parse_args()

    scorer = Scorer(args.bundle)
    month = load_month(args.month)
    raw_cols = [c for c in month.columns if c in set(scorer.spec["raw_columns"])]
    missing = set(scorer.spec["raw_columns"]) - set(raw_cols)
    if missing:
        raise SystemExit(f"В файле месяца нет колонок запроса: {sorted(missing)[:5]}…")
    print(f"[INFO] {scorer.model_version}: {len(month):,} платежей, пачки по {args.batch}")

    t0 = time.perf_counter()
    scores, probs, verdicts = [], [], []
    for i, reqs in enumerate(iter_requests(month, raw_cols, chunk=args.batch)):
        res = scorer.score(json.loads(json.dumps(reqs)))   # как по сети: только JSON-типы
        scores += [r["score"] for r in res]
        probs += [r["probability"] for r in res]
        verdicts += [r["verdict"] for r in res]
        if i % 10 == 0:
            print(f"  {len(scores):>7,} / {len(month):,}  {time.perf_counter() - t0:5.0f} с", flush=True)
    wall = time.perf_counter() - t0
    score = np.array(scores)
    diff = np.abs(score - month[SCORE_TRAINING].to_numpy())
    s_kaggle = month[SCORE_TRAINING].to_numpy()
    p_kaggle = scorer.decision.probability(s_kaggle)
    verdict_kaggle = np.array([scorer.verdict(float(s), float(p), float(a)) for s, p, a in
                               zip(s_kaggle, p_kaggle, month[AMOUNT_COL].to_numpy(dtype=float))])
    verdicts = np.array(verdicts)

    thr = scorer.decision.thr_info
    rep = daily_report(month, score, scorer.thresholds, thr["costs"], verdicts=verdicts)
    out = Path(args.out_dir)
    rep.to_csv(out / f"{args.name}.csv", index=False)
    plot(rep, {"control": thr["max_control_share"], "deny": thr.get("max_deny_share")}, out / f"{args.name}.png")

    total = rep.iloc[-1]
    days = rep.iloc[:-1]
    summary = {
        "model_version": scorer.model_version,
        "n": int(len(month)), "days": [int(days["day"].min()), int(days["day"].max())],
        "wall_s": round(wall, 1), "ms_per_payment_batch": round(wall / len(month) * 1000, 3),
        "max_abs_diff_vs_kaggle": float(diff.max()), "verdict_mismatch_vs_kaggle": int((verdicts != verdict_kaggle).sum()),
        "verdicts": {v: int((verdicts == v).sum()) for v in ("allow", "control", "deny")},
        "queue_policy": thr.get("policy"),
        "month": {k: (float(total[k]) if k != "day" else total[k]) for k in rep.columns},
        "val_cal": thr["val_cal"],
        "days_control_over_quota": int((days["control_share"] > thr["max_control_share"]).sum()),
        "days_deny_over_cap": int((days["deny_share"] > (thr.get("max_deny_share") or 1)).sum()),
        "control_share_range": [float(days["control_share"].min()), float(days["control_share"].max())],
        "deny_share_range": [float(days["deny_share"].min()), float(days["deny_share"].max())],
    }
    save_json(summary, out / f"{args.name}.json")
    Path(ROOT / "var").mkdir(exist_ok=True)
    vpath = ROOT / ("var/month_verdicts.parquet" if args.name == "month_replay" else f"var/{args.name}_verdicts.parquet")
    pd.DataFrame({ID_COL: month[ID_COL].to_numpy(), "score": score, "probability": probs, "verdict": verdicts,
                  TARGET: month[TARGET].to_numpy()}).to_parquet(vpath, index=False)

    print(f"[INFO] {len(month):,} платежей за {wall:.0f} с ({summary['ms_per_payment_batch']} мс на платёж пачками); "
          f"max |скор сервиса − скор Kaggle| = {diff.max():.1e}, вердиктов не совпало: "
          f"{summary['verdict_mismatch_vs_kaggle']}")
    print(f"[INFO] Месяц: control {total['control_share']:.2%} (квота {thr['max_control_share']:.0%}), "
          f"deny {total['deny_share']:.2%}, фрод пойман {total['fraud_recall']:.1%}, "
          f"сумма фрода {total['fraud_amount_stopped']:.1%}; дней с control выше квоты: "
          f"{summary['days_control_over_quota']} из {len(days)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
