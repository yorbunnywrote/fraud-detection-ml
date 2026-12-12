"""
Нейросеть против LightGBM: сравнение по протоколу из docstring src/fraudscore/nn.py.

    python scripts/nn_report.py

Входы (данные соревнования, в git не попадают):
  reports/kaggle/10_nn/nn/nn_scores.parquet — логиты сети по платежам дней 120+ (ноутбук 10_nn);
  reports/kaggle/10_nn/reports/nn_runs.json — сетка, эпохи, время;
  reports/kaggle/08_backtest/backtest/backtest_scores.parquet — M_120 на тех же платежах.

Решение — только на val_cal (правило протокола). val_es — там выбирался вариант сети и останавливалось
обучение, цифры по нему описательные. test — одна описательная таблица (просмотр test № 17).

После прогона, описательно (на решение не влияют, правило уже применено):
  - вес смеси w · LightGBM + (1 − w) · сеть от 0 до 1 на val_cal и test — верхняя оценка того, что
    смесь могла бы дать при подобранном весе;
  - срезы val_cal «клиент встречался раньше / новый»: «раньше» — uid есть в днях 60–119 выгрузки
    бэктеста (раньше дня 60 скоров нет), очередь — общий верх 3% окна.

Результаты: reports/step6_nn.csv (метрики по окнам и моделям), reports/step6_nn_weights.csv,
reports/step6_nn_segments.csv, reports/step6_nn.json (бутстреп, решение, сводка обучения).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudscore.config import DAY_COL, UID_COL  # noqa: E402
from fraudscore.nn import (  # noqa: E402
    RUNS_FILE, SCORES_FILE, TEST, TRAIN_END, VAL_CAL, VAL_ES, decide, join_scores, metrics_table,
    segment_table, weight_sweep, window,
)

NN_DIR = ROOT / "reports" / "kaggle" / "10_nn"
BACKTEST = ROOT / "reports" / "kaggle" / "08_backtest" / "backtest" / "backtest_scores.parquet"
WINDOWS = {"val_es": VAL_ES, "val_cal": VAL_CAL, "test": TEST}


def training_summary(runs: dict) -> dict:
    def short(r):
        return {k: r[k] for k in ("cfg", "seed", "best_epoch", "epochs_run", "es_pr_auc", "minutes")}

    return {"device": runs["device"], "gpu": runs["gpu"], "torch": runs["torch"], "params": runs["params"],
            "inputs": runs["prep"]["inputs"], "num": runs["prep"]["num"], "flags": runs["prep"]["flags"],
            "embeddings": len(runs["prep"]["embeddings"]), "dropped": runs["prep"]["dropped"],
            "rows": runs["rows"], "chosen": runs["chosen"], "grid": [short(r) for r in runs["grid"]],
            "seed_runs": [short(r) for r in runs["seed_runs"]], "minutes_total": runs["minutes_total"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    scores = pd.read_parquet(NN_DIR / "nn" / SCORES_FILE)
    bt = pd.read_parquet(BACKTEST)
    m = join_scores(scores, bt)
    seeds = sorted(c for c in scores.columns if c.startswith("nn_s"))
    table = metrics_table(m, ["lgbm", "nn", "blend", *seeds], WINDOWS)
    table.to_csv(ROOT / "reports" / "step6_nn.csv", index=False, float_format="%.4f")

    weights = weight_sweep(m, {"val_cal": VAL_CAL, "test": TEST})
    weights.to_csv(ROOT / "reports" / "step6_nn_weights.csv", index=False, float_format="%.4f")
    known = set(bt.loc[bt[DAY_COL] < TRAIN_END, UID_COL].dropna())
    segments = segment_table(m, known, VAL_CAL, ["lgbm", "nn", "blend"])
    segments.to_csv(ROOT / "reports" / "step6_nn_segments.csv", index=False, float_format="%.4f")

    dec = decide(window(m, VAL_CAL), n_boot=args.n_boot)
    test = decide(window(m, TEST), n_boot=args.n_boot)       # описательно: правило — только val_cal
    runs = json.loads((NN_DIR / "reports" / RUNS_FILE).read_text(encoding="utf-8"))
    out = {"decision_val_cal": dec,
           "test_descriptive": {k: test[k] for k in ("bootstrap", "gain", "gain_lo", "gain_hi")},
           "training": training_summary(runs)}
    with open(ROOT / "reports" / "step6_nn.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

    pd.set_option("display.width", 160)
    print(table.round(4).to_string(index=False))
    print(weights.pivot(index="w_lgbm", columns="window", values="amount_recall").round(4).to_string())
    print(segments.round(4).to_string(index=False))
    print(f"\nПравило: {dec['rule']}")
    print(f"Смесь − M_120 на val_cal: {dec['gain'] * 100:+.1f} п. п. [{dec['gain_lo'] * 100:+.1f}; "
          f"{dec['gain_hi'] * 100:+.1f}] -> {'в продукт' if dec['accept'] else 'исследовательский результат'}")
    nn = dec["bootstrap"]["nn − M_120"]
    print(f"Сеть − M_120 на val_cal: {nn['dAmtRecall@3%'] * 100:+.1f} п. п. "
          f"[{nn['dAmtRecall@3%_lo'] * 100:+.1f}; {nn['dAmtRecall@3%_hi'] * 100:+.1f}]")
    print(f"test (описательно): смесь − M_120 {test['gain'] * 100:+.1f} п. п. "
          f"[{test['gain_lo'] * 100:+.1f}; {test['gain_hi'] * 100:+.1f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
