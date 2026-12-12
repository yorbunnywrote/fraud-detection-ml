"""
Блок 2 (ML2–ML5): расчёт по протоколу из src/fraudscore/backtest.py на выгрузке ноутбука 08_backtest.

    python scripts/backtest_report.py

Вход: reports/kaggle/08_backtest/backtest/backtest_scores.parquet (скоры пяти моделей по платежам
с дня 60, скоры правил второго разбиения) и reports/kaggle/08_backtest/reports/backtest_models.json.
Результаты в reports/:
  step5_backtest_windows.csv   — метрики каждой модели в каждом окне по 15 дней (до test и test);
  step5_backtest_age.csv       — Δ «возраст a − возраст 15» по окнам с ДИ;
  step5_backtest_age_pooled.csv — то же, усреднённое по окнам (до test — для решения, test — проверка);
  step5_backtest_split2_*.csv  — главный вывод на втором разбиении;
  step5_backtest.json          — решения протокола: ML3, ML2 (какой бандл), ML4 (частота), ML5;
  step5_backtest.png           — качество от возраста модели.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudscore.backtest import (  # noqa: E402
    BASE_AGE, SCORES_FILE, TEST_WINDOWS, age_deltas, freshness, pooled_age_effect, retrain_every,
    save_json, split2_tables, window_table, windows,
)

KAGGLE = ROOT / "reports/kaggle/08_backtest"


def plot(wt: pd.DataFrame, pooled: pd.DataFrame, pooled_test: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, (start, g) in enumerate(wt.groupby("start")):
        g = g.sort_values("age")
        test = start >= 150
        ax1.plot(g["age"], 100 * g["amount_recall"], "--" if test else "-", marker="o", ms=4,
                 color=f"C{i % 10}", label=f"окно {g['window'].iloc[0]}" + (" (test)" if test else ""))
    ax1.set(xlabel="возраст модели: дней от конца обучения до начала окна",
            ylabel="% суммы фрода в верхних 3% окна", title="Одно окно — модели разного возраста")
    ax1.legend(fontsize=7, ncol=2)
    for df, lbl, fmt, shift in ((pooled, "окна до test (решение)", "o-", 0), (pooled_test, "окна test (проверка)", "s--", 1.5)):
        if df is None or df.empty:
            continue
        x = df["age"] + shift
        y = 100 * df["dAmtRecall"]
        err = [y - 100 * df["dAmtRecall_lo"], 100 * df["dAmtRecall_hi"] - y]
        ax2.errorbar(x, y, yerr=err, fmt=fmt, capsize=3, label=lbl)
    ax2.axhline(0, color="grey", lw=1)
    ax2.axhline(-2, color="C3", lw=1, ls=":", label="допуск −2 п. п.")
    ax2.set(xlabel="возраст модели, дней", ylabel=f"Δ доли суммы к возрасту {BASE_AGE}, п. п.",
            title=f"Качество относительно модели возраста {BASE_AGE} дней (95% ДИ)")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=str(KAGGLE / "backtest" / SCORES_FILE))
    ap.add_argument("--models", default=str(KAGGLE / "reports" / "backtest_models.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out_dir)

    scores = pd.read_parquet(args.scores)
    models = json.load(open(args.models, encoding="utf-8"))
    print(f"[INFO] {len(scores):,} платежей с дня {int(scores['day'].min())}; модели: "
          + ", ".join(f"T{t} ({m['rows']:,} строк, {m['n_trees']} деревьев, {m['fit_minutes']} мин)"
                      for t, m in models["models"].items()))
    print(f"[ML5] детерминизм: {models['determinism']['identical']}")

    val_w, test_w = windows(), TEST_WINDOWS
    wt = pd.concat([window_table(scores, wins=val_w).assign(split="до test"),
                    window_table(scores, wins=test_w).assign(split="test")], ignore_index=True)
    wt.to_csv(out / "step5_backtest_windows.csv", index=False)

    d_val = age_deltas(scores, wins=val_w, n_boot=args.n_boot).assign(split="до test")
    d_test = age_deltas(scores, wins=test_w, n_boot=args.n_boot).assign(split="test")
    pd.concat([d_val, d_test], ignore_index=True).to_csv(out / "step5_backtest_age.csv", index=False)
    pooled = pooled_age_effect(scores, d_val, n_boot=args.n_boot)
    pooled_test = pooled_age_effect(scores, d_test, n_boot=args.n_boot) if len(d_test) else None
    pd.concat([pooled.assign(split="до test"), (pooled_test if pooled_test is not None else pd.DataFrame())
               .assign(split="test")], ignore_index=True).to_csv(out / "step5_backtest_age_pooled.csv", index=False)
    rec = retrain_every(pooled)

    fr = freshness(scores, n_boot=args.n_boot)
    s2 = split2_tables(scores, n_boot=args.n_boot)
    s2["queues"].to_csv(out / "step5_backtest_split2_queues.csv", index=False)
    s2["bootstrap"].to_csv(out / "step5_backtest_split2_bootstrap.csv", index=False)

    save_json({"protocol": "src/fraudscore/backtest.py", "models": models["models"],
               "determinism": models["determinism"], "freshness": fr, "retrain": rec,
               "split2": {"choices": s2["choices"], "sizes": s2["sizes"]}}, out / "step5_backtest.json")
    plot(wt[wt["split"] == "до test"].pipe(lambda x: pd.concat([x, wt[wt["split"] == "test"]])),
         pooled, pooled_test, out / "step5_backtest.png")

    pd.set_option("display.width", 220)
    print("\n[окна] доля суммы при 3% (строки — окна, столбцы — T):")
    print((100 * wt.pivot_table(index="window", columns="T", values="amount_recall", sort=False)).round(1).to_string())
    print("\n[ML4] Δ к возрасту 15, окна до test:\n" + pooled.round(4).to_string(index=False))
    if pooled_test is not None:
        print("\n[ML4] Δ к возрасту 15, окна test (проверка):\n" + pooled_test.round(4).to_string(index=False))
    print(f"\n[ML4] частота переобучения: {rec['retrain_every_days']} дней ({rec['rule']})")
    g = fr["step_30_to_15"]
    print(f"\n[ML3] цена задержки меток на val_cal: " + "; ".join(
        f"{k}: Δ суммы {100 * v['dAmtRecall@3%']:+.1f} п. п. [{100 * v['dAmtRecall@3%_lo']:+.1f}; "
        f"{100 * v['dAmtRecall@3%_hi']:+.1f}], Δ PR-AUC {v['dPR-AUC']:+.4f}" for k, v in fr["label_delay_cost"].items()))
    print(f"[ML2] шаг 30 -> 15 дней: Δ суммы {100 * g['dAmtRecall']:+.1f} п. п. [{100 * g['lo']:+.1f}; {100 * g['hi']:+.1f}], "
          f"Δ PR-AUC {g['dPR-AUC']:+.4f} -> переобучать: {fr['retrain']}, бандл {fr['bundle']}")
    print("\n[второе разбиение] итог:\n" + s2["bootstrap"].drop(columns=["n_boot", "n_groups"]).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
