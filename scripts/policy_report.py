"""
ML1: выбор политики очереди «вероятность × сумма^λ» по протоколу из src/fraudscore/policy.py.

    python scripts/policy_report.py            # расчёт и отчётные таблицы
    python scripts/policy_report.py --apply    # + записать политику в thresholds.json бандла

Вход: reports/kaggle/06_month/month/policy_inputs.parquet (ноутбук 06_month) и слой решений
бандла (calibrator.json, thresholds.json). λ и версия правил выбираются на val_cal, test — только
итоговые таблицы. Перед расчётом скрипт проверяет, что при λ = 0 очереди совпадают с главной
таблицей этапа 3 (step3_choices.json, step3_decision.csv).

Результаты в reports/: step5_policy_grid.csv (все λ на val_cal и test), step5_policy_choices.json
(выбор по протоколу), step5_policy_test.csv и step5_policy_bootstrap.csv (итог на test),
step5_policy_product.csv (зоны сервиса: нынешние пороги против приоритета), step5_policy.png.
После --apply карточку модели нужно пересобрать: scripts/export_bundle.py --card.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudscore.config import AMOUNT_COL, CONTROL_SHARES, TARGET  # noqa: E402
from fraudscore.decision import CALIBRATOR_FILE, THRESHOLDS_FILE, attach_policy  # noqa: E402
from fraudscore.numpy_impl.isotonic import calibrator_from_dict  # noqa: E402
from fraudscore.policy import (  # noqa: E402
    LAMBDAS, ML, POLICY_FILE, PRODUCT_SHARE, TOLERANCE, choose, final_tables, fit_priority_threshold,
    policy_grid, save_json, zone_report, zones,
)

INPUTS = ROOT / "reports/kaggle/06_month/month" / POLICY_FILE
STEP3 = ROOT / "reports/kaggle/05_decision/reports"


def check_stage3(grid_val: pd.DataFrame, grid_te: pd.DataFrame) -> float:
    """При λ = 0 доли суммы должны совпасть с этапом 3: те же скоры, те же очереди."""
    ch = json.load(open(STEP3 / "step3_choices.json", encoding="utf-8"))["choices"]
    dec = pd.read_csv(STEP3 / "step3_decision.csv")
    diffs = []
    for q in CONTROL_SHARES:
        g = grid_val[np.isclose(grid_val["share"], q) & (grid_val["lambda"] == 0)].set_index("side")
        for v, val in ch[f"{q:.0%}"]["val_cal_amount_recall_by_version"].items():
            diffs.append(abs(g.loc[f"правила {v}", "amount_recall"] - val))
        t = grid_te[np.isclose(grid_te["share"], q) & (grid_te["lambda"] == 0)].set_index("side")
        d = dec[np.isclose(dec["share"], q)].set_index("scheme")
        diffs.append(abs(t.loc[ML, "amount_recall"] - d.loc["B (ML)", "amount_recall"]))
        diffs.append(abs(t.loc[ML, "recall"] - d.loc["B (ML)", "recall"]))
    return float(max(diffs))


def plot(grid: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = grid[np.isclose(grid["share"], PRODUCT_SHARE)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    metrics = (("amount_recall", "доля перехваченной суммы"), ("recall", "доля найденных случаев"),
               ("precision", "точность очереди"))
    for ax, (m, title) in zip(axes, metrics):
        for i, side in enumerate(g["side"].unique()):
            for split, ls in (("val_cal", "-"), ("test", "--")):
                s = g[(g["side"] == side) & (g["split"] == split)].sort_values("lambda")
                ax.plot(s["lambda"], 100 * s[m], ls, marker="o", ms=4, color=f"C{i}",
                        label=f"{side}, {split}" if m == "amount_recall" else None)
        ax.set(xlabel="λ (приоритет = вероятность × сумма^λ)", ylabel="%",
               title=f"{title} при {PRODUCT_SHARE:.0%} на проверку")
        ax.set_xticks(LAMBDAS)
        ax.grid(alpha=0.3)
    fig.legend(loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default=str(INPUTS))
    ap.add_argument("--bundle", default=str(ROOT / "artifacts"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--apply", action="store_true", help="записать политику в thresholds.json бандла")
    ap.add_argument("--name", default="step5_policy",
                    help="префикс файлов отчёта (другой — чтобы не затереть расчёт для прежней модели)")
    args = ap.parse_args()
    out = Path(args.out_dir)

    data = pd.read_parquet(args.inputs)
    bundle = Path(args.bundle)
    calib = calibrator_from_dict(json.load(open(bundle / CALIBRATOR_FILE, encoding="utf-8")))
    thr = json.load(open(bundle / THRESHOLDS_FILE, encoding="utf-8"))
    val = data[data["split"] == "val_cal"].reset_index(drop=True)
    te = data[data["split"] == "test"].reset_index(drop=True)
    p_val = np.clip(calib.predict(val["score"].to_numpy()), 0, 1)
    p_te = np.clip(calib.predict(te["score"].to_numpy()), 0, 1)
    print(f"[INFO] val_cal {len(val):,}, test {len(te):,}; модель {thr['model_version']}")

    grid_val, grid_te = policy_grid(val, p_val), policy_grid(te, p_te)
    step3_model = json.load(open(STEP3 / THRESHOLDS_FILE, encoding="utf-8"))["model_version"]
    diff = None
    if thr["model_version"] == step3_model:          # сверка возможна только для модели этапа 3
        diff = check_stage3(grid_val, grid_te)
        print(f"[INFO] сверка с этапом 3 при λ = 0: max |diff| = {diff:.1e}")
        if diff > 1e-9:
            raise SystemExit("Очереди при λ = 0 не совпали с этапом 3: другие данные или скоры")
    else:
        print(f"[INFO] модель {thr['model_version']} — не модель этапа 3, сверка с этапом 3 пропущена")
    grid = pd.concat([grid_val.assign(split="val_cal"), grid_te.assign(split="test")], ignore_index=True)
    grid.to_csv(out / f"{args.name}_grid.csv", index=False)

    choices = choose(val, p_val, grid_val, n_boot=args.n_boot)
    queues, boot = final_tables(te, p_te, choices, n_boot=args.n_boot)
    queues.to_csv(out / f"{args.name}_test.csv", index=False)
    boot.to_csv(out / f"{args.name}_bootstrap.csv", index=False)

    # сервис: deny по-прежнему по скору, control — по приоритету при той же нагрузке на val_cal
    lam = choices[f"{PRODUCT_SHARE:.0%}"][ML]["chosen"]["lambda"]
    t_c, t_d = float(thr["t_control"]), (float("inf") if thr["t_deny"] is None else float(thr["t_deny"]))
    policy = fit_priority_threshold(val["score"], p_val, val[AMOUNT_COL], t_c, t_d, lam)
    policy |= {"model_version": thr["model_version"], "fit_on": "val_cal",
               "rule": "control: вероятность × сумма^λ ≥ t_priority среди платежей ниже порога deny; "
                       "доля control на val_cal — как у порогов по скору",
               "choice": f"протокол fraudscore.policy: наименьшее λ в пределах {TOLERANCE:.0%} от максимума "
                         f"доли суммы при {PRODUCT_SHARE:.0%} на val_cal, принято при ДИ бутстрепа выше 0"}
    rows = []
    for split, frame, prob in (("val_cal", val, p_val), ("test", te, p_te)):
        y, amt, s = frame[TARGET].to_numpy(), frame[AMOUNT_COL].to_numpy(float), frame["score"].to_numpy()
        for name, pol in (("пороги по скору (сейчас)", None), (f"приоритет, λ = {lam:g}", policy)):
            rows.append({"split": split, "policy": name} | zone_report(y, amt, zones(s, prob, amt, t_c, t_d, pol)))
    product = pd.DataFrame(rows)
    product.to_csv(out / f"{args.name}_product.csv", index=False)
    save_json({"protocol": "src/fraudscore/policy.py", "choices": choices, "service_policy": policy,
               "check_stage3_max_diff": diff}, out / f"{args.name}_choices.json")
    plot(grid, out / f"{args.name}.png")

    pd.set_option("display.width", 200)
    print("\n[val_cal] выбор по протоколу:")
    for q, c in choices.items():
        for kind in (ML, "rules"):
            e = c[kind]
            b = e["bootstrap"]
            ci = f"Δ {100 * b['dAmtRecall']:+.1f} п. п. [{100 * b['dAmtRecall_lo']:+.1f}; {100 * b['dAmtRecall_hi']:+.1f}]" if b else "—"
            print(f"  {q} {kind:5s}: сейчас {e['current']['side']} {100 * e['current']['amount_recall']:.1f}%; "
                  f"кандидат {e['candidate']['side']} λ={e['candidate']['lambda']:g} "
                  f"{100 * e['candidate']['amount_recall']:.1f}%; {ci}; принят: {e['accepted']}")
    print("\n[test] очереди:\n" + queues.round(4).to_string(index=False))
    print("\n[test] сравнения:\n" + boot.drop(columns=["n_boot", "n_groups"]).round(4).to_string(index=False))
    print("\n[сервис] зоны:\n" + product.round(4).to_string(index=False))

    if args.apply:
        attach_policy(str(bundle), policy)
        print(f"\n[INFO] политика λ = {lam:g} записана в {bundle / THRESHOLDS_FILE}; "
              f"пересоберите карточку: scripts/export_bundle.py --card")
    return 0


if __name__ == "__main__":
    sys.exit(main())
