"""
Неделя 5: качество против сложности и точка окупаемости.

    python scripts/value_report.py

1. Парето «качество — сложность» на val_cal (выбор модели — только там). Варианты признаков
   LightGBM из абляции (ноутбук 03) и перезапуска без упора в лимит деревьев (04), правила v0–v2
   из сетки ML1. Сложность — число признаков; рядом деревья, время обучения и нужна ли сервису
   история клиента (хранилище состояния). Правило из PLAN (неделя 5): самая простая модель
   в пределах 1–2 п. п. доли суммы при 3% от лучшей.
2. Лестница продукта: откуда прирост к правилам — модель, политика очереди, свежесть модели.
   val_cal — то, на чём выбирали, test — итог (таблицы ML1 и блока 2, без пересчёта).
3. Точка окупаемости на тестовом месяце. Потери на платёж по матрице проекта (пропуск — сумма
   платежа, проверка — c_ctrl, ошибочный отказ — c_fp из бандла) для трёх вариантов:
   без системы; правила v2 с политикой по сумме (λ = 1), порог на val_cal при 3%; сервис
   (M_135, λ = 1, вердикты из скоров бандла). Экономия ML = потери правил − потери сервиса,
   95% ДИ — кластерный бутстреп по клиентам (uid), 2 000 повторов.
   Допущения о затратах записаны до расчёта — VALUE_ASSUMPTIONS. Затраты аналитиков входят
   в потери через c_ctrl с обеих сторон; сопровождение правил не вычитается (в пользу правил).
   Перенос на поток с другой долей фрода — допущение «доли остановленной суммы те же».

Результаты: reports/step5_pareto.csv, step5_pareto.png, step5_ladder.csv,
step5_breakeven.csv, step5_breakeven.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudscore.decision import DecisionLayer  # noqa: E402
from fraudscore.month import save_json, verdict_loss  # noqa: E402
from fraudscore.policy import priority, zones  # noqa: E402

KAGGLE = ROOT / "reports/kaggle"
REPORTS = ROOT / "reports"
SHARE = 0.03

# Допущения о затратах (записаны до расчёта, 16.11). Ставка и часы — порядок величины для
# небольшой команды; таблица сценариев ниже показывает, насколько вывод от них зависит.
VALUE_ASSUMPTIONS = {
    "rate_usd_per_hour": 50,
    "one_time_hours": 480,      # внедрение: ~3 человеко-месяца — встраивание в поток платежей, защита API, выкатка
    "monthly_hours": 32,        # переобучение раз в 15 дней (2 × 8 ч) + разбор мониторинга (16 ч)
    "infra_usd_month": 60,      # ВМ сервиса 2 vCPU / 4 ГБ (~40 $), обучение дважды в месяц (~5 $), журнал (~15 $)
    "days_per_month": 30,
    "volumes_per_month": [86_000, 1_000_000],   # как тестовый месяц (94.6 тыс. за 33 дня) и поток в 12 раз больше
    "fraud_share_of_turnover": [None, 0.01, 0.003, 0.001],   # None — как в данных
}

# варианты абляции -> имя в перезапуске (там лимит деревьев не достигался)
RERUN_NAME = {
    "ядро: D{i}n (baseline)": "ядро D{i}n",
    "+ история клиента": "ядро + история",
    "+ V* все": "ядро + V* все",
    "всё (ядро+время+строки+история+V* отобр.)": "всё, V* отобр.",
}
SHORT = {
    "ядро: без D": "ядро без D", "ядро: D сырые": "ядро, D сырые", "ядро D{i}n": "ядро (D{i}n)",
    "ядро: D оба": "ядро, D оба", "+ время": "ядро + время", "+ строки": "ядро + строки",
    "ядро + история": "ядро + история", "+ V* отобранные": "ядро + V* отобр.",
    "ядро + V* все": "ядро + V* все (продукт)", "всё, V* отобр.": "всё, V* отобр.", "всё, V* все": "всё, V* все",
}


# ---------------------------------------------------------------------------
# 1. Парето
# ---------------------------------------------------------------------------
def pareto_table() -> pd.DataFrame:
    abl = pd.read_csv(KAGGLE / "03_ablation/reports/step2_ablation.csv")
    # «без первых 30 дней» — тот же набор признаков на другом окне данных: это не ось сложности
    abl = abl[(abl["split"] == "val_cal") & ~abl["model"].str.contains("без первых")]
    rerun = pd.read_csv(KAGGLE / "04_fusion/reports/step2_rerun.csv")
    rerun = rerun[rerun["split"] == "val_cal"].set_index("model")
    boot = pd.read_csv(KAGGLE / "04_fusion/reports/step2_bootstrap.csv")
    boot = boot[boot["vs"] == "всё, V* все"].set_index("model")

    rows = []
    for _, r in abl.iterrows():
        name = RERUN_NAME.get(r["model"], r["model"])
        src = rerun.loc[name] if name in rerun.index else r
        rows.append((name, src, "04" if name in rerun.index else "03"))
    rows.append(("всё, V* все", rerun.loc["всё, V* все"], "04"))

    out = []
    for name, s, nb in rows:
        b = boot.loc[name] if name in boot.index else None
        out.append({
            "variant": SHORT.get(name, name), "source": nb,
            "n_features": int(s["n_features"]), "trees": int(s["best_iteration"]),
            "fit_minutes": float(s["fit_minutes"]),
            "needs_client_history": ("история" in name) or name.startswith("всё"),
            "pr_auc": float(s["PR-AUC"]), "amount_recall_3": float(s["AmtRecall@3%ctrl"]),
            "recall_3": float(s["Recall@3%ctrl"]),
            "d_amount_vs_best": None if b is None else float(b["dAmtRecall@3%"]),
            "d_amount_lo": None if b is None else float(b["dAmtRecall@3%_lo"]),
            "d_amount_hi": None if b is None else float(b["dAmtRecall@3%_hi"]),
            "d_prauc_lo": None if b is None else float(b["dPR-AUC_lo"]),
            "d_prauc_hi": None if b is None else float(b["dPR-AUC_hi"]),
        })
    t = pd.DataFrame(out).sort_values(["n_features", "amount_recall_3"], ascending=[True, False]).reset_index(drop=True)
    best = t["amount_recall_3"].max()
    t["gap_to_best_pp"] = (best - t["amount_recall_3"]) * 100
    running, front = -1.0, []
    for v in t["amount_recall_3"]:
        front.append(v > running)
        running = max(running, v)
    t["on_frontier"] = front
    t["within_1pp"] = t["gap_to_best_pp"] <= 1.0 + 1e-9
    t["within_2pp"] = t["gap_to_best_pp"] <= 2.0 + 1e-9
    return t


def rules_val_cal() -> dict:
    g = pd.read_csv(REPORTS / "step5_policy_grid.csv")
    g = g[(g["split"] == "val_cal") & (g["share"] == SHARE) & (g["side"] != "ML")]
    plain = g[g["lambda"] == 0].sort_values("amount_recall", ascending=False).iloc[0]
    best = g.sort_values("amount_recall", ascending=False).iloc[0]
    return {"plain": (f"{plain['side']} по вероятности", float(plain["amount_recall"])),
            "policy": (f"{best['side']} с политикой по сумме (λ = {best['lambda']:g})", float(best["amount_recall"]))}


def plot_pareto(t: pd.DataFrame, rules: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.4))
    best = t["amount_recall_3"].max() * 100
    ax.axhspan(best - 2, best, color="#2a9d8f", alpha=0.12, label="в пределах 2 п. п. от лучшего")
    for hist, marker, lbl in ((False, "o", "сервису не нужна история клиента"),
                              (True, "s", "нужна история клиента (хранилище состояния)")):
        s = t[t["needs_client_history"] == hist]
        ax.scatter(s["n_features"], s["amount_recall_3"] * 100, marker=marker, s=55, zorder=3,
                   color="#264653" if not hist else "#e76f51", label=lbl)
    ci = t.dropna(subset=["d_amount_lo"])
    for _, r in ci.iterrows():
        if r["d_amount_vs_best"] == 0:
            continue
        lo, hi = (best / 100 + r["d_amount_lo"]) * 100, (best / 100 + r["d_amount_hi"]) * 100
        ax.plot([r["n_features"]] * 2, [lo, hi], color="#888", lw=1, zorder=2)
    f = t[t["on_frontier"]]
    ax.plot(f["n_features"], f["amount_recall_3"] * 100, color="#264653", lw=1, ls="--", zorder=1,
            label="граница Парето")
    offsets = {   # подписи вручную: варианты на 93–102 признаках лежат кучно
        "ядро без D": (8, -4), "ядро (D{i}n)": (-95, 22), "ядро, D сырые": (8, -6),
        "ядро + время": (45, -78), "ядро + строки": (25, -32), "ядро + история": (-10, 30),
        "ядро, D оба": (30, -14), "ядро + V* отобр.": (-40, -22), "всё, V* отобр.": (-55, 16),
        "ядро + V* все (продукт)": (-150, -26), "всё, V* все": (-70, 14),
    }
    for _, r in t.iterrows():
        xy = (r["n_features"], r["amount_recall_3"] * 100)
        dx, dy = offsets.get(r["variant"], (6, 6))
        ax.annotate(r["variant"], xy, fontsize=8, xytext=(dx, dy), textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "color": "#bbb", "lw": 0.7} if abs(dx) + abs(dy) > 20 else None)
    prod = t[t["variant"].str.contains("продукт")]
    ax.scatter(prod["n_features"], prod["amount_recall_3"] * 100, s=180, facecolors="none",
               edgecolors="#2a9d8f", lw=1.8, zorder=4, label="выбор M2 (продукт)")
    for (name, v), ls in zip(rules.values(), (":", "-.")):
        ax.axhline(v * 100, color="#999", ls=ls, lw=1)
        ax.text(80, v * 100 + 0.6, name, fontsize=8, color="#555")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([80, 100, 150, 250, 450])
    ax.set_xticklabels(["80", "100", "150", "250", "450"])
    ax.set_xlabel("число признаков (лог. шкала)")
    ax.set_ylabel("остановлено суммы фрода при 3% на проверку, val_cal, %")
    ax.set_title("Качество против сложности (val_cal; серые отрезки — 95% ДИ разницы с лучшим)", fontsize=10)
    ax.set_ylim(10, 62)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Лестница продукта
# ---------------------------------------------------------------------------
def ladder() -> pd.DataFrame:
    g120, g135 = pd.read_csv(REPORTS / "step5_policy_grid.csv"), pd.read_csv(REPORTS / "step5_policy_d135_grid.csv")
    t120, t135 = pd.read_csv(REPORTS / "step5_policy_test.csv"), pd.read_csv(REPORTS / "step5_policy_d135_test.csv")

    def grid(g, side, lam):
        r = g[(g["split"] == "val_cal") & (g["share"] == SHARE) & (g["side"] == side) & (g["lambda"] == lam)]
        return float(r["amount_recall"].iloc[0]), float(r["recall"].iloc[0])

    def test(t, queue):
        r = t[(t["share"] == SHARE) & (t["queue"] == queue)]
        return float(r["amount_recall"].iloc[0]), float(r["recall"].iloc[0])

    # шаги по порядку (каждый добавляет одно изменение к предыдущему) и эталон для сравнения.
    # val_cal у M_135 идёт сразу за обучением (разрыв 0 дней): шаг «свежая модель» там завышен,
    # честная оценка этого шага — ML3 (разрыв 30 -> 15 дней), step5_backtest.md
    steps = [
        ("step", "лучшие правила по вероятности (v0)", "старт", grid(g120, "правила v0", 0.0),
         test(t120, "правила v0, λ = 0")),
        ("step", "ML M_120 по вероятности", "модель вместо правил", grid(g120, "ML", 0.0), test(t120, "ML, λ = 0")),
        ("step", "ML M_120 с политикой (λ = 0.5)", "очередь по ожидаемому ущербу", grid(g120, "ML", 0.5),
         test(t120, "ML, λ = 0.5")),
        ("step", "ML M_135 с политикой (λ = 1)", "модель переобучена на днях 0–134", grid(g135, "ML", 1.0),
         test(t135, "ML, λ = 1")),
        ("reference", "правила с политикой по сумме (v2, λ = 1)", "эталон: та же политика у правил",
         grid(g120, "правила v2", 1.0), test(t120, "правила v2, λ = 1")),
    ]
    rows = [{"kind": k, "step": s, "change": c, "val_cal_amount": v[0], "val_cal_recall": v[1],
             "test_amount": te[0], "test_recall": te[1]} for k, s, c, v, te in steps]
    out = pd.DataFrame(rows)
    st = out["kind"] == "step"
    out.loc[st, "test_amount_gain_pp"] = out.loc[st, "test_amount"].diff() * 100
    out.loc[st, "val_cal_amount_gain_pp"] = out.loc[st, "val_cal_amount"].diff() * 100
    return out


# ---------------------------------------------------------------------------
# 3. Окупаемость
# ---------------------------------------------------------------------------
def per_payment_loss(y, amount, verdicts, c_ctrl, c_fp):
    allow = verdicts == "allow"
    return np.where(allow, y * amount, 0.0) + c_ctrl * (verdicts == "control") \
        + c_fp * ((verdicts == "deny") & (y == 0))


def breakeven(inputs: Path, bundle: Path, n_boot: int = 2_000, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    p = pd.read_parquet(inputs)
    val, te = p[p["split"] == "val_cal"], p[p["split"] == "test"].reset_index(drop=True)
    thr = json.loads((bundle / "thresholds.json").read_text(encoding="utf-8"))
    layer = DecisionLayer(str(bundle), thr["model_version"])
    c_ctrl, c_fp = float(thr["costs"]["c_ctrl"]), float(thr["costs"]["c_fp"])
    y, amt = te["isFraud"].to_numpy(float), te["TransactionAmt"].to_numpy(float)

    # сервис: вердикты из скоров бандла (на всём месяце совпали с сервисом, month_replay_d135.json)
    prob = layer.probability(te["score"].to_numpy(float))
    v_ml = zones(te["score"], prob, amt, layer.thresholds["control"], layer.thresholds["deny"], layer.policy)
    # правила v2, λ = 1: порог приоритета — 3% потока val_cal, как порог сервиса
    pr_val = priority(val["rule_p_v2"], val["TransactionAmt"], 1.0)
    t_rules = float(np.sort(pr_val)[::-1][int(np.ceil(SHARE * len(val))) - 1])
    v_rules = np.where(priority(te["rule_p_v2"], amt, 1.0) >= t_rules, "control", "allow").astype(object)
    v_none = np.full(len(te), "allow", dtype=object)

    sides = {"без системы": v_none, "правила v2, λ = 1": v_rules, "сервис M_135, λ = 1": v_ml}
    summary = {k: verdict_loss(y, amt, v, c_ctrl, c_fp) for k, v in sides.items()}
    l_rules, l_ml = (per_payment_loss(y, amt, sides[k], c_ctrl, c_fp) for k in ("правила v2, λ = 1", "сервис M_135, λ = 1"))
    missed_r, missed_m = np.where(v_rules == "allow", y * amt, 0), np.where(v_ml == "allow", y * amt, 0)
    d_missed, d_ops = missed_r - missed_m, (l_rules - missed_r) - (l_ml - missed_m)   # ops: проверки и отказы

    uid = pd.factorize(te["uid"])[0]
    k = uid.max() + 1
    sums = np.vstack([np.bincount(uid, w, minlength=k) for w in (d_missed, d_ops)] + [np.bincount(uid, minlength=k)])
    rng = np.random.default_rng(seed)
    reps = np.empty((n_boot, 2))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        s = sums @ w
        reps[b] = s[0] / s[2], s[1] / s[2]
    dm, do = float(d_missed.mean()), float(d_ops.mean())

    a = VALUE_ASSUMPTIONS
    monthly = a["monthly_hours"] * a["rate_usd_per_hour"] + a["infra_usd_month"]
    one_time = a["one_time_hours"] * a["rate_usd_per_hour"]
    fraud_share0 = float((y * amt).sum() / amt.sum())
    rows = []
    for fs in a["fraud_share_of_turnover"]:
        scale = 1.0 if fs is None else fs / fraud_share0
        d = dm * scale - do
        d_boot = reps[:, 0] * scale - reps[:, 1]
        lo, hi = np.percentile(d_boot, [2.5, 97.5])
        row = {"fraud_share_of_turnover": fraud_share0 if fs is None else fs, "as_in_data": fs is None,
               "saving_per_payment": d, "saving_lo": float(lo), "saving_hi": float(hi),
               "breakeven_payments_per_month": monthly / d if d > 0 else None,
               "breakeven_payments_per_month_lo": monthly / lo if lo > 0 else None}
        for vol in a["volumes_per_month"]:
            net = d * vol - monthly
            row[f"net_per_month_at_{vol}"] = net
            row[f"payback_months_at_{vol}"] = one_time / net if net > 0 else None
        rows.append(row)

    n = len(te)
    out = {
        "model_version": thr["model_version"], "payments": n, "days": int(te["day"].nunique()),
        "fraud_amount_total": float((y * amt).sum()), "turnover": float(amt.sum()),
        "fraud_share_of_turnover": fraud_share0, "fraud_amount_per_payment": float((y * amt).sum() / n),
        "c_ctrl": c_ctrl, "c_fp": c_fp, "rules_priority_threshold_val_cal": t_rules,
        "sides": {k: {kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in s.items()}
                  for k, s in summary.items()},
        "saving_per_payment": {"total": dm - do, "missed_fraud": dm, "ops_extra_cost": do,
                               "ci95": [float(x) for x in np.percentile(reps[:, 0] - reps[:, 1], [2.5, 97.5])],
                               "n_boot": n_boot, "clusters": int(k)},
        "costs": {"monthly_usd": monthly, "one_time_usd": one_time, "assumptions": a},
        "c_fp_sensitivity": {f"c_fp={x:g}": dm - do - (x - c_fp) * summary["сервис M_135, λ = 1"]["legit_denied"] / n
                             for x in (30.0, 100.0)},
    }
    return out, pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default=str(KAGGLE / "08_backtest/backtest/T135/policy_inputs.parquet"))
    ap.add_argument("--bundle", default=str(ROOT / "artifacts"))
    args = ap.parse_args()

    t = pareto_table()
    rules = rules_val_cal()
    t.to_csv(REPORTS / "step5_pareto.csv", index=False)
    plot_pareto(t, rules, REPORTS / "step5_pareto.png")
    pd.set_option("display.width", 200)
    print(t[["variant", "n_features", "trees", "fit_minutes", "needs_client_history", "pr_auc", "amount_recall_3",
             "gap_to_best_pp", "on_frontier", "within_2pp", "d_amount_lo", "d_prauc_lo", "d_prauc_hi"]].round(4))
    print("правила на val_cal:", rules)

    lad = ladder()
    lad.to_csv(REPORTS / "step5_ladder.csv", index=False)
    print(lad.round(4))

    be, scen = breakeven(Path(args.inputs), Path(args.bundle))
    save_json(be, str(REPORTS / "step5_breakeven.json"))
    scen.to_csv(REPORTS / "step5_breakeven.csv", index=False)
    print(json.dumps({k: v for k, v in be.items() if k != "sides"}, ensure_ascii=False, indent=1))
    for k, s in be["sides"].items():
        print(f"  {k}: {s}")
    print(scen.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
