"""
Мониторинг (S2, S3) и дневная ёмкость аналитиков (D1) на тестовом месяце.

    python scripts/monitor_report.py

Протокол и пороги записаны до прогона в docstring src/fraudscore/monitoring.py. Это
оценка на test, по ней ничего не выбирается: пороги мониторинга общепринятые, ёмкость
считается от объёма val_cal.

Что считается:
  A. Каждый день месяца как окно мониторинга: статусы скора, признаков, входа, зон и возраста
     модели по тому же health(), что отдаёт GET /monitoring. Получаем число ложных тревог на чистом потоке.
  B. PSI скора и 20 главных признаков по неделям против val_cal.
  C. Сломанный вход в первый день месяца: поле переименовано, сессия или V* не приходят,
     сумма приходит строкой с запятой. Проверяем, видит ли это мониторинг и что происходит с решениями.
  D. Квота как дневная ёмкость (D1): N = 3% среднего дневного потока val_cal. Не проверено
     к концу суток при ёмкости N (правило: проводится или ждёт ещё сутки).
  E. Фиксированный порог приоритета против скользящего квантиля за 7 дней при той же средней доле control.

Вход: test_month.parquet (ноутбук 06_month), var/month_replay_d135_verdicts.parquet
(scripts/replay_month.py --name month_replay_d135), бандл artifacts/ с reference_stats.json.
Результат: reports/step5_monitoring_*.csv, reports/step5_monitoring.json, reports/step5_monitoring.png.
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

from fraudscore.config import AMOUNT_COL, DAY_COL, ID_COL, TARGET, TXN_VESTA  # noqa: E402
from fraudscore.monitoring import (  # noqa: E402
    MIN_ROWS, STATUS_NAMES, column_shares, has_issues, health, psi,
)
from fraudscore.month import DAY_SECONDS, capacity_report, iter_requests, load_month, save_json  # noqa: E402
from fraudscore.serving import Scorer  # noqa: E402
from service.journal import QUALITY_COUNTS  # noqa: E402
from service.simulator import MONTH_PATH  # noqa: E402

VERDICTS = ROOT / "var/month_replay_d135_verdicts.parquet"
WEEKS = [(150, 157), (157, 164), (164, 171), (171, 178), (178, 183)]
BROKEN_DAY = 150
CAPACITY_FACTORS = (1.0, 1.25, 1.5)
ROLL_WINDOW, ROLL_FIRST = 7, 157


def rows_frame(results: list[dict]) -> pd.DataFrame:
    """Результаты Scorer.score -> строки окна, как их отдаёт журнал (без разметки аналитика)."""
    return pd.DataFrame([{
        "score": r["score"], "probability": r["probability"], "verdict": r["verdict"], "analyst_label": None,
        **{k: r["quality"][k] for k in QUALITY_COUNTS},
        "quality": r["quality"] if has_issues(r["quality"]) else None,
    } for r in results])


def collect(scorer: Scorer, month: pd.DataFrame, raw_cols: list[str], batch: int):
    """Признаки месяца для мониторинга: главные признаки и день, пропуски по дням, качество входа."""
    top = [t["name"] for t in scorer.reference["top_features"]]
    frames, quality = [], []
    miss_sum, n_day = {}, {}
    t0 = time.perf_counter()
    for i, reqs in enumerate(iter_requests(month, raw_cols, chunk=batch)):
        frame, X, q = scorer.prepare(reqs)
        frames.append(frame[top + [DAY_COL]].copy())
        quality += q
        days = frame[DAY_COL].to_numpy()
        nan = np.isnan(X)
        for d in np.unique(days):
            m = days == d
            miss_sum[d] = miss_sum.get(d, 0) + nan[m].sum(axis=0)
            n_day[d] = n_day.get(d, 0) + int(m.sum())
        if i % 10 == 0:
            print(f"  {len(quality):>7,} / {len(month):,}  {time.perf_counter() - t0:5.0f} с", flush=True)
    frame = pd.concat(frames, ignore_index=True)
    return frame, quality, miss_sum, n_day


def day_health(scorer, month, verdicts, frame, quality, miss_sum, n_day) -> pd.DataFrame:
    """A: каждый день как окно мониторинга."""
    day = frame[DAY_COL].to_numpy()
    rows = []
    q = pd.DataFrame(quality)
    for d in np.unique(day):
        m = day == d
        win = pd.DataFrame({"score": verdicts["score"].to_numpy()[m], "probability": verdicts["probability"].to_numpy()[m],
                            "verdict": verdicts["verdict"].to_numpy()[m], "analyst_label": None,
                            **{k: q[k].to_numpy()[m] for k in QUALITY_COUNTS}})
        win["quality"] = [x if has_issues(x) else None for x in np.asarray(quality, dtype=object)[m]]
        missing = dict(zip(scorer.features, (miss_sum[d] / n_day[d]).tolist()))
        h = health(win, frame[m], missing, scorer.reference)
        counted = [f for f in h["features"]["rows"] if not f["expected_drift"]]
        top_f = max(counted, key=lambda f: f["psi"])
        drift = [f for f in h["features"]["rows"] if f["expected_drift"]]
        rows.append({
            "day": int(d), "n": int(m.sum()), "status": h["status"],
            "score_psi": h["score"]["psi"], "score_status": h["score"]["status"],
            "features_status": h["features"]["status"], "features_max_psi": top_f["psi"], "features_max": top_f["feature"],
            "dn_max_psi": max(f["psi"] for f in drift), "dn_max": max(drift, key=lambda f: f["psi"])["feature"],
            "input_status": h["input"]["status"], "missing_jumps": ", ".join(j["feature"] for j in h["input"]["missing_jumps"]),
            "missing_rare_share": h["input"]["missing_rare_share"], "missing_per_row": h["input"]["missing_per_row_mean"],
            "control_share": h["zones"]["control"]["share"], "deny_share": h["zones"]["deny"]["share"],
            "zones_status": h["zones"]["status"], "age_days": h["age"]["age_days"], "age_status": h["age"]["status"],
            "fraud_rate": float(month[TARGET].to_numpy()[m].mean()),
        })
    return pd.DataFrame(rows)


def week_psi(scorer, verdicts, frame) -> pd.DataFrame:
    """B: PSI скора и главных признаков по неделям."""
    ref = scorer.reference
    day = frame[DAY_COL].to_numpy()
    rows = []
    for lo, hi in WEEKS:
        m = (day >= lo) & (day < hi)
        rows.append({"week": f"{lo}–{hi - 1}", "feature": "скор", "kind": "num", "expected_drift": False,
                     "psi": psi(column_shares(verdicts["score"].to_numpy()[m], ref["score"]), ref["score"]["shares"])})
        for t in ref["top_features"]:
            f = t["name"]
            r = ref["features"][f]
            sh = column_shares(frame.loc[m, f], r)
            rows.append({"week": f"{lo}–{hi - 1}", "feature": f, "kind": r["kind"], "gain_share": t["gain_share"],
                         "expected_drift": f.startswith("D") and f.endswith("n"),
                         "psi": psi(sh, r["shares"]), "missing": float(sh[-1]), "missing_val_cal": r["missing"]})
    return pd.DataFrame(rows)


def broken_inputs(scorer, month, raw_cols) -> pd.DataFrame:
    """C: первый день месяца с испорченным входом — видит ли это мониторинг и что с решениями."""
    lo, hi = BROKEN_DAY * DAY_SECONDS, (BROKEN_DAY + 1) * DAY_SECONDS
    part = month[(month["TransactionDT"] >= lo) & (month["TransactionDT"] < hi)]
    base = [r for chunk in iter_requests(part, raw_cols, chunk=5_000) for r in chunk]
    y = part[TARGET].to_numpy(float)
    amt = part[AMOUNT_COL].to_numpy(float)
    vesta = set(TXN_VESTA)

    def rename(r):
        r["transaction"]["card_1"] = r["transaction"].pop("card1")

    def no_identity(r):
        r["identity"] = None

    def no_vesta(r):
        r["transaction"] = {k: v for k, v in r["transaction"].items() if k not in vesta}

    def amount_comma(r):
        r["transaction"][AMOUNT_COL] = f"{r['transaction'][AMOUNT_COL]:.2f}".replace(".", ",")

    variants = {"норма": None, "card1 переименовано в card_1": rename, "сессия не приходит": no_identity,
                "V* не приходят": no_vesta, "сумма строкой с запятой": amount_comma}
    rows = []
    for name, fn in variants.items():
        reqs = json.loads(json.dumps(base))
        if fn is not None:
            for r in reqs:
                fn(r)
        res = scorer.score(reqs)
        frame, X, _ = scorer.prepare(reqs)
        h = health(rows_frame(res), frame, dict(zip(scorer.features, np.isnan(X).mean(axis=0))), scorer.reference)
        v = np.array([r["verdict"] for r in res])
        caught = v != "allow"
        inp = h["input"]
        rows.append({
            "variant": name, "n": len(reqs), "status": STATUS_NAMES[h["status"]],
            "input_status": STATUS_NAMES[inp["status"]],
            "unknown_fields_share": inp["unknown_fields_share"], "unparsed_share": inp["unparsed_share"],
            "missing_rare_share": inp["missing_rare_share"],
            "missing_jumps": len(inp["missing_jumps"]),
            "missing_jumps_top": ", ".join(j["feature"] for j in inp["missing_jumps"][:4]),
            "score_psi": h["score"]["psi"], "score_status": STATUS_NAMES[h["score"]["status"]],
            "features_max_psi": h["features"]["max_psi"],
            "control_share": float((v == "control").mean()), "deny_share": float((v == "deny").mean()),
            "fraud_recall": float(y[caught].sum() / y.sum()),
            "fraud_amount_stopped": float((y * amt)[caught].sum() / (y * amt).sum()),
            "legit_denied": int(((1 - y)[v == "deny"]).sum()),
        })
    return pd.DataFrame(rows)


def capacity(scorer, month, verdicts) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """D: квота как дневная ёмкость. N — 3% среднего дневного потока val_cal (val_cal 15 дней)."""
    ref = scorer.reference
    quota = scorer.decision.thr_info["max_control_share"]
    n_plan = int(round(quota * ref["rows"]["val_cal"] / (ref["val_cal_days"][1] - ref["val_cal_days"][0])))
    day = (month["TransactionDT"].to_numpy() // DAY_SECONDS).astype(int)
    y, amt = month[TARGET].to_numpy(float), month[AMOUNT_COL].to_numpy(float)
    prio = verdicts["probability"].to_numpy(float) * amt ** scorer.policy["lambda"]
    v = verdicts["verdict"].to_numpy()
    rows, daily = [], None
    for cap in [None] + [int(round(n_plan * f)) for f in CAPACITY_FACTORS]:
        for carry in ((False,) if cap is None else (False, True)):
            s, d = capacity_report(day, y, amt, v, prio, cap, carry)
            rows.append({"capacity": "без ограничения" if cap is None else cap,
                         "factor": None if cap is None else round(cap / n_plan, 2),
                         "rule": "—" if cap is None else ("ждёт ещё сутки" if carry else "проводится в конце суток"),
                         **{k: s[k] for k in ("days_over_capacity", "reviewed", "released", "released_fraud",
                                              "released_fraud_amount", "utilization", "fraud_amount_stopped", "fraud_recall")}})
            if cap == n_plan and not carry:
                daily = d
    return pd.DataFrame(rows), daily, n_plan


def rolling_vs_fixed(scorer, month, verdicts, n_plan: int) -> pd.DataFrame:
    """E: порог приоритета фиксированный против скользящего квантиля за 7 дней (дни 157+)."""
    day = (month["TransactionDT"].to_numpy() // DAY_SECONDS).astype(int)
    y, amt = month[TARGET].to_numpy(float), month[AMOUNT_COL].to_numpy(float)
    prio = verdicts["probability"].to_numpy(float) * amt ** scorer.policy["lambda"]
    deny = verdicts["verdict"].to_numpy() == "deny"
    days = np.unique(day)
    fixed_t = scorer.policy["t_priority"]
    fraud_amt = y * amt

    def evaluate(thr: dict) -> dict:
        ctrl_all = np.zeros(len(day), bool)
        for d in days:
            if d < ROLL_FIRST:
                continue
            m = day == d
            ctrl_all[m] = (prio[m] >= thr[d]) & ~deny[m]
        m = day >= ROLL_FIRST
        per_day = pd.Series(ctrl_all[m]).groupby(day[m]).agg(["sum", "size"])
        share = per_day["sum"] / per_day["size"]
        caught = (ctrl_all | deny) & m
        cap_s, _ = capacity_report(day[m], y[m], amt[m], np.where(deny, "deny", np.where(ctrl_all, "control", "allow"))[m],
                                   prio[m], n_plan)
        return {"control_share": float(ctrl_all[m].mean()), "share_std_pp": float(share.std() * 100),
                "days_over_3pct": int((share > 0.03).sum()), "queue_min": int(per_day["sum"].min()),
                "queue_max": int(per_day["sum"].max()),
                "fraud_amount_stopped": float(fraud_amt[caught].sum() / fraud_amt[m].sum()),
                "fraud_recall": float(y[caught].sum() / y[m].sum()),
                "amount_stopped_at_capacity": cap_s["fraud_amount_stopped"]}

    def rolling(q: float) -> dict:
        thr = {}
        for d in days:
            if d < ROLL_FIRST:
                continue
            hist = (day >= d - ROLL_WINDOW) & (day < d)
            k = int(round(q * hist.sum()))
            ss = np.sort(prio[hist & ~deny])[::-1]
            thr[d] = ss[k - 1] if k >= 1 else np.inf
        return thr

    fixed = evaluate({d: fixed_t for d in days})
    roll3 = evaluate(rolling(0.03))
    lo, hi = 0.02, 0.06
    for _ in range(25):   # квота скользящего порога с той же средней долей control, что у фиксированного
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if evaluate(rolling(mid))["control_share"] < fixed["control_share"] else (lo, mid)
    same = evaluate(rolling(hi))
    return pd.DataFrame([{"variant": "фиксированный порог", "quota": None, **fixed},
                         {"variant": "скользящий, квота 3%", "quota": 0.03, **roll3},
                         {"variant": "скользящий, та же доля", "quota": round(hi, 4), **same}])


def plot(weeks: pd.DataFrame, days: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    piv = weeks.pivot_table(index="week", columns="feature", values="psi", sort=False)
    dn = [c for c in piv.columns if c.startswith("D") and c.endswith("n")]
    other = [c for c in piv.columns if c not in dn and c != "скор"]
    x = np.arange(len(piv))
    for c in other:
        ax1.plot(x, piv[c], color="grey", alpha=0.35, lw=1)
    for c in dn:
        ax1.plot(x, piv[c], color="C1", alpha=0.6, lw=1)
    ax1.plot(x, piv["скор"], color="C0", lw=2.5, marker="o", label="скор")
    ax1.plot([], [], color="grey", label="14 главных признаков")
    ax1.plot([], [], color="C1", label="D*n (растут по построению)")
    for t, ls in ((0.10, ":"), (0.25, "--")):
        ax1.axhline(t, color="k", ls=ls, lw=0.8)
    ax1.set_yscale("symlog", linthresh=0.1)
    ticks = [0, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5]
    ax1.set(xticks=x, xticklabels=piv.index, xlabel="неделя test (дни)", ylabel="PSI против val_cal (шкала сжата выше 0.1)",
            title="Сдвиг скора и главных признаков по неделям", ylim=(0, 1.8), yticks=ticks)
    ax1.set_yticklabels([f"{v:g}" for v in ticks])
    ax1.legend(fontsize=8)
    ax2.plot(days["day"], days["score_psi"], "o-", label="PSI скора за день")
    ax2.plot(days["day"], days["features_max_psi"], "s-", label="наибольший PSI признака (без D*n)")
    ax2.axhline(0.10, color="k", ls=":", lw=0.8)
    ax2.axhline(0.25, color="k", ls="--", lw=0.8)
    ax2.set(xlabel="день test", ylabel="PSI", title="Окно мониторинга = день")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", default=str(MONTH_PATH))
    ap.add_argument("--verdicts", default=str(VERDICTS))
    ap.add_argument("--bundle", default=str(ROOT / "artifacts"))
    ap.add_argument("--batch", type=int, default=2_000)
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    args = ap.parse_args()

    scorer = Scorer(args.bundle)
    if scorer.reference is None:
        raise SystemExit("В бандле нет reference_stats.json: scripts/export_bundle.py --reference")
    month = load_month(args.month)
    verdicts = month[[ID_COL]].merge(pd.read_parquet(args.verdicts), on=ID_COL, how="left", validate="1:1")
    if verdicts["verdict"].isna().any():
        raise SystemExit("Вердикты месяца не для всех платежей: перезапустите replay_month.py")
    raw_cols = [c for c in month.columns if c in set(scorer.spec["raw_columns"])]
    out = Path(args.out_dir)
    print(f"[INFO] {scorer.model_version}: {len(month):,} платежей")

    frame, quality, miss_sum, n_day = collect(scorer, month, raw_cols, args.batch)
    days = day_health(scorer, month, verdicts, frame, quality, miss_sum, n_day)
    weeks = week_psi(scorer, verdicts, frame)
    broken = broken_inputs(scorer, month, raw_cols)
    cap, cap_daily, n_plan = capacity(scorer, month, verdicts)
    roll = rolling_vs_fixed(scorer, month, verdicts, n_plan)

    days.to_csv(out / "step5_monitoring_days.csv", index=False)
    weeks.to_csv(out / "step5_monitoring_psi_weeks.csv", index=False)
    broken.to_csv(out / "step5_monitoring_broken.csv", index=False)
    cap.to_csv(out / "step5_capacity.csv", index=False)
    cap_daily.to_csv(out / "step5_capacity_days.csv", index=False)
    roll.to_csv(out / "step5_rolling_threshold.csv", index=False)
    plot(weeks, days, out / "step5_monitoring.png")

    q = pd.DataFrame(quality)
    counted = weeks[(weeks["feature"] != "скор") & ~weeks["expected_drift"]]
    summary = {
        "model_version": scorer.model_version, "n": int(len(month)), "min_rows": MIN_ROWS,
        "input_month": {k: int((q[k].fillna(0) > 0).sum()) for k in QUALITY_COUNTS if k != "n_missing"}
                       | {"n_missing_mean": float(q["n_missing"].mean())},
        "days": int(len(days)),
        "days_status": days["status"].value_counts().to_dict(),
        "days_by_part": {c: days[c].value_counts().to_dict() for c in
                         ("score_status", "features_status", "input_status", "zones_status", "age_status")},
        "score_psi_weeks": weeks[weeks["feature"] == "скор"][["week", "psi"]].to_dict("records"),
        "features_psi_max_by_week": counted.groupby("week", sort=False)["psi"].max().to_dict(),
        "dn_psi_max_by_week": weeks[weeks["expected_drift"]].groupby("week", sort=False)["psi"].max().to_dict(),
        "capacity_plan": n_plan,
    }
    save_json(summary, out / "step5_monitoring.json")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(days[["day", "n", "status", "score_psi", "features_max_psi", "features_max", "dn_max_psi",
                "input_status", "missing_jumps", "control_share", "zones_status", "age_days", "age_status"]].round(3).to_string(index=False))
    print(weeks.pivot_table(index="feature", columns="week", values="psi", sort=False).round(3).to_string())
    print(broken.round(3).to_string(index=False))
    print(f"[D1] ёмкость по плану N = {n_plan} в день")
    print(cap.round(4).to_string(index=False))
    print(roll.round(4).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
