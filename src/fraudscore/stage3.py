"""
Неделя 3: слой решений и главный вопрос проекта — даёт ли ML достаточный прирост над правилами.

Протокол (зафиксирован до запуска; методика — PLAN.md, раздел 6):
  Модель B — модель продукта из бандла (02_bundle, early fusion на «ядро + V* все», M2).
  Всё, что настраивается, настраивается на val_cal; test — только для итоговых таблиц.

  1. Калибровка: сырой скор / Platt / PAV. Выбор — наименьший Brier при кросс-фите по блокам
     дней val_cal (decision.choose_calibrator). Итог на test: Brier, LogLoss, ECE, reliability diagram.
  2. Пороги светофора (t_control, t_deny) — своя оптимизация потерь на val_cal.
     Базовый случай — config.COSTS; чувствительность: C_FN/C_FP ∈ {5, 10, 20, 50} × квота 1/3/5%
     × потолок deny {1%, нет}. Вариант без потолка показывает, чего «хотят» сами цены
     (добавлен после прогона 15.11: с потолком обе квоты активны и пороги от цен не зависят).
     На test: потери и доли зон при порогах с val_cal; для сравнения — пороги скелета (квантили).
  3. Сравнение при одинаковой доле control q ∈ {1, 3, 5}% на test:
       A — правила: лучшая из версий v0 / v1 / v2 по доле перехваченной суммы на val_cal (для каждого q);
       B — ML (модель продукта);
       C — правила ИЛИ ML: доля α бюджета — верх правил A, остальное — верх ML (без повторов);
           α ∈ {0, 0.1, 0.2, 0.3, 0.5, 0.7, 1} выбирается на val_cal;
       D — правила как признаки: LightGBM на признаках продукта + срабатывания R1–R8 и скоры v0 / v2.
     Ничьи в скорах правил разбиваются по сумме платежа (крупнее — выше): так поступил бы аналитик,
     и это честнее к правилам на главной метрике (доля суммы).
     Парный кластерный бутстреп по клиентам (uid) для готовых очередей: B−A, C−A, D−A, D−B.
     КРИТЕРИЙ ДОСТАТОЧНОГО ПРИРОСТА: нижняя граница 95% ДИ Δ доли суммы > 0 И Δ ≥ +10 п. п.;
     альтернативный: полнота ML при доле 0.7·q значимо выше полноты правил при q (нижняя граница > 0).
  4. Диагностика из M2: late против early на новых клиентах test (предсказания 04_fusion).

Результаты (OUTPUT_DIR): step3_calibration.csv, reliability_test.png, calibrator.json,
thresholds.json, step3_thresholds_sensitivity.csv, thresholds_shift.png, step3_decision.csv,
step3_bootstrap.csv, step3_choices.json, step3_late_new_clients.csv.
"""

import json
import math
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraudscore.artifacts import NATIVE_FILE, SKELETON_SHARES, load_spec
from fraudscore.config import (
    AMOUNT_COL, CONTROL_SHARES, COSTS, DAY_COL, ID_COL, OUTPUT_DIR, SENSITIVITY_FN_TO_FP,
    SENSITIVITY_SHARES, TARGET, UID_COL,
)
from fraudscore.data import split_by_time
from fraudscore.decision import (
    calibration_metrics, c_fp_from_ratio, fit_decision_layer, oof_calibration, reliability_table,
    save_decision_layer,
)
from fraudscore.metrics import alert_metrics, paired_bootstrap, paired_bootstrap_masks, top_share_mask
from fraudscore.models import build_lgbm, fit_lgbm
from fraudscore.numpy_impl.isotonic import CALIBRATORS
from fraudscore.numpy_impl.thresholds import optimize_thresholds, threshold_loss
from fraudscore.rules import (
    RULE_WEIGHTS, RuleTree, apply_rules, fit_rule_thresholds, fit_rule_weights, rule_score,
    weights_dict,
)

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
MIN_GAIN = 0.10           # +10 п. п. к доле перехваченной суммы
ALT_SHARE_FACTOR = 0.7    # «та же полнота при доле control на 30% меньше»
N_BOOT = 2000


# ---------------------------------------------------------------------------
# Вспомогательное
# ---------------------------------------------------------------------------
def tiebreak_by_amount(score, amount) -> np.ndarray:
    """Позиционный скор: по убыванию score, при равенстве — крупнее сумма выше."""
    order = np.lexsort((-np.asarray(amount, float), -np.asarray(score, float)))
    out = np.empty(len(order))
    out[order] = np.arange(len(order), 0, -1, dtype=float)
    return out


def union_mask(rules_score, ml_score, share: float, alpha: float) -> np.ndarray:
    """Очередь «правила ИЛИ ML» размером ceil(share·n): верх правил на долю alpha бюджета,
    остальное — верх ML без повторов."""
    n = len(ml_score)
    k = max(1, math.ceil(share * n))
    kr = int(round(alpha * k))
    mask = np.zeros(n, dtype=bool)
    if kr:
        mask[np.argsort(-np.asarray(rules_score), kind="stable")[:kr]] = True
    order = np.argsort(-np.asarray(ml_score), kind="stable")
    rest = order[~mask[order]][: k - int(mask.sum())]
    mask[rest] = True
    return mask


def rule_scores(part: pd.DataFrame, th: dict, w1: dict, tree: RuleTree) -> dict:
    flags = apply_rules(part, th)
    amt = part[AMOUNT_COL]
    raw = {"v0": rule_score(flags, amt, th), "v1": rule_score(flags, weights=w1), "v2": tree.score(part)}
    return {k: tiebreak_by_amount(v, amt) for k, v in raw.items()} | {"_flags": flags, "_raw": raw}


def rule_features(part: pd.DataFrame, rs: dict) -> pd.DataFrame:
    """Признаки варианта D: срабатывания правил и скоры v0 / v2 (v1 — линейная комбинация флагов)."""
    out = rs["_flags"][list(RULE_WEIGHTS)].astype(np.int8).add_prefix("rule_")
    out["rule_score_v0"] = rs["_raw"]["v0"]
    out["rule_score_v2"] = rs["_raw"]["v2"]
    return out.set_index(part.index)


def _plot_reliability(tables: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, scale in zip(axes, ("linear", "log")):
        lim = max(t["p_mean"].max() for t in tables.values()) * 1.05
        lo = min(t["p_mean"].min() for t in tables.values()) if scale == "log" else 0
        ax.plot([max(lo, 1e-4), lim], [max(lo, 1e-4), lim], color="#999", lw=1, ls="--", label="идеал")
        for name, t in tables.items():
            ax.plot(t["p_mean"], t["fraud_rate"], marker="o", ms=4, label=name)
        ax.set_xscale(scale)
        ax.set_yscale(scale)
        ax.set_xlabel("предсказанная вероятность (среднее по бину)")
        ax.set_ylabel("доля фрода в бине")
        ax.set_title(f"Reliability diagram, test ({'лог. шкала' if scale == 'log' else 'лин. шкала'})")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_thresholds(sens: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = dict(zip(SENSITIVITY_SHARES, ("#1f77b4", "#ff7f0e", "#2ca02c")))
    caps = sens["max_deny_share"].astype(object).where(sens["max_deny_share"].notna(), None)
    for (q, cap), g in sens.assign(cap=caps.astype(str)).groupby(["max_control_share", "cap"]):
        g = g.sort_values("fn_to_fp")
        capped = cap != "None"
        lbl = f"control {q:.0%}, " + (f"deny ≤ {float(cap):.0%}" if capped else "deny без потолка")
        kw = {"color": colors.get(q), "marker": "o" if capped else "s", "ls": "-" if capped else "--", "label": lbl}
        axes[0].plot(g["fn_to_fp"], g["p_control"], **kw)
        axes[1].plot(g["fn_to_fp"], g["p_deny"], **kw)
        axes[2].plot(g["fn_to_fp"], 100 * g["test_deny_share"], **kw)
    titles = ["Порог control (вероятность)", "Порог deny (вероятность)", "Доля deny на test, %"]
    for ax, t in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xticks(SENSITIVITY_FN_TO_FP)
        ax.set_xticklabels([str(r) for r in SENSITIVITY_FN_TO_FP])
        ax.set_xlabel("C_FN / C_FP (средний фрод / цена ложного отказа)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Прогон
# ---------------------------------------------------------------------------
def run_stage3(df: pd.DataFrame, bundle_dir: str, output_dir: str = OUTPUT_DIR,
               preds_path: str | None = None, lgbm_params: dict | None = None,
               n_boot: int = N_BOOT, plots: bool = True) -> dict:
    import lightgbm as lgb

    t_start = time.time()
    os.makedirs(output_dir, exist_ok=True)
    parts = split_by_time(df)
    train, val_es, val_cal, test = parts["train"], parts["val_es"], parts["val_cal"], parts["test"]
    y_tr, y_cal, y_te = (p[TARGET].to_numpy() for p in (train, val_cal, test))
    amt_cal, amt_te = val_cal[AMOUNT_COL].to_numpy(float), test[AMOUNT_COL].to_numpy(float)
    groups_te = test[UID_COL].to_numpy()

    # --- модель B из бандла ------------------------------------------------------------------
    spec = load_spec(bundle_dir)
    feats = spec["features"]
    with open(os.path.join(bundle_dir, NATIVE_FILE), encoding="utf-8") as f:
        booster = lgb.Booster(model_str=f.read())
    s_cal, s_te = booster.predict(val_cal[feats]), booster.predict(test[feats])
    ap_cal = average_precision_score(y_cal, s_cal)
    ref = (spec.get("metrics_val_cal") or {}).get("PR-AUC")
    print(f"[B] {spec['model_version']}: {len(feats)} пр., val_cal PR-AUC {ap_cal:.4f}"
          + (f" (в бандле {ref:.4f})" if ref is not None else ""), flush=True)
    if ref is not None and abs(ap_cal - ref) > 1e-4:
        raise AssertionError("Скоры модели из бандла не совпадают с бандлом: другие данные или признаки")

    # --- 1. калибровка ---------------------------------------------------------------------------
    print("\n[1] Калибровка", flush=True)
    oof = oof_calibration(s_cal, y_cal, val_cal[DAY_COL].to_numpy())
    oof.insert(0, "split", "val_cal (кросс-фит по дням)")
    cal_rows, rel_tables, fitted = [], {}, {}
    for name, cls in CALIBRATORS.items():
        c = cls().fit(s_cal, y_cal)
        fitted[name] = c
        p_te = np.clip(c.predict(s_te), 0, 1)
        cal_rows.append({"split": "test", "method": name} | calibration_metrics(p_te, y_te))
        rel_tables[name] = reliability_table(p_te, y_te)
    calib_table = pd.concat([oof, pd.DataFrame(cal_rows)], ignore_index=True)
    calib_table.to_csv(os.path.join(output_dir, "step3_calibration.csv"), index=False)
    print(calib_table.round(5).to_string(index=False))
    if plots:
        _plot_reliability(rel_tables, os.path.join(output_dir, "reliability_test.png"))

    # --- 2. пороги -------------------------------------------------------------------------------
    print("\n[2] Пороги светофора", flush=True)
    mean_fraud_amt = float(train.loc[train[TARGET] == 1, AMOUNT_COL].mean())
    calib, thr = fit_decision_layer(s_cal, y_cal, amt_cal, val_cal[DAY_COL].to_numpy(), mean_fraud_amt,
                                    spec["model_version"])
    save_decision_layer(output_dir, calib, thr)
    chosen_cal = fitted[calib["method"]]
    print(f"  калибратор: {calib['method']}; базовые пороги: control ≥ {thr['t_control']:.4f} "
          f"(p={thr.get('p_control', float('nan')):.3f}), deny ≥ {thr['t_deny']} "
          f"(p={thr.get('p_deny')}); C_FP = {thr['costs']['c_fp']:.2f}")

    skeleton = {z: float(np.quantile(s_cal, 1 - sh)) for z, sh in SKELETON_SHARES.items()}
    sens_rows = []
    for ratio, q, deny_cap in [(r, q, d) for d in (COSTS["max_deny_share"], None)
                               for r in SENSITIVITY_FN_TO_FP for q in SENSITIVITY_SHARES]:
        c_fp = c_fp_from_ratio(mean_fraud_amt, ratio)
        r = optimize_thresholds(s_cal, y_cal, amt_cal, COSTS["c_ctrl"], c_fp, q, deny_cap)
        t_deny = r["t_deny"]
        te = threshold_loss(s_te, y_te, amt_te, r["t_control"], t_deny, COSTS["c_ctrl"], c_fp)
        sk = threshold_loss(s_te, y_te, amt_te, skeleton["control"], skeleton["deny"], COSTS["c_ctrl"], c_fp)
        sens_rows.append({
            "fn_to_fp": ratio, "c_fp": c_fp, "c_ctrl": COSTS["c_ctrl"], "max_control_share": q,
            "max_deny_share": deny_cap,
            "t_control": r["t_control"], "t_deny": t_deny,
            "p_control": float(chosen_cal.predict([r["t_control"]])[0]),
            "p_deny": float(chosen_cal.predict([t_deny])[0]) if np.isfinite(t_deny) else np.nan,
            "val_cal_control_share": r["n_control"] / r["n"], "val_cal_deny_share": r["n_deny"] / r["n"],
            **{f"test_{k}": v for k, v in te.items()},
            "test_loss_per_txn_skeleton": sk["loss_per_txn"],
            "is_base": (ratio == COSTS["fn_to_fp"] and q == COSTS["max_control_share"]
                        and deny_cap == COSTS["max_deny_share"]),
        })
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(os.path.join(output_dir, "step3_thresholds_sensitivity.csv"), index=False)
    print(sens[["fn_to_fp", "max_control_share", "max_deny_share", "p_control", "p_deny", "test_control_share",
                "test_deny_share", "test_fraud_amount_stopped", "test_loss_per_txn",
                "test_loss_per_txn_skeleton"]].round(4).to_string(index=False))
    if plots:
        _plot_thresholds(sens, os.path.join(output_dir, "thresholds_shift.png"))

    # --- 3. A / B / C / D ------------------------------------------------------------------------
    print("\n[3] Правила / ML / правила ИЛИ ML / правила как признаки", flush=True)
    th = fit_rule_thresholds(train)
    w1 = weights_dict(fit_rule_weights(apply_rules(train, th), y_tr))
    tree = RuleTree().fit(train, y_tr)
    rs = {name: rule_scores(p, th, w1, tree) for name, p in
          (("train", train), ("val_es", val_es), ("val_cal", val_cal), ("test", test))}

    t0 = time.time()
    Xd = {name: pd.concat([p[feats], rule_features(p, rs[name])], axis=1)
          for name, p in (("train", train), ("val_es", val_es), ("val_cal", val_cal), ("test", test))}
    d_cols = list(Xd["train"].columns[len(feats):])
    model_d = fit_lgbm(build_lgbm(**{"n_estimators": 8000, **(lgbm_params or {})}),
                       Xd["train"], y_tr, Xd["val_es"], val_es[TARGET].to_numpy())
    d_cal, d_te = model_d.predict_proba(Xd["val_cal"])[:, 1], model_d.predict_proba(Xd["test"])[:, 1]
    d_info = {"n_features": len(feats) + len(d_cols), "best_iteration": int(model_d.best_iteration_ or 0),
              "fit_minutes": round((time.time() - t0) / 60, 1),
              "val_cal_PR-AUC": float(average_precision_score(y_cal, d_cal))}
    print(f"  D: {d_info}", flush=True)

    rows, boot_rows, choices = [], [], {}
    # PR-AUC — свойство скора, а не очереди; у C (объединение) единого скора нет
    pr_auc_te = {"B": average_precision_score(y_te, s_te), "D": average_precision_score(y_te, d_te)}
    pr_auc_te |= {v: average_precision_score(y_te, rs["test"]["_raw"][v]) for v in ("v0", "v1", "v2")}

    for q in CONTROL_SHARES:
        # выбор версии правил и α — на val_cal
        amt_by_v = {v: alert_metrics(y_cal, amt_cal, top_share_mask(rs["val_cal"][v], q))["amount_recall"]
                    for v in ("v0", "v1", "v2")}
        a_ver = max(amt_by_v, key=amt_by_v.get)
        amt_by_alpha = {a: alert_metrics(y_cal, amt_cal, union_mask(rs["val_cal"][a_ver], s_cal, q, a))["amount_recall"]
                        for a in ALPHAS}
        alpha = max(amt_by_alpha, key=amt_by_alpha.get)
        bd_cal = {k: alert_metrics(y_cal, amt_cal, top_share_mask(s, q)) for k, s in (("B", s_cal), ("D", d_cal))}
        choices[f"{q:.0%}"] = {"A_rules_version": a_ver, "val_cal_amount_recall_by_version": amt_by_v,
                               "C_alpha": alpha, "val_cal_amount_recall_by_alpha": amt_by_alpha,
                               "val_cal_B_vs_D": {k: {m: float(v[m]) for m in ("recall", "amount_recall")}
                                                  for k, v in bd_cal.items()}}

        a_name = f"A (правила {a_ver})"
        b_name, c_name, d_name = "B (ML)", f"C (правила ИЛИ ML, α={alpha})", "D (правила как признаки)"
        b_alt = f"B (ML) при {ALT_SHARE_FACTOR:.0%}·q"
        # имя очереди -> (маска, ключ скора для PR-AUC)
        masks = {
            a_name: (top_share_mask(rs["test"][a_ver], q), a_ver),
            b_name: (top_share_mask(s_te, q), "B"),
            c_name: (union_mask(rs["test"][a_ver], s_te, q, alpha), None),
            d_name: (top_share_mask(d_te, q), "D"),
            b_alt: (top_share_mask(s_te, ALT_SHARE_FACTOR * q), "B"),
        }
        for v in ("v0", "v1", "v2"):                  # остальные версии правил — для полноты таблицы
            if v != a_ver:
                masks[f"правила {v}"] = (top_share_mask(rs["test"][v], q), v)
        for name, (m, key) in masks.items():
            rows.append({"share": q, "scheme": name, "alert_share": m.mean(), **alert_metrics(y_te, amt_te, m),
                         "PR-AUC": pr_auc_te[key] if key else np.nan})
        masks = {k: m for k, (m, _) in masks.items()}
        for x, ref_name in ((b_name, a_name), (c_name, a_name), (d_name, a_name), (d_name, b_name), (b_alt, a_name)):
            r = paired_bootstrap_masks(y_te, amt_te, masks[x], masks[ref_name], groups_te, n_boot=n_boot)
            row = {"share": q, "scheme": x, "vs": ref_name} | r
            if ref_name == a_name and x != b_alt:
                row["criterion_amount"] = bool(r["dAmtRecall_lo"] > 0 and r["dAmtRecall"] >= MIN_GAIN)
            if x == b_alt:
                row["criterion_recall_at_70pct"] = bool(r["dRecall_lo"] > 0)
            boot_rows.append(row)

    decision = pd.DataFrame(rows)
    boot = pd.DataFrame(boot_rows)
    decision.to_csv(os.path.join(output_dir, "step3_decision.csv"), index=False)
    boot.to_csv(os.path.join(output_dir, "step3_bootstrap.csv"), index=False)
    with open(os.path.join(output_dir, "step3_choices.json"), "w", encoding="utf-8") as f:
        json.dump({"choices": choices, "D": d_info, "D_rule_features": d_cols,
                   "criterion": f"ДИ Δ доли суммы > 0 и Δ ≥ {MIN_GAIN:.0%}; альтернативно полнота ML при "
                                f"{ALT_SHARE_FACTOR:.0%}·q значимо выше полноты правил при q"},
                  f, ensure_ascii=False, indent=1)
    print(decision.round(4).to_string(index=False))
    print(boot.round(4).to_string(index=False))

    # --- 4. late против early на новых клиентах ---------------------------------------------------
    late = None
    if preds_path and os.path.exists(preds_path):
        print("\n[4] Late против early на test (предсказания 04_fusion)", flush=True)
        pr = pd.read_parquet(preds_path)
        m = test[[ID_COL, UID_COL, TARGET, AMOUNT_COL]].merge(pr[pr["split"] == "test"], on=ID_COL)
        new = ~m[UID_COL].isin(set(train[UID_COL])).to_numpy()
        late_rows = []
        for seg, mask in (("все", np.ones(len(m), bool)), ("новый клиент", new), ("известный клиент", ~new)):
            sub = m[mask]
            r = paired_bootstrap(sub[TARGET], sub[AMOUNT_COL], sub["p_late"], sub["p_early"],
                                 groups=sub[UID_COL].to_numpy(), n_boot=min(n_boot, 1000))
            late_rows.append({"segment": seg, "n": int(mask.sum()),
                              "PR-AUC_early": average_precision_score(sub[TARGET], sub["p_early"]),
                              "PR-AUC_late": average_precision_score(sub[TARGET], sub["p_late"])} | r)
        late = pd.DataFrame(late_rows)
        late.to_csv(os.path.join(output_dir, "step3_late_new_clients.csv"), index=False)
        print(late.round(4).to_string(index=False))

    base = boot[(boot["share"] == COSTS["max_control_share"]) & (boot["scheme"] == "B (ML)")].iloc[0]
    verdict = (f"При {COSTS['max_control_share']:.0%} платежей на проверку ML перехватывает на "
               f"{100 * base['dAmtRecall']:+.1f} п. п. суммы фрода больше правил "
               f"[95% ДИ {100 * base['dAmtRecall_lo']:+.1f}; {100 * base['dAmtRecall_hi']:+.1f}] — критерий "
               f"достаточного прироста {'ВЫПОЛНЕН' if base['criterion_amount'] else 'НЕ выполнен'}.")
    print("\n" + verdict + f"\n[время] {round((time.time() - t_start) / 60, 1)} мин")
    return {"calibration": calib_table, "calibrator": calib, "thresholds": thr, "sensitivity": sens,
            "decision": decision, "bootstrap": boot, "choices": choices, "late": late, "verdict": verdict,
            "D": d_info}
