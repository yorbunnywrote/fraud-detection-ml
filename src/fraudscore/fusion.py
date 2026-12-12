"""
Неделя 2, часть 2: окончательный выбор признаков и схема fusion.

Протокол (зафиксирован до запуска; test для выбора не открывается):
  1. Перезапуск вариантов абляции с лимитом 8 000 деревьев (в абляции три больших варианта
     упёрлись в 3 000). Шаг обучения тот же — 0.03, ранняя остановка на val_es, оценка на val_cal.
     Варианты: ядро D{i}n, + история, + V* все, всё (V* отобр.), всё (V* все).
     Вариант «без первого месяца» не повторяем: решение «первый месяц оставляем» принято
     на двух одинаково недообученных моделях, и перезапуск его не изменит.
  2. Парный бутстреп по клиентам (uid) на val_cal: Δ PR-AUC и Δ доли суммы @3% каждого варианта
     к лучшему по PR-AUC. ПРАВИЛО ВЫБОРА: самый компактный вариант, у которого 95% ДИ обеих разниц
     с лучшим содержит 0 (статистически не хуже лучшего). Меньше признаков — проще сервис.
  3. Fusion на выбранном наборе F:
       txn-only  — LightGBM на признаках платежа (F без сессионных), все платежи;
       sess-only — LightGBM на признаках сессии, только платежи с сессией (~24%);
       early     — один LightGBM на всём F (это и есть модель из шага 1);
       late      — мета-модель (своя NumpyLogisticRegression) поверх логитов txn и sess
                   + флаг наличия сессии. Учится на val_cal, поэтому её оценка на val_cal —
                   кросс-фит по блокам дней (мета-модель не видит дни, на которых оценивается).
     Срезы: с сессией / без, известный клиент (uid есть в train) / новый.

Результаты (OUTPUT_DIR): step2_rerun.csv, step2_bootstrap.csv, step2_selection.json,
step2_fusion.csv, late_fusion_meta.json; предсказания val_cal и test — preds/step2_preds.parquet
(для недели 3; из Kaggle не скачиваются).
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraudscore.ablation import BASE, select_vesta
from fraudscore.config import (
    AMOUNT_COL, DAY_COL, HAS_IDENTITY_COL, HISTORY_FEATURES, ID_COL, OUTPUT_DIR, SESS_FEATURES,
    STRING_FEATURES, TARGET, TIME_FEATURES, TXN_TIMEDELTAS, TXN_VESTA, UID_COL,
)
from fraudscore.data import split_by_time
from fraudscore.metrics import alert_metrics, evaluate, paired_bootstrap, top_share_mask
from fraudscore.models import build_lgbm, fit_lgbm
from fraudscore.numpy_impl import NumpyLogisticRegression

N_ESTIMATORS = 8000
PATIENCE = 100
SHARE = 0.03
N_BOOT = 1000
META_FOLDS = 5

# Строковые группы, которые выводятся из данных сессии (DeviceInfo, id_30, id_31)
SESSION_DERIVED = ["device_brand", "os_family", "browser_family"]


def variants(v_reduced: list[str]) -> dict[str, list[str]]:
    core = BASE + TXN_TIMEDELTAS
    extras = TIME_FEATURES + STRING_FEATURES + HISTORY_FEATURES
    return {
        "ядро D{i}n": core,
        "ядро + история": core + HISTORY_FEATURES,
        "ядро + V* все": core + TXN_VESTA,
        "всё, V* отобр.": core + extras + v_reduced,
        "всё, V* все": core + extras + TXN_VESTA,
    }


def split_txn_sess(features: list[str]) -> tuple[list[str], list[str]]:
    sess = [c for c in features if c in SESS_FEATURES or c in SESSION_DERIVED]
    txn = [c for c in features if c not in sess and c != HAS_IDENTITY_COL]
    return txn, sess


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def meta_features(p_txn: np.ndarray, p_sess: np.ndarray, has_id: np.ndarray) -> np.ndarray:
    """Вход мета-модели: логит txn, флаг сессии, логит sess (0 без сессии) и логит txn × флаг —
    чтобы вес модели платежа мог быть разным для платежей с сессией и без неё."""
    has_id = has_id.astype(float)
    z_t = _logit(p_txn)
    z_s = np.where(has_id == 1, _logit(np.nan_to_num(p_sess, nan=0.5)), 0.0)
    return np.column_stack([z_t, has_id, z_s, z_t * has_id])


META_NAMES = ["logit_txn", "has_identity", "logit_sess", "logit_txn*has_identity"]


def day_folds(days: np.ndarray, k: int = META_FOLDS) -> list[np.ndarray]:
    """Маски фолдов: непрерывные блоки дней (соседние дни зависимы, поэтому не случайное деление)."""
    blocks = np.array_split(np.unique(days), k)
    return [np.isin(days, b) for b in blocks if len(b)]


def late_fusion_oof(X_meta: np.ndarray, y: np.ndarray, days: np.ndarray, C: float = 1.0) -> np.ndarray:
    """Out-of-fold скор мета-модели на val_cal: каждый блок дней скорится моделью,
    обученной на остальных блоках."""
    oof = np.full(len(y), np.nan)
    for fold in day_folds(days):
        m = NumpyLogisticRegression(C=C, solver="newton").fit(X_meta[~fold], y[~fold])
        oof[fold] = m.predict_proba(X_meta[fold])[:, 1]
    return oof


def _fit(name, feats, train, val_es, lgbm_params):
    t0 = time.time()
    params = {"n_estimators": N_ESTIMATORS, **(lgbm_params or {})}
    model = fit_lgbm(build_lgbm(**params), train[feats], train[TARGET].values,
                     val_es[feats], val_es[TARGET].values, patience=PATIENCE)
    info = {"n_features": len(feats), "n_train": len(train), "best_iteration": model.best_iteration_,
            "hit_limit": bool(model.best_iteration_ > params["n_estimators"] - PATIENCE),
            "fit_minutes": round((time.time() - t0) / 60, 1)}
    print(f"  {name:<28} {len(feats):>4} пр. | деревьев {model.best_iteration_:>5} | "
          f"{info['fit_minutes']} мин{' | УПОР В ЛИМИТ' if info['hit_limit'] else ''}", flush=True)
    return model, info


def _proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def select_variant(rerun: pd.DataFrame, boot: pd.DataFrame) -> str:
    """Правило из протокола: самый компактный вариант, не хуже лучшего по обоим ДИ."""
    amt_hi = f"dAmtRecall@{SHARE:.0%}_hi"
    ok = boot[(boot["dPR-AUC_hi"] >= 0) & (boot[amt_hi] >= 0)]["model"]
    cand = rerun[rerun["model"].isin(ok)].sort_values(["n_features", "PR-AUC"], ascending=[True, False])
    return cand["model"].iloc[0]


def segment_rows(scheme: str, part: pd.DataFrame, score: np.ndarray, train_uids: set,
                 global_threshold: bool = True) -> list[dict]:
    """Метрики по срезам. Порог — top-3% по всей выборке (как в продукте);
    у sess-only общего порога нет (скор есть не у всех), поэтому только PR-AUC."""
    y, amt = part[TARGET].values, part[AMOUNT_COL].values
    has_score = ~np.isnan(score)
    alert = top_share_mask(np.nan_to_num(score, nan=-1.0), SHARE) if global_threshold else None
    known = part[UID_COL].isin(train_uids).values
    segs = {"все": np.ones(len(part), bool),
            "с сессией": part[HAS_IDENTITY_COL].values == 1, "без сессии": part[HAS_IDENTITY_COL].values == 0,
            "известный клиент": known, "новый клиент": ~known}
    rows = []
    for name, seg in segs.items():
        seg = seg & has_score
        if seg.sum() == 0:
            continue
        ys = y[seg]
        row = {"scheme": scheme, "segment": name, "n": int(seg.sum()), "fraud_rate": ys.mean(),
               "PR-AUC": average_precision_score(ys, score[seg]) if 0 < ys.sum() < len(ys) else np.nan}
        if alert is not None:
            m = alert_metrics(ys, amt[seg], alert[seg])
            row |= {"alert_share": alert[seg].mean(), f"Recall@{SHARE:.0%}ctrl": m["recall"],
                    f"AmtRecall@{SHARE:.0%}ctrl": m["amount_recall"], f"Prec@{SHARE:.0%}ctrl": m["precision"]}
        rows.append(row)
    return rows


def run_fusion(df: pd.DataFrame, output_dir: str = OUTPUT_DIR, lgbm_params: dict | None = None,
               n_boot: int = N_BOOT, only: list[str] | None = None) -> dict:
    """only — подмножество вариантов шага 1 (для быстрых тестов)."""
    os.makedirs(output_dir, exist_ok=True)
    parts = split_by_time(df)
    train, val_es, val_cal, test = parts["train"], parts["val_es"], parts["val_cal"], parts["test"]
    y_cal, amt_cal = val_cal[TARGET].values, val_cal[AMOUNT_COL].values
    train_uids = set(train[UID_COL])
    preds = {"val_cal": {}, "test": {}}

    # --- 1. перезапуск вариантов ------------------------------------------------------------
    var = variants(select_vesta(train))
    if only:
        var = {k: v for k, v in var.items() if k in only}
    print(f"\n[1] Перезапуск вариантов (лимит {N_ESTIMATORS} деревьев)", flush=True)
    rows = []
    for name, feats in var.items():
        model, info = _fit(name, feats, train, val_es, lgbm_params)
        p_cal = _proba(model, val_cal[feats])
        preds["val_cal"][name], preds["test"][name] = p_cal, _proba(model, test[feats])
        res = evaluate(name, "val_cal", y_cal, p_cal, amt_cal)
        res.pop("throughput_us_per_txn", None)
        rows.append(res | info)
    rerun = pd.DataFrame(rows)
    rerun.to_csv(os.path.join(output_dir, "step2_rerun.csv"), index=False)

    # --- 2. парный бутстреп к лучшему ---------------------------------------------------------
    best = rerun.loc[rerun["PR-AUC"].idxmax(), "model"]
    print(f"\n[2] Парный бутстреп по клиентам к лучшему ({best}), {n_boot} повторов", flush=True)
    boot_rows = []
    for name in var:
        r = paired_bootstrap(y_cal, amt_cal, preds["val_cal"][name], preds["val_cal"][best],
                             groups=val_cal[UID_COL].values, share=SHARE, n_boot=n_boot)
        boot_rows.append({"model": name, "vs": best} | r)
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(os.path.join(output_dir, "step2_bootstrap.csv"), index=False)
    chosen = select_variant(rerun, boot)
    features = var[chosen]
    txn_cols, sess_cols = split_txn_sess(features)
    selection = {"best_by_pr_auc": best, "chosen": chosen, "rule": "самый компактный вариант, у которого "
                 "95% ДИ Δ PR-AUC и Δ доли суммы @3% к лучшему содержат 0",
                 "n_features": len(features), "n_txn": len(txn_cols), "n_sess": len(sess_cols),
                 "features": features}
    with open(os.path.join(output_dir, "step2_selection.json"), "w", encoding="utf-8") as f:
        json.dump(selection, f, ensure_ascii=False, indent=1)
    print(f"  -> выбран: {chosen} ({len(features)} пр.: платёж {len(txn_cols)}, сессия {len(sess_cols)})")

    # --- 3. fusion ------------------------------------------------------------------------------
    print("\n[3] Fusion", flush=True)
    model_t, info_t = _fit("txn-only", txn_cols, train, val_es, lgbm_params)
    sess_mask = {k: p[HAS_IDENTITY_COL].values == 1 for k, p in parts.items()}
    model_s, info_s = _fit("sess-only (только с сессией)", sess_cols, train[sess_mask["train"]],
                           val_es[sess_mask["val_es"]], lgbm_params)

    def sess_scores(part_name, part):
        out = np.full(len(part), np.nan)
        m = sess_mask[part_name]
        if m.any():
            out[m] = _proba(model_s, part.loc[m, sess_cols])
        return out

    for part_name, part in (("val_cal", val_cal), ("test", test)):
        preds[part_name]["txn-only"] = _proba(model_t, part[txn_cols])
        preds[part_name]["sess-only"] = sess_scores(part_name, part)
        preds[part_name]["early"] = preds[part_name][chosen]

    has_cal = val_cal[HAS_IDENTITY_COL].values
    X_cal = meta_features(preds["val_cal"]["txn-only"], preds["val_cal"]["sess-only"], has_cal)
    preds["val_cal"]["late"] = late_fusion_oof(X_cal, y_cal, val_cal[DAY_COL].values)
    meta = NumpyLogisticRegression(C=1.0, solver="newton").fit(X_cal, y_cal)
    X_te = meta_features(preds["test"]["txn-only"], preds["test"]["sess-only"], test[HAS_IDENTITY_COL].values)
    preds["test"]["late"] = meta.predict_proba(X_te)[:, 1]
    meta_info = {"inputs": META_NAMES, "coef": meta.coef_.ravel().tolist(),
                 "intercept": float(meta.intercept_[0]), "C": 1.0, "fit_on": "val_cal",
                 "converged": meta.converged_, "n_iter": meta.n_iter_}
    with open(os.path.join(output_dir, "late_fusion_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_info, f, ensure_ascii=False, indent=1)
    print("  мета-модель: " + ", ".join(f"{n} {c:+.3f}" for n, c in zip(META_NAMES, meta_info["coef"])))

    fusion_rows = []
    for scheme in ("txn-only", "sess-only", "early", "late"):
        fusion_rows += segment_rows(scheme, val_cal, preds["val_cal"][scheme], train_uids,
                                    global_threshold=scheme != "sess-only")
    fusion = pd.DataFrame(fusion_rows)
    fusion.insert(0, "split", "val_cal")
    fusion.to_csv(os.path.join(output_dir, "step2_fusion.csv"), index=False)

    # парные интервалы схем к early — на всех платежах val_cal
    fb = [{"model": s, "vs": "early"} | paired_bootstrap(
              y_cal, amt_cal, preds["val_cal"][s], preds["val_cal"]["early"],
              groups=val_cal[UID_COL].values, share=SHARE, n_boot=n_boot)
          for s in ("txn-only", "late")]
    boot = pd.concat([boot, pd.DataFrame(fb)], ignore_index=True)
    boot.to_csv(os.path.join(output_dir, "step2_bootstrap.csv"), index=False)

    # --- предсказания для недели 3 ---------------------------------------------------------------
    pred_dir = os.path.join(output_dir, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    frames = []
    for part_name, part in (("val_cal", val_cal), ("test", test)):
        frames.append(pd.DataFrame({ID_COL: part[ID_COL].values, "split": part_name,
                                    **{f"p_{k}": v for k, v in preds[part_name].items()}}))
    pd.concat(frames, ignore_index=True).to_parquet(os.path.join(pred_dir, "step2_preds.parquet"), index=False)

    fit_info = pd.DataFrame([{"model": "txn-only"} | info_t, {"model": "sess-only"} | info_s])
    fit_info.to_csv(os.path.join(output_dir, "step2_fusion_fit.csv"), index=False)
    print("\n" + rerun[["model", "n_features", "PR-AUC", f"Recall@{SHARE:.0%}ctrl", f"AmtRecall@{SHARE:.0%}ctrl",
                        "best_iteration", "hit_limit", "fit_minutes"]].round(4).to_string(index=False))
    print("\n" + boot.round(4).to_string(index=False))
    print("\n" + fusion.round(4).to_string(index=False))
    return {"rerun": rerun, "bootstrap": boot, "selection": selection, "fusion": fusion,
            "meta": meta_info, "fit_info": fit_info}
