"""
Неделя 2: абляция признаков — что даёт каждый блок.

Протокол (зафиксирован до запуска):
  - обучение на train, ранняя остановка на val_es, ОЦЕНКА НА val_cal. Test не открывается:
    выбор признаков по test был бы подгонкой под финальную проверку;
  - параметры LightGBM одинаковые во всех вариантах (models.build_lgbm), меняются только признаки;
  - главная метрика выбора — PR-AUC на val_cal; рядом полнота и доля суммы при 3% на проверку.

Варианты:
  1. Признаки D: без D / сырые / D{i}n как в baseline / оба. EDA не подтвердил нормализацию,
     поэтому решает эксперимент. Лучший вариант D становится ядром для следующих шагов.
  2. От ядра по одному блоку: + время, + строки, + история клиента, + V* отобранные, + V* все.
  3. Всё вместе (ядро + время + строки + история + V* отобранные) и то же без первого месяца
     обучения (EDA: первый месяц — сезонный пик с другим профилем фрода).

Результаты: OUTPUT_DIR/step2_ablation.csv, OUTPUT_DIR/v_reduced.json (список отобранных V*).
"""

import json
import os
import time

import pandas as pd

from fraudscore.config import (
    AMOUNT_COL, D_BOTH, D_RAW, DAY_COL, HAS_IDENTITY_COL, HISTORY_FEATURES, OUTPUT_DIR,
    SESS_FEATURES, STRING_FEATURES, TARGET, TIME_FEATURES, TXN_BASE, TXN_COUNTS, TXN_MATCHES,
    TXN_TIMEDELTAS, TXN_VESTA,
)
from fraudscore.data import split_by_time
from fraudscore.metrics import evaluate
from fraudscore.models import build_lgbm, fit_lgbm, timed_predict

BASE = TXN_BASE + TXN_COUNTS + TXN_MATCHES + SESS_FEATURES + [HAS_IDENTITY_COL]
D_VARIANTS = {"без D": [], "D сырые": D_RAW, "D{i}n (baseline)": TXN_TIMEDELTAS, "D оба": D_BOTH}
FIRST_MONTH_DAYS = 30


def select_vesta(train: pd.DataFrame, threshold: float = 0.75, sample: int = 100_000,
                 seed: int = 0) -> list[str]:
    """Отбор V*: группы колонок с одинаковым числом пропусков (Vesta заполняла их блоками),
    внутри группы жадно оставляем колонку, если |corr| с уже оставленными <= threshold.
    Считается только по train."""
    cols = [c for c in TXN_VESTA if c in train.columns]
    sub = train[cols].sample(min(sample, len(train)), random_state=seed)
    n_nan = sub.isna().sum()
    keep = []
    for _, group in n_nan.groupby(n_nan):
        names = list(group.index)
        corr = sub[names].corr().abs()
        kept = []
        for c in names:
            if all(not (corr.loc[c, k] > threshold) for k in kept):   # NaN-корреляция не мешает
                kept.append(c)
        keep += kept
    return sorted(keep, key=lambda c: int(c[1:]))


def _run(name: str, feats: list[str], train, val_es, val_cal, lgbm_params) -> dict:
    t0 = time.time()
    model = fit_lgbm(build_lgbm(**(lgbm_params or {})), train[feats], train[TARGET].values,
                     val_es[feats], val_es[TARGET].values)
    p, _ = timed_predict(model, val_cal[feats])
    res = evaluate(name, "val_cal", val_cal[TARGET].values, p, val_cal[AMOUNT_COL].values)
    res.pop("throughput_us_per_txn", None)
    res.update({"n_features": len(feats), "n_train": len(train), "best_iteration": model.best_iteration_,
                "fit_minutes": round((time.time() - t0) / 60, 1)})
    print(f"  {name:<45} PR-AUC {res['PR-AUC']:.4f} | Recall@3% {res['Recall@3%ctrl']:.3f} | "
          f"{len(feats)} пр. | {res['fit_minutes']} мин")
    return res


def run_ablation(df: pd.DataFrame, output_dir: str = OUTPUT_DIR, lgbm_params: dict | None = None,
                 with_full_v: bool = True) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    parts = split_by_time(df)
    train, val_es, val_cal = parts["train"], parts["val_es"], parts["val_cal"]
    rows = []

    print("\n[1] Признаки D")
    for name, d_cols in D_VARIANTS.items():
        rows.append(_run(f"ядро: {name}", BASE + d_cols, train, val_es, val_cal, lgbm_params) | {"block": "D"})
    best_d = max((r for r in rows if r["block"] == "D"), key=lambda r: r["PR-AUC"])
    d_name = best_d["model"].removeprefix("ядро: ")
    core = BASE + D_VARIANTS[d_name]
    print(f"  -> ядро дальше: {d_name}")

    v_reduced = select_vesta(train)
    with open(os.path.join(output_dir, "v_reduced.json"), "w", encoding="utf-8") as f:
        json.dump({"threshold": 0.75, "n": len(v_reduced), "columns": v_reduced}, f, ensure_ascii=False)
    print(f"\n[2] Блоки к ядру (V* отобрано {len(v_reduced)} из {len(TXN_VESTA)})")
    blocks = {"+ время": TIME_FEATURES, "+ строки": STRING_FEATURES, "+ история клиента": HISTORY_FEATURES,
              "+ V* отобранные": v_reduced}
    if with_full_v:
        blocks["+ V* все"] = TXN_VESTA
    for name, cols in blocks.items():
        rows.append(_run(name, core + cols, train, val_es, val_cal, lgbm_params) | {"block": "блок"})

    print("\n[3] Всё вместе")
    everything = core + TIME_FEATURES + STRING_FEATURES + HISTORY_FEATURES + v_reduced
    rows.append(_run("всё (ядро+время+строки+история+V* отобр.)", everything, train, val_es, val_cal,
                     lgbm_params) | {"block": "всё"})
    late = train[train[DAY_COL] >= FIRST_MONTH_DAYS]
    rows.append(_run(f"всё, обучение без первых {FIRST_MONTH_DAYS} дней", everything, late, val_es, val_cal,
                     lgbm_params) | {"block": "всё"})

    out = pd.DataFrame(rows)
    ref = out.loc[out["model"] == f"ядро: {d_name}", "PR-AUC"].iloc[0]
    out["dPR-AUC_vs_core"] = out["PR-AUC"] - ref
    out.to_csv(os.path.join(output_dir, "step2_ablation.csv"), index=False)
    print(out[["model", "n_features", "PR-AUC", "dPR-AUC_vs_core", "Recall@3%ctrl",
               "AmtRecall@3%ctrl", "best_iteration", "fit_minutes"]].round(4).to_string(index=False))
    return out
