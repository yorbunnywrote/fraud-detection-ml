"""
Бандл модели для сервиса: всё, что нужно, чтобы оценить новый платёж так же, как при обучении.

artifacts/
  model.onnx          — модель для сервиса (решение спайка R1: reports/onnx_spike.md)
  model.txt           — та же модель в формате LightGBM (сверка, вклады признаков)
  feature_spec.json   — порядок признаков, словари категорий, типы сырых колонок, пороги, версия
  samples.jsonl       — платежи из test в формате запроса /score + метка и скор, посчитанный при обучении
  rules_v2.json       — правила v2 (дерево глубины 3 на train) для объяснения решений
  calibrator.json     — скор -> вероятность (PAV или Platt на val_cal, decision.py)
  thresholds.json     — пороги светофора: оптимизация потерь на val_cal при квоте control
  model_card.json     — паспорт бандла: окно данных, метрики, пороги, хеши файлов и списка
                        признаков, версии библиотек (model_card.py); без неё сервис не стартует

Два шага, потому что в Kaggle-ноутбуке нет интернета и onnxmltools не поставить:
  1. export_bundle(..., onnx=False) в Kaggle: model.txt, feature_spec.json, samples.jsonl;
  2. attach_onnx(bundle) локально: model.txt -> model.onnx и сверка всего пути
     «JSON-запрос -> features.py -> ONNX» со скорами, посчитанными в Kaggle;
     после неё — write_model_card (scripts/export_bundle.py --from-kaggle делает оба шага).
Локально на синтетике оба шага выполняются сразу (onnx=True).

Пороги в feature_spec.json — квантили скора на val_cal (скелет недели 1: 3% на проверку,
0.5% отклонить). Сервис берёт их, только если в бандле нет thresholds.json (старые бандлы).
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from fraudscore.config import (
    AMOUNT_COL, DAY_COL, FEATURE_SETS, HAS_IDENTITY_COL, PRODUCT_FEATURE_SET, PRODUCT_LGBM_PARAMS, ID_COL, SESS_FEATURES, TARGET, TIME_COL,
    TXN_BASE, TXN_COUNTS, TXN_MATCHES, TXN_VESTA,
)
from fraudscore.data import split_by_time
from fraudscore.decision import CALIBRATOR_FILE, THRESHOLDS_FILE, fit_decision_layer, save_decision_layer
from fraudscore.export import to_numeric_codes
from fraudscore.metrics import evaluate
from fraudscore.models import build_lgbm, fit_lgbm
from fraudscore.rules import RuleTree

SPEC_FILE = "feature_spec.json"
ONNX_FILE = "model.onnx"
NATIVE_FILE = "model.txt"
SAMPLES_FILE = "samples.jsonl"
RULES_FILE = "rules_v2.json"
BUNDLE_FILES = (NATIVE_FILE, SPEC_FILE, SAMPLES_FILE, RULES_FILE)
DECISION_FILES = (CALIBRATOR_FILE, THRESHOLDS_FILE)   # слой решений (неделя 3); в бандлах до 15.11 их нет

SKELETON_SHARES = {"control": 0.03, "deny": 0.005}   # доли val_cal выше порога


def raw_columns(features: list[str]) -> list[str]:
    """Сырые колонки платежа, из которых features.py строит признаки модели."""
    cols = [ID_COL, TIME_COL] + TXN_BASE + TXN_COUNTS + [f"D{i}" for i in range(1, 16)] + TXN_MATCHES
    if any(f in TXN_VESTA for f in features):
        cols += TXN_VESTA
    return cols + SESS_FEATURES


def _dtype_name(s: pd.Series) -> str:
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "category"
    return str(s.dtype)


def _to_python(v):
    """Значение ячейки -> JSON: NaN -> None, numpy-числа -> int/float."""
    if v is None or v is pd.NA:
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    return v


def to_request(row: pd.Series, raw_cols: list[str]) -> dict:
    """Строка таблицы -> тело запроса /score: transaction + identity (null, если сессии нет)."""
    txn = {c: _to_python(row[c]) for c in raw_cols if c not in SESS_FEATURES}
    identity = None
    if int(row[HAS_IDENTITY_COL]) == 1:
        identity = {c: _to_python(row[c]) for c in SESS_FEATURES}
    return {"transaction": txn, "identity": identity}


def export_bundle(df: pd.DataFrame, out_dir: str = "artifacts", feature_set: str = PRODUCT_FEATURE_SET,
                  lgbm_params: dict | None = None, n_samples: int = 500,
                  data_source: str = "ieee-cis", onnx: bool = True,
                  model_str: str | None = None, train_end_day: int | None = None) -> dict:
    """Обучить LightGBM на train (early stopping на val_es), выгрузить бандл в out_dir.

    df — результат baseline.prepare_dataset (признаки уже построены, строки -> category).
    onnx=False — без конвертации (Kaggle); потом attach_onnx локально.
    По умолчанию — набор и параметры продукта (решение M2, config.PRODUCT_*).
    model_str — готовая модель (текст LightGBM): бандл собирается из неё без обучения, чтобы в
    продукт шла ровно та модель, что оценивалась (бэктест, ML5). train_end_day — модель обучена
    на днях [0, train_end_day) без ранней остановки (ML2): правила v2, средний фрод и окно данных
    считаются по этим дням, val_es отдельно не выделяется.
    """
    from fraudscore.model_card import TRAINING_LIBS, data_window, library_versions, write_model_card

    if lgbm_params is None and feature_set == PRODUCT_FEATURE_SET:
        lgbm_params = PRODUCT_LGBM_PARAMS
    os.makedirs(out_dir, exist_ok=True)
    parts = split_by_time(df, verbose=False)
    bounds, roles = None, None
    if train_end_day is not None:
        parts = {"train": df[df[DAY_COL] < train_end_day], "val_cal": parts["val_cal"], "test": parts["test"]}
        bounds = {"train": (0, train_end_day)}
        roles = {"train": "обучение без ранней остановки, число деревьев по правилу бэктеста (backtest.py)"}
    train, val_cal, test = parts["train"], parts["val_cal"], parts["test"]
    feats = FEATURE_SETS[feature_set]

    if model_str is None:
        val_es = parts.get("val_es")
        if val_es is None:
            raise ValueError("train_end_day без готовой модели: обучение без ранней остановки — в backtest.py")
        model = fit_lgbm(build_lgbm(**(lgbm_params or {})),
                         train[feats], train[TARGET].values, val_es[feats], val_es[TARGET].values)
        booster = model.booster_
        n_trees = int(model.best_iteration_ or model.n_estimators)
        model_str = booster.model_to_string()
    else:
        import lightgbm as lgb
        booster = lgb.Booster(model_str=model_str)
        n_trees = int(booster.num_trees())
    _, categories = to_numeric_codes(train[feats])
    # не save_model: C++-часть LightGBM на Windows не открывает пути с кириллицей
    with open(os.path.join(out_dir, NATIVE_FILE), "w", encoding="utf-8") as f:
        f.write(model_str)

    # пороги скелета — по native-скору на val_cal (ONNX совпадает с ним до ~1e-7)
    p_cal = booster.predict(val_cal[feats])
    thresholds = {zone: float(np.quantile(p_cal, 1 - share)) for zone, share in SKELETON_SHARES.items()}
    # сетка квантилей скора на val_cal: «выше, чем у X% платежей» в объяснении
    score_quantiles = np.quantile(p_cal, np.linspace(0, 1, 1001)).tolist()
    p_test = booster.predict(test[feats])

    rules = RuleTree().fit(train, train[TARGET].values)
    with open(os.path.join(out_dir, RULES_FILE), "w", encoding="utf-8") as f:
        json.dump(rules.to_dict(), f, ensure_ascii=False)
    test_metrics = evaluate(f"LightGBM {feature_set}", "test", test[TARGET].values, p_test,
                            test[AMOUNT_COL].values)
    cal_metrics = evaluate(f"LightGBM {feature_set}", "val_cal", val_cal[TARGET].values, p_cal,
                           val_cal[AMOUNT_COL].values)

    def _clean(m: dict) -> dict:
        return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                for k, v in m.items() if k not in ("model", "split", "throughput_us_per_txn")}

    raw_cols = raw_columns(feats)
    spec = {
        "model_version": f"lgbm-{feature_set}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
                         + ("" if train_end_day is None else f"-d{train_end_day}"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": data_source,
        "feature_set": feature_set,
        "n_trees": n_trees,
        "features": feats,
        "categories": {c: [str(v) for v in vals] for c, vals in categories.items()},
        "raw_columns": raw_cols,
        "raw_dtypes": {c: _dtype_name(df[c]) for c in raw_cols},
        "thresholds": thresholds,
        "threshold_shares": SKELETON_SHARES,
        "score_quantiles_val_cal": score_quantiles,
        "metrics_val_cal": _clean(cal_metrics),   # для сверки с выбором модели (04_fusion)
        "metrics_test": _clean(test_metrics),
        "onnx_vs_training_max_abs_diff": None,
        # для model_card.json: окно данных и версии библиотек среды обучения (Kaggle)
        "data_window": data_window(parts, DAY_COL, TARGET, HAS_IDENTITY_COL, bounds, roles),
        "train_window": None if train_end_day is None else {
            "days": [0, train_end_day], "early_stopping": False,
            "assumption": f"метки фрода за дни до {train_end_day} известны к началу работы модели (день 150)"},
        "training_env": library_versions(TRAINING_LIBS),
    }
    with open(os.path.join(out_dir, SPEC_FILE), "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=1)

    # слой решений: калибратор и пороги светофора на val_cal (decision.py)
    mean_fraud_amt = float(train.loc[train[TARGET] == 1, AMOUNT_COL].mean())
    calib, thr = fit_decision_layer(p_cal, val_cal[TARGET].values, val_cal[AMOUNT_COL].values,
                                    val_cal[DAY_COL].values, mean_fraud_amt, spec["model_version"])
    save_decision_layer(out_dir, calib, thr)

    pos = test.index.get_indexer(test.sample(min(n_samples, len(test)), random_state=0).index)
    pos = pos[np.argsort(test[TIME_COL].to_numpy()[pos], kind="stable")]
    with open(os.path.join(out_dir, SAMPLES_FILE), "w", encoding="utf-8") as f:
        for i in pos:
            row = test.iloc[i]
            req = to_request(row, raw_cols)
            # для демо и сверки; сервис эти поля не читает
            req["label"] = int(row[TARGET])
            req["score_training"] = float(p_test[i])
            f.write(json.dumps(req, ensure_ascii=False) + "\n")

    print(f"[INFO] Бандл {spec['model_version']} -> {out_dir}: {len(feats)} признаков, "
          f"{spec['n_trees']} деревьев, val_cal PR-AUC {cal_metrics['PR-AUC']:.4f}, "
          f"test PR-AUC {test_metrics['PR-AUC']:.3f}, "
          f"пороги control {thresholds['control']:.4f} / deny {thresholds['deny']:.4f}")
    if onnx:
        attach_onnx(out_dir)
        write_model_card(out_dir)
    return load_spec(out_dir)


def attach_onnx(bundle_dir: str) -> float:
    """model.txt -> model.onnx и сверка полного пути сервиса со скорами из обучения.

    Платежи из samples.jsonl проходят тот же путь, что запрос к /score (JSON -> features.py ->
    коды категорий из spec -> ONNX), и сравниваются со score_training, который посчитал native
    LightGBM на таблице обучения. Расхождение пишется в spec; больше 1e-4 — ошибка.
    """
    import lightgbm as lgb

    from fraudscore.export import lgbm_to_onnx
    from fraudscore.serving import Scorer

    spec = load_spec(bundle_dir)
    with open(os.path.join(bundle_dir, NATIVE_FILE), encoding="utf-8") as f:
        booster = lgb.Booster(model_str=f.read())
    onnx_model = lgbm_to_onnx(booster, len(spec["features"]))
    with open(os.path.join(bundle_dir, ONNX_FILE), "wb") as f:
        f.write(onnx_model.SerializeToString())

    samples = load_samples(bundle_dir)
    scored = Scorer(bundle_dir, verify=False).score(samples)   # карточки ещё нет: её пишут после сверки
    diff = float(np.max(np.abs([s["score_training"] - r["score"] for s, r in zip(samples, scored)])))
    spec["onnx_vs_training_max_abs_diff"] = diff
    with open(os.path.join(bundle_dir, SPEC_FILE), "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=1)
    print(f"[INFO] ONNX -> {bundle_dir}; сервис против обучения на {len(samples)} платежах: "
          f"max |diff| = {diff:.1e}")
    if diff > 1e-4:
        raise AssertionError(f"Скоры сервиса расходятся со скорами обучения: {diff}")
    return diff


def load_spec(bundle_dir: str) -> dict:
    with open(os.path.join(bundle_dir, SPEC_FILE), encoding="utf-8") as f:
        return json.load(f)


def load_samples(bundle_dir: str) -> list[dict]:
    with open(os.path.join(bundle_dir, SAMPLES_FILE), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
