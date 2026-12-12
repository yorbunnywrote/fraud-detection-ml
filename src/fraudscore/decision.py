"""
Слой решений поверх скора модели: калибровка и светофор (allow / control / deny).

  calibrator.json — скор -> вероятность фрода (своя PAV или Platt, numpy_impl.isotonic);
  thresholds.json — пороги по СЫРОМУ скору (своя оптимизация, numpy_impl.thresholds)
                    и те же пороги в виде вероятностей — для экрана аналитика.

Обе части учатся на val_cal. Калибратор выбирается заранее записанным правилом: метод
с наименьшим Brier при кросс-фите по блокам дней val_cal (на тех же платежах, на которых
калибратор учится, сравнивать нечестно: PAV там всегда выиграет).

Пороги ставятся по сырому скору, а не по вероятности: калибровка монотонна и порядок
платежей не меняет, а у PAV много одинаковых значений (ступеньки), и порог по ним
был бы грубее.

Файлы привязаны к model_version: сервис отказывается работать, если калибратор или пороги
посчитаны для другой модели.
"""

import json
import os

import numpy as np
import pandas as pd

from fraudscore.config import COSTS
from fraudscore.numpy_impl.isotonic import CALIBRATORS, calibrator_from_dict
from fraudscore.numpy_impl.thresholds import optimize_thresholds, threshold_loss

CALIBRATOR_FILE = "calibrator.json"
THRESHOLDS_FILE = "thresholds.json"
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Метрики калибровки
# ---------------------------------------------------------------------------
def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_table(p, y, n_bins: int = 15) -> pd.DataFrame:
    """Бины равной численности по предсказанию: средняя вероятность против доли фрода."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p, kind="mergesort")
    rows = []
    for idx in np.array_split(order, n_bins):
        rows.append({"p_mean": p[idx].mean(), "fraud_rate": y[idx].mean(), "n": len(idx)})
    return pd.DataFrame(rows)


def ece(p, y, n_bins: int = 15) -> float:
    """Expected calibration error: взвешенное |средняя вероятность − доля фрода| по бинам."""
    t = reliability_table(p, y, n_bins)
    return float((t["n"] * (t["p_mean"] - t["fraud_rate"]).abs()).sum() / t["n"].sum())


def calibration_metrics(p, y) -> dict:
    return {"Brier": brier(p, y), "LogLoss": log_loss(p, y), "ECE": ece(p, y),
            "p_mean": float(np.mean(p)), "fraud_rate": float(np.mean(y))}


# ---------------------------------------------------------------------------
# Выбор калибратора
# ---------------------------------------------------------------------------
def oof_calibration(score, y, days, methods=tuple(CALIBRATORS)) -> pd.DataFrame:
    """Кросс-фит по блокам дней: каждый блок калибруется на остальных. Строка на метод."""
    score, y, days = np.asarray(score, float), np.asarray(y), np.asarray(days)
    blocks = [b for b in np.array_split(np.unique(days), N_FOLDS) if len(b)]
    rows = []
    for name in methods:
        oof = np.empty(len(y))
        for b in blocks:
            hold = np.isin(days, b)
            oof[hold] = CALIBRATORS[name]().fit(score[~hold], y[~hold]).predict(score[hold])
        rows.append({"method": name} | calibration_metrics(oof, y))
    return pd.DataFrame(rows)


def choose_calibrator(score, y, days) -> tuple[str, pd.DataFrame]:
    table = oof_calibration(score, y, days)
    return table.loc[table["Brier"].idxmin(), "method"], table


# ---------------------------------------------------------------------------
# Пороги
# ---------------------------------------------------------------------------
def c_fp_from_ratio(mean_fraud_amount: float, fn_to_fp: float) -> float:
    return float(mean_fraud_amount) / float(fn_to_fp)


def fit_thresholds(score, y, amount, mean_fraud_amount: float, calibrator=None,
                   costs: dict | None = None) -> dict:
    costs = {**COSTS, **(costs or {})}
    c_fp = c_fp_from_ratio(mean_fraud_amount, costs["fn_to_fp"])
    r = optimize_thresholds(score, y, amount, costs["c_ctrl"], c_fp, costs["max_control_share"],
                            costs.get("max_deny_share"))
    fit_stats = threshold_loss(score, y, amount, r["t_control"], r["t_deny"], costs["c_ctrl"], c_fp)
    out = {
        "t_control": r["t_control"],
        "t_deny": None if np.isinf(r["t_deny"]) else r["t_deny"],   # None — зоны deny нет
        "costs": {"c_ctrl": costs["c_ctrl"], "c_fp": c_fp, "fn_to_fp": costs["fn_to_fp"],
                  "c_fn": "сумма платежа", "mean_fraud_amount_train": float(mean_fraud_amount)},
        "max_control_share": costs["max_control_share"],
        "max_deny_share": costs.get("max_deny_share"),
        "val_cal": fit_stats,
    }
    if calibrator is not None:
        out["p_control"] = float(calibrator.predict([r["t_control"]])[0])
        out["p_deny"] = None if out["t_deny"] is None else float(calibrator.predict([r["t_deny"]])[0])
    return out


# ---------------------------------------------------------------------------
# Сборка слоя решений для бандла
# ---------------------------------------------------------------------------
def fit_decision_layer(score_cal, y_cal, amount_cal, days_cal, mean_fraud_amount: float,
                       model_version: str, costs: dict | None = None) -> tuple[dict, dict]:
    """-> (calibrator.json, thresholds.json) для модели model_version."""
    method, table = choose_calibrator(score_cal, y_cal, days_cal)
    calibrator = CALIBRATORS[method]().fit(score_cal, y_cal)
    calib = calibrator.to_dict() | {
        "model_version": model_version, "fit_on": "val_cal",
        "choice_rule": "наименьший Brier при кросс-фите по блокам дней val_cal",
        "oof_val_cal": table.round(6).to_dict(orient="records"),
    }
    thr = fit_thresholds(score_cal, y_cal, amount_cal, mean_fraud_amount, calibrator, costs)
    thr |= {"model_version": model_version, "fit_on": "val_cal", "score": "сырой скор модели"}
    return calib, thr


def save_decision_layer(out_dir: str, calib: dict, thr: dict) -> None:
    for name, obj in ((CALIBRATOR_FILE, calib), (THRESHOLDS_FILE, thr)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)


def attach_policy(bundle_dir: str, policy: dict) -> None:
    """Политика очереди ML1 (fraudscore.policy) -> поле policy в thresholds.json той же модели.

    После записи thresholds.json изменился, и карточку модели нужно пересобрать
    (scripts/export_bundle.py --card), иначе сервис не стартует.
    """
    path = os.path.join(bundle_dir, THRESHOLDS_FILE)
    with open(path, encoding="utf-8") as f:
        thr = json.load(f)
    if policy.get("model_version") != thr.get("model_version"):
        raise ValueError(f"Политика посчитана для модели {policy.get('model_version')}, "
                         f"а пороги — для {thr.get('model_version')}")
    thr["policy"] = policy
    with open(path, "w", encoding="utf-8") as f:
        json.dump(thr, f, ensure_ascii=False, indent=1)


class DecisionLayer:
    """Загруженные calibrator.json и thresholds.json (для сервиса)."""

    def __init__(self, bundle_dir: str, model_version: str):
        with open(os.path.join(bundle_dir, CALIBRATOR_FILE), encoding="utf-8") as f:
            self.calib_info = json.load(f)
        with open(os.path.join(bundle_dir, THRESHOLDS_FILE), encoding="utf-8") as f:
            self.thr_info = json.load(f)
        for name, info in ((CALIBRATOR_FILE, self.calib_info), (THRESHOLDS_FILE, self.thr_info)):
            if info.get("model_version") != model_version:
                raise ValueError(f"{name} посчитан для модели {info.get('model_version')}, "
                                 f"а в бандле {model_version}: слой решений не согласован с моделью")
        self.calibrator = calibrator_from_dict(self.calib_info)
        t_deny = self.thr_info["t_deny"]
        self.thresholds = {"control": float(self.thr_info["t_control"]),
                           "deny": float("inf") if t_deny is None else float(t_deny)}
        # ML1: control по приоритету «вероятность × сумма^λ» (fraudscore.policy); нет поля — по скору
        pol = self.thr_info.get("policy")
        if pol is not None and pol.get("model_version") != model_version:
            raise ValueError(f"Политика очереди посчитана для модели {pol.get('model_version')}, "
                             f"а в бандле {model_version}: слой решений не согласован с моделью")
        self.policy = None if pol is None else {"lambda": float(pol["lambda"]),
                                                "t_priority": float(pol["t_priority"])}

    @staticmethod
    def exists(bundle_dir: str) -> bool:
        return all(os.path.exists(os.path.join(bundle_dir, f)) for f in (CALIBRATOR_FILE, THRESHOLDS_FILE))

    def probability(self, score) -> np.ndarray:
        return np.clip(self.calibrator.predict(score), 0.0, 1.0)
