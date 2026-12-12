"""
Калибровка скора модели: своя изотоническая регрессия (PAV) и Platt scaling на NumPy.

Скор LightGBM ранжирует хорошо, но как вероятность он смещён: модель учится на train, а доля
фрода и профиль платежей дрейфуют во времени. Калибратор учится на val_cal (после обучения
и ранней остановки) и переводит скор в вероятность фрода.

PAV (pool adjacent violators). Ищем неубывающую функцию f(score), минимизирующую
    Σ w_i (y_i − f(x_i))².
Решение кусочно-постоянное: идём по точкам в порядке роста скора и держим стек блоков
(сумма w·y, сумма w); если среднее последнего блока меньше среднего предыдущего (нарушение
монотонности), блоки сливаются, и проверка повторяется. Каждая точка входит в стек и
сливается не больше одного раза, поэтому O(n) после сортировки.
Предсказание между узлами — линейная интерполяция, за краями — значения на краях
(так же, как sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")).

Platt: p = σ(a·logit(score) + b) — логистическая регрессия с одним признаком
(своя NumpyLogisticRegression, почти без регуляризации).
"""

import numpy as np

from fraudscore.numpy_impl.logreg import NumpyLogisticRegression


def pav(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Изотоническая (неубывающая) аппроксимация последовательности y с весами w."""
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    sums, weights, sizes = [], [], []          # стек блоков
    for yi, wi in zip(y, w):
        sums.append(yi * wi)
        weights.append(wi)
        sizes.append(1)
        while len(sums) > 1 and sums[-2] * weights[-1] > sums[-1] * weights[-2]:   # mean[-2] > mean[-1]
            s, ww, n = sums.pop(), weights.pop(), sizes.pop()
            sums[-1] += s
            weights[-1] += ww
            sizes[-1] += n
    means = np.array(sums) / np.array(weights)
    return np.repeat(means, sizes)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class IsotonicCalibrator:
    """Изотоническая калибровка. Узлы x_thresholds_ / y_thresholds_ — в calibrator.json."""

    method = "isotonic"

    def fit(self, score, y, sample_weight=None) -> "IsotonicCalibrator":
        score, y = np.asarray(score, dtype=float), np.asarray(y, dtype=float)
        w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        order = np.argsort(score, kind="mergesort")
        x, y, w = score[order], y[order], w[order]
        # одинаковые скоры -> одна точка (взвешенное среднее): иначе порядок внутри ничьей влиял бы на ответ
        ux, start = np.unique(x, return_index=True)
        wsum = np.add.reduceat(w, start)
        ymean = np.add.reduceat(w * y, start) / wsum
        fitted = pav(ymean, wsum)
        # оставляем только концы постоянных участков: функция та же, JSON в разы меньше
        keep = np.ones(len(ux), dtype=bool)
        if len(ux) > 2:
            same_prev = np.r_[False, fitted[1:] == fitted[:-1]]
            same_next = np.r_[fitted[:-1] == fitted[1:], False]
            keep = ~(same_prev & same_next)
        self.x_thresholds_, self.y_thresholds_ = ux[keep], fitted[keep]
        return self

    def predict(self, score) -> np.ndarray:
        return np.interp(np.asarray(score, dtype=float), self.x_thresholds_, self.y_thresholds_)

    def to_dict(self) -> dict:
        return {"method": self.method, "x": self.x_thresholds_.tolist(), "y": self.y_thresholds_.tolist()}


class PlattCalibrator:
    """p = σ(a·logit(score) + b)."""

    method = "platt"

    def __init__(self, C: float = 1e6):
        self.C = C

    def fit(self, score, y, sample_weight=None) -> "PlattCalibrator":
        m = NumpyLogisticRegression(C=self.C, solver="newton", max_iter=100)
        m.fit(_logit(score).reshape(-1, 1), np.asarray(y), sample_weight=sample_weight)
        self.a_, self.b_ = float(m.coef_[0, 0]), float(m.intercept_[0])
        return self

    def predict(self, score) -> np.ndarray:
        z = self.a_ * _logit(score) + self.b_
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict:
        return {"method": self.method, "a": self.a_, "b": self.b_}


class IdentityCalibrator:
    """Без калибровки — сырой скор (эталон для сравнения)."""

    method = "raw"

    def fit(self, score, y, sample_weight=None) -> "IdentityCalibrator":
        return self

    def predict(self, score) -> np.ndarray:
        return np.asarray(score, dtype=float)

    def to_dict(self) -> dict:
        return {"method": self.method}


CALIBRATORS = {"raw": IdentityCalibrator, "platt": PlattCalibrator, "isotonic": IsotonicCalibrator}


def calibrator_from_dict(d: dict):
    """calibrator.json -> объект с predict (для сервиса)."""
    if d["method"] == "isotonic":
        c = IsotonicCalibrator()
        c.x_thresholds_, c.y_thresholds_ = np.asarray(d["x"], float), np.asarray(d["y"], float)
        return c
    if d["method"] == "platt":
        c = PlattCalibrator()
        c.a_, c.b_ = float(d["a"]), float(d["b"])
        return c
    if d["method"] == "raw":
        return IdentityCalibrator()
    raise ValueError(f"Неизвестный метод калибровки: {d['method']}")
