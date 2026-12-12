"""
Взвешенная L2-регуляризованная логистическая регрессия на NumPy (своя реализация для курса).

Целевая функция — та же, что у sklearn.linear_model.LogisticRegression(penalty="l2"):

    J(w, b) = C · Σ_i s_i · ℓ(y_i, z_i) + ½‖w‖²,     z_i = x_i·w + b,  b не штрафуется,
    ℓ(y, z) = −[y·log σ(z) + (1−y)·log(1−σ(z))] = log(1 + e^z) − y·z,

s_i = sample_weight_i · class_weight[y_i]; "balanced": вес класса c = Σ sw / (2 · Σ_{y=c} sw).

Градиент (p_i = σ(z_i)):
    ∇_w J = C · Xᵀ (s ⊙ (p − y)) + w,       ∂J/∂b = C · Σ s_i (p_i − y_i).
Гессиан (для метода Ньютона):
    H = C · X̃ᵀ diag(s ⊙ p(1−p)) X̃ + diag(1, …, 1, 0),   X̃ = [X, 1] (у b нет штрафа).

Обучение:
  solver="gd"     — полнопакетный градиентный спуск, шаг выбирается поиском с возвратом (Армихо):
                    начинаем с lr и делим шаг пополам, пока J(θ + αd) ≤ J(θ) + c·α·∇J·d, c = 1e-4;
  solver="newton" — метод Ньютона (IRLS) с тем же поиском шага; используется как быстрая сверка.
Остановка: ‖∇J‖_∞ < tol · max(1, √(C·Σs)) или max_iter.

Численная устойчивость:
  ℓ(y, z) = logaddexp(0, z) − y·z (нет переполнения e^z);
  σ(z) и σ'(z) через t = e^{−|z|};
  изменение потерь при сдвиге логита на δ считается точно, без вычитания близких чисел:
      ℓ(y, z+δ) − ℓ(y, z) = log1p(p·expm1(δ)) − y·δ,
  иначе у оптимума, где J меняется на 1e-12 при J ~ 1e3, поиск шага упирается в округление.
"""

import numpy as np

ARMIJO_C = 1e-4
MAX_HALVINGS = 60


def _sigmoid(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """σ(z) и σ'(z) = σ(z)(1 − σ(z)) без переполнения."""
    t = np.exp(-np.abs(z))
    inv = 1.0 / (1.0 + t)
    p = np.where(z >= 0, 1.0, t) * inv
    return p, t * inv * inv


class NumpyLogisticRegression:
    def __init__(self, C: float = 1.0, fit_intercept: bool = True, class_weight=None,
                 solver: str = "gd", max_iter: int = 10_000, tol: float = 1e-8, lr: float = 1.0):
        self.C, self.fit_intercept, self.class_weight = C, fit_intercept, class_weight
        self.solver, self.max_iter, self.tol, self.lr = solver, max_iter, tol, lr

    # ------------------------------------------------------------------ проверки входа
    def _check_params(self) -> None:
        if not (np.isfinite(self.C) and self.C > 0):
            raise ValueError(f"C должно быть > 0, получено {self.C!r}")
        if self.solver not in ("gd", "newton"):
            raise ValueError(f"solver: 'gd' или 'newton', получено {self.solver!r}")
        if not (self.max_iter >= 1 and self.tol >= 0 and self.lr > 0):
            raise ValueError("max_iter >= 1, tol >= 0, lr > 0")
        cw = self.class_weight
        if not (cw is None or cw == "balanced" or (isinstance(cw, dict) and set(cw) <= {0, 1}
                                                   and all(v >= 0 for v in cw.values()))):
            raise ValueError("class_weight: None, 'balanced' или {0: w0, 1: w1} с весами >= 0")

    @staticmethod
    def _X(X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.size == 0 or not np.isfinite(X).all():
            raise ValueError("X: непустая двумерная матрица без NaN и inf")
        return X

    @staticmethod
    def _y(y, n: int) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64).ravel()
        if len(y) != n or not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("y: метки {0, 1}, по одной на строку X")
        return y

    def _weights(self, y: np.ndarray, sample_weight) -> np.ndarray:
        """s_i = sample_weight_i · class_weight[y_i]."""
        sw = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
        if len(sw) != len(y) or not np.isfinite(sw).all() or (sw < 0).any():
            raise ValueError("sample_weight: неотрицательные конечные числа, по одному на строку")
        if self.class_weight is None:
            w0 = w1 = 1.0
        elif self.class_weight == "balanced":
            n0, n1 = sw[y == 0].sum(), sw[y == 1].sum()
            if hasattr(self, "class_weights_") and (n0 == 0 or n1 == 0):
                w0, w1 = self.class_weights_            # loss()/gradient() на части выборки после fit
            elif n0 == 0 or n1 == 0:
                raise ValueError("для 'balanced' нужны оба класса")
            else:
                w0, w1 = (n0 + n1) / (2 * n0), (n0 + n1) / (2 * n1)
        else:
            w0, w1 = float(self.class_weight.get(0, 1.0)), float(self.class_weight.get(1, 1.0))
        self._cw_last = (w0, w1)
        return sw * np.where(y == 1, w1, w0)

    # ------------------------------------------------------------------ J, ∇J, H
    def _loss(self, y, s, w, z) -> float:
        return float(self.C * s @ (np.logaddexp(0.0, z) - y * z) + 0.5 * w @ w)

    def _grad(self, X, y, s, w, p) -> tuple[np.ndarray, float]:
        r = self.C * s * (p - y)
        return X.T @ r + w, (float(r.sum()) if self.fit_intercept else 0.0)

    def _newton_step(self, X, s, dp, g_w, g_b) -> tuple[np.ndarray, float]:
        """Решение H·d = −∇J; при вырожденном H — шаг антиградиента."""
        Xt = np.column_stack([X, np.ones(len(X))]) if self.fit_intercept else X
        H = (Xt * (self.C * s * dp)[:, None]).T @ Xt
        H[np.arange(X.shape[1]), np.arange(X.shape[1])] += 1.0
        g = np.append(g_w, g_b) if self.fit_intercept else g_w
        try:
            d = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            d = -g
        if not np.isfinite(d).all() or d @ g >= 0:
            d = -g
        return (d[:-1], float(d[-1])) if self.fit_intercept else (d, 0.0)

    # ------------------------------------------------------------------ обучение
    def fit(self, X, y, sample_weight=None) -> "NumpyLogisticRegression":
        self._check_params()
        X = self._X(X)
        y = self._y(y, len(X))
        if y.min() == y.max():
            raise ValueError("в обучающей выборке нужны оба класса")
        s = self._weights(y, sample_weight)
        self.class_weights_ = self._cw_last

        w, b = np.zeros(X.shape[1]), 0.0
        z = np.zeros(len(X))
        J = self._loss(y, s, w, z)
        p, dp = _sigmoid(z)
        g_w, g_b = self._grad(X, y, s, w, p)
        stop = self.tol * max(1.0, np.sqrt(self.C * s.sum()))
        history, converged, it = [], False, 0

        for it in range(1, self.max_iter + 1):
            if max(np.abs(g_w).max(), abs(g_b)) < stop:
                converged, it = True, it - 1
                break
            if self.solver == "gd":
                d_w, d_b, alpha = -g_w, -g_b, float(self.lr)
            else:
                d_w, d_b = self._newton_step(X, s, dp, g_w, g_b)
                alpha = 1.0
            slope = g_w @ d_w + g_b * d_b                 # производная J вдоль d, < 0
            dz = X @ d_w + d_b                            # как меняются логиты вдоль d

            for _ in range(MAX_HALVINGS):                 # поиск шага Армихо
                step_w = alpha * d_w
                with np.errstate(over="ignore"):
                    dl = np.log1p(p * np.expm1(alpha * dz)) - y * alpha * dz   # Δℓ_i точно
                dJ = self.C * s @ dl + w @ step_w + 0.5 * step_w @ step_w
                if np.isfinite(dJ) and dJ <= ARMIJO_C * alpha * slope:
                    break
                alpha *= 0.5
            else:
                break                                     # шаг не уменьшает J: дальше только шум

            w, b = w + step_w, b + alpha * d_b
            z = X @ w + b
            J = self._loss(y, s, w, z)
            history.append(J)
            p, dp = _sigmoid(z)
            g_w, g_b = self._grad(X, y, s, w, p)
        else:
            converged = max(np.abs(g_w).max(), abs(g_b)) < stop

        self.coef_, self.intercept_ = w.reshape(1, -1), np.array([b])
        self.n_iter_, self.loss_history_, self.converged_ = len(history), history, bool(converged)
        self.classes_, self.n_features_in_ = np.array([0, 1]), X.shape[1]
        return self

    # ------------------------------------------------------------------ предсказание и диагностика
    def decision_function(self, X) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise ValueError("модель не обучена: вызовите fit()")
        return self._X(X) @ self.coef_.ravel() + float(self.intercept_[0])

    def predict_proba(self, X) -> np.ndarray:
        p, _ = _sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) > 0).astype(int)

    def _at_current(self, X, y, sample_weight):
        if not hasattr(self, "coef_"):
            raise ValueError("модель не обучена: вызовите fit() или задайте coef_ и intercept_")
        X = self._X(X)
        y = self._y(y, len(X))
        w = self.coef_.ravel()
        b = float(self.intercept_[0]) if self.fit_intercept else 0.0
        return X, y, self._weights(y, sample_weight), w, X @ w + b

    def loss(self, X, y, sample_weight=None) -> float:
        """J(w, b) в текущих coef_ / intercept_."""
        self._check_params()
        X, y, s, w, z = self._at_current(X, y, sample_weight)
        return self._loss(y, s, w, z)

    def gradient(self, X, y, sample_weight=None) -> tuple[np.ndarray, float]:
        """(∇_w J, ∂J/∂b) в текущих coef_ / intercept_ (для проверки конечными разностями)."""
        self._check_params()
        X, y, s, w, z = self._at_current(X, y, sample_weight)
        p, _ = _sigmoid(z)
        return self._grad(X, y, s, w, p)
