"""Тесты собственной NumPy-реализации логистической регрессии против scikit-learn."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from fraudscore.numpy_impl import NumpyLogisticRegression


@pytest.fixture(scope="module")
def synthetic_data() -> tuple[np.ndarray, np.ndarray]:
    """Синтетический дисбалансный набор (~5% позитивов) из известной логистической модели."""
    rng = np.random.default_rng(0)
    n = 3000
    scales = np.array([0.3, 0.6, 1.0, 1.8, 3.0])
    X = rng.normal(size=(n, len(scales))) * scales
    w_true = np.array([1.0, -0.8, 0.6, -0.4, 0.25]) / scales
    b_true = -3.8
    logits = X @ w_true + b_true
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs)
    return X, y


def test_synthetic_fixture_balance(synthetic_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Проверяет, что синтетическая выборка действительно имеет ~5% положительного класса."""
    _, y = synthetic_data
    pos_rate = float(np.mean(y))
    assert 0.02 < pos_rate < 0.10


@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("class_weight", [None, "balanced"])
@pytest.mark.parametrize("C", [0.1, 1.0, 100.0])
def test_matches_sklearn(
    synthetic_data: tuple[np.ndarray, np.ndarray],
    solver: str,
    class_weight: str | None,
    C: float,
) -> None:
    """Веса, свободный член и вероятности совпадают со sklearn при разных C и class_weight."""
    X, y = synthetic_data

    ours = NumpyLogisticRegression(C=C, class_weight=class_weight, solver=solver).fit(X, y)
    sk = LogisticRegression(
        C=C,
        class_weight=class_weight,
        tol=1e-12,
        max_iter=100_000,
        solver="lbfgs",
    ).fit(X, y)

    assert ours.converged_ is True
    assert ours.coef_.shape == sk.coef_.shape == (1, X.shape[1])
    assert ours.intercept_.shape == sk.intercept_.shape == (1,)

    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ours.intercept_, sk.intercept_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ours.predict_proba(X), sk.predict_proba(X), atol=1e-4)
    np.testing.assert_allclose(ours.decision_function(X), sk.decision_function(X), atol=1e-3)
    np.testing.assert_array_equal(ours.predict(X), (ours.predict_proba(X)[:, 1] >= 0.5).astype(int))


@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("class_weight", [None, "balanced", {0: 1.0, 1: 5.0}])
def test_sample_weight_matches_sklearn(
    synthetic_data: tuple[np.ndarray, np.ndarray],
    solver: str,
    class_weight: str | dict | None,
) -> None:
    """Случайные положительные sample_weight (в том числе совместно с class_weight) совпадают со sklearn."""
    X, y = synthetic_data
    rng = np.random.default_rng(42)
    sample_weight = rng.uniform(0.1, 3.0, size=len(y))

    ours = NumpyLogisticRegression(C=1.0, class_weight=class_weight, solver=solver).fit(
        X, y, sample_weight=sample_weight
    )
    sk = LogisticRegression(
        C=1.0,
        class_weight=class_weight,
        tol=1e-12,
        max_iter=100_000,
        solver="lbfgs",
    ).fit(X, y, sample_weight=sample_weight)

    assert ours.converged_ is True
    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ours.intercept_, sk.intercept_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ours.predict_proba(X), sk.predict_proba(X), atol=1e-4)


@pytest.mark.parametrize("class_weight", [None, "balanced", {0: 1.0, 1: 4.0}])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_numerical_gradient_check(
    synthetic_data: tuple[np.ndarray, np.ndarray],
    class_weight: str | dict | None,
    fit_intercept: bool,
) -> None:
    """Аналитический градиент совпадает с центральными конечными разностями (eps=1e-6)."""
    X, y = synthetic_data
    rng = np.random.default_rng(123)
    sample_weight = rng.uniform(0.2, 2.5, size=len(y))
    w0 = rng.normal(scale=0.5, size=X.shape[1])
    b0 = float(rng.normal(scale=0.5)) if fit_intercept else 0.0

    model = NumpyLogisticRegression(
        C=1.5, fit_intercept=fit_intercept, class_weight=class_weight
    )
    model.coef_ = w0.reshape(1, -1).copy()
    model.intercept_ = np.array([b0], dtype=np.float64)

    grad_w, grad_b = model.gradient(X, y, sample_weight=sample_weight)
    eps = 1e-6

    num_grad_w = np.zeros_like(w0)
    for j in range(X.shape[1]):
        w_plus = w0.copy()
        w_plus[j] += eps
        w_minus = w0.copy()
        w_minus[j] -= eps

        model.coef_ = w_plus.reshape(1, -1)
        loss_plus = model.loss(X, y, sample_weight=sample_weight)
        model.coef_ = w_minus.reshape(1, -1)
        loss_minus = model.loss(X, y, sample_weight=sample_weight)
        num_grad_w[j] = (loss_plus - loss_minus) / (2.0 * eps)

    np.testing.assert_allclose(grad_w, num_grad_w, rtol=1e-5, atol=1e-7)

    model.coef_ = w0.reshape(1, -1)
    if fit_intercept:
        model.intercept_ = np.array([b0 + eps], dtype=np.float64)
        loss_b_plus = model.loss(X, y, sample_weight=sample_weight)
        model.intercept_ = np.array([b0 - eps], dtype=np.float64)
        loss_b_minus = model.loss(X, y, sample_weight=sample_weight)
        num_grad_b = (loss_b_plus - loss_b_minus) / (2.0 * eps)
        np.testing.assert_allclose(grad_b, num_grad_b, rtol=1e-5, atol=1e-7)
    else:
        assert grad_b == 0.0


def test_gd_loss_history_non_increasing(synthetic_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Значение целевой функции в solver='gd' не возрастает по итерациям."""
    X, y = synthetic_data
    model = NumpyLogisticRegression(C=1.0, solver="gd").fit(X, y)

    assert model.converged_ is True
    assert len(model.loss_history_) == model.n_iter_ > 0
    diffs = np.diff(model.loss_history_)
    assert np.all(diffs <= 1e-12)
    np.testing.assert_allclose(model.loss_history_[-1], model.loss(X, y), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("solver", ["gd", "newton"])
def test_separable_1d_finite_and_converges(solver: str) -> None:
    """На линейно разделимых 1-D данных при C=1 L2-штраф удерживает веса конечными."""
    X_sep = np.concatenate(
        [np.linspace(-3.0, -0.5, 25), np.linspace(0.5, 3.0, 25)]
    ).reshape(-1, 1)
    y_sep = np.array([0] * 25 + [1] * 25)

    ours = NumpyLogisticRegression(C=1.0, solver=solver).fit(X_sep, y_sep)
    sk = LogisticRegression(C=1.0, tol=1e-12, max_iter=100_000, solver="lbfgs").fit(
        X_sep, y_sep
    )

    assert ours.converged_ is True
    assert np.all(np.isfinite(ours.coef_))
    assert np.all(np.isfinite(ours.intercept_))
    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ours.intercept_, sk.intercept_, rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(ours.predict(X_sep), y_sep)


def test_pandas_dataframe_input_matches_numpy(
    synthetic_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Вход в виде pandas.DataFrame и pandas.Series даёт тот же результат, что и NumPy."""
    X, y = synthetic_data
    rng = np.random.default_rng(7)
    sw = rng.uniform(0.5, 2.0, size=len(y))

    X_df = pd.DataFrame(X, columns=[f"score_{i}" for i in range(X.shape[1])])
    y_s = pd.Series(y, name="isFraud")
    sw_s = pd.Series(sw, name="weight")

    m_np = NumpyLogisticRegression(C=1.0, solver="newton", class_weight="balanced").fit(
        X, y, sample_weight=sw
    )
    m_pd = NumpyLogisticRegression(C=1.0, solver="newton", class_weight="balanced").fit(
        X_df, y_s, sample_weight=sw_s
    )

    np.testing.assert_allclose(m_pd.coef_, m_np.coef_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_pd.intercept_, m_np.intercept_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_pd.predict_proba(X_df), m_np.predict_proba(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(m_pd.predict(X_df), m_np.predict(X))
    np.testing.assert_allclose(m_pd.loss(X_df, y_s, sw_s), m_np.loss(X, y, sw), rtol=1e-12)


def test_fit_without_intercept_matches_sklearn(
    synthetic_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Обучение с fit_intercept=False совпадает со sklearn и фиксирует intercept_ == 0."""
    X, y = synthetic_data
    ours = NumpyLogisticRegression(C=1.0, fit_intercept=False, solver="newton").fit(X, y)
    sk = LogisticRegression(
        C=1.0, fit_intercept=False, tol=1e-12, max_iter=100_000, solver="lbfgs"
    ).fit(X, y)

    assert ours.converged_ is True
    assert ours.intercept_.shape == (1,)
    assert ours.intercept_[0] == 0.0
    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ours.predict_proba(X), sk.predict_proba(X), atol=1e-4)


def test_numerical_stability_no_overflow_warnings() -> None:
    """Экстремальные логиты не вызывают предупреждений переполнения и NaN."""
    model = NumpyLogisticRegression(C=1.0)
    model.coef_ = np.array([[1.0]])
    model.intercept_ = np.array([0.0])

    X_ext = np.array([[1000.0], [-1000.0]])
    y_ext = np.array([1, 0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        proba = model.predict_proba(X_ext)
        loss_val = model.loss(X_ext, y_ext)
        gw, gb = model.gradient(X_ext, y_ext)

    assert np.all(np.isfinite(proba))
    assert np.isfinite(loss_val)
    assert np.all(np.isfinite(gw)) and np.isfinite(gb)
    np.testing.assert_allclose(proba, [[0.0, 1.0], [1.0, 0.0]])


def test_input_validation() -> None:
    """Проверяет валидацию меток y, весов, размерностей и состояния модели."""
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0]])

    with pytest.raises(ValueError):
        NumpyLogisticRegression().fit(X, np.array([-1, 1, 1]))
    with pytest.raises(ValueError):
        NumpyLogisticRegression().fit(X, np.array([0, 1, 2]))
    with pytest.raises(ValueError):
        NumpyLogisticRegression().fit(X, np.array([0, 0, 0]))
    with pytest.raises(ValueError):
        NumpyLogisticRegression().fit(X, np.array([0, 1, 1]), sample_weight=np.array([1.0, -0.5, 1.0]))
    with pytest.raises(ValueError):
        NumpyLogisticRegression(solver="lbfgs").fit(X, np.array([0, 1, 0]))
    with pytest.raises(ValueError):
        NumpyLogisticRegression().predict(X)
