"""
Базовые модели 1–3: логистическая регрессия (sklearn) и LightGBM.
Собственные реализации на NumPy — в fraudscore.numpy_impl (неделя 2–3).
"""

import inspect
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fraudscore.config import RANDOM_STATE


# ---------------------------------------------------------------------------
# 1. Логистическая регрессия
# ---------------------------------------------------------------------------
def to_str(X):
    return X.astype(str)


def build_logreg(X: pd.DataFrame) -> Pipeline:
    cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in X.columns if c not in cat_cols]
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("str", FunctionTransformer(to_str)),  # NaN -> 'nan' как отдельная категория
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)),
        ]), cat_cols),
    ])
    # class_weight='balanced' искажает вероятности; для ранжирования это не важно,
    # калибровка выполняется на неделе 3.
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


# ---------------------------------------------------------------------------
# 2. LightGBM
# ---------------------------------------------------------------------------
def build_lgbm(**overrides):
    import lightgbm as lgb  # импорт здесь: модули без бустинга работают и без lightgbm

    params = dict(
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=127,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=1.0,
        metric="average_precision",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    params.update(overrides)
    return lgb.LGBMClassifier(**params)


def fit_lgbm(model, X_tr, y_tr, X_es, y_es, patience: int = 100):
    import lightgbm as lgb

    # LightGBM >= 4.7 принимает eval_X / eval_y, а eval_set объявлен устаревшим.
    # В образе Kaggle версия может быть старше, поэтому выбираем по сигнатуре.
    if "eval_X" in inspect.signature(model.fit).parameters:
        eval_kw = {"eval_X": (X_es,), "eval_y": (y_es,)}
    else:
        eval_kw = {"eval_set": [(X_es, y_es)]}
    model.fit(X_tr, y_tr, callbacks=[lgb.early_stopping(patience, verbose=False)], **eval_kw)
    return model


def timed_predict(model, X) -> tuple:
    t0 = time.perf_counter()
    p = model.predict_proba(X)[:, 1]
    return p, time.perf_counter() - t0
