"""
Тест конвертации LightGBM -> ONNX на варианте с числовыми кодами категорий.
"""

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxmltools")

from fraudscore.config import FEATURE_SETS, TARGET
from fraudscore.data import split_by_time
from fraudscore.export import lgbm_to_onnx, onnx_predict, to_numeric_codes
from fraudscore.metrics import top_share_mask
from fraudscore.models import build_lgbm, fit_lgbm


def test_lgbm_numeric_codes_to_onnx(dataset):
    parts = split_by_time(dataset, verbose=False)
    train, val_es, test = parts["train"], parts["val_es"], parts["test"]
    feats = FEATURE_SETS["core"]
    y_tr, y_es = train[TARGET].values, val_es[TARGET].values

    X_tr, cats = to_numeric_codes(train[feats])
    X_es, _ = to_numeric_codes(val_es[feats], cats)
    X_te, _ = to_numeric_codes(test[feats], cats)

    model = fit_lgbm(
        build_lgbm(n_estimators=30, num_leaves=15, min_child_samples=20),
        X_tr, y_tr, X_es, y_es,
    )
    onnx_model = lgbm_to_onnx(model, n_features=len(feats))

    p_native = model.predict_proba(X_te)[:, 1]
    p_onnx = onnx_predict(onnx_model, X_te.to_numpy(dtype=np.float32))

    max_diff = float(np.max(np.abs(p_native - p_onnx)))
    assert max_diff < 1e-4, f"max |p_native - p_onnx| = {max_diff}"

    m_native = top_share_mask(p_native, 0.03)
    m_onnx = top_share_mask(p_onnx, 0.03)
    overlap = float((m_native & m_onnx).sum() / m_native.sum())
    assert overlap == 1.0, f"top-3% overlap = {overlap}"
