"""
Экспорт моделей LightGBM в ONNX и инференс через onnxruntime.
"""

import os

import numpy as np
import pandas as pd


def to_numeric_codes(
    X: pd.DataFrame, categories: dict[str, list] | None = None
) -> tuple[pd.DataFrame, dict[str, list]]:
    """Категориальные колонки -> целочисленные коды (float32), неизвестные/NaN -> NaN.

    Если словарь `categories` не передан, он собирается по `X` (train) и возвращается
    для повторного применения на валидации, тесте и в сервисе.
    """
    if categories is None:
        cat_cols = [
            c for c in X.columns
            if isinstance(X[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(X[c])
            or pd.api.types.is_string_dtype(X[c])
        ]
        categories = {
            c: (
                list(X[c].cat.categories)
                if isinstance(X[c].dtype, pd.CategoricalDtype)
                else list(pd.Categorical(X[c]).categories)
            )
            for c in cat_cols
        }

    cols = {}
    for c in X.columns:
        if c in categories:
            # get_indexer: неизвестное значение и пропуск -> -1 (pd.Categorical с чужими
            # значениями в pandas 4 будет падать, а в сервис новые категории приходят всегда)
            codes = pd.Index(categories[c]).get_indexer(X[c].astype(object))
            cols[c] = np.where(codes < 0, np.float32(np.nan), codes.astype(np.float32))
        else:
            cols[c] = X[c].to_numpy(dtype=np.float32, na_value=np.nan)
    return pd.DataFrame(cols, index=X.index), categories


def lgbm_to_onnx(model, n_features: int | None = None, target_opset: int = 15):
    """Конвертация LGBMClassifier в ONNX (выход вероятностей как тензор без ZipMap)."""
    import onnxmltools
    from onnxmltools.convert.common.data_types import FloatTensorType

    if n_features is None:
        n_features = int(model.n_features_in_)
    initial_types = [("input", FloatTensorType([None, n_features]))]
    return onnxmltools.convert_lightgbm(
        model,
        initial_types=initial_types,
        target_opset=target_opset,
        zipmap=False,
    )


def make_onnx_session(onnx_model_or_bytes, intra_threads: int | None = None):
    """Создаёт `onnxruntime.InferenceSession` из модели ONNX, байтов или возвращает готовую сессию.

    intra_threads — потоков на один вызов (None: переменная FRAUDSCORE_ORT_THREADS, иначе
    настройка onnxruntime по умолчанию — все ядра). Для одиночного запроса лучше умолчание
    (reports/onnx_spike.md); под параллельной нагрузкой — сравнение в reports/latency.csv.
    """
    import onnxruntime as ort

    if isinstance(onnx_model_or_bytes, ort.InferenceSession):
        return onnx_model_or_bytes
    raw = (
        onnx_model_or_bytes.SerializeToString()
        if hasattr(onnx_model_or_bytes, "SerializeToString")
        else onnx_model_or_bytes
    )
    if intra_threads is None:
        intra_threads = int(os.environ.get("FRAUDSCORE_ORT_THREADS", "0"))
    opts = ort.SessionOptions()
    if intra_threads > 0:
        opts.intra_op_num_threads = intra_threads
    return ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])


def onnx_predict(onnx_model_or_bytes, X: np.ndarray) -> np.ndarray:
    """Предсказание вероятности фрода (колонка 1 выхода `probabilities`) через onnxruntime."""
    sess = make_onnx_session(onnx_model_or_bytes)
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]
    prob_name = "probabilities" if "probabilities" in output_names else output_names[-1]
    arr = np.ascontiguousarray(X, dtype=np.float32)
    probs = sess.run([prob_name], {input_name: arr})[0]
    return np.asarray(probs)[:, 1]
