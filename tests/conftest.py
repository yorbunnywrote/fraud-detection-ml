"""
Фикстуры на синтетике со схемой IEEE-CIS (генератор — fraudscore.synthetic).
Реальные данные соревнования в тестах не нужны и в репозиторий не попадают.
"""

import pytest

from fraudscore.synthetic import make_raw, write_raw_csv  # noqa: F401  (make_raw нужен тестам)


@pytest.fixture(scope="session")
def raw_tables():
    return make_raw()


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Каталог с CSV в том же формате, что у соревнования."""
    return write_raw_csv(str(tmp_path_factory.mktemp("ieee")))


@pytest.fixture(scope="session")
def dataset(data_dir):
    from fraudscore.baseline import prepare_dataset
    return prepare_dataset(data_dir=data_dir)


SMALL_LGBM = {"n_estimators": 40, "num_leaves": 15, "min_child_samples": 20}


@pytest.fixture(scope="session")
def bundle(dataset, tmp_path_factory):
    """Полный бандл набора продукта (M2: 432 признака, в запросе все V*): ONNX, слой решений,
    model_card.json — как его видит сервис. Тесты, которые портят бандл, работают с копией."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxmltools")
    from fraudscore.artifacts import export_bundle

    out = tmp_path_factory.mktemp("artifacts")
    export_bundle(dataset.copy(), str(out), lgbm_params=SMALL_LGBM, n_samples=50, data_source="synthetic")
    attach_test_reference(dataset, str(out))
    return str(out)


def attach_test_reference(dataset, bundle_dir: str) -> None:
    """Эталон мониторинга, как его собирает export_bundle.py --reference: шаг Kaggle на синтетике,
    скоры val_cal — моделью бандла; затем карточка пересобирается."""
    import lightgbm as lgb

    from fraudscore.artifacts import NATIVE_FILE, load_spec
    from fraudscore.data import split_by_time
    from fraudscore.model_card import write_model_card
    from fraudscore.monitoring import build_reference, feature_reference, save_reference

    spec = load_spec(bundle_dir)
    with open(f"{bundle_dir}/{NATIVE_FILE}", encoding="utf-8") as f:
        booster = lgb.Booster(model_str=f.read())
    val_cal = split_by_time(dataset, verbose=False)["val_cal"]
    feature_ref = feature_reference(dataset, train_end_day=120)
    save_reference(bundle_dir, build_reference(bundle_dir, feature_ref, booster.predict(val_cal[spec["features"]])))
    write_model_card(bundle_dir)
