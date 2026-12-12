"""EDA на синтетике: все графики строятся, таблицы содержат каждую колонку, метки test не используются."""

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from fraudscore.config import D_NORMALIZE, SPLIT_DAYS, TARGET  # noqa: E402
from fraudscore.eda import d_drift_table, feature_catalog, feature_group, run_eda  # noqa: E402


def test_run_eda_writes_everything(dataset, tmp_path):
    out = run_eda(dataset.copy(), str(tmp_path))
    for name in ["eda_feature_catalog.csv", "eda_d_drift.csv", "eda_time.png", "eda_missing_groups.png",
                 "eda_amount.png", "eda_categorical.png", "eda_d_drift.png", "eda_top_features.png"]:
        assert os.path.getsize(tmp_path / name) > 0, name
    cat = out["catalog"]
    assert {"TransactionAmt", "C1", "D1n", "V1", "id_23", "DeviceInfo"} <= set(cat["column"])
    assert not {TARGET, "uid"} & set(cat["column"])


def test_catalog_uses_only_train_labels(dataset):
    """Если перемешать метки test, сила признаков в каталоге не меняется."""
    train = dataset[dataset["day"] < SPLIT_DAYS["train"][1]]
    shuffled = dataset.copy()
    is_test = shuffled["day"] >= SPLIT_DAYS["test"][0]
    shuffled.loc[is_test, TARGET] = np.random.default_rng(1).permutation(shuffled.loc[is_test, TARGET].to_numpy())
    a = feature_catalog(dataset, train)["strength"]
    b = feature_catalog(shuffled, train)["strength"]
    pd.testing.assert_series_equal(a, b)


def test_d_drift_detects_growing_feature():
    day = np.repeat(np.arange(100), 50)
    df = pd.DataFrame({"day": day})
    for i in range(1, 16):
        # D_i = day - t0: растёт со временем, у нормализованного D_i n — константа
        df[f"D{i}"] = (day - 3).astype(float) if i in D_NORMALIZE else np.random.default_rng(i).random(len(day))
    t = d_drift_table(df).set_index("feature")
    assert t.loc["D1", "corr_raw_with_day"] > 0.99
    assert np.isnan(t.loc["D1", "corr_norm_with_day"]) or abs(t.loc["D1", "corr_norm_with_day"]) < 0.1


def test_feature_groups():
    assert feature_group("D4n") == "txn: дельты D"
    assert feature_group("V12") == "txn: Vesta V"
    assert feature_group("id_23") == "sess: устройство и сеть"
    assert feature_group("C3") == "txn: счётчики C"
