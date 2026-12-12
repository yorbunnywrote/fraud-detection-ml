import numpy as np
import pandas as pd

from fraudscore.baseline import prepare_dataset
from fraudscore.config import D_NORMALIZE, FEATURE_SETS, SPLIT_DAYS, UID_COL
from fraudscore.data import merge_tables, split_by_time, strings_to_category
from fraudscore.features import build_features


def test_merge_flags_identity(raw_tables):
    tx, idt = raw_tables
    df = merge_tables(tx.copy(), idt.copy())
    assert len(df) == len(tx)
    assert df["has_identity"].sum() == len(idt)
    assert not df.select_dtypes("float64").columns.size


def test_split_is_disjoint_and_complete(dataset):
    parts = split_by_time(dataset, verbose=False)
    assert sum(len(p) for p in parts.values()) == len(dataset)
    # части идут строго по времени: максимум дня в одной < минимум в следующей
    names = list(SPLIT_DAYS)
    for a, b in zip(names, names[1:]):
        assert parts[a]["day"].max() < parts[b]["day"].min()


def test_feature_sets_exist(dataset):
    for name, cols in FEATURE_SETS.items():
        missing = [c for c in cols if c not in dataset.columns]
        assert not missing, (name, missing[:5])


def test_strings_become_category_but_uid_stays_string(dataset):
    assert isinstance(dataset["ProductCD"].dtype, pd.CategoricalDtype)
    assert isinstance(dataset["DeviceInfo"].dtype, pd.CategoricalDtype)
    assert not isinstance(dataset[UID_COL].dtype, pd.CategoricalDtype)


def test_strings_to_category_handles_str_dtype():
    df = pd.DataFrame({"a": pd.Series(["x", None, "y"], dtype="string"), "b": [1.0, 2.0, 3.0]})
    out = strings_to_category(df)
    assert isinstance(out["a"].dtype, pd.CategoricalDtype)
    assert out["b"].dtype == float


def test_normalize_d_is_event_day(dataset):
    for i in D_NORMALIZE:
        expected = (dataset["day"] - dataset[f"D{i}"]).astype(np.float32)
        np.testing.assert_allclose(dataset[f"D{i}n"], expected, equal_nan=True)


def test_features_do_not_look_into_future(raw_tables):
    """Признаки строки не меняются, если удалить все строки позже неё."""
    tx, idt = raw_tables
    full = build_features(merge_tables(tx.copy(), idt.copy()).assign(day=tx["TransactionDT"] // 86400))
    cut_day = 100
    past_tx = tx[tx["TransactionDT"] // 86400 <= cut_day]
    past = build_features(merge_tables(past_tx.copy(), idt.copy()).assign(day=past_tx["TransactionDT"] // 86400))
    cols = [f"D{i}n" for i in D_NORMALIZE] + [UID_COL]
    pd.testing.assert_frame_equal(
        full.loc[full["day"] <= cut_day, cols].reset_index(drop=True),
        past[cols].reset_index(drop=True),
    )


def test_parquet_cache_roundtrip(data_dir, tmp_path):
    path = str(tmp_path / "cache" / "step1.parquet")
    first = prepare_dataset(data_dir=data_dir, cache_path=path)
    second = prepare_dataset(data_dir="does-not-exist", cache_path=path)  # читается из кеша
    assert first.shape == second.shape
    assert isinstance(second["ProductCD"].dtype, pd.CategoricalDtype)


# ---------------------------------------------------------------------------
# Неделя 2: время, строки, история
# ---------------------------------------------------------------------------
def _with_history(raw_tables, n_cut=None):
    from fraudscore.data import add_day
    from fraudscore.features import add_history

    tx, idt = raw_tables
    df = add_day(merge_tables(tx.copy(), idt.copy()))
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    if n_cut is not None:
        df = df.iloc[:n_cut].copy()
    return add_history(build_features(df))


def test_history_has_no_leakage(raw_tables):
    """Признаки строки не меняются, если удалить все более поздние операции."""
    from fraudscore.config import HISTORY_FEATURES

    full = _with_history(raw_tables)
    cut = len(full) // 2
    part = _with_history(raw_tables, n_cut=cut)
    pd.testing.assert_frame_equal(full.loc[: cut - 1, HISTORY_FEATURES].reset_index(drop=True),
                                  part[HISTORY_FEATURES].reset_index(drop=True))


def test_history_window_counts_by_brute_force(raw_tables):
    df = _with_history(raw_tables)
    # синтетика почти без повторов uid: берём клиента с несколькими операциями, иначе — сами строим
    df = df.copy()
    df.loc[df.index[:6], UID_COL] = "same_client"
    t0 = int(df["TransactionDT"].iloc[0])
    df.loc[df.index[:6], "TransactionDT"] = [t0, t0 + 3600, t0 + 86400 * 3, t0 + 86400 * 10,
                                            t0 + 86400 * 10 + 60, t0 + 86400 * 40]
    df.loc[df.index[:6], "TransactionAmt"] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    from fraudscore.features import add_history
    h = add_history(df).loc[df.index[:6]]
    assert h[f"{UID_COL}_n_7d"].tolist() == [0, 1, 2, 0, 1, 0]
    assert h[f"{UID_COL}_n_30d"].tolist() == [0, 1, 2, 3, 4, 1]   # граница окна не входит
    np.testing.assert_allclose(h[f"{UID_COL}_amt_mean_30d"].to_numpy()[1:], [10, 15, 20, 25, 50])
    assert np.isnan(h[f"{UID_COL}_amt_mean_30d"].iloc[0])
    np.testing.assert_allclose(h[f"amt_to_{UID_COL}_mean_30d"].iloc[5], 60 / 50, rtol=1e-6)
    np.testing.assert_allclose(h[f"{UID_COL}_secs_since_prev"].to_numpy()[1:3], [3600, 86400 * 3 - 3600])


def test_string_groups_and_time():
    from fraudscore.features import browser_family, device_brand, email_provider, email_tld, os_family

    assert email_provider("yahoo.com.mx") == "yahoo" and email_tld("yahoo.com.mx") == "com.mx"
    assert email_provider("hotmail.co.uk") == "microsoft" and email_provider("weird.org") == "other"
    assert email_provider(None) is None
    assert device_brand("SM-G950U Build/NRD90M") == "samsung" and device_brand("iOS Device") == "apple"
    assert device_brand("Moto G (5) Plus Build/NPNS25.137-35-5") == "motorola"
    assert os_family("iOS 11.2.1") == "ios" and os_family("Windows 10") == "windows"
    assert browser_family("chrome 63.0 for android") == "chrome" and browser_family("edge 16.0") == "edge"
    assert browser_family("mobile safari 11.0") == "safari"


def test_new_blocks_present_and_categorical(dataset):
    from fraudscore.config import HISTORY_FEATURES, STRING_FEATURES, TIME_FEATURES

    for col in TIME_FEATURES + STRING_FEATURES + HISTORY_FEATURES:
        assert col in dataset.columns, col
    for col in STRING_FEATURES:
        assert isinstance(dataset[col].dtype, pd.CategoricalDtype), col
    assert dataset["hour"].between(0, 23).all() and dataset["weekday"].between(0, 6).all()
