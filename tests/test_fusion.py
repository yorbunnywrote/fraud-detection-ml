"""Fusion и парный бутстреп: свойства на маленьких примерах + сквозной прогон на синтетике."""

import json
import os

import numpy as np
import pytest

from fraudscore.config import HAS_IDENTITY_COL, SESS_FEATURES
from fraudscore.fusion import (
    META_NAMES, day_folds, late_fusion_oof, meta_features, split_txn_sess, variants,
)
from fraudscore.metrics import paired_bootstrap


def _toy(n=4000, seed=7):   # не 0: бутстреп тоже берёт seed=0, потоки совпали бы
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    amt = rng.lognormal(4, 1, n)
    good = y + rng.normal(0, 0.7, n)          # информативный скор
    noise = rng.normal(0, 1, n)               # случайный
    groups = rng.integers(0, n // 4, n)       # ~4 платежа на клиента
    return y, amt, good, noise, groups


def test_paired_bootstrap_identical_scores_give_zero():
    y, amt, good, _, groups = _toy()
    r = paired_bootstrap(y, amt, good, good, groups=groups, n_boot=50)
    assert r["dPR-AUC"] == 0 and r["dPR-AUC_lo"] == 0 and r["dPR-AUC_hi"] == 0
    assert r["dAmtRecall@3%"] == 0


def test_paired_bootstrap_detects_better_model():
    y, amt, good, noise, groups = _toy()
    r = paired_bootstrap(y, amt, good, noise, groups=groups, n_boot=200)
    assert r["dPR-AUC_lo"] > 0                       # хороший скор значимо лучше шума
    assert r["dPR-AUC_lo"] <= r["dPR-AUC"] <= r["dPR-AUC_hi"]
    rev = paired_bootstrap(y, amt, noise, good, groups=groups, n_boot=200)
    assert rev["dPR-AUC"] == pytest.approx(-r["dPR-AUC"])


def test_cluster_bootstrap_is_wider_than_row_bootstrap():
    """Если платежи одного клиента дублируются, построчный ДИ занижен — кластерный честнее."""
    y, amt, good, noise, _ = _toy(n=1000)
    rep = 5
    y5, amt5, g5, n5 = (np.repeat(a, rep) for a in (y, amt, good, noise))
    groups = np.repeat(np.arange(1000), rep)
    rows = paired_bootstrap(y5, amt5, g5, n5, groups=None, n_boot=200)
    clus = paired_bootstrap(y5, amt5, g5, n5, groups=groups, n_boot=200)
    assert clus["dPR-AUC_hi"] - clus["dPR-AUC_lo"] > 1.5 * (rows["dPR-AUC_hi"] - rows["dPR-AUC_lo"])


def test_split_txn_sess_is_disjoint():
    feats = variants(["V1", "V2"])["всё, V* отобр."] + [HAS_IDENTITY_COL]
    txn, sess = split_txn_sess(feats)
    assert not set(txn) & set(sess)
    assert HAS_IDENTITY_COL not in txn + sess
    assert set(SESS_FEATURES) <= set(sess)
    assert {"device_brand", "os_family", "browser_family"} <= set(sess)
    assert {"TransactionAmt", "P_email_provider", "uid_n_7d"} <= set(txn)


def test_meta_features_zero_session_part_without_session():
    p_txn = np.array([0.1, 0.9, 0.5])
    p_sess = np.array([np.nan, 0.8, 0.2])
    has = np.array([0, 1, 1])
    X = meta_features(p_txn, p_sess, has)
    assert X.shape == (3, len(META_NAMES))
    assert X[0, 2] == 0 and X[0, 3] == 0            # нет сессии -> нет вклада sess и взаимодействия
    assert X[1, 2] == pytest.approx(np.log(0.8 / 0.2))


def test_late_fusion_oof_does_not_see_own_fold():
    """Перемешивание меток в одном блоке дней не меняет OOF-скор этого блока."""
    rng = np.random.default_rng(1)
    n = 3000
    days = np.sort(rng.integers(135, 150, n))
    y = (rng.random(n) < 0.1).astype(int)
    X = np.column_stack([y + rng.normal(0, 1, n), rng.integers(0, 2, n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
    base = late_fusion_oof(X, y, days)
    fold = day_folds(days)[2]
    y2 = y.copy()
    y2[fold] = rng.permutation(y2[fold])
    again = late_fusion_oof(X, y2, days)
    np.testing.assert_allclose(again[fold], base[fold])
    assert not np.isnan(base).any()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_run_fusion_end_to_end(dataset, tmp_path):
    pytest.importorskip("lightgbm")
    from fraudscore.fusion import run_fusion

    out = run_fusion(dataset.copy(), output_dir=str(tmp_path), n_boot=20,
                     lgbm_params={"n_estimators": 40, "num_leaves": 15, "min_child_samples": 20},
                     only=["ядро D{i}n", "ядро + история"])
    for f in ["step2_rerun.csv", "step2_bootstrap.csv", "step2_selection.json", "step2_fusion.csv",
              "step2_fusion_fit.csv", "late_fusion_meta.json", os.path.join("preds", "step2_preds.parquet")]:
        assert os.path.exists(tmp_path / f), f

    sel = json.loads((tmp_path / "step2_selection.json").read_text(encoding="utf-8"))
    assert sel["chosen"] in {"ядро D{i}n", "ядро + история"}

    fusion = out["fusion"]
    assert set(fusion["scheme"]) == {"txn-only", "sess-only", "early", "late"}
    sess = fusion[fusion["scheme"] == "sess-only"]
    assert set(sess["segment"]) <= {"все", "с сессией", "известный клиент", "новый клиент"}
    assert sess["Recall@3%ctrl"].isna().all()       # у sess-only нет общего порога
    early_all = fusion[(fusion["scheme"] == "early") & (fusion["segment"] == "все")].iloc[0]
    assert early_all["alert_share"] == pytest.approx(0.03, abs=0.002)
    assert len(out["meta"]["coef"]) == len(META_NAMES)


def test_product_feature_set_is_the_chosen_variant():
    """Бандл должен воспроизводить модель, выбранную в 04_fusion: тот же список и порядок признаков."""
    from fraudscore.config import FEATURE_SETS, PRODUCT_FEATURE_SET

    assert FEATURE_SETS[PRODUCT_FEATURE_SET] == variants([])["ядро + V* все"]
    assert set(FEATURE_SETS[PRODUCT_FEATURE_SET]) == set(FEATURE_SETS["full"])
