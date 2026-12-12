"""Опция после M4: нейросеть — подготовка признаков, обучение, выгрузки и правило сравнения на синтетике."""

import json

import numpy as np
import pandas as pd
import pytest

from fraudscore.config import AMOUNT_COL, DAY_COL, FEATURE_SETS, ID_COL, PRODUCT_FEATURE_SET, TARGET, UID_COL
from fraudscore.nn import (
    CODE_COLS, LGBM_COL, RUNS_FILE, SCORES_FILE, TRAIN_END, VAL_CAL, VAL_ES, TabularPrep, blend, decide,
    join_scores, prob_to_logit,
)

FEATS = FEATURE_SETS[PRODUCT_FEATURE_SET]


@pytest.fixture(scope="module")
def parts(dataset):
    train = dataset[dataset[DAY_COL] < TRAIN_END]
    rest = dataset[dataset[DAY_COL] >= TRAIN_END]
    prep = TabularPrep(fit_rows=1000, min_count=5).fit(train, FEATS)
    return train, rest, prep


def test_prep_splits_columns(parts):
    _, _, prep = parts
    assert set(CODE_COLS) <= set(prep.cat_cols)
    assert "ProductCD" in prep.cat_cols and "TransactionAmt" in prep.num_cols
    assert set(prep.cat_cols) | set(prep.num_cols) | set(prep.dropped) == set(FEATS)
    assert set(prep.flag_cols) <= set(prep.num_cols)
    s = prep.summary()
    assert s["inputs"] == prep.n_num + sum(d for _, d in prep.cards)
    assert all(1 <= d <= 16 for _, d in prep.cards)


def test_prep_numbers_and_flags(parts):
    train, _, prep = parts
    num, cat = prep.transform(train)
    assert num.dtype == np.float32 and cat.dtype == np.int64
    assert num.shape == (len(train), prep.n_num) and cat.shape == (len(train), len(prep.cat_cols))
    assert np.isfinite(num).all()
    k = len(prep.num_cols)
    for j, c in enumerate(prep.flag_cols):
        np.testing.assert_array_equal(num[:, k + j], train[c].isna().to_numpy())
        assert (num[train[c].isna().to_numpy(), prep.num_cols.index(c)] == 0).all()
    # квантильное преобразование: непрерывный признак на train — около стандартного нормального
    amt = num[:, prep.num_cols.index("TransactionAmt")]
    assert abs(amt.mean()) < 0.1 and 0.8 < amt.std() < 1.2


def test_prep_categories_unknown_and_missing(parts):
    train, _, prep = parts
    assert prep.vocab["card3"]
    rows = train.iloc[:3].copy()
    rows["card3"] = [99_999_999, np.nan, prep.vocab["card3"][0]]
    _, cat = prep.transform(rows)
    j = prep.cat_cols.index("card3")
    assert cat[0, j] == 1           # неизвестное -> «редкое»
    assert cat[1, j] == 0           # пропуск
    assert cat[2, j] >= 2           # частое значение из словаря
    assert (cat < np.array([k for k, _ in prep.cards])).all()


def test_prep_vocab_only_from_train(dataset):
    train = dataset[dataset[DAY_COL] < TRAIN_END].copy()
    later = dataset[dataset[DAY_COL] >= TRAIN_END].copy()
    later["P_emaildomain"] = later["P_emaildomain"].cat.add_categories(["new.example"])
    later.loc[:, "P_emaildomain"] = "new.example"
    prep = TabularPrep(fit_rows=1000, min_count=5).fit(train, FEATS)
    assert "new.example" not in prep.vocab["P_emaildomain"]
    _, cat = prep.transform(later)
    assert (cat[:, prep.cat_cols.index("P_emaildomain")] == 1).all()


def test_fit_one_restores_best_epoch(parts):
    pytest.importorskip("torch")
    from sklearn.metrics import average_precision_score

    from fraudscore.nn import fit_one, pick_device, predict_logits

    train, rest, prep = parts
    es_rows = rest[rest[DAY_COL] < VAL_ES[1]]
    tr = (*prep.transform(train), train[TARGET].to_numpy(np.float32))
    es = (*prep.transform(es_rows), es_rows[TARGET].to_numpy())
    dev = pick_device("cpu")
    model, info = fit_one(tr, es, prep.cards, {"lr": 3e-3, "dropout": 0.1}, 0, dev, hidden=(32, 16),
                          max_epochs=4, patience=10, batch=256, log=lambda m: None)
    assert info["epochs_run"] == 4 and 1 <= info["best_epoch"] <= 4
    best = max(h["es_pr_auc"] for h in info["history"])
    assert info["es_pr_auc"] == best
    ap = average_precision_score(es[2], predict_logits(model, es[0], es[1], dev))
    assert ap == pytest.approx(best, abs=1e-5)     # загружены веса лучшей эпохи
    losses = [h["train_logloss"] for h in info["history"]]
    assert losses[-1] < losses[0]


@pytest.fixture(scope="module")
def nn_run(dataset, tmp_path_factory):
    pytest.importorskip("torch")
    from fraudscore.nn import run_nn

    out = tmp_path_factory.mktemp("nn")
    grid = ({"lr": 1e-3, "dropout": 0.1}, {"lr": 3e-3, "dropout": 0.3})
    res = run_nn(dataset.copy(), str(out), grid=grid, seeds=(0, 1), hidden=(16,), max_epochs=2, patience=2,
                 batch=256, fit_rows=1000, min_count=5, device="cpu", log=lambda m: None)
    return out, res, grid


def test_run_nn_outputs(nn_run, dataset):
    out, res, grid = nn_run
    scores = pd.read_parquet(out / "nn" / SCORES_FILE)
    assert list(scores.columns) == [ID_COL, DAY_COL, "nn_s0", "nn_s1", "nn"]
    assert len(scores) == int((dataset[DAY_COL] >= VAL_ES[0]).sum()) and scores[DAY_COL].min() >= VAL_ES[0]
    np.testing.assert_allclose(scores["nn"], scores[["nn_s0", "nn_s1"]].mean(axis=1))
    assert scores[["nn_s0", "nn_s1"]].notna().all().all()
    runs = json.loads((out / "reports" / RUNS_FILE).read_text(encoding="utf-8"))
    assert runs["chosen"] in [dict(g) for g in grid]
    assert len(runs["grid"]) == len(grid) and [r["seed"] for r in runs["seed_runs"]] == [0, 1]
    best = max(runs["grid"], key=lambda r: r["es_pr_auc"])
    assert runs["seed_runs"][0] == best and runs["chosen"] == best["cfg"]
    assert runs["device"] == "cpu" and runs["params"] > 0


def test_prob_to_logit_inverts_sigmoid():
    z = np.array([-5.0, -1.0, 0.0, 2.0])
    np.testing.assert_allclose(prob_to_logit(1 / (1 + np.exp(-z))), z, atol=1e-9)
    assert np.isfinite(prob_to_logit([0.0, 1.0])).all()
    np.testing.assert_allclose(blend([0.5, 0.5], [2.0, -2.0]), [1.0, -1.0])


def _frames(nn_run, dataset, rng_seed=0):
    """Скоры «бэктеста» под синтетику: M_120 — шум, чтобы правило было что проверять."""
    out, _, _ = nn_run
    scores = pd.read_parquet(out / "nn" / SCORES_FILE)
    bt = dataset.loc[dataset[DAY_COL] >= 60, [ID_COL, DAY_COL, AMOUNT_COL, TARGET, UID_COL]].copy()
    bt[LGBM_COL] = np.random.default_rng(rng_seed).uniform(0.01, 0.99, len(bt))
    return scores, bt


def test_join_scores(nn_run, dataset):
    scores, bt = _frames(nn_run, dataset)
    m = join_scores(scores, bt)
    assert len(m) == len(scores) and m[DAY_COL].min() >= VAL_ES[0]
    np.testing.assert_allclose(m["blend"], 0.5 * prob_to_logit(m[LGBM_COL]) + 0.5 * m["nn"])
    with pytest.raises(ValueError, match="не совпали"):
        join_scores(scores.iloc[:-1], bt)


def test_decide_rule(nn_run, dataset):
    scores, bt = _frames(nn_run, dataset)
    m = join_scores(scores, bt)
    cal = m[(m[DAY_COL] >= VAL_CAL[0]) & (m[DAY_COL] < VAL_CAL[1])].copy()
    # смесь, которая знает ответ, против случайной M_120 -> принимается
    good = cal.assign(blend=cal[TARGET] * 10.0 + cal[AMOUNT_COL] * 1e-6)
    res = decide(good, n_boot=50)
    assert res["accept"] and res["gain"] > 0.02 and res["gain_lo"] > 0
    # смесь, равная M_120 -> прироста нет
    same = cal.assign(blend=cal["lgbm"])
    res = decide(same, n_boot=50)
    assert not res["accept"] and res["gain"] == 0
    assert set(res["bootstrap"]) == {"blend − M_120", "nn − M_120"}


def test_weight_sweep_ends_match_models(nn_run, dataset):
    from fraudscore.nn import metrics_table, weight_sweep

    scores, bt = _frames(nn_run, dataset)
    m = join_scores(scores, bt)
    ws = weight_sweep(m, {"val_cal": VAL_CAL}, weights=[0.0, 0.5, 1.0])
    mt = metrics_table(m, ["lgbm", "nn", "blend"], {"val_cal": VAL_CAL}).set_index("model")
    got = ws.set_index("w_lgbm")["amount_recall"]
    assert got[1.0] == pytest.approx(mt.loc["lgbm", "amount_recall"])
    assert got[0.0] == pytest.approx(mt.loc["nn", "amount_recall"])
    assert got[0.5] == pytest.approx(mt.loc["blend", "amount_recall"])


def test_segment_table_splits_window(nn_run, dataset):
    from fraudscore.nn import segment_table

    scores, bt = _frames(nn_run, dataset)
    m = join_scores(scores, bt)
    known = set(bt.loc[bt[DAY_COL] < TRAIN_END, UID_COL].dropna())
    seg = segment_table(m, known, VAL_CAL, ["lgbm", "nn"])
    n_cal = int(((m[DAY_COL] >= VAL_CAL[0]) & (m[DAY_COL] < VAL_CAL[1])).sum())
    for _, g in seg.groupby("model"):
        assert g["n"].sum() == n_cal and g["fraud_amount_share"].sum() == pytest.approx(1.0)
