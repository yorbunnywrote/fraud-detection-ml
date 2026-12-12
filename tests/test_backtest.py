"""Блок 2 (ML2–ML5): бэктест на синтетике — модели, выгрузки, бандл из готовой модели, расчёты протокола."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from fraudscore.backtest import (
    SCORES_FILE, TRAIN_ENDS, age_deltas, freshness, n_trees_for, pooled_age_effect, retrain_every,
    run_backtest, score_col, split2_tables, window_table, windows,
)
from fraudscore.config import DAY_COL

pytest.importorskip("lightgbm")

TINY = {"num_leaves": 7, "min_child_samples": 20}


@pytest.fixture(scope="module")
def backtest(dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("backtest")
    res = run_backtest(dataset.copy(), str(out), lgbm_params=TINY, n_trees={t: 15 for t in TRAIN_ENDS},
                       n_samples=30, determinism_rows=3000, determinism_trees=15)
    scores = pd.read_parquet(out / "backtest" / SCORES_FILE)
    return out, res, scores


def test_tree_rule_scales_with_rows():
    assert n_trees_for(410_601) == 3154
    assert n_trees_for(456_371) == round(3154 * 456_371 / 410_601)


def test_models_and_scores(backtest):
    out, res, scores = backtest
    assert res["determinism"]["identical"]
    assert set(res["models"]) == set(TRAIN_ENDS)
    assert scores[DAY_COL].min() >= 60
    for t in TRAIN_ENDS:
        col = scores[score_col(t)]
        assert col[scores[DAY_COL] < t].isna().all()                 # только после конца обучения
        assert col[scores[DAY_COL] >= t].notna().all()
    info = json.load(open(out / "reports" / "backtest_models.json", encoding="utf-8"))
    assert info["determinism"]["identical"]


def test_bundle_is_the_evaluated_model(backtest, dataset):
    """ML5: в бандле ровно тот текст модели, чьи скоры лежат в выгрузке бэктеста."""
    import lightgbm as lgb

    from fraudscore.artifacts import NATIVE_FILE, load_spec

    out, res, scores = backtest
    bdir = out / "artifacts" / "T135"
    spec = load_spec(str(bdir))
    assert spec["model_version"].endswith("-d135") and spec["train_window"]["days"] == [0, 135]
    assert spec["data_window"]["splits"]["train"]["days"][1] <= 135
    assert "val_es" not in spec["data_window"]["splits"]
    booster = lgb.Booster(model_str=open(bdir / NATIVE_FILE, encoding="utf-8").read())
    rows = dataset[dataset[DAY_COL] >= 150]
    got = booster.predict(rows[spec["features"]])
    ref = scores.set_index("TransactionID").loc[rows["TransactionID"], score_col(135)].to_numpy()
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    for name in ("calibrator.json", "thresholds.json", "rules_v2.json", "samples.jsonl"):
        assert (bdir / name).exists()
    assert (out / "backtest" / "T135" / "policy_inputs.parquet").exists()
    assert (out / "backtest" / "T135" / "test_month.parquet").exists()


def test_bundle_without_early_stopping_passes_service_checks(backtest, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxmltools")
    import shutil

    from fraudscore.artifacts import attach_onnx
    from fraudscore.model_card import write_model_card
    from fraudscore.serving import Scorer

    out, _, _ = backtest
    b = tmp_path / "b"
    shutil.copytree(out / "artifacts" / "T135", b)
    attach_onnx(str(b))
    card = write_model_card(str(b))
    assert card["model"]["train_window"]["days"] == [0, 135]
    assert any("переобучена перед запуском" in s for s in card["limitations"])
    Scorer(str(b))                                                  # карточка согласована


def test_local_analysis(backtest):
    _, _, scores = backtest
    wt = window_table(scores)
    assert set(wt["age"]) >= {0, 15}
    assert (wt["age"] >= 0).all()
    d = age_deltas(scores, n_boot=50)
    assert set(d["age"]) >= {0, 30}
    pooled = pooled_age_effect(scores, d, n_boot=60, chunk=25)
    assert {"age", "dAmtRecall", "dAmtRecall_lo", "windows"} <= set(pooled.columns)
    rec = retrain_every(pooled)
    assert rec["retrain_every_days"] in (None, 15, 30, 45, 60)
    fr = freshness(scores, n_boot=50)
    assert fr["bundle"] in ("T120", "T135") and fr["retrain"] == (fr["step_30_to_15"]["lo"] > 0)
    s2 = split2_tables(scores, n_boot=50)
    assert {"ML − правила, этап 3", "ML − правила, с политикой"} <= set(s2["bootstrap"]["comparison"])


def test_retrain_rule():
    pooled = pd.DataFrame({"age": [30, 45, 60, 75], "dAmtRecall": [-0.005, -0.015, -0.03, -0.04]})
    assert retrain_every(pooled)["retrain_every_days"] == 30
    assert retrain_every(pooled.assign(dAmtRecall=-0.05))["retrain_every_days"] is None


def test_windows_before_test():
    assert windows()[0] == (60, 75) and windows()[-1] == (135, 150)
