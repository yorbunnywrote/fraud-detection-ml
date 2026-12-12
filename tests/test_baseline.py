"""Сквозной прогон этапа 1 на синтетике: код работает, CSV появляются, метрики в допустимых пределах."""

import os

import pytest

pytest.importorskip("lightgbm")

from fraudscore.baseline import run_baseline  # noqa: E402


def test_run_baseline_end_to_end(dataset, tmp_path):
    out = run_baseline(
        dataset.copy(), output_dir=str(tmp_path),
        feature_sets=("core",), lgbm_params={"n_estimators": 50, "num_leaves": 15, "min_child_samples": 20},
    )
    for key in ["results", "vs_rules", "segments", "rules", "rules_v2"]:
        assert os.path.exists(tmp_path / f"step1_{key}.csv")

    scored = {"Правила v0 (скор)", "Правила v1 (скор)", "Правила v2 (скор)", "LogReg core", "LightGBM core"}
    res = out["results"]
    assert set(res["model"]) == scored
    test_rows = res[res["split"] == "test"]
    assert test_rows["ROC-AUC"].between(0, 1).all()

    cmp = out["vs_rules"]
    # при рабочих долях правила и модели сравниваются при одной и той же доле
    for share in [0.01, 0.03, 0.05]:
        assert set(cmp.loc[cmp["alert_share"] == share, "model"]) == scored
    assert {"Правила v0 (any)", "Правила v1 (any)", "Правила v2 (any)"} <= set(cmp["model"])

    # веса v1 сохранены рядом с метриками правил
    assert out["rules"]["weight_v1"].notna().sum() == 8

    # правила v2: не больше 8 листьев, у каждого текст правила и метрики на test
    v2 = out["rules_v2"]
    assert 1 <= len(v2) <= 8
    assert v2["rule"].str.len().gt(0).all()
    assert v2["alert_share_test"].sum() == pytest.approx(1.0)


def test_ablation_runs_and_reports_vs_core(dataset, tmp_path):
    import json

    from fraudscore.ablation import run_ablation, select_vesta

    out = run_ablation(dataset.copy(), output_dir=str(tmp_path), with_full_v=False,
                       lgbm_params={"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20})
    assert (tmp_path / "step2_ablation.csv").exists()
    assert out["PR-AUC"].between(0, 1).all()
    assert (out["dPR-AUC_vs_core"].abs() < 1).all()
    assert set(out["block"]) == {"D", "блок", "всё"}
    assert out.loc[out["model"].str.contains("без первых"), "n_train"].iloc[0] < out["n_train"].max()
    v = json.loads((tmp_path / "v_reduced.json").read_text(encoding="utf-8"))
    assert 0 < v["n"] <= 339 and v["columns"] == select_vesta(dataset[dataset["day"] < 120])
