"""Неделя 3: слой решений в бандле, очередь «правила ИЛИ ML», сквозной прогон на синтетике."""

import json
import os
import shutil

import numpy as np
import pytest

from fraudscore.decision import CALIBRATOR_FILE, THRESHOLDS_FILE, DecisionLayer
from fraudscore.stage3 import tiebreak_by_amount, union_mask

pytest.importorskip("lightgbm")

SMALL = {"n_estimators": 40, "num_leaves": 15, "min_child_samples": 20}


@pytest.fixture(scope="module")
def bundle(dataset, tmp_path_factory):
    from fraudscore.artifacts import export_bundle

    out = tmp_path_factory.mktemp("bundle3")
    export_bundle(dataset.copy(), str(out), lgbm_params=SMALL, n_samples=30, data_source="synthetic", onnx=False)
    return str(out)


def test_union_mask_size_and_composition():
    rng = np.random.default_rng(0)
    rules, ml = rng.random(1000), rng.random(1000)
    for alpha in (0.0, 0.3, 1.0):
        m = union_mask(rules, ml, 0.05, alpha)
        assert m.sum() == 50
        top_rules = np.argsort(-rules)[: int(round(alpha * 50))]
        assert m[top_rules].all()
    np.testing.assert_array_equal(union_mask(rules, ml, 0.05, 0.0), np.isin(np.arange(1000), np.argsort(-ml)[:50]))


def test_tiebreak_keeps_order_and_breaks_ties_by_amount():
    score = np.array([1.0, 2.0, 2.0, 0.5])
    amount = np.array([10.0, 5.0, 50.0, 1.0])
    r = tiebreak_by_amount(score, amount)
    assert list(np.argsort(-r)) == [2, 1, 0, 3]
    assert len(np.unique(r)) == 4


def test_bundle_has_consistent_decision_layer(bundle):
    from fraudscore.artifacts import load_spec

    spec = load_spec(bundle)
    dl = DecisionLayer(bundle, spec["model_version"])
    assert dl.calib_info["method"] in {"raw", "platt", "isotonic"}
    assert dl.thresholds["control"] <= dl.thresholds["deny"]
    p = dl.probability(np.linspace(0, 1, 50))
    assert (np.diff(p) >= -1e-12).all() and p.min() >= 0 and p.max() <= 1


def test_service_refuses_foreign_decision_layer(bundle, tmp_path):
    """Калибратор и пороги от другой модели — сервис не стартует (test_artifacts из плана)."""
    from fraudscore.artifacts import load_spec

    other = tmp_path / "b"
    shutil.copytree(bundle, other)
    path = other / THRESHOLDS_FILE
    thr = json.loads(path.read_text(encoding="utf-8"))
    thr["model_version"] = "lgbm-другая-модель"
    path.write_text(json.dumps(thr), encoding="utf-8")
    with pytest.raises(ValueError, match="не согласован"):
        DecisionLayer(str(other), load_spec(bundle)["model_version"])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_run_stage3_end_to_end(dataset, bundle, tmp_path):
    from fraudscore.stage3 import run_stage3

    out = run_stage3(dataset.copy(), bundle, output_dir=str(tmp_path), lgbm_params=SMALL, n_boot=50)
    for f in ["step3_calibration.csv", "reliability_test.png", CALIBRATOR_FILE, THRESHOLDS_FILE,
              "step3_thresholds_sensitivity.csv", "thresholds_shift.png", "step3_decision.csv",
              "step3_bootstrap.csv", "step3_choices.json"]:
        assert os.path.exists(tmp_path / f), f

    # слой решений из прогона совпадает со слоем, записанным при сборке бандла (тот же код и данные)
    for f in (CALIBRATOR_FILE, THRESHOLDS_FILE):
        a = json.loads((tmp_path / f).read_text(encoding="utf-8"))
        b = json.loads(open(os.path.join(bundle, f), encoding="utf-8").read())
        assert a == b, f

    dec = out["decision"]
    for q in (0.01, 0.03, 0.05):
        sub = dec[dec["share"] == q]
        assert sub["scheme"].str.startswith("A (").sum() == 1
        assert {"B (ML)", "D (правила как признаки)"} <= set(sub["scheme"])
        main = sub[~sub["scheme"].str.contains("70%")]
        assert np.allclose(main["alert_share"], main["alert_share"].iloc[0], atol=2 / len(dataset))

    boot = out["bootstrap"]
    assert (boot["dAmtRecall_lo"] <= boot["dAmtRecall"] + 1e-12).all()
    assert (boot["dAmtRecall"] <= boot["dAmtRecall_hi"] + 1e-12).all()
    assert boot["criterion_amount"].dropna().isin([True, False]).all()
    assert "критерий" in out["verdict"]
    sens = out["sensitivity"]
    assert len(sens) == 24 and sens["is_base"].sum() == 1
    capped = sens[sens["max_deny_share"].notna()]
    assert (capped["val_cal_deny_share"] <= 0.01 + 1e-9).all()
    assert (sens[sens["max_deny_share"].isna()]["val_cal_deny_share"] >= capped["val_cal_deny_share"].min()).all()
    assert set(out["choices"]["3%"]["val_cal_B_vs_D"]) == {"B", "D"}
