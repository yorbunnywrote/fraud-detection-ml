import numpy as np
import pandas as pd
import pytest

from fraudscore.config import CONTROL_SHARES
from fraudscore.metrics import alert_metrics, evaluate, top_share_mask
from fraudscore.rules import (
    RULE_WEIGHTS, any_enabled, apply_rules, fit_rule_thresholds, fit_rule_weights, rule_score,
    weights_dict,
)


# ---------------------------------------------------------------------------
# Правила
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def rules_on_dataset(dataset):
    th = fit_rule_thresholds(dataset)
    return th, apply_rules(dataset, th)


def test_every_weighted_rule_is_applied(rules_on_dataset):
    _, rules = rules_on_dataset
    assert set(RULE_WEIGHTS) | {"any"} == set(rules.columns)
    assert rules["any"].equals(rules[list(RULE_WEIGHTS)].any(axis=1))


def test_proxy_rule_matches_raw_values(dataset, rules_on_dataset):
    _, rules = rules_on_dataset
    expected = dataset["id_23"].astype(str).isin(["IP_PROXY:ANONYMOUS", "IP_PROXY:HIDDEN"])
    assert rules["R1_anon_proxy"].equals(expected)
    assert rules["R1_anon_proxy"].any()


def test_rules_without_session_do_not_fire_on_session_signals(dataset, rules_on_dataset):
    _, rules = rules_on_dataset
    no_sess = dataset["has_identity"] == 0
    assert not rules.loc[no_sess, "R1_anon_proxy"].any()
    assert not rules.loc[no_sess, "R4_new_device_big_amt"].any()


def test_rule_score_orders_levels_before_amount():
    th = {"amt_max": 1000.0}
    rules = pd.DataFrame({name: [False, False, False] for name in RULE_WEIGHTS})
    rules.loc[0, "R7_email_mismatch"] = True        # вес 1, крупная сумма
    rules.loc[1, "R1_anon_proxy"] = True            # вес 3, мелкая сумма
    rules.loc[2, "R7_email_mismatch"] = True        # вес 1, мелкая сумма
    amount = pd.Series([5000.0, 1.0, 10.0])
    s = rule_score(rules, amount, th)
    assert s[1] > s[0] > s[2]          # уровень скора важнее суммы; внутри уровня — сумма
    assert s[1] < 4 and s[0] < 2       # добавка за сумму меньше 1


def _rules_frame(columns: dict) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    frame = pd.DataFrame({name: np.zeros(n, dtype=bool) for name in RULE_WEIGHTS})
    for name, values in columns.items():
        frame[name] = values
    return frame


def test_fit_rule_weights_follow_lift():
    # базовая доля фрода 10%; R1 срабатывает на фроде, R5 — только на честных
    y = np.array([1] * 100 + [0] * 900)
    r1 = np.zeros(1000, dtype=bool); r1[:80] = True; r1[100:120] = True   # 80% фрода
    r5 = np.zeros(1000, dtype=bool); r5[200:400] = True                   # 0% фрода
    r7 = np.zeros(1000, dtype=bool); r7[:5] = True; r7[100:115] = True    # 25%, но мало срабатываний
    table = fit_rule_weights(_rules_frame({"R1_anon_proxy": r1, "R5_very_big_amt": r5,
                                           "R7_email_mismatch": r7}), y)
    w = weights_dict(table)
    assert w["R1_anon_proxy"] > w["R7_email_mismatch"] > 0
    assert w["R5_very_big_amt"] == 0.0           # lift < 1 -> правило выключено
    assert w["R8_far_distance"] == 0.0           # не срабатывает ни разу -> lift = 1
    # сглаживание: у редкого правила lift ближе к 1, чем точечная оценка 2.5
    lift_r7 = table.set_index("rule").loc["R7_email_mismatch", "lift_train"]
    assert 1 < lift_r7 < 2.5


def test_rule_score_v1_ignores_amount_and_any_enabled():
    rules = _rules_frame({"R1_anon_proxy": [True, False, False], "R5_very_big_amt": [False, True, False]})
    w = {name: 0.0 for name in RULE_WEIGHTS} | {"R1_anon_proxy": 2.0}
    s = rule_score(rules, weights=w)
    np.testing.assert_allclose(s, [2.0, 0.0, 0.0])
    assert any_enabled(rules, w).tolist() == [True, False, False]   # R5 выключено


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------
def test_top_share_mask_size():
    score = np.arange(1000, dtype=float)
    for s in CONTROL_SHARES:
        m = top_share_mask(score, s)
        assert m.sum() == int(np.ceil(s * 1000))
        assert m[-1] and not m[0]


def test_alert_metrics_by_hand():
    y = np.array([1, 1, 0, 0, 1])
    amt = np.array([100.0, 10.0, 50.0, 50.0, 90.0])
    mask = np.array([True, False, True, False, False])
    m = alert_metrics(y, amt, mask)
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["precision"] == pytest.approx(0.5)
    assert m["amount_recall"] == pytest.approx(100 / 200)


def test_evaluate_perfect_score():
    y = np.array([0] * 90 + [1] * 10)
    score = y.astype(float)
    res = evaluate("m", "test", y, score, np.ones(100), infer_sec=0.001)
    assert res["ROC-AUC"] == 1.0 and res["PR-AUC"] == 1.0
    # фрода 10%, на проверку уходит 5% — ловим ровно половину
    assert res["Recall@5%ctrl"] == pytest.approx(0.5)
    assert res["Prec@5%ctrl"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Правила v2: дерево на train
# ---------------------------------------------------------------------------
def _tree_frame(n=4000, seed=1):
    """Фрод почти только у продукта C с кредитной картой — дерево должно это найти."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "ProductCD": rng.choice(["W", "C"], n, p=[0.8, 0.2]),
        "card4": rng.choice(["visa", "mastercard"], n),
        "card6": rng.choice(["debit", "credit"], n),
        "DeviceType": pd.Series(rng.choice(["mobile", "desktop", None], n), dtype=object),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com"], n),
        "R_emaildomain": pd.Series([None] * n, dtype=object),
        "id_23": pd.Series([None] * n, dtype=object),
        "TransactionAmt": rng.lognormal(4, 1, n),
        "C1": rng.poisson(1.5, n).astype(float),
        "C2": rng.poisson(1.5, n).astype(float),
        "D1": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 300, n)).astype(float),
        "dist1": np.nan,
        "has_identity": (rng.random(n) < 0.3).astype(int),
    })
    risky = (df["ProductCD"] == "C") & (df["card6"] == "credit")
    y = np.where(risky, rng.random(n) < 0.5, rng.random(n) < 0.02).astype(int)
    return df, y


def test_rule_tree_finds_risky_segment_and_reads_as_rules():
    from fraudscore.rules import RuleTree

    df, y = _tree_frame()
    tree = RuleTree().fit(df, y)
    table = tree.table()
    assert 2 <= len(table) <= 8
    assert table["n_train"].sum() == len(df)
    top = table.iloc[0]
    assert "ProductCD = C" in top["rule"]
    assert "card6 = credit" in top["rule"] or "card6 ≠ debit" in top["rule"]   # при двух значениях одно и то же
    assert top["alert"] and top["lift_train"] > 5
    # скор = доля фрода в листе; alert совпадает с листьями, отмеченными в таблице
    s = tree.score(df)
    risky = ((df["ProductCD"] == "C") & (df["card6"] == "credit")).to_numpy()
    assert s[risky].mean() > 5 * s[~risky].mean()
    assert tree.alert(df).sum() == table.loc[table["alert"], "n_train"].sum()


def test_rule_tree_handles_unseen_categories():
    from fraudscore.rules import RuleTree

    df, y = _tree_frame()
    tree = RuleTree().fit(df, y)
    new = df.head(5).copy()
    new["ProductCD"] = "Z"                    # такого продукта не было в train
    assert np.isfinite(tree.score(new)).all()


def test_rule_tree_traversal_matches_sklearn_and_survives_json():
    import json

    from sklearn.tree import DecisionTreeClassifier

    from fraudscore.rules import RuleTree

    df, y = _tree_frame()
    tree = RuleTree().fit(df, y)
    ref = DecisionTreeClassifier(max_depth=3, min_samples_leaf=0.002, random_state=0).fit(tree._encode(df), y)

    new, _ = _tree_frame(n=2000, seed=7)
    new.loc[new.index[:300], "C1"] = np.nan                 # в train у C1 пропусков не было
    new.loc[new.index[300:600], "TransactionAmt"] = np.nan
    new.loc[new.index[600:700], "ProductCD"] = "Z"          # неизвестная категория
    X = tree._encode(new)
    np.testing.assert_array_equal(tree.leaves_encoded(X), ref.apply(X))

    restored = RuleTree.from_dict(json.loads(json.dumps(tree.to_dict())))
    np.testing.assert_array_equal(restored.leaves(new), tree.leaves(new))
    assert restored.table().equals(tree.table())
