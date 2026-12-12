"""
Этап 1: подготовка данных, временное разбиение и базовые модели.

Базовые модели:
  0. Экспертные правила (эталон «как сейчас»): срабатывание `any` и скор правил;
     v0 — экспертные веса, v1 — веса настроены на train,
     v2 — правила, выведенные из истории (дерево глубины 3 на train)
  1. Логистическая регрессия (ядро признаков)
  2. LightGBM на ядре признаков (~100, без V*)
  3. LightGBM на полном наборе (~434, с V*)

Диагностика на test:
  - сравнение моделей с правилами при одинаковой доле ручной проверки;
  - срезы «есть сессия / нет сессии» (основа для Early vs Late Fusion);
  - срезы «известный клиент / новый клиент» (суррогатный ID), чтобы отделить
    обобщение от запоминания карт.

Запуск: notebooks/02_baseline.ipynb в Kaggle или `python -m fraudscore.baseline`.
Результаты: OUTPUT_DIR/step1_results.csv, step1_vs_rules.csv, step1_segments.csv, step1_rules.csv,
step1_rules_v2.csv (читаемые правила v2 с метриками train и test)
"""

import os

import pandas as pd

from fraudscore.config import (
    AMOUNT_COL, CONTROL_SHARES, FEATURE_SETS, OUTPUT_DIR, TARGET, UID_COL,
)
from fraudscore.data import add_day, load_cached, load_raw, split_by_time, strings_to_category
from fraudscore.features import add_history, build_features
from fraudscore.metrics import alert_metrics, evaluate, segment_report, top_share_mask
from fraudscore.models import build_lgbm, build_logreg, fit_lgbm, timed_predict
from fraudscore.rules import (
    RuleTree, any_enabled, apply_rules, fit_rule_thresholds, fit_rule_weights, rule_score,
    weights_dict,
)


def prepare_dataset(data_dir: str | None = None, cache_path: str | None = None) -> pd.DataFrame:
    """Сырые CSV -> таблица со всеми признаками (с кешем в parquet, если указан путь).

    Признаки по истории (add_history) считаются здесь, в пакетном режиме: история — сама таблица.
    """
    def build():
        df = add_day(load_raw(data_dir))
        df = add_history(build_features(df))
        return strings_to_category(df, exclude=(UID_COL,))

    return load_cached(cache_path, build) if cache_path else build()


def compare_with_rules(y, amt, rule_alerts: dict, rule_scores: dict, model_scores: dict) -> pd.DataFrame:
    """Модели против правил при одинаковой доле ручной проверки.

    rule_alerts — срабатывания `any` каждой версии правил: модели сравниваются при той доле,
    на которой реально срабатывают правила (она может быть большой);
    1/3/5% — рабочие доли, правила ранжируются своим скором.
    """
    rows = []
    for rule_name, alert in rule_alerts.items():
        share = alert.mean()
        rows.append({"model": rule_name, "alert_share": share, **alert_metrics(y, amt, alert)})
        for name, p in model_scores.items():
            rows.append({"model": name, "alert_share": share,
                         **alert_metrics(y, amt, top_share_mask(p, share))})
    for s in CONTROL_SHARES:
        for name, p in {**rule_scores, **model_scores}.items():
            rows.append({"model": name, "alert_share": s,
                         **alert_metrics(y, amt, top_share_mask(p, s))})
    return pd.DataFrame(rows)


def rule_tree_report(tree: RuleTree, test: pd.DataFrame, y_te, amt_te) -> pd.DataFrame:
    """Листья v2 как правила: статистика train (по ней правило выведено) и что оно даёт на test."""
    table = tree.table()
    leaves_te = tree.leaves(test)
    test_stats = []
    for leaf in table["leaf"]:
        mask = leaves_te == leaf
        test_stats.append({"leaf": leaf, "alert_share_test": mask.mean(),
                           **{f"{k}_test": v for k, v in alert_metrics(y_te, amt_te, mask).items()}})
    return table.merge(pd.DataFrame(test_stats), on="leaf", how="left")


def run_baseline(df: pd.DataFrame, output_dir: str = OUTPUT_DIR,
                 feature_sets: tuple = ("core", "full"), lgbm_params: dict | None = None) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    print("[INFO] Временное разбиение:")
    parts = split_by_time(df)
    train, val_es, test = parts["train"], parts["val_es"], parts["test"]
    y_tr, y_es, y_te = train[TARGET].values, val_es[TARGET].values, test[TARGET].values
    amt_te = test[AMOUNT_COL].values

    results, segments, scores_te = [], [], {}
    n_models = 1 + len(feature_sets)

    # --- 0. Правила: v0 (экспертные веса), v1 (веса на train), v2 (дерево на train) ---
    print("\n[0] Экспертные правила...")
    th = fit_rule_thresholds(train)
    rules_te = apply_rules(test, th)
    weights_v1 = fit_rule_weights(apply_rules(train, th), y_tr)
    w1 = weights_dict(weights_v1)
    rules_df = pd.DataFrame([
        {"rule": col, "alert_share": rules_te[col].mean(),
         **alert_metrics(y_te, amt_te, rules_te[col].values)}
        for col in rules_te.columns
    ]).merge(weights_v1, on="rule", how="left")
    tree = RuleTree().fit(train, y_tr)
    rules_v2 = rule_tree_report(tree, test, y_te, amt_te)
    rule_scores_te = {
        "Правила v0 (скор)": rule_score(rules_te, test[AMOUNT_COL], th),
        "Правила v1 (скор)": rule_score(rules_te, weights=w1),
        "Правила v2 (скор)": tree.score(test),
    }
    rule_alerts_te = {
        "Правила v0 (any)": rules_te["any"].values,
        "Правила v1 (any)": any_enabled(rules_te, w1).values,
        "Правила v2 (any)": tree.alert(test),
    }
    for name, s in rule_scores_te.items():
        results.append(evaluate(name, "test", y_te, s, amt_te))
    print(rules_df.round(4).to_string(index=False))
    print("\nПравила v2 (листья дерева, по убыванию доли фрода на train):")
    print(rules_v2.round(4).to_string(index=False))

    # --- 1. LogReg (ядро) ---
    print(f"\n[1/{n_models}] Логистическая регрессия (core)...")
    feats = FEATURE_SETS["core"]
    lr = build_logreg(train[feats])
    lr.fit(train[feats], y_tr)
    p, sec = timed_predict(lr, test[feats])
    scores_te["LogReg core"] = p
    results.append(evaluate("LogReg core", "test", y_te, p, amt_te, sec))

    # --- 2–3. LightGBM ---
    for i, fs in enumerate(feature_sets, start=2):
        name = f"LightGBM {fs}"
        feats = FEATURE_SETS[fs]
        print(f"[{i}/{n_models}] {name} ({len(feats)} признаков)...")
        model = fit_lgbm(build_lgbm(**(lgbm_params or {})),
                         train[feats], y_tr, val_es[feats], y_es)
        print(f"      деревьев после early stopping: {model.best_iteration_}")
        p_es, _ = timed_predict(model, val_es[feats])
        results.append(evaluate(name, "val_es", y_es, p_es, val_es[AMOUNT_COL].values))
        p, sec = timed_predict(model, test[feats])
        scores_te[name] = p
        results.append(evaluate(name, "test", y_te, p, amt_te, sec))

    # --- Сравнение с правилами и срезы ---
    cmp_df = compare_with_rules(y_te, amt_te, rule_alerts_te, rule_scores_te, scores_te)
    train_uids = set(train[UID_COL])
    for name, p in {**rule_scores_te, **scores_te}.items():
        segments += segment_report(name, test, p, train_uids)

    out = {
        "results": pd.DataFrame(results),
        "vs_rules": cmp_df,
        "segments": pd.DataFrame(segments),
        "rules": rules_df,
        "rules_v2": rules_v2,
    }
    for key, frame in out.items():
        frame.to_csv(os.path.join(output_dir, f"step1_{key}.csv"), index=False)

    print("\n=== ИТОГИ ЭТАПА 1 ===")
    print(out["results"].round(4).to_string(index=False))
    print("\n=== МОДЕЛИ ПРОТИВ ПРАВИЛ (test) ===")
    print(cmp_df.round(4).to_string(index=False))
    print("\n=== СРЕЗЫ (test) ===")
    print(out["segments"].round(4).to_string(index=False))
    print(f"\n[INFO] CSV сохранены в {output_dir}")
    return out


if __name__ == "__main__":
    run_baseline(prepare_dataset())
