"""
Блок 2 бэклога: свежесть модели (ML2), задержка меток (ML3), бэктест по возрасту модели (ML4),
детерминированное обучение (ML5). Ноутбук 08_backtest, расчёт — scripts/backtest_report.py.

Протокол (записан 15.11 до прогона; методика — PLAN.md, раздел 6; разбор — reports/arch_review.md):

  Модели — одна процедура для всех: признаки и параметры LightGBM продукта, обучение на днях [0, T)
  без ранней остановки, число деревьев n(T) = round(N_REF × строк(T) / ROWS_REF), где N_REF = 3 154 —
  ранняя остановка модели бандла (дни 0–119, ROWS_REF = 410 601 строка). T ∈ {60, 90, 105, 120, 135}.
  Обучение детерминированное (ML5): deterministic, force_row_wise, 4 потока, фиксированный seed.
  ML5 проверяется так: малая модель (50 тыс. строк train, 300 деревьев) обучается дважды, текст
  моделей должен совпасть. Модель бандла — ровно та модель, что оценивалась (тот же текст модели).

  Метрика решений — доля перехваченной суммы фрода при 3% на проверку (верх 3% окна по скору модели,
  λ = 0); вспомогательные — полнота при 3%, PR-AUC, ROC-AUC. Бутстреп — парный кластерный по клиентам
  (uid), 2 000 повторов.

  ML3 — цена задержки меток, val_cal (дни 135–149). M_120 — разрыв между концом обучения и началом
    окна 15 дней, M_105 — 30, M_90 — 45. Цена = M_105 − M_120 и M_90 − M_120 с 95% ДИ.
  ML2 — переобучение перед запуском. Шаг разрыва 30 → 15 дней = M_120 − M_105 на val_cal: ровно тот
    шаг, который даёт переобучение на днях 0–134 перед запуском с дня 150. Правило: если нижняя
    граница 95% ДИ Δ доли суммы > 0, в продукт идёт бандл M_135 (дни 0–134), а допущение «метки
    фрода приходят за 15 дней» записывается в ограничения; иначе — бандл M_120 (дни 0–119, как сейчас,
    но детерминированный). Прямое сравнение M_135 с M_120 на val_cal не делается: M_135 обучена
    вплотную к val_cal, и такое сравнение завысило бы выигрыш.
  ML4 — качество от возраста модели. Окна по 15 дней с 60 по 150 (до test), возраст = начало окна − T.
    В каждом окне сравниваются модели разного возраста на одних и тех же платежах:
    Δ(a) = метрика при возрасте a − метрика при возрасте 15. Возраст 15 — самая свежая модель,
    которая реально доступна: метки приходят с задержкой. Δ(a) усредняется по окнам, где есть оба
    возраста; ДИ — совместный бутстреп по клиентам.
    Частота переобучения k — наибольшее k ∈ {15, 30, 45, 60} дней, при котором Δ(15 + k) по доле
    суммы ≥ −2 п. п. (точечная оценка; «в пределах 1–2 п. п. — проще», раздел 6). Если не проходит
    и k = 15 — «чаще раза в 15 дней». Окна test (дни 150+) — только итоговая проверка, в выбор k
    не входят.
  Второе разбиение для главного вывода: обучение [0, 90), выбор [90, 105), проверка [105, 135).
    ML — M_90, вероятность — Platt на [90, 105). Правила v0 / v1 / v2 обучаются на [0, 90). Выбор
    версии правил и λ — протоколом fraudscore.policy на [90, 105), итог и критерий достаточного
    прироста — на [105, 135), с политикой и без неё (λ = 0, как в этапе 3).

  Выгрузки ноутбука: скоры всех моделей по платежам с дня 60 и скоры правил второго разбиения
  (backtest_scores.parquet); бандлы M_120 и M_135 с калибратором и порогами на val_cal; для каждого —
  вход протокола ML1 (policy_inputs_T*.parquet) и тестовый месяц (test_month_T*.parquet). Это данные
  соревнования, в git они не попадают.
"""

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from fraudscore.config import (
    AMOUNT_COL, DAY_COL, FEATURE_SETS, ID_COL, PRODUCT_FEATURE_SET, TARGET, UID_COL,
)
from fraudscore.metrics import alert_metrics, paired_bootstrap, paired_bootstrap_masks, top_share_mask

N_REF = 3154
ROWS_REF = 410_601
TRAIN_ENDS = (60, 90, 105, 120, 135)
BUNDLE_ENDS = (120, 135)
DETERMINISTIC = {"deterministic": True, "force_row_wise": True, "n_jobs": 4}
WINDOW = 15
FIRST_DAY = 60
VAL_END = 150                      # окна до test
LAST_DAY = 10_000
SHARE = 0.03
BASE_AGE = 15                      # самая свежая реально доступная модель: задержка меток
AGE_TOLERANCE = 0.02               # 2 п. п. доли суммы
RETRAIN_STEPS = (15, 30, 45, 60)
SPLIT2 = {"train_end": 90, "select": (90, 105), "check": (105, 135)}
N_BOOT = 2000
SCORES_FILE = "backtest_scores.parquet"


def score_col(t: int) -> str:
    return f"score_T{t}"


def n_trees_for(n_rows: int) -> int:
    return max(1, int(round(N_REF * n_rows / ROWS_REF)))


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Kaggle: обучение и выгрузки
# ---------------------------------------------------------------------------
def train_window(df: pd.DataFrame, end_day: int, feats: list[str], lgbm_params: dict | None = None,
                 n_trees: int | None = None) -> tuple:
    """Модель на днях [0, end_day) по процедуре протокола -> (booster, текст модели, сводка)."""
    from fraudscore.models import build_lgbm

    tr = df[df[DAY_COL] < end_day]
    n = n_trees or n_trees_for(len(tr))
    t0 = time.time()
    model = build_lgbm(**{**DETERMINISTIC, **(lgbm_params or {}), "n_estimators": n})
    model.fit(tr[feats], tr[TARGET].to_numpy())
    text = model.booster_.model_to_string()
    info = {"train_days": [0, end_day], "rows": int(len(tr)), "fraud_rate": round(float(tr[TARGET].mean()), 5),
            "n_trees": n, "fit_minutes": round((time.time() - t0) / 60, 1), "sha256": sha256_text(text)}
    return model.booster_, text, info


def determinism_check(df: pd.DataFrame, feats: list[str], n_rows: int = 50_000, n_trees: int = 300,
                      seed: int = 0) -> dict:
    """ML5: малая модель дважды с параметрами протокола -> одинаковый текст модели."""
    from fraudscore.models import build_lgbm

    tr = df[df[DAY_COL] < 120]
    tr = tr.sample(min(n_rows, len(tr)), random_state=seed)
    texts = []
    for _ in range(2):
        m = build_lgbm(**{**DETERMINISTIC, "n_estimators": n_trees})
        m.fit(tr[feats], tr[TARGET].to_numpy())
        texts.append(m.booster_.model_to_string())
    return {"rows": int(len(tr)), "n_trees": n_trees, "params": DETERMINISTIC,
            "identical": texts[0] == texts[1], "sha256": [sha256_text(t) for t in texts]}


def rule_scores_frame(df: pd.DataFrame, train_end: int, rows: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Сырые и калиброванные (PAV на обучении) скоры правил v0 / v1 / v2, обученных на днях [0, train_end)."""
    from fraudscore.numpy_impl.isotonic import IsotonicCalibrator
    from fraudscore.policy import VERSIONS, raw_rule_scores
    from fraudscore.rules import RuleTree, apply_rules, fit_rule_thresholds, fit_rule_weights, weights_dict

    train = df[df[DAY_COL] < train_end]
    y = train[TARGET].to_numpy()
    th = fit_rule_thresholds(train)
    w1 = weights_dict(fit_rule_weights(apply_rules(train, th), y))
    tree = RuleTree().fit(train, y)
    raw_tr, raw = raw_rule_scores(train, th, w1, tree), raw_rule_scores(rows, th, w1, tree)
    out = pd.DataFrame(index=rows.index)
    for v in VERSIONS:
        out[f"rule_raw_{v}{suffix}"] = raw[v]
        out[f"rule_p_{v}{suffix}"] = IsotonicCalibrator().fit(raw_tr[v], y).predict(raw[v])
    return out


def run_backtest(df: pd.DataFrame, out_dir: str, train_ends=TRAIN_ENDS, bundle_ends=BUNDLE_ENDS,
                 lgbm_params: dict | None = None, n_trees: dict | None = None, n_samples: int = 500,
                 determinism_rows: int = 50_000, determinism_trees: int = 300) -> dict:
    """Ноутбук 08_backtest: модели, скоры, бандлы и выгрузки (пути — в docstring модуля)."""
    from fraudscore.artifacts import export_bundle
    from fraudscore.month import MONTH_FILE, export_month
    from fraudscore.policy import POLICY_FILE, export_policy_inputs

    feats = FEATURE_SETS[PRODUCT_FEATURE_SET]
    data_dir, rep_dir, art_dir = (os.path.join(out_dir, d) for d in ("backtest", "reports", "artifacts"))
    for d in (data_dir, rep_dir, art_dir):
        os.makedirs(d, exist_ok=True)

    det = determinism_check(df, feats, determinism_rows, determinism_trees)
    print(f"[ML5] детерминизм: {det['identical']} ({det['rows']:,} строк, {det['n_trees']} деревьев)", flush=True)

    base = df.loc[df[DAY_COL] >= FIRST_DAY, [ID_COL, DAY_COL, AMOUNT_COL, TARGET]].copy()
    base[UID_COL] = df.loc[base.index, UID_COL].astype("string")
    infos, texts = {}, {}
    for t in train_ends:
        booster, text, info = train_window(df, t, feats, lgbm_params, (n_trees or {}).get(t))
        rows = df[DAY_COL] >= max(t, FIRST_DAY)
        base[score_col(t)] = np.nan
        base.loc[rows[rows].index, score_col(t)] = booster.predict(df.loc[rows, feats])
        infos[t] = info
        if t in bundle_ends:
            texts[t] = text
        print(f"[M_{t}] {info['rows']:,} строк, {info['n_trees']} деревьев, {info['fit_minutes']} мин", flush=True)

    s2 = SPLIT2
    rows2 = df[(df[DAY_COL] >= s2["select"][0]) & (df[DAY_COL] < s2["check"][1])]
    base = base.join(rule_scores_frame(df, s2["train_end"], rows2, "_s2"))
    base.to_parquet(os.path.join(data_dir, SCORES_FILE), compression="zstd", index=False)
    with open(os.path.join(rep_dir, "backtest_models.json"), "w", encoding="utf-8") as f:
        json.dump({"models": {str(t): i for t, i in infos.items()}, "determinism": det,
                   "procedure": {"n_ref": N_REF, "rows_ref": ROWS_REF, "params": DETERMINISTIC}},
                  f, ensure_ascii=False, indent=1)

    bundles = {}
    for t in bundle_ends:
        bdir = os.path.join(art_dir, f"T{t}")
        spec = export_bundle(df, bdir, model_str=texts[t], train_end_day=t, onnx=False, n_samples=n_samples)
        export_policy_inputs(df, bdir, os.path.join(data_dir, f"T{t}", POLICY_FILE), train_end_day=t)
        export_month(df, bdir, os.path.join(data_dir, f"T{t}", MONTH_FILE))
        bundles[t] = spec["model_version"]
    return {"models": infos, "determinism": det, "bundles": bundles}


# ---------------------------------------------------------------------------
# Локально: окна, возраст модели, решения протокола
# ---------------------------------------------------------------------------
def windows(lo: int = FIRST_DAY, hi: int = VAL_END) -> list[tuple[int, int]]:
    return [(s, s + WINDOW) for s in range(lo, hi, WINDOW)]


TEST_WINDOWS = [(150, 165), (165, LAST_DAY)]


def window_rows(scores: pd.DataFrame, w: tuple[int, int]) -> pd.DataFrame:
    return scores[(scores[DAY_COL] >= w[0]) & (scores[DAY_COL] < w[1])]


def window_table(scores: pd.DataFrame, train_ends=TRAIN_ENDS, wins=None, share: float = SHARE) -> pd.DataFrame:
    """Метрики каждой модели в каждом окне, где она уже обучена (возраст ≥ 0)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    for w in (wins or windows()):
        part = window_rows(scores, w)
        y, amt = part[TARGET].to_numpy(float), part[AMOUNT_COL].to_numpy(float)
        for t in train_ends:
            if t > w[0]:
                continue
            s = part[score_col(t)].to_numpy(float)
            m = alert_metrics(y, amt, top_share_mask(s, share))
            rows.append({"window": f"{w[0]}–{min(w[1], int(part[DAY_COL].max()) + 1)}", "start": w[0], "T": t,
                         "age": w[0] - t, "n": len(part), "fraud_rate": float(y.mean()),
                         "ROC-AUC": float(roc_auc_score(y, s)), "PR-AUC": float(average_precision_score(y, s))} | m)
    return pd.DataFrame(rows)


def _masks(part: pd.DataFrame, t: int, share: float) -> np.ndarray:
    return top_share_mask(part[score_col(t)].to_numpy(float), share)


def age_deltas(scores: pd.DataFrame, train_ends=TRAIN_ENDS, wins=None, base_age: int = BASE_AGE,
               share: float = SHARE, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Δ доли суммы и полноты «возраст a − возраст base_age» в каждом окне, где есть оба возраста."""
    rows = []
    for w in (wins or windows()):
        part = window_rows(scores, w)
        ages = {w[0] - t: t for t in train_ends if t <= w[0]}
        if base_age not in ages:
            continue
        y, amt, g = part[TARGET].to_numpy(float), part[AMOUNT_COL].to_numpy(float), part[UID_COL].to_numpy()
        mb = _masks(part, ages[base_age], share)
        for a, t in sorted(ages.items()):
            if a == base_age:
                continue
            b = paired_bootstrap_masks(y, amt, _masks(part, t, share), mb, g, n_boot=n_boot)
            rows.append({"start": w[0], "end": w[1], "age": a, "T": t, "T_base": ages[base_age]} | b)
    return pd.DataFrame(rows)


def pooled_age_effect(scores: pd.DataFrame, deltas: pd.DataFrame, share: float = SHARE,
                      n_boot: int = N_BOOT, seed: int = 0, chunk: int = 50) -> pd.DataFrame:
    """Среднее Δ(a) по окнам с совместным бутстрепом клиентов (одни и те же клиенты во всех окнах)."""
    codes = pd.factorize(scores[UID_COL], use_na_sentinel=False)[0]
    n_groups = int(codes.max()) + 1
    y, amt = scores[TARGET].to_numpy(float), scores[AMOUNT_COL].to_numpy(float)

    def gsum(v):
        return np.bincount(codes, weights=v, minlength=n_groups)

    out = []
    rng = np.random.default_rng(seed)
    for a, grp in deltas.groupby("age"):
        items = []
        for r in grp.itertuples():
            inw = ((scores[DAY_COL] >= r.start) & (scores[DAY_COL] < r.end)).to_numpy()
            part = scores[inw]
            ma, mb = np.zeros(len(y), bool), np.zeros(len(y), bool)
            ma[np.where(inw)[0][_masks(part, r.T, share)]] = True
            mb[np.where(inw)[0][_masks(part, r.T_base, share)]] = True
            items.append((gsum(y * amt * ma), gsum(y * amt * mb), gsum(y * amt * inw),
                          gsum(y * ma), gsum(y * mb), gsum(y * inw)))

        def stat(c):
            d_amt = np.mean([(c @ fa - c @ fb) / (c @ F) for fa, fb, F, *_ in items], axis=0)
            d_rec = np.mean([(c @ ra - c @ rb) / (c @ R) for *_, ra, rb, R in items], axis=0)
            return d_amt, d_rec

        point = stat(np.ones(n_groups))
        boot_a, boot_r = [], []
        for start in range(0, n_boot, chunk):
            m = min(chunk, n_boot - start)
            C = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=m).astype(float)
            da, dr = stat(C)
            boot_a.append(np.atleast_1d(da))
            boot_r.append(np.atleast_1d(dr))
        boot_a, boot_r = np.concatenate(boot_a), np.concatenate(boot_r)
        lo_a, hi_a = np.percentile(boot_a, [2.5, 97.5])
        lo_r, hi_r = np.percentile(boot_r, [2.5, 97.5])
        out.append({"age": int(a), "windows": int(len(grp)), "dAmtRecall": float(point[0]),
                    "dAmtRecall_lo": float(lo_a), "dAmtRecall_hi": float(hi_a), "dRecall": float(point[1]),
                    "dRecall_lo": float(lo_r), "dRecall_hi": float(hi_r)})
    return pd.DataFrame(out).sort_values("age").reset_index(drop=True)


def retrain_every(pooled: pd.DataFrame, base_age: int = BASE_AGE, tolerance: float = AGE_TOLERANCE,
                  steps=RETRAIN_STEPS) -> dict:
    """Наибольший шаг k, при котором Δ(base_age + k) ≥ −tolerance; Δ берётся по доле суммы."""
    by_age = pooled.set_index("age")["dAmtRecall"].to_dict()
    ok, checked = None, []
    for k in steps:
        d = by_age.get(base_age + k)
        checked.append({"k": k, "age": base_age + k, "dAmtRecall": d})
        if d is None or d < -tolerance:
            break
        ok = k
    return {"retrain_every_days": ok, "rule": f"наибольшее k, при котором Δ({base_age} + k) ≥ −{tolerance:.0%}",
            "checked": checked}


def freshness(scores: pd.DataFrame, share: float = SHARE, n_boot: int = N_BOOT) -> dict:
    """ML3 и ML2 на val_cal: цена задержки меток и решение о переобучении перед запуском."""
    part = window_rows(scores, (135, 150))
    y, amt, g = part[TARGET].to_numpy(), part[AMOUNT_COL].to_numpy(float), part[UID_COL].to_numpy()
    res = {}
    for t_old in (105, 90):
        b = paired_bootstrap(y, amt, part[score_col(t_old)], part[score_col(120)], groups=g, share=share,
                             n_boot=n_boot)
        res[f"M_{t_old} − M_120"] = {k: float(v) for k, v in b.items()}
    step = res["M_105 − M_120"]
    key = f"dAmtRecall@{share:.0%}"
    # шаг 30 -> 15 дней = M_120 − M_105: знак обратный
    gain = {"dAmtRecall": -step[key], "lo": -step[f"{key}_hi"], "hi": -step[f"{key}_lo"],
            "dPR-AUC": -step["dPR-AUC"], "dPR-AUC_lo": -step["dPR-AUC_hi"], "dPR-AUC_hi": -step["dPR-AUC_lo"]}
    retrain = gain["lo"] > 0
    return {"label_delay_cost": res, "step_30_to_15": gain, "retrain": bool(retrain),
            "bundle": "T135" if retrain else "T120",
            "rule": "M_120 − M_105 на val_cal: нижняя граница 95% ДИ Δ доли суммы > 0 -> бандл M_135"}


def split2_frames(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Второе разбиение: (окно выбора, окно проверки) в формате fraudscore.policy."""
    from fraudscore.policy import VERSIONS

    s2 = SPLIT2
    cols = {score_col(s2["train_end"]): "score"} | {f"rule_{k}_{v}_s2": f"rule_{k}_{v}"
                                                     for v in VERSIONS for k in ("raw", "p")}
    keep = [TARGET, AMOUNT_COL, UID_COL, DAY_COL, *cols]
    sel = window_rows(scores, s2["select"])[keep].rename(columns=cols).reset_index(drop=True)
    chk = window_rows(scores, s2["check"])[keep].rename(columns=cols).reset_index(drop=True)
    return sel, chk


def split2_tables(scores: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """Главный вывод на втором разбиении: протокол ML1 на окне выбора, итог на окне проверки."""
    from fraudscore.numpy_impl.isotonic import PlattCalibrator
    from fraudscore.policy import choose, final_tables

    sel, chk = split2_frames(scores)
    cal = PlattCalibrator().fit(sel["score"].to_numpy(), sel[TARGET].to_numpy())
    p_sel, p_chk = cal.predict(sel["score"].to_numpy()), cal.predict(chk["score"].to_numpy())
    choices = choose(sel, p_sel, n_boot=n_boot)
    queues, boot = final_tables(chk, p_chk, choices, n_boot=n_boot)
    return {"choices": choices, "queues": queues, "bootstrap": boot,
            "sizes": {"select": len(sel), "check": len(chk)}}


def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)

