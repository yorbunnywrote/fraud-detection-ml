"""
ML1: очередь на проверку по ожидаемому ущербу — приоритет = вероятность фрода × сумма^λ.

Протокол (записан 15.11 до расчёта на val_cal; методика — PLAN.md, раздел 6):

  Зачем. Главная метрика проекта — доля перехваченной суммы фрода при доле проверки 1/3/5%,
  а очередь до сих пор строилась по вероятности. В матрице потерь проекта пропуск стоит суммы
  платежа, а проверка — C_ctrl, поэтому проверять выгодно, если p · сумма > C_ctrl: оптимальная
  по потерям очередь — по p · сумма (λ = 1). λ < 1 — компромисс: меньше ставка на сумму, больше
  найденных случаев. λ = 0 — нынешняя очередь.

  Семейство: priority = p × amount^λ, λ ∈ LAMBDAS = {0, 0.25, 0.5, 0.75, 1}.
    ML      — p: калиброванная вероятность модели продукта (calibrator.json бандла, Platt на val_cal).
    Правила — p: доля фрода на train для уровня скора правил, изотоническая калибровка (PAV)
              сырого скора v0 / v1 / v2 на train. Порядок уровней при λ = 0 не меняется.
    Ничьи разбиваются по сырому скору, затем по сумме (крупнее выше), как в этапе 3: при λ = 0
    очереди совпадают с главной таблицей этапа 3.
    Очередь — верх доли q потока по приоритету, q ∈ {1, 3, 5}%.

  Правило выбора — на val_cal, для каждой доли q и для каждой стороны отдельно (у правил вместе
  с версией, то есть по парам «версия × λ»):
    1. доля перехваченной суммы для каждого кандидата;
    2. кандидат — наименьшее λ, у которого доля суммы ниже максимума не больше чем на TOLERANCE
       (1 п. п.); при равных λ — с большей долей суммы. Меньшее λ сохраняет больше найденных
       случаев: «в пределах 1 п. п. — более простой вариант», как в разделе 6;
    3. кандидат принимается, если нижняя граница 95% ДИ парного кластерного бутстрепа (клиенты
       uid, N_BOOT повторов) разницы доли суммы «кандидат − нынешний вариант» на val_cal больше 0.
       Нынешний вариант: у ML — λ = 0, у правил — лучшая версия при λ = 0, как в этапе 3.
       Иначе остаётся нынешний вариант.
  λ для сервиса — выбор ML при q = 3% (квота control продукта).

  Test — только итоговые таблицы:
    - ML: выбранное λ против λ = 0 при каждой q (парный бутстреп по клиентам);
    - главная таблица «ML против правил»: обе стороны со своим выбором на val_cal, тот же
      критерий достаточного прироста, что в этапе 3 (ДИ Δ доли суммы > 0 и Δ ≥ +10 п. п.;
      альтернативно — полнота ML при 0.7·q значимо выше полноты правил при q).
  Сервис: deny — по вероятности, порог бандла не меняется (отказ крупному легитимному платежу
  дорог). control — среди остальных платежей по приоритету; порог приоритета подбирается так,
  чтобы доля control на val_cal была той же, что у нынешних порогов (та же нагрузка на аналитиков).

  Угроза валидности: диагностика на test (reports/month_diagnostics.txt, раздел A, только ML,
  λ ∈ {0, 0.5, 1}) была посмотрена до записи протокола. Записывается в раздел «Угрозы
  валидности» отчёта (ML7).

Kaggle (ноутбук 06_month): export_policy_inputs выгружает val_cal и test — метку, сумму, день,
клиента, скор модели бандла, сырые и калиброванные скоры правил. Это данные соревнования,
в git файл не попадает. Расчёт — локально (scripts/policy_report.py).
"""

import json
import math
import os

import numpy as np
import pandas as pd

from fraudscore.config import AMOUNT_COL, CONTROL_SHARES, COSTS, DAY_COL, ID_COL, TARGET, UID_COL
from fraudscore.metrics import alert_metrics, paired_bootstrap_masks

LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TOLERANCE = 0.01          # 1 п. п. доли суммы
N_BOOT = 2000
MIN_GAIN = 0.10           # критерий достаточного прироста этапа 3
ALT_SHARE_FACTOR = 0.7
PRODUCT_SHARE = COSTS["max_control_share"]
VERSIONS = ("v0", "v1", "v2")
POLICY_FILE = "policy_inputs.parquet"
ML = "ML"


# ---------------------------------------------------------------------------
# Kaggle: выгрузка
# ---------------------------------------------------------------------------
def raw_rule_scores(part: pd.DataFrame, th: dict, w1: dict, tree) -> dict:
    """Сырые скоры правил без добавки за сумму: сумма учитывается при разбиении ничьих."""
    from fraudscore.rules import apply_rules, rule_score

    flags = apply_rules(part, th)
    return {"v0": rule_score(flags), "v1": rule_score(flags, weights=w1), "v2": tree.score(part)}


def export_policy_inputs(df: pd.DataFrame, bundle_dir: str, out_path: str,
                         train_end_day: int | None = None) -> pd.DataFrame:
    """val_cal и test: метка, сумма, день, клиент, скор модели бандла, скоры правил (Kaggle).
    train_end_day — правила обучаются на тех же днях [0, T), что и модель бандла (ML2)."""
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score

    from fraudscore.artifacts import NATIVE_FILE, load_spec
    from fraudscore.data import split_by_time
    from fraudscore.numpy_impl.isotonic import IsotonicCalibrator
    from fraudscore.rules import RuleTree, apply_rules, fit_rule_thresholds, fit_rule_weights, weights_dict

    spec = load_spec(bundle_dir)
    parts = split_by_time(df, verbose=False)
    train = parts["train"] if train_end_day is None else df[df[DAY_COL] < train_end_day]
    y_tr = train[TARGET].to_numpy()
    th = fit_rule_thresholds(train)
    w1 = weights_dict(fit_rule_weights(apply_rules(train, th), y_tr))
    tree = RuleTree().fit(train, y_tr)
    raw_tr = raw_rule_scores(train, th, w1, tree)
    rule_cal = {v: IsotonicCalibrator().fit(raw_tr[v], y_tr) for v in VERSIONS}
    with open(os.path.join(bundle_dir, NATIVE_FILE), encoding="utf-8") as f:
        booster = lgb.Booster(model_str=f.read())

    frames = []
    for name in ("val_cal", "test"):
        p = parts[name]
        raw = raw_rule_scores(p, th, w1, tree)
        out = pd.DataFrame({
            "split": name, ID_COL: p[ID_COL].to_numpy(), DAY_COL: p[DAY_COL].to_numpy(),
            AMOUNT_COL: p[AMOUNT_COL].to_numpy(float), TARGET: p[TARGET].to_numpy(),
            UID_COL: p[UID_COL].astype("string").to_numpy(), "score": booster.predict(p[spec["features"]]),
        })
        for v in VERSIONS:
            out[f"rule_raw_{v}"] = raw[v]
            out[f"rule_p_{v}"] = rule_cal[v].predict(raw[v])
        frames.append(out)
    res = pd.concat(frames, ignore_index=True)

    cal = res[res["split"] == "val_cal"]
    ap = float(average_precision_score(cal[TARGET], cal["score"]))
    ref = (spec.get("metrics_val_cal") or {}).get("PR-AUC")
    print(f"[INFO] {spec['model_version']}: val_cal {len(cal):,}, test {len(res) - len(cal):,}; "
          f"val_cal PR-AUC {ap:.4f}" + (f" (в бандле {ref:.4f})" if ref is not None else ""))
    if ref is not None and abs(ap - ref) > 1e-4:
        raise AssertionError("Скоры модели не совпадают с бандлом: другие данные или признаки")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    res.to_parquet(out_path, compression="zstd", index=False)
    print(f"[INFO] {out_path}: {os.path.getsize(out_path) / 2**20:.1f} МБ")
    return res


# ---------------------------------------------------------------------------
# Очередь по приоритету
# ---------------------------------------------------------------------------
def priority(p, amount, lam: float) -> np.ndarray:
    """p × amount^λ; при λ = 0 — сама вероятность."""
    p = np.asarray(p, float)
    return p if lam == 0 else p * np.power(np.asarray(amount, float), lam)


def queue_order(p, amount, lam: float, raw=None) -> np.ndarray:
    """Индексы по убыванию приоритета; ничьи — по сырому скору, затем по сумме (крупнее выше)."""
    amount = np.asarray(amount, float)
    raw = np.asarray(p, float) if raw is None else np.asarray(raw, float)
    return np.lexsort((-amount, -raw, -priority(p, amount, lam)))


def queue_mask(p, amount, lam: float, share: float, raw=None) -> np.ndarray:
    """Верх доли share потока по приоритету: столько же платежей, сколько в top_share_mask."""
    n = len(amount)
    mask = np.zeros(n, dtype=bool)
    mask[queue_order(p, amount, lam, raw)[: max(1, math.ceil(share * n))]] = True
    return mask


# ---------------------------------------------------------------------------
# Стороны сравнения: ML и три версии правил
# ---------------------------------------------------------------------------
def sides(frame: pd.DataFrame, ml_prob) -> dict:
    """Имя стороны -> (вероятность, сырой скор для ничьих)."""
    out = {ML: (np.asarray(ml_prob, float), frame["score"].to_numpy(float))}
    for v in VERSIONS:
        out[f"правила {v}"] = (frame[f"rule_p_{v}"].to_numpy(float), frame[f"rule_raw_{v}"].to_numpy(float))
    return out


def policy_grid(frame: pd.DataFrame, ml_prob, shares=CONTROL_SHARES, lambdas=LAMBDAS) -> pd.DataFrame:
    """Полнота, точность и доля суммы для каждой стороны × λ × q."""
    y, amt = frame[TARGET].to_numpy(float), frame[AMOUNT_COL].to_numpy(float)
    rows = []
    for name, (p, raw) in sides(frame, ml_prob).items():
        for lam in lambdas:
            order = queue_order(p, amt, lam, raw)
            for q in shares:
                mask = np.zeros(len(y), dtype=bool)
                mask[order[: max(1, math.ceil(q * len(y)))]] = True
                rows.append({"side": name, "lambda": lam, "share": q} | alert_metrics(y, amt, mask))
    return pd.DataFrame(rows)


def pick(candidates: pd.DataFrame, tolerance: float = TOLERANCE) -> pd.Series:
    """Шаг 2 протокола: наименьшее λ в пределах tolerance от максимума доли суммы."""
    best = candidates["amount_recall"].max()
    near = candidates[candidates["amount_recall"] >= best - tolerance - 1e-12]
    return near.sort_values(["lambda", "amount_recall"], ascending=[True, False]).iloc[0]


def choose(frame: pd.DataFrame, ml_prob, grid: pd.DataFrame | None = None, shares=CONTROL_SHARES,
           tolerance: float = TOLERANCE, n_boot: int = N_BOOT) -> dict:
    """Протокол на val_cal: для каждой q выбор ML (λ) и правил (версия × λ) с проверкой бутстрепом."""
    grid = policy_grid(frame, ml_prob, shares) if grid is None else grid
    y, amt = frame[TARGET].to_numpy(float), frame[AMOUNT_COL].to_numpy(float)
    groups = frame[UID_COL].to_numpy()
    sd = sides(frame, ml_prob)
    out = {}
    for q in shares:
        g = grid[np.isclose(grid["share"], q)]
        res = {}
        for kind, cand in ((ML, g[g["side"] == ML]), ("rules", g[g["side"] != ML])):
            current = cand[cand["lambda"] == 0].sort_values("amount_recall", ascending=False).iloc[0]
            best = pick(cand, tolerance)
            entry = {"current": {"side": current["side"], "lambda": 0.0,
                                 "amount_recall": float(current["amount_recall"])},
                     "candidate": {"side": best["side"], "lambda": float(best["lambda"]),
                                   "amount_recall": float(best["amount_recall"])}}
            if best["side"] == current["side"] and best["lambda"] == 0:
                entry |= {"bootstrap": None, "accepted": False, "chosen": entry["current"]}
            else:
                p_new, raw_new = sd[best["side"]]
                p_old, raw_old = sd[current["side"]]
                m_new = queue_mask(p_new, amt, best["lambda"], q, raw_new)
                m_old = queue_mask(p_old, amt, 0.0, q, raw_old)
                b = paired_bootstrap_masks(y, amt, m_new, m_old, groups, n_boot=n_boot)
                ok = bool(b["dAmtRecall_lo"] > 0)
                entry |= {"bootstrap": {k: float(v) for k, v in b.items()}, "accepted": ok,
                          "chosen": entry["candidate"] if ok else entry["current"]}
            res[kind] = entry
        out[f"{q:.0%}"] = res
    return out


# ---------------------------------------------------------------------------
# Итоговые таблицы на test
# ---------------------------------------------------------------------------
def final_tables(frame: pd.DataFrame, ml_prob, choices: dict, shares=CONTROL_SHARES,
                 n_boot: int = N_BOOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (очереди на test: метрики, бутстреп-сравнения).

    Для каждой q: ML и правила при λ = 0 (как в этапе 3) и с выбором на val_cal; сравнения
    «ML с выбором − ML при λ = 0», «ML − правила» до и после политики, ML при 0.7·q против правил.
    """
    y, amt = frame[TARGET].to_numpy(float), frame[AMOUNT_COL].to_numpy(float)
    groups = frame[UID_COL].to_numpy()
    sd = sides(frame, ml_prob)

    def mask(side, lam, q):
        p, raw = sd[side]
        return queue_mask(p, amt, lam, q, raw)

    rows, boot = [], []
    for q in shares:
        c = choices[f"{q:.0%}"]
        ml_lam = c[ML]["chosen"]["lambda"]
        r_old, r_new = c["rules"]["current"], c["rules"]["chosen"]
        queues = {
            "ML, λ = 0": mask(ML, 0.0, q),
            f"ML, λ = {ml_lam:g}": mask(ML, ml_lam, q),
            f"{r_old['side']}, λ = 0": mask(r_old["side"], 0.0, q),
            f"{r_new['side']}, λ = {r_new['lambda']:g}": mask(r_new["side"], r_new["lambda"], q),
            f"ML, λ = {ml_lam:g}, при {ALT_SHARE_FACTOR:.0%}·q": mask(ML, ml_lam, ALT_SHARE_FACTOR * q),
        }
        for name, m in queues.items():
            rows.append({"share": q, "queue": name, "alert_share": float(m.mean())} | alert_metrics(y, amt, m))
        ml0, ml1 = "ML, λ = 0", f"ML, λ = {ml_lam:g}"
        rl0, rl1 = f"{r_old['side']}, λ = 0", f"{r_new['side']}, λ = {r_new['lambda']:g}"
        alt = f"ML, λ = {ml_lam:g}, при {ALT_SHARE_FACTOR:.0%}·q"
        for x, ref, kind in ((ml1, ml0, "политика ML"), (rl1, rl0, "политика правил"),
                             (ml0, rl0, "ML − правила, этап 3"), (ml1, rl1, "ML − правила, с политикой"),
                             (alt, rl1, "полнота ML при 0.7·q")):
            if x == ref:
                continue
            b = paired_bootstrap_masks(y, amt, queues[x], queues[ref], groups, n_boot=n_boot)
            row = {"share": q, "comparison": kind, "queue": x, "vs": ref} | b
            if kind.startswith("ML − правила"):
                row["criterion_amount"] = bool(b["dAmtRecall_lo"] > 0 and b["dAmtRecall"] >= MIN_GAIN)
            if kind == "полнота ML при 0.7·q":
                row["criterion_recall_at_70pct"] = bool(b["dRecall_lo"] > 0)
            boot.append(row)
    return pd.DataFrame(rows), pd.DataFrame(boot)


# ---------------------------------------------------------------------------
# Сервис: порог приоритета для control
# ---------------------------------------------------------------------------
def fit_priority_threshold(score, prob, amount, t_control: float, t_deny: float, lam: float) -> dict:
    """Порог приоритета: среди не-deny в control столько же платежей val_cal, сколько при t_control."""
    score, amount = np.asarray(score, float), np.asarray(amount, float)
    deny = score >= t_deny
    n_control = int(((score >= t_control) & ~deny).sum())
    pr = np.sort(priority(prob, amount, lam)[~deny])[::-1]
    t = float(pr[n_control - 1]) if n_control else float("inf")
    return {"lambda": float(lam), "t_priority": t, "n_control_val_cal": n_control,
            "control_share_val_cal": n_control / len(score)}


def zones(score, prob, amount, t_control: float, t_deny: float, policy: dict | None = None) -> np.ndarray:
    """Вердикты массивом: deny по скору; control — по приоритету (policy) или по скору."""
    score, amount = np.asarray(score, float), np.asarray(amount, float)
    out = np.full(len(score), "allow", dtype=object)
    if policy is None:
        ctrl = score >= t_control
    else:
        ctrl = priority(prob, amount, policy["lambda"]) >= policy["t_priority"]
    out[ctrl] = "control"
    out[score >= t_deny] = "deny"
    return out


def zone_report(y, amount, verdicts) -> dict:
    y, amount = np.asarray(y, float), np.asarray(amount, float)
    ctrl, deny = verdicts == "control", verdicts == "deny"
    stop = ctrl | deny
    return {"control_share": float(ctrl.mean()), "deny_share": float(deny.mean()),
            "amount_stopped": float((y * amount)[stop].sum() / max((y * amount).sum(), 1e-9)),
            "fraud_found": float(y[stop].sum() / max(y.sum(), 1)),
            "control_precision": float(y[ctrl].mean()) if ctrl.any() else float("nan"),
            "deny_precision": float(y[deny].mean()) if deny.any() else float("nan"),
            "legit_denied": int(((1 - y) * deny).sum()),
            "control_amount_median": float(np.median(amount[ctrl])) if ctrl.any() else float("nan")}


def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)
