"""
Тестовый месяц целиком как поток платежей (неделя 4: симулятор и нагрузочный замер).

Kaggle (ноутбук 06_month): export_month сохраняет все платежи test (день 150 и дальше),
отсортированные по времени. В файле сырые колонки запроса /score, метка isFraud и скор,
который native-модель бандла посчитала на таблице обучения (score_training). Результат —
test_month.parquet. Это данные соревнования, в git файл не попадает.

Локально:
  iter_requests — тела запросов, те же, что шлёт симулятор: transaction + identity или null;
  daily_report  — по дням месяца: доли зон, пойманный фрод и потери при порогах бандла.
                  Так видно, как пороги, подобранные на val_cal, держатся внутри месяца.
"""

import json
import os

import numpy as np
import pandas as pd

from fraudscore.artifacts import NATIVE_FILE, load_samples, load_spec
from fraudscore.config import AMOUNT_COL, HAS_IDENTITY_COL, ID_COL, SESS_FEATURES, TARGET, TIME_COL
from fraudscore.data import split_by_time
from fraudscore.numpy_impl.thresholds import threshold_loss

MONTH_FILE = "test_month.parquet"
SCORE_TRAINING = "score_training"
DAY_SECONDS = 86_400


def export_month(df: pd.DataFrame, bundle_dir: str, out_path: str) -> pd.DataFrame:
    """Весь test по времени: сырые колонки запроса + метка + скор модели бандла (Kaggle)."""
    import lightgbm as lgb

    spec = load_spec(bundle_dir)
    test = split_by_time(df, verbose=False)["test"].sort_values(TIME_COL, kind="stable")
    with open(os.path.join(bundle_dir, NATIVE_FILE), encoding="utf-8") as f:
        booster = lgb.Booster(model_str=f.read())
    out = test[spec["raw_columns"] + [HAS_IDENTITY_COL, TARGET]].copy()
    out[SCORE_TRAINING] = booster.predict(test[spec["features"]])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out.to_parquet(out_path, compression="zstd", index=False)

    # те же скоры, что записаны в samples.jsonl бандла: файл и бандл от одной модели
    samples = {s["transaction"][ID_COL]: s["score_training"] for s in load_samples(bundle_dir)}
    hit = out[out[ID_COL].isin(samples)]
    diff = float(np.max(np.abs(hit[SCORE_TRAINING].to_numpy() - hit[ID_COL].map(samples).to_numpy())))
    print(f"[INFO] {spec['model_version']}: {len(out):,} платежей test -> {out_path} "
          f"({os.path.getsize(out_path) / 2**20:.1f} МБ); сверка с samples.jsonl на {len(hit)}: "
          f"max |diff| = {diff:.1e}")
    if diff > 1e-6:
        raise AssertionError(f"Скоры месяца расходятся с samples.jsonl бандла: {diff}")
    return out


def load_month(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def _records(frame: pd.DataFrame) -> list[dict]:
    """Строки -> словари с JSON-значениями: NaN -> None, numpy-числа -> int/float, категории -> str."""
    cols = {}
    for c in frame.columns:
        s = frame[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(s):
            vals = s.astype(object).to_numpy()
            cols[c] = [None if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else str(v)
                       for v in vals]
        elif pd.api.types.is_integer_dtype(s) and not s.isna().any():
            cols[c] = s.astype("int64").tolist()
        else:
            v = s.to_numpy(dtype=np.float64, na_value=np.nan)
            cols[c] = [None if np.isnan(x) else x for x in v.tolist()]
    names = list(cols)
    return [dict(zip(names, row)) for row in zip(*(cols[n] for n in names))]


def iter_requests(month: pd.DataFrame, raw_cols: list[str], chunk: int = 2_000):
    """Тела запросов /score кусками по chunk (вся таблица словарями заняла бы гигабайты)."""
    txn_cols = [c for c in raw_cols if c not in SESS_FEATURES]
    sess_cols = [c for c in raw_cols if c in SESS_FEATURES]
    for start in range(0, len(month), chunk):
        part = month.iloc[start:start + chunk]
        txn, sess = _records(part[txn_cols]), _records(part[sess_cols])
        has = part[HAS_IDENTITY_COL].to_numpy()
        yield [{"transaction": t, "identity": s if int(h) == 1 else None}
               for t, s, h in zip(txn, sess, has)]


def verdict_loss(y, amount, verdicts, c_ctrl: float, c_fp: float) -> dict:
    """То же, что threshold_loss, но по готовым вердиктам: control может решаться не порогом
    скора, а приоритетом «вероятность × сумма^λ» (политика ML1)."""
    y, amount, v = np.asarray(y, float), np.asarray(amount, float), np.asarray(verdicts)
    deny, control = v == "deny", v == "control"
    allow = ~(deny | control)
    fn_amt = float((y * amount)[allow].sum())
    fraud_amt = float((y * amount).sum())
    loss = fn_amt + c_ctrl * control.sum() + c_fp * ((1 - y)[deny]).sum()
    return {
        "loss": float(loss), "loss_per_txn": float(loss) / len(y),
        "control_share": float(control.mean()), "deny_share": float(deny.mean()),
        "fraud_amount_stopped": 1 - fn_amt / fraud_amt if fraud_amt > 0 else np.nan,
        "fraud_recall": float(y[~allow].sum() / max(y.sum(), 1)),
        "deny_precision": float(y[deny].mean()) if deny.any() else np.nan,
        "control_precision": float(y[control].mean()) if control.any() else np.nan,
        "legit_denied": int(((1 - y)[deny]).sum()),
    }


def daily_report(month: pd.DataFrame, score: np.ndarray, thresholds: dict, costs: dict,
                 verdicts=None) -> pd.DataFrame:
    """Зоны, пойманный фрод и потери по дням; последняя строка — весь месяц.

    verdicts — готовые вердикты сервиса (с политикой очереди ML1); без них зоны считаются
    по порогам скора."""
    day = (month[TIME_COL].to_numpy() // DAY_SECONDS).astype(int)
    y = month[TARGET].to_numpy()
    amt = month[AMOUNT_COL].to_numpy(dtype=float)
    t_c, t_d = thresholds["control"], thresholds["deny"]   # нет зоны deny -> inf, как в Scorer
    v = None if verdicts is None else np.asarray(verdicts)

    def row(mask, label):
        if v is None:
            r = threshold_loss(score[mask], y[mask], amt[mask], t_c, t_d, costs["c_ctrl"], costs["c_fp"])
        else:
            r = verdict_loss(y[mask], amt[mask], v[mask], costs["c_ctrl"], costs["c_fp"])
        return {"day": label, "n": int(mask.sum()), "fraud_rate": float(y[mask].mean()),
                "control_share": r["control_share"], "deny_share": r["deny_share"],
                "fraud_recall": r["fraud_recall"], "fraud_amount_stopped": r["fraud_amount_stopped"],
                "deny_precision": r["deny_precision"], "control_precision": r["control_precision"],
                "legit_denied": r["legit_denied"], "loss_per_txn": r["loss"] / max(mask.sum(), 1)}

    rows = [row(day == d, int(d)) for d in np.unique(day)]
    rows.append(row(np.ones(len(day), bool), "месяц"))
    return pd.DataFrame(rows)


def capacity_report(day, y, amount, verdicts, priority, capacity: int | None, carry: bool = False) -> tuple[dict, pd.DataFrame]:
    """Квота как дневная ёмкость аналитиков (D1).

    За сутки аналитики проверяют не больше capacity платежей control, начиная с наибольшего
    приоритета. Что не проверено к концу суток, проводится: это правило по умолчанию, см.
    семантику вердиктов в README. При carry=True непроверенное ждёт ещё одни сутки, конкурирует
    по приоритету с новой очередью и только потом проводится. Фрод в проверенном control считается
    остановленным (то же допущение, что у оптимизатора порогов), в проведённом — пропущенным.
    deny отклоняется автоматически, ёмкость аналитиков на него не тратится. capacity=None — без
    ограничения. Возвращает итог и таблицу по дням.
    """
    day, y = np.asarray(day), np.asarray(y, float)
    amt, v, prio = np.asarray(amount, float), np.asarray(verdicts), np.asarray(priority, float)
    stopped = v == "deny"
    backlog = np.array([], dtype=int)
    rows = []
    days = np.unique(day)
    for d in days:
        new = np.flatnonzero((day == d) & (v == "control"))
        pool = np.concatenate([backlog, new])
        order = pool[np.argsort(-prio[pool], kind="stable")]
        k = len(order) if capacity is None else min(capacity, len(order))
        reviewed, left = order[:k], order[k:]
        stopped[reviewed] = True
        if carry and d != days[-1]:
            wait = np.isin(left, new)
            backlog, released = left[wait], left[~wait]
        else:
            backlog, released = np.array([], dtype=int), left
        rows.append({"day": int(d), "queue_new": len(new), "queue": len(pool), "reviewed": int(k),
                     "released": len(released), "released_fraud": int(y[released].sum()),
                     "released_fraud_amount": float((y * amt)[released].sum()), "carried": len(backlog)})
    daily = pd.DataFrame(rows)
    fraud_amt = float((y * amt).sum())
    summary = {
        "capacity": capacity, "carry": carry, "days": len(daily),
        "days_over_capacity": int((daily["queue"] > capacity).sum()) if capacity is not None else 0,
        "reviewed": int(daily["reviewed"].sum()), "released": int(daily["released"].sum()),
        "released_fraud": int(daily["released_fraud"].sum()),
        "released_fraud_amount": float(daily["released_fraud_amount"].sum()),
        "utilization": float(daily["reviewed"].sum() / (capacity * len(daily))) if capacity else None,
        "fraud_amount_stopped": float((y * amt)[stopped].sum() / fraud_amt) if fraud_amt > 0 else np.nan,
        "fraud_recall": float(y[stopped].sum() / max(y.sum(), 1)),
    }
    return summary, daily


def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
