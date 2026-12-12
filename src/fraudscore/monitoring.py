"""
Наблюдение за моделью в работе: качество входа (S2) и сдвиг распределений (S3) из reports/arch_review.md.

Эталон лежит в бандле в файле reference_stats.json. Он описывает вход и скор в тот момент, когда модель проверяли:
  train_missing    доля пропусков каждого признака модели на днях обучения бандла (S2);
  missing_per_row  сколько признаков модели пусто в одном платеже на val_cal (S2);
  score            границы децилей скора модели на val_cal и доли платежей в них (S3);
  features         20 главных признаков модели по суммарному gain в model.txt: для чисел — децили,
                   для категорий — 10 самых частых значений на val_cal; у каждого признака — доля пропусков;
  zones            доли control и deny на val_cal и квоты слоя решений.

Эталон считается в два шага, как и сам бандл.
  1. Kaggle, ноутбук 09_reference: feature_reference(df, train_end_day) считает эталон по данным
     соревнования для ВСЕХ признаков продукта. Модель для этого не нужна.
  2. Локально: build_reference выбирает 20 главных признаков по model.txt, берёт скор на val_cal
     из выгрузки ML1 (policy_inputs.parquet), зоны из thresholds.json и привязывает эталон
     к model_version. После этого карточку модели пересобирают: reference_stats.json входит в
     список файлов под хешем. Оба действия делает scripts/export_bundle.py --reference.

Протокол записан 16.11, до первого прогона на тестовом месяце; пороги по test не подбираются.
  * PSI = Σ (a − e) · ln(a / e) по бинам эталона. Пропуск — отдельный бин, доли сглажены EPS.
    Пороги общепринятые: < 0.10 — норма, 0.10–0.25 — внимание, ≥ 0.25 — тревога. Даже без сдвига
    PSI на окне из n решений в среднем ≈ (число бинов − 1) / n, поэтому статус ставится только
    от MIN_ROWS решений; при меньшем окне статус — «мало данных».
  * Признаки D{i}n = день − D{i} растут вместе с календарём по построению (config.D_NORMALIZE).
    Их PSI показывается, но в общий статус не входит. Их сдвиг уже учтён в бэктесте ML4
    (качество в зависимости от возраста модели), а ответ на него — переобучение по расписанию, а не тревога.
  * Вход (S2). На данных соревнования незнакомых полей и неразобранных чисел не бывает, поэтому
    любой такой запрос в окне — тревога. Если признак пуст в окне чаще, чем на train, и разница
    долей не меньше MISSING_JUMP, это тоже тревога: так выглядит поле, которое переименовали
    или перестали присылать. В карточке платежа перечисляются пустые признаки, которые на train
    почти всегда заполнены (пропусков меньше RARE_MISSING).
  * Зоны. Доля control в окне сравнивается с квотой, доля deny — с потолком. Отношение ≤ 1.2 —
    норма, 1.2–1.5 — внимание, больше 1.5 — тревога: очередь не помещается в ёмкость аналитиков (D1).
  * Калибровка по разметке аналитика. Среди размеченных решений ожидаемое число фродов
    E = Σ p сравнивается с подтверждённым O через z = (O − E) / √Σ p(1 − p). |z| < 2 — норма,
    2–3 — внимание, ≥ 3 — тревога. Если размечено меньше MIN_LABELS решений — «мало данных».
    Размечают только control и deny, поэтому это калибровка верхней части шкалы, а не всего потока.
    z — статистический критерий, а не размер расхождения: на большом окне он замечает и малое
    расхождение, поэтому рядом показывается отношение O / E (добавлено после прогона на test, 16.11;
    правило статуса не менялось).
  * Возраст модели — день последнего платежа окна минус конец окна обучения. По бэктесту ML4
    (reports/step5_backtest.md) при задержке меток 15 дней переобучать нужно чаще раза в 15 дней.
    Возраст ≤ 30 дней — норма, 30–45 — внимание, больше 45 — тревога.
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from fraudscore.config import D_NORMALIZE, DAY_COL, FEATURE_SETS, PRODUCT_FEATURE_SET, SPLIT_DAYS

REFERENCE_FILE = "reference_stats.json"
FEATURE_REFERENCE_FILE = "feature_reference.json"
REFERENCE_FORMAT = 1

N_BINS = 10
N_TOP_CATS = 10
N_TOP_FEATURES = 20
EPS = 1e-4
PSI_WARN, PSI_ALARM = 0.10, 0.25
MIN_ROWS = 500
RARE_MISSING = 0.01
MISSING_JUMP = 0.20
ZONE_WARN, ZONE_ALARM = 1.2, 1.5
CALIB_WARN, CALIB_ALARM = 2.0, 3.0
MIN_LABELS = 30
AGE_WARN, AGE_ALARM = 30, 45
MAX_NAMES = 10
MAX_VALUE_LEN = 60
EXPECTED_DRIFT = frozenset(f"D{i}n" for i in D_NORMALIZE)
DAY_SECONDS = 86_400

# по возрастанию тяжести; no_data в общий статус не входит
SEVERITY = {"no_data": -1, "ok": 0, "warn": 1, "alarm": 2}
STATUS_NAMES = {"no_data": "мало данных", "ok": "норма", "warn": "внимание", "alarm": "тревога"}
PROTOCOL = {
    "psi": [PSI_WARN, PSI_ALARM], "min_rows": MIN_ROWS, "missing_jump": MISSING_JUMP,
    "rare_missing": RARE_MISSING, "zone_ratio": [ZONE_WARN, ZONE_ALARM], "calibration_z": [CALIB_WARN, CALIB_ALARM],
    "min_labels": MIN_LABELS, "age_days": [AGE_WARN, AGE_ALARM], "expected_drift": sorted(EXPECTED_DRIFT),
}


# ---------------------------------------------------------------------------
# Бины и PSI
# ---------------------------------------------------------------------------
def _floats(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values, copy=False), errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _strings(values) -> np.ndarray:
    """Категории как строки, пропуск -> None: category из Kaggle и object из сервиса дают одно и то же."""
    vals = pd.Series(values, copy=False).astype(object).to_numpy()
    return np.array([None if v is None or v is pd.NA or (isinstance(v, float) and v != v) else str(v)
                     for v in vals], dtype=object)


def column_shares(values, ref: dict) -> np.ndarray:
    """Доли значений по бинам эталона. Для категорий: значения эталона, «другое», пропуск;
    для чисел: интервалы между границами, пропуск. Последний бин всегда — пропуск."""
    n = len(values)
    if ref["kind"] == "cat":
        index = {c: i for i, c in enumerate(ref["values"])}
        k = len(index)
        idx = np.array([k + 1 if v is None else index.get(v, k) for v in _strings(values)], dtype=int)
        counts = np.bincount(idx, minlength=k + 2)
    else:
        x = _floats(values)
        edges = np.asarray(ref["edges"], dtype=float)
        ok = ~np.isnan(x)
        counts = np.append(np.bincount(np.searchsorted(edges, x[ok], side="right"), minlength=len(edges) + 1),
                           (~ok).sum())
    return counts / n if n else counts.astype(float)


def column_reference(values, kind: str) -> dict:
    """Эталон одного признака: границы децилей (числа) или самые частые значения (категории)."""
    if kind == "cat":
        s = pd.Series(_strings(values))
        ref = {"kind": "cat", "values": s.dropna().value_counts().index[:N_TOP_CATS].tolist()}
    else:
        x = _floats(values)
        x = x[~np.isnan(x)]
        edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)[1:-1])) if len(x) else np.array([])
        ref = {"kind": "num", "edges": [float(e) for e in edges]}
    shares = column_shares(values, ref)
    ref["shares"] = [round(float(s), 6) for s in shares]
    ref["missing"] = ref["shares"][-1]
    return ref


def psi(actual, expected) -> float:
    a = np.clip(np.asarray(actual, float), EPS, None)
    e = np.clip(np.asarray(expected, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _describe(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": round(float(x.mean()), 3), "q50": float(np.quantile(x, 0.5)),
            "q90": float(np.quantile(x, 0.9)), "q99": float(np.quantile(x, 0.99)), "max": float(x.max())}


# ---------------------------------------------------------------------------
# Эталон: шаг 1 (Kaggle) и шаг 2 (локально)
# ---------------------------------------------------------------------------
def feature_reference(df: pd.DataFrame, train_end_day: int, feature_set: str = PRODUCT_FEATURE_SET) -> dict:
    """Эталон по данным соревнования для всех признаков набора (Kaggle, ноутбук 09_reference).

    df — результат baseline.prepare_dataset. train_end_day — конец окна обучения бандла
    (дни [0, train_end_day)), от него считаются доли пропусков train."""
    lo, hi = SPLIT_DAYS["val_cal"]
    if train_end_day > lo:
        raise ValueError(f"окно обучения [0, {train_end_day}) заходит в val_cal [{lo}, {hi})")
    feats = FEATURE_SETS[feature_set]
    train = df[df[DAY_COL] < train_end_day]
    val_cal = df[(df[DAY_COL] >= lo) & (df[DAY_COL] < hi)]
    kinds = {c: "cat" if isinstance(df[c].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(df[c])
             else "num" for c in feats}
    return {
        "format": REFERENCE_FORMAT,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_set": feature_set,
        "train_days": [0, int(train_end_day)],
        "val_cal_days": [int(lo), int(hi)],
        "rows": {"train": int(len(train)), "val_cal": int(len(val_cal))},
        "train_missing": {c: round(float(train[c].isna().mean()), 6) for c in feats},
        "missing_per_row": _describe(val_cal[feats].isna().sum(axis=1).to_numpy()),
        "features": {c: column_reference(val_cal[c], kinds[c]) for c in feats},
    }


def top_features(model_text: str, n: int = N_TOP_FEATURES) -> list[dict]:
    """Главные признаки модели по суммарному gain (из model.txt, а не из кода обучения)."""
    import lightgbm as lgb

    booster = lgb.Booster(model_str=model_text)
    gain = booster.feature_importance("gain")
    names = booster.feature_name()
    order = np.argsort(-gain, kind="stable")[:n]
    return [{"name": names[i], "gain_share": round(float(gain[i] / gain.sum()), 4)} for i in order]


def build_reference(bundle_dir: str, feature_ref: dict, val_cal_scores) -> dict:
    """Эталон бандла: шаг 2. val_cal_scores — скоры модели бандла на val_cal (выгрузка ML1)."""
    from fraudscore.artifacts import NATIVE_FILE, load_spec
    from fraudscore.decision import THRESHOLDS_FILE

    spec = load_spec(bundle_dir)
    train_days = list((spec.get("train_window") or {}).get("days") or SPLIT_DAYS["train"])
    problems = []
    if feature_ref.get("feature_set") != spec.get("feature_set"):
        problems.append(f"набор признаков {feature_ref.get('feature_set')}, в бандле {spec.get('feature_set')}")
    if list(feature_ref["train_days"]) != train_days:
        problems.append(f"окно обучения {feature_ref['train_days']}, у модели бандла {train_days}")
    if set(feature_ref["features"]) != set(spec["features"]):
        problems.append("признаки эталона не совпадают с признаками модели")
    scores = np.asarray(val_cal_scores, float)
    if len(scores) != feature_ref["rows"]["val_cal"]:
        problems.append(f"скоров val_cal {len(scores)}, платежей val_cal в эталоне {feature_ref['rows']['val_cal']}")
    if problems:
        raise ValueError("Эталон не подходит к бандлу: " + "; ".join(problems))

    with open(os.path.join(bundle_dir, NATIVE_FILE), encoding="utf-8") as f:
        top = top_features(f.read())
    zones = None
    thr_path = os.path.join(bundle_dir, THRESHOLDS_FILE)
    if os.path.exists(thr_path):
        with open(thr_path, encoding="utf-8") as f:
            thr = json.load(f)
        zones = {"control_val_cal": thr["val_cal"]["control_share"], "deny_val_cal": thr["val_cal"]["deny_share"],
                 "max_control_share": thr["max_control_share"], "max_deny_share": thr.get("max_deny_share")}
    return {
        "format": REFERENCE_FORMAT,
        "model_version": spec["model_version"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"features": f"ноутбук 09_reference ({feature_ref.get('created_utc')})",
                   "score": "скоры модели бандла на val_cal (policy_inputs.parquet)"},
        "train_days": train_days,
        "val_cal_days": feature_ref["val_cal_days"],
        "rows": feature_ref["rows"],
        "train_missing": feature_ref["train_missing"],
        "missing_per_row": feature_ref["missing_per_row"],
        "score": column_reference(scores, "num"),
        "top_features": top,
        "features": {t["name"]: feature_ref["features"][t["name"]] for t in top},
        "zones": zones,
        "protocol": PROTOCOL,
    }


def save_reference(bundle_dir: str, ref: dict) -> str:
    path = os.path.join(bundle_dir, REFERENCE_FILE)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=1)
    return path


def load_reference(bundle_dir: str, model_version: str) -> dict | None:
    """Эталон бандла или None, если его нет. Эталон чужой модели -> ValueError."""
    path = os.path.join(bundle_dir, REFERENCE_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        ref = json.load(f)
    if ref.get("model_version") != model_version:
        raise ValueError(f"{REFERENCE_FILE} посчитан для {ref.get('model_version')}, а модель {model_version}")
    return ref


# ---------------------------------------------------------------------------
# S2: качество входа по каждому запросу
# ---------------------------------------------------------------------------
def _short(v) -> str:
    s = str(v)
    return s if len(s) <= MAX_VALUE_LEN else s[:MAX_VALUE_LEN] + "…"


def input_quality(requests: list[dict], known: set, unparsed: dict, unknown_cat: dict,
                  missing: np.ndarray, rare: np.ndarray | None, features: list[str]) -> list[dict]:
    """Качество входа по каждому запросу.

    known — поля запроса, которые ждёт модель (raw_columns бандла); unparsed и unknown_cat —
    {колонка: {номер запроса: значение}}, их собирают serving.requests_to_frame и Scorer.matrix;
    missing — np.isnan(X) по признакам модели; rare — признаки, почти всегда заполненные на train
    (None, если в бандле нет эталона)."""
    feats = np.asarray(features, dtype=object)
    per_unparsed = [{} for _ in requests]
    per_unknown = [{} for _ in requests]
    for src, dst in ((unparsed, per_unparsed), (unknown_cat, per_unknown)):
        for col, hits in src.items():
            for i, v in hits.items():
                dst[i][col] = _short(v)
    out = []
    for i, req in enumerate(requests):
        fields = set(req.get("transaction") or {}) | set(req.get("identity") or {})
        unknown_fields = sorted(fields - known)
        miss_rare = feats[missing[i] & rare].tolist() if rare is not None else []
        out.append({
            "n_missing": int(missing[i].sum()),
            "n_missing_rare": None if rare is None else len(miss_rare),
            "n_unknown_cat": len(per_unknown[i]),
            "n_unparsed": len(per_unparsed[i]),
            "n_unknown_fields": len(unknown_fields),
            "unknown_fields": unknown_fields[:MAX_NAMES],
            "missing_rare": miss_rare[:MAX_NAMES],
            "unknown_cat": dict(list(per_unknown[i].items())[:MAX_NAMES]),
            "unparsed": dict(list(per_unparsed[i].items())[:MAX_NAMES]),
        })
    return out


def has_issues(q: dict | None) -> bool:
    return bool(q) and any(q.get(k) for k in ("unknown_fields", "missing_rare", "unknown_cat", "unparsed"))


# ---------------------------------------------------------------------------
# S3: состояние модели по окну решений
# ---------------------------------------------------------------------------
def _level(value: float, warn: float, alarm: float) -> str:
    return "alarm" if value >= alarm else "warn" if value >= warn else "ok"


def worst(statuses) -> str:
    counted = [s for s in statuses if s != "no_data"]
    return max(counted, key=SEVERITY.get) if counted else "no_data"


def score_drift(scores, reference: dict) -> dict:
    n = len(scores)
    value = psi(column_shares(scores, reference["score"]), reference["score"]["shares"]) if n else None
    return {"psi": value, "status": "no_data" if n < MIN_ROWS else _level(value, PSI_WARN, PSI_ALARM)}


def feature_drift(frame: pd.DataFrame, reference: dict) -> list[dict]:
    """PSI главных признаков окна против val_cal. frame — признаки платежей окна (Scorer.frame)."""
    n = len(frame)
    rows = []
    for t in reference["top_features"]:
        name, ref = t["name"], reference["features"][t["name"]]
        shares = column_shares(frame[name] if name in frame.columns else [], ref)
        value = psi(shares, ref["shares"]) if n else None
        rows.append({
            "feature": name, "kind": ref["kind"], "gain_share": t["gain_share"], "psi": value,
            "status": "no_data" if n < MIN_ROWS else _level(value, PSI_WARN, PSI_ALARM),
            "expected_drift": name in EXPECTED_DRIFT,
            "missing_window": float(shares[-1]) if n else None, "missing_val_cal": ref["missing"],
        })
    return rows


def missing_jumps(missing_share: dict, reference: dict, n: int) -> list[dict]:
    """Признаки, которые в окне пусты заметно чаще, чем на train (переименованное или пропавшее поле).
    На окне меньше MIN_ROWS доли шумят, поэтому там скачки не ищутся."""
    if n < MIN_ROWS:
        return []
    train = reference["train_missing"]
    rows = [{"feature": f, "window": float(s), "train": train[f], "jump": float(s) - train[f]}
            for f, s in missing_share.items() if f in train and float(s) - train[f] >= MISSING_JUMP]
    return sorted(rows, key=lambda r: -r["jump"])


def input_summary(rows: pd.DataFrame, jumps: list[dict]) -> dict:
    """Качество входа за окно: доли запросов с проблемами и самые частые имена полей.
    rows — решения окна с колонками n_* и quality (dict или None) из журнала."""
    n = len(rows)

    def share(col):
        if col not in rows or not n:
            return 0.0
        return float((pd.to_numeric(rows[col], errors="coerce").fillna(0) > 0).mean())

    names = {"unknown_fields": {}, "unparsed": {}, "unknown_cat": {}, "missing_rare": {}}
    for q in rows.get("quality", pd.Series(dtype=object)):
        if not isinstance(q, dict):
            continue
        for key, counter in names.items():
            for name in q.get(key) or []:
                counter[name] = counter.get(name, 0) + 1
    top = {k: sorted(v.items(), key=lambda kv: -kv[1])[:MAX_NAMES] for k, v in names.items()}
    out = {
        "n": n,
        "unknown_fields_share": share("n_unknown_fields"),
        "unparsed_share": share("n_unparsed"),
        "unknown_cat_share": share("n_unknown_cat"),
        "missing_rare_share": share("n_missing_rare"),
        "missing_per_row_mean": float(pd.to_numeric(rows["n_missing"], errors="coerce").mean())
        if "n_missing" in rows and n else None,
        "missing_jumps": jumps[:MAX_NAMES],
        "top_names": {k: [{"name": a, "count": b} for a, b in v] for k, v in top.items()},
    }
    alarm = out["unknown_fields_share"] > 0 or out["unparsed_share"] > 0 or bool(jumps)
    out["status"] = "alarm" if alarm else ("ok" if n else "no_data")
    return out


def zones_status(verdicts, reference: dict) -> dict:
    v = np.asarray(verdicts)
    n = len(v)
    z = reference.get("zones") or {}
    out = {"n": n}
    for zone, quota_key, ref_key in (("control", "max_control_share", "control_val_cal"),
                                     ("deny", "max_deny_share", "deny_val_cal")):
        share = float((v == zone).mean()) if n else None
        quota = z.get(quota_key)
        ratio = share / quota if share is not None and quota else None
        out[zone] = {"share": share, "quota": quota, "val_cal": z.get(ref_key), "ratio": ratio,
                     "status": "no_data" if n < MIN_ROWS or ratio is None else _level(ratio, ZONE_WARN, ZONE_ALARM)}
    out["status"] = worst([out["control"]["status"], out["deny"]["status"]])
    return out


def calibration_status(probability, labels) -> dict:
    p = pd.to_numeric(pd.Series(probability, copy=False), errors="coerce").to_numpy(float)
    y = pd.to_numeric(pd.Series(labels, copy=False), errors="coerce").to_numpy(float)
    m = ~np.isnan(p) & ~np.isnan(y)
    n = int(m.sum())
    if n == 0:
        return {"n_labeled": 0, "expected": None, "observed": None, "z": None, "status": "no_data"}
    e, o, var = float(p[m].sum()), float(y[m].sum()), float((p[m] * (1 - p[m])).sum())
    z = (o - e) / np.sqrt(var) if var > 0 else 0.0
    return {"n_labeled": n, "expected": e, "observed": o, "ratio": o / e if e > 0 else None,
            "p_mean": float(p[m].mean()), "fraud_share": float(y[m].mean()), "z": float(z),
            "status": "no_data" if n < MIN_LABELS else _level(abs(z), CALIB_WARN, CALIB_ALARM)}


def age_status(last_day: int | None, train_end_day: int) -> dict:
    if last_day is None:
        return {"age_days": None, "train_end_day": train_end_day, "status": "no_data"}
    age = int(last_day) - int(train_end_day)
    return {"age_days": age, "train_end_day": train_end_day, "last_day": int(last_day),
            "status": "alarm" if age > AGE_ALARM else "warn" if age > AGE_WARN else "ok"}


def health(rows: pd.DataFrame, frame: pd.DataFrame, missing_share: dict, reference: dict) -> dict:
    """Состояние модели по окну решений.

    rows — решения окна из журнала (score, probability, verdict, analyst_label, n_*, quality);
    frame — признаки тех же платежей (Scorer.frame по сохранённым запросам);
    missing_share — доля пропусков каждого признака модели в окне (np.isnan(X).mean(axis=0))."""
    n = len(rows)
    feats = feature_drift(frame, reference)
    counted = [f for f in feats if not f["expected_drift"]]
    jumps = missing_jumps(missing_share, reference, n)
    last_day = int(frame[DAY_COL].max()) if n and DAY_COL in frame else None
    parts = {
        "score": score_drift(rows["score"].to_numpy(float) if n else [], reference),
        "features": {"rows": feats, "status": worst([f["status"] for f in counted]),
                     "max_psi": max((f["psi"] for f in counted if f["psi"] is not None), default=None)},
        "input": input_summary(rows, jumps),
        "zones": zones_status(rows["verdict"].to_numpy() if n else [], reference),
        "calibration": calibration_status(rows["probability"] if n else [], rows["analyst_label"] if n else []),
        "age": age_status(last_day, reference["train_days"][1]),
    }
    status = worst(p["status"] for p in parts.values())
    return {"n": n, "status": status, "status_name": STATUS_NAMES[status], "protocol": PROTOCOL, **parts}
