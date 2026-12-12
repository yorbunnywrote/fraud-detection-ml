"""
Скоринг одного платежа в сервисе: запрос -> те же признаки, что при обучении -> ONNX -> вердикт.

Признаки строит тот же features.build_features, что и в Kaggle-ноутбуках (принцип 2 в PLAN.md).
Категории кодируются словарями из feature_spec.json, поэтому новый платёж кодируется
ровно так, как модель видела train (риск R2). Совпадение с пакетным режимом проверяет
tests/test_serving.py.

Быстрый путь (S1, FastFeatures): те же признаки собираются из словаря запроса прямо в вектор,
без pandas. Набор продукта состоит из сырых полей, D{i}n = день − D{i} и has_identity — это арифметика
и поиск по словарю. На одном платеже это ~1 мс вместо ~30 мс через DataFrame. Совпадение с
build_features проверяют tests/test_serving.py (синтетика) и scripts/check_fast_path.py (весь
тестовый месяц). Путь через DataFrame остаётся эталоном и нужен мониторингу (Scorer.prepare).
Выключить быстрый путь: FRAUDSCORE_FAST_FEATURES=0.

Каждый запрос проходит и проверку входа (S2, monitoring.input_quality): сколько признаков модели
пусто, сколько категорий не нашлось в словарях, сколько значений не разобрано как число и какие
поля запроса модели незнакомы. Если источник переименует поле, сервис всё равно ответит 200,
но в ответе, в журнале и на экране это будет видно.
"""

import json
import os
import re
import time

import numpy as np
import pandas as pd

from fraudscore.artifacts import NATIVE_FILE, ONNX_FILE, RULES_FILE, load_spec
from fraudscore.config import AMOUNT_COL, D_NORMALIZE, HAS_IDENTITY_COL, TIME_COL
from fraudscore.data import add_day
from fraudscore.decision import DecisionLayer
from fraudscore.explain import explain_row, score_percentile
from fraudscore.export import make_onnx_session, onnx_predict
from fraudscore.features import build_features
from fraudscore.model_card import env_mismatch, verify_bundle
from fraudscore.monitoring import RARE_MISSING, input_quality, load_reference
from fraudscore.rules import V2_NUM, RuleTree

VERDICTS = ("allow", "control", "deny")


def _num(v) -> float:
    """Число из JSON: None, пустое и нечисловое -> NaN."""
    if v is None:
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _cat(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return str(v)


def requests_to_frame(requests: list[dict], spec: dict, unparsed: dict | None = None) -> pd.DataFrame:
    """Тела запросов -> сырая таблица с теми же колонками и типами, что после merge_tables.

    Колонки собираются numpy-массивами, а не через pandas по одной: на одном платеже
    поколоночные операции pandas стоили ~60 мс из ~100 (замер 2026-11-08).
    unparsed — если передан словарь, в него пишутся значения, которые есть в запросе, но не
    разобраны как число: {колонка: {номер запроса: значение}} (они становятся пропуском).
    """
    rows = []
    for req in requests:
        row = dict(req["transaction"])
        identity = req.get("identity")
        if identity:
            row.update(identity)
        row[HAS_IDENTITY_COL] = 1 if identity else 0
        rows.append(row)

    cols = {}
    for col, dtype in spec["raw_dtypes"].items():
        vals = [r.get(col) for r in rows]
        if dtype == "category":
            cols[col] = np.array([_cat(v) for v in vals], dtype=object)
        else:
            num = np.array([_num(v) for v in vals], dtype=np.float64)
            if unparsed is not None:
                present = np.fromiter((v is not None for v in vals), dtype=bool, count=len(vals))
                bad = np.flatnonzero(present & np.isnan(num))
                if len(bad):
                    unparsed[col] = {int(i): vals[i] for i in bad}
            if dtype.startswith("float"):
                cols[col] = num.astype(dtype)
            else:   # целые в train без пропусков; если в запросе пропуск — остаётся float
                cols[col] = num if np.isnan(num).any() else num.astype(dtype)
    cols[HAS_IDENTITY_COL] = np.array([r[HAS_IDENTITY_COL] for r in rows], dtype=np.int8)
    return pd.DataFrame(cols)


class FastFeatures:
    """Признаки модели из словарей запросов без pandas (S1).

    Повторяет requests_to_frame -> add_day -> build_features -> Scorer.matrix для признаков, которые
    без состояния и без строковых групп: сырое число (тип из raw_dtypes: float32 округляется, у целых
    отбрасывается дробная часть), категория (код из словаря бандла), D{i}n = день − D{i} в float32,
    has_identity. Если в наборе есть другой признак, plan() возвращает None и сервис идёт через DataFrame.

    Одно расхождение по построению: путь через DataFrame не отбрасывает дробную часть в целой колонке,
    если в той же пачке у кого-то пропуск (тип колонки тогда остаётся float). В данных соревнования
    целые колонки (card1) дробей не содержат, проверка на месяце — scripts/check_fast_path.py.
    """

    def __init__(self, spec: dict, features: list[str], codes: dict, rules: RuleTree | None):
        raw = spec["raw_dtypes"]
        self.features, self.codes, self.rules = features, codes, rules
        self.num_cols = [c for c, t in raw.items() if t != "category"]
        col = {c: i for i, c in enumerate(self.num_cols)}
        self.f32 = np.array([i for i, c in enumerate(self.num_cols) if raw[c] == "float32"], dtype=int)
        self.ints = np.array([i for i, c in enumerate(self.num_cols) if raw[c].startswith(("int", "uint"))], dtype=int)
        self.time = col[TIME_COL]
        self.amount = col.get(AMOUNT_COL)
        num_pos, num_src, dn_pos, dn_src, self.cat_pos, self.hid_pos = [], [], [], [], [], []
        for j, f in enumerate(features):
            m = re.fullmatch(r"D(\d+)n", f)
            if f == HAS_IDENTITY_COL:
                self.hid_pos.append(j)
            elif f in codes and raw.get(f) == "category":
                self.cat_pos.append((j, f))
            elif f in col:
                num_pos.append(j)
                num_src.append(col[f])
            elif m and int(m.group(1)) in D_NORMALIZE and f"D{m.group(1)}" in col:
                dn_pos.append(j)
                dn_src.append(col[f"D{m.group(1)}"])
            else:
                raise ValueError(f"признак {f} быстрым путём не собирается")
        self.num_pos, self.num_src = np.array(num_pos, dtype=int), np.array(num_src, dtype=int)
        self.dn_pos, self.dn_src = np.array(dn_pos, dtype=int), np.array(dn_src, dtype=int)
        self.rule_cats = list(rules.categories_) if rules is not None else []
        self.rule_nums = {c: col[c] for c in V2_NUM if c in col}

    @classmethod
    def plan(cls, spec, features, codes, rules):
        try:
            return cls(spec, features, codes, rules)
        except (ValueError, KeyError):
            return None

    def build(self, requests: list[dict]):
        """-> (X, сырые числа V, unparsed, unknown_cat, правила в кодировке RuleTree или None)."""
        n = len(requests)
        rows, has = [], np.empty(n, dtype=np.float32)
        for i, req in enumerate(requests):
            row = dict(req["transaction"])
            identity = req.get("identity")
            if identity:
                row.update(identity)
            has[i] = 1.0 if identity else 0.0
            rows.append(row)
        unparsed: dict = {}
        V = np.empty((n, len(self.num_cols)), dtype=np.float64)
        for i, row in enumerate(rows):
            vals = [row.get(c) for c in self.num_cols]
            nums = [_num(v) for v in vals]
            V[i] = nums
            for c, v, x in zip(self.num_cols, vals, nums):
                if x != x and v is not None:
                    unparsed.setdefault(c, {})[i] = v
        V[:, self.f32] = V[:, self.f32].astype(np.float32)
        V[:, self.ints] = np.trunc(V[:, self.ints])
        t = V[:, self.time]
        if np.isnan(t).any():
            raise ValueError(f"{TIME_COL} обязателен: по нему считается день")
        day = np.floor_divide(t, 86_400)

        X = np.empty((n, len(self.features)), dtype=np.float32)
        X[:, self.num_pos] = V[:, self.num_src]
        X[:, self.dn_pos] = day[:, None] - V[:, self.dn_src]
        X[:, self.hid_pos] = has[:, None]
        unknown: dict = {}
        for j, c in self.cat_pos:
            codes = self.codes[c]
            vals = [_cat(row.get(c)) for row in rows]
            X[:, j] = [codes.get(v, np.nan) for v in vals]
            for i, v in enumerate(vals):
                if v is not None and v not in codes:
                    unknown.setdefault(c, {})[i] = v
        R = None
        if self.rules is not None:
            cats = {c: [_cat(row.get(c)) for row in rows] for c in self.rule_cats}
            nums = {c: V[:, k] for c, k in self.rule_nums.items()} | {HAS_IDENTITY_COL: has}
            R = self.rules.encode_records(cats, nums, n)
        return X, V, unparsed, unknown, R


class Scorer:
    """Загруженный бандл: модель ONNX + feature_spec.json (+ model.txt и rules_v2.json для объяснений).

    verify=True (сервис): бандл сверяется с model_card.json — хеши файлов, model_version,
    список признаков; при расхождении ValueError и сервис не стартует. verify=False — только
    для сверки ONNX внутри attach_onnx (карточки ещё нет) и для замеров старых бандлов.
    """

    def __init__(self, bundle_dir: str = "artifacts", verify: bool = True, fast: bool | None = None):
        self.spec = load_spec(bundle_dir)
        self.card = verify_bundle(bundle_dir, self.spec) if verify else None
        self.env_mismatch = env_mismatch(self.card) if self.card else []
        with open(os.path.join(bundle_dir, ONNX_FILE), "rb") as f:
            self.session = make_onnx_session(f.read())
        self.features = self.spec["features"]
        n_in = self.session.get_inputs()[0].shape[-1]
        if isinstance(n_in, int) and n_in != len(self.features):
            raise ValueError(f"ONNX ждёт {n_in} признаков, в feature_spec.json {len(self.features)}: "
                             f"бандл не согласован")
        self.categories = self.spec["categories"]
        self.model_version = self.spec["model_version"]
        # эталон мониторинга (S2, S3): доли пропусков train и распределения val_cal; бандл без него рабочий
        self.reference = load_reference(bundle_dir, self.model_version)
        self._known = set(self.spec["raw_columns"])
        self._rare = None if self.reference is None else np.array(
            [self.reference["train_missing"].get(f, 1.0) < RARE_MISSING for f in self.features])
        # слой решений (неделя 3): калибратор + оптимальные пороги; старые бандлы — квантили из spec
        self.decision = DecisionLayer(bundle_dir, self.model_version) if DecisionLayer.exists(bundle_dir) else None
        self.thresholds = self.decision.thresholds if self.decision else self.spec["thresholds"]
        # ML1: control по приоритету «вероятность × сумма^λ»; None — по порогу скора
        self.policy = self.decision.policy if self.decision else None
        # словари «значение -> код» строятся один раз; кодирование — как to_numeric_codes
        self._codes = {c: {v: i for i, v in enumerate(vals)} for c, vals in self.categories.items()}
        self._num_cols = [c for c in self.features if c not in self._codes]
        self._num_pos = np.array([j for j, c in enumerate(self.features) if c not in self._codes])
        self._cat_pos = [(j, c) for j, c in enumerate(self.features) if c in self._codes]

        # для объяснений: native-модель (вклады признаков) и правила v2; бандл без них тоже рабочий
        self.booster = None
        native = os.path.join(bundle_dir, NATIVE_FILE)
        if os.path.exists(native):
            import lightgbm as lgb
            with open(native, encoding="utf-8") as f:
                self.booster = lgb.Booster(model_str=f.read())
        self.rules = None
        self._rule_info = {}
        rules_path = os.path.join(bundle_dir, RULES_FILE)
        if os.path.exists(rules_path):
            with open(rules_path, encoding="utf-8") as f:
                self.rules = RuleTree.from_dict(json.load(f))
            for row in self.rules.table().itertuples():
                self._rule_info[row.leaf] = {
                    "rule": row.rule, "fraud_rate_train": round(float(row.fraud_rate_train), 4),
                    "lift_train": round(float(row.lift_train), 2), "alert": bool(row.alert),
                }
        # S1: быстрый путь признаков; fast=None — по переменной окружения (по умолчанию включён)
        if fast is None:
            fast = os.environ.get("FRAUDSCORE_FAST_FEATURES", "1") != "0"
        self.fast = FastFeatures.plan(self.spec, self.features, self._codes, self.rules) if fast else None

    def frame(self, requests: list[dict], unparsed: dict | None = None) -> pd.DataFrame:
        """Запросы -> таблица признаков (тот же features.py, что при обучении)."""
        return build_features(add_day(requests_to_frame(requests, self.spec, unparsed)))

    def matrix(self, df: pd.DataFrame, unknown: dict | None = None) -> np.ndarray:
        """Числовые признаки — одним вызовом to_numpy: на 400+ колонках поколоночное чтение
        стоило ~21 мс на платёж, одним блоком — ~4 мс (замер 2026-11-15, набор product).
        unknown — если передан словарь, в него пишутся категории, которых нет в словарях бандла."""
        X = np.empty((len(df), len(self.features)), dtype=np.float32)
        X[:, self._num_pos] = df[self._num_cols].to_numpy(dtype=np.float32, na_value=np.nan)
        for j, col in self._cat_pos:   # неизвестная категория и пропуск -> NaN
            codes = self._codes[col]
            vals = df[col].to_numpy(dtype=object)
            X[:, j] = [codes.get(v, np.nan) for v in vals]
            if unknown is not None:
                hits = {int(i): vals[i] for i in np.flatnonzero(np.isnan(X[:, j]))
                        if vals[i] is not None and not (isinstance(vals[i], float) and vals[i] != vals[i])}
                if hits:
                    unknown[col] = hits
        return X

    def features_matrix(self, requests: list[dict]) -> np.ndarray:
        """Матрица признаков для модели: быстрым путём, если он есть, иначе через DataFrame."""
        if self.fast is not None:
            return self.fast.build(requests)[0]
        return self.matrix(self.frame(requests))

    def prepare(self, requests: list[dict]) -> tuple[pd.DataFrame, np.ndarray, list[dict]]:
        """Признаки, матрица для модели и качество входа по каждому запросу (S2)."""
        unparsed, unknown = {}, {}
        df = self.frame(requests, unparsed)
        X = self.matrix(df, unknown)
        quality = input_quality(requests, self._known, unparsed, unknown, np.isnan(X), self._rare, self.features)
        return df, X, quality

    def priority(self, probability: float | None, amount: float | None) -> float | None:
        """Приоритет в очереди проверки: вероятность × сумма^λ (None — политики нет или нет суммы)."""
        if self.policy is None or probability is None or amount is None or not np.isfinite(amount):
            return None
        return float(probability) * float(amount) ** self.policy["lambda"]

    def verdict(self, score: float, probability: float | None = None, amount: float | None = None) -> str:
        """deny — по скору; control — по приоритету, если в бандле есть политика, иначе по скору.
        Платёж без суммы при политике идёт в control по порогу скора, как раньше."""
        if score >= self.thresholds["deny"]:
            return "deny"
        prio = self.priority(probability, amount)
        if prio is not None:
            return "control" if prio >= self.policy["t_priority"] else "allow"
        if self.policy is not None and probability is None:
            raise ValueError("В бандле политика очереди: для вердикта нужна вероятность и сумма")
        if score >= self.thresholds["control"]:
            return "control"
        return "allow"

    def score(self, requests: list[dict], with_matrix: bool = False):
        """Скор, вердикт, положение в потоке, правило v2 и качество входа по каждому платежу.

        Время features_ms / model_ms — на один платёж. with_matrix=True дополнительно
        возвращает матрицу признаков: по ней потом считаются вклады (explain).
        """
        t0 = time.perf_counter()
        if self.fast is not None:     # S1: без DataFrame
            X, V, unparsed, unknown, R = self.fast.build(requests)
            quality = input_quality(requests, self._known, unparsed, unknown, np.isnan(X), self._rare, self.features)
            amounts = V[:, self.fast.amount] if self.fast.amount is not None else np.full(len(requests), np.nan)
            leaves = self.rules.leaves_encoded(R) if R is not None else [None] * len(requests)
        else:
            df, X, quality = self.prepare(requests)
            amounts = df[AMOUNT_COL].to_numpy(dtype=float, na_value=np.nan)
            leaves = self.rules.leaves(df) if self.rules is not None else [None] * len(df)
        t1 = time.perf_counter()
        p = onnx_predict(self.session, X)
        t2 = time.perf_counter()
        quantiles = self.spec.get("score_quantiles_val_cal")
        prob = self.decision.probability(p) if self.decision else [None] * len(p)
        res = [{
            "score": float(s),
            "probability": None if pr is None else float(pr),
            "priority": self.priority(pr, a),
            "verdict": self.verdict(float(s), None if pr is None else float(pr), a),
            "percentile": score_percentile(float(s), quantiles),
            "rule_v2": self._rule_info.get(int(leaf)) if leaf is not None else None,
            "quality": q,
            "features_ms": (t1 - t0) * 1000 / len(requests),
            "model_ms": (t2 - t1) * 1000 / len(requests),
        } for s, pr, a, leaf, q in zip(p, prob, amounts, leaves, quality)]
        return (res, X) if with_matrix else res

    def explain(self, x: np.ndarray) -> dict | None:
        """Вклады признаков одного платежа (~0.2 с на 1 500 деревьях — не в пути ответа)."""
        if self.booster is None:
            return None
        contrib = self.booster.predict(x.reshape(1, -1), pred_contrib=True, num_threads=1)[0]
        return explain_row(contrib, x, self.features, self.categories)
