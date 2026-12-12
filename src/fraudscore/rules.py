"""
Базовая модель 0: экспертные правила (эталон «как сейчас» — аналог правил движка).

Правила и веса записаны ДО обучения моделей и не подгоняются под метки:
пороги — перцентили train, веса — экспертная оценка серьёзности сигнала.
Любое изменение правил после первых результатов моделей нужно отмечать в отчёте.

Две версии эталона:
  v0 — экспертные веса RULE_WEIGHTS, зафиксированы до обучения моделей;
  v1 — те же правила и пороги, веса настроены по истории (только train, fit_rule_weights).
       Добавлена 2026-11-05 после первого прогона: v0 оказались слабее случайного выбора.
  v2 — правила, выведенные из истории: дерево решений глубины 3 на train (RuleTree),
       каждый лист — читаемое правило. Добавлена 2026-11-08: v1 осталась слабой (ROC-AUC 0.53).

Смысл id_15 / id_23 / id_28 (новое устройство, тип прокси) — интерпретация сообщества
по значениям колонок, а не официальный словарь Vesta.
"""

import numpy as np
import pandas as pd

from fraudscore.config import AMOUNT_COL

ANON_PROXY = ["IP_PROXY:ANONYMOUS", "IP_PROXY:HIDDEN"]
ANON_EMAIL = ["anonymous.com", "protonmail.com"]

# Вес = серьёзность сигнала: 3 — сильный, 2 — средний, 1 — слабый.
RULE_WEIGHTS = {
    "R1_anon_proxy": 3,
    "R2_new_card_big_amt": 2,
    "R3_many_links": 2,
    "R4_new_device_big_amt": 2,
    "R5_very_big_amt": 2,
    "R6_anon_email": 1,
    "R7_email_mismatch": 1,
    "R8_far_distance": 1,
}


def fit_rule_thresholds(train: pd.DataFrame) -> dict:
    return {
        "amt_p90": train[AMOUNT_COL].quantile(0.90),
        "amt_p95": train[AMOUNT_COL].quantile(0.95),
        "amt_p995": train[AMOUNT_COL].quantile(0.995),
        "amt_max": train[AMOUNT_COL].max(),
        "c1_p99": train["C1"].quantile(0.99),
        "c2_p99": train["C2"].quantile(0.99),
        "dist1_p99": train["dist1"].quantile(0.99),
    }


def apply_rules(df: pd.DataFrame, th: dict) -> pd.DataFrame:
    """Срабатывания правил (bool) по каждой транзакции + колонка `any`."""
    amt = df[AMOUNT_COL]
    p_mail = df["P_emaildomain"].astype(str)
    r_mail = df["R_emaildomain"].astype(str)
    new_device = (df["id_15"].astype(str) == "New") | (df["id_28"].astype(str) == "New")

    rules = pd.DataFrame(index=df.index)
    rules["R1_anon_proxy"] = df["id_23"].astype(str).isin(ANON_PROXY)
    rules["R2_new_card_big_amt"] = (df["D1"] == 0) & (amt > th["amt_p90"])
    rules["R3_many_links"] = (df["C1"] > th["c1_p99"]) | (df["C2"] > th["c2_p99"])
    rules["R4_new_device_big_amt"] = new_device & (amt > th["amt_p95"])
    rules["R5_very_big_amt"] = amt > th["amt_p995"]
    rules["R6_anon_email"] = p_mail.isin(ANON_EMAIL) | r_mail.isin(ANON_EMAIL)
    rules["R7_email_mismatch"] = (
        df["P_emaildomain"].notna() & df["R_emaildomain"].notna() & (p_mail != r_mail)
    )
    rules["R8_far_distance"] = df["dist1"] > th["dist1_p99"]
    rules["any"] = rules[list(RULE_WEIGHTS)].any(axis=1)
    return rules


def rule_score(rules: pd.DataFrame, amount: pd.Series | None = None, th: dict | None = None,
               weights: dict | None = None) -> np.ndarray:
    """Скор правил для ранжирования: взвешенная сумма сработавших правил.

    Нужен, чтобы сравнивать правила с моделями при одинаковой доле ручной проверки
    (1/3/5%), а не только при доле, на которой срабатывает `any`.

    v0 (weights=None): экспертные веса RULE_WEIGHTS; ничьи внутри одного уровня скора
    разбиваются по сумме платежа (крупнее — выше), добавка < 1 и порядок уровней не меняет.
    v1 (weights из fit_rule_weights): веса настроены на train, суммы не учитываются —
    на train крупные платежи мошеннические реже среднего, и добавка за сумму вредит.
    """
    w = pd.Series(RULE_WEIGHTS if weights is None else weights, dtype=float)
    base = rules[w.index].astype(float).to_numpy() @ w.to_numpy()
    if weights is not None or amount is None:
        return base
    tie = 0.99 * np.clip(amount.to_numpy(dtype=float) / th["amt_max"], 0.0, 1.0)
    return base + tie


# ---------------------------------------------------------------------------
# Правила v1: те же правила и пороги, веса настроены по истории (только train)
# ---------------------------------------------------------------------------
def fit_rule_weights(rules_train: pd.DataFrame, y_train, prior: float = 100.0) -> pd.DataFrame:
    """Вес правила = ln(lift), lift = доля фрода при срабатывании / средняя доля фрода.

    Так аналитик настраивает правила по истории: правило, при котором фрода больше среднего,
    получает вес тем больше, чем сильнее сигнал; правило с lift <= 1 получает вес 0 (выключено).
    Сглаживание: к срабатываниям правила добавляется `prior` «средних» транзакций,
    чтобы редкое правило с парой случайных попаданий не получило огромный вес.

    Возвращает таблицу по правилам: n, доля фрода, lift, вес.
    """
    y = np.asarray(y_train, dtype=float)
    base_rate = y.mean()
    rows = []
    for name in RULE_WEIGHTS:
        fired = rules_train[name].to_numpy(dtype=bool)
        n, frauds = int(fired.sum()), float(y[fired].sum())
        rate = (frauds + prior * base_rate) / (n + prior)
        lift = rate / base_rate
        rows.append({"rule": name, "n_train": n, "fraud_rate_train": frauds / n if n else np.nan,
                     "lift_train": lift, "weight_v1": max(0.0, float(np.log(lift)))})
    return pd.DataFrame(rows)


def weights_dict(table: pd.DataFrame) -> dict:
    return dict(zip(table["rule"], table["weight_v1"]))


def any_enabled(rules: pd.DataFrame, weights: dict) -> pd.Series:
    """`any` только по включённым правилам (вес > 0)."""
    enabled = [r for r, w in weights.items() if w > 0]
    return rules[enabled].any(axis=1) if enabled else pd.Series(False, index=rules.index)


# ---------------------------------------------------------------------------
# Правила v2: правила, выведенные из истории (неглубокое дерево решений на train)
# ---------------------------------------------------------------------------
# Добавлена 2026-11-08: v0/v1 узкие и слабые, нужен честный сильный эталон.
# Дерево глубины 3 даёт до 8 листьев; каждый лист — правило «ЕСЛИ ... И ... ТО ...».
# Признаки — только те, что аналитик понимает и может написать в правиле руками
# (без анонимных V*, D* кроме D1 и id_* кроме прокси).
V2_CAT = ["ProductCD", "card4", "card6", "DeviceType", "P_emaildomain", "R_emaildomain", "id_23"]
V2_NUM = [AMOUNT_COL, "C1", "C2", "D1", "dist1", "has_identity"]
V2_MIN_COUNT = 500        # категория попадает в правила, если встречается в train не реже
V2_ALERT_LIFT = 2.0       # лист отправляет на проверку, если фрода в нём в 2+ раза больше среднего


class RuleTree:
    """Дерево решений глубины 3 на понятных признаках, обученное только на train.

    score() — доля фрода в листе на train (так аналитик оценил бы правило по истории);
    alert() — `any`: транзакция попала в лист с lift >= V2_ALERT_LIFT;
    table() — читаемые правила по листьям со статистикой train;
    to_dict() / from_dict() — правила как JSON для сервиса (без sklearn и pickle:
    версии sklearn в Kaggle и в сервисе разные).
    Внутри листа скор одинаковый: правила не умеют ранжировать дальше, это честно.
    """

    def __init__(self, max_depth: int = 3, min_leaf: float = 0.002, alert_lift: float = V2_ALERT_LIFT):
        self.max_depth, self.min_leaf, self.alert_lift = max_depth, min_leaf, alert_lift

    # --- кодирование: категории -> флаги «col = значение», числа как есть (NaN дерево умеет) ---
    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for col, values in self.categories_.items():
            s = df[col].astype(str).to_numpy()
            cols += [(s == v).astype(np.float32) for v in values]
        cols += [df[col].to_numpy(dtype=np.float32, na_value=np.nan) for col in V2_NUM]
        return np.column_stack(cols)

    def _feature_names(self) -> list[str]:
        return [f"{c} = {v}" for c, vals in self.categories_.items() for v in vals] + list(V2_NUM)

    def fit(self, train: pd.DataFrame, y) -> "RuleTree":
        from sklearn.tree import DecisionTreeClassifier

        self.categories_ = {}
        for col in V2_CAT:
            counts = train[col].dropna().astype(str).value_counts()
            self.categories_[col] = counts[counts >= V2_MIN_COUNT].index.tolist() or counts.index[:3].tolist()
        self.features_ = self._feature_names()
        X = self._encode(train)
        y = np.asarray(y, dtype=int)
        tree = DecisionTreeClassifier(
            max_depth=self.max_depth, min_samples_leaf=self.min_leaf, random_state=0,
        ).fit(X, y)
        t = tree.tree_
        miss = getattr(t, "missing_go_to_left", None)
        self.has_nan_ = {f for f, has in zip(self.features_, np.isnan(X).any(axis=0)) if has}
        self.nodes_ = {
            "left": t.children_left.tolist(), "right": t.children_right.tolist(),
            "feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
            "n": t.n_node_samples.tolist(),
            "missing_left": (miss.astype(bool).tolist() if miss is not None
                             else [True] * t.node_count),
        }
        self.base_rate_ = float(y.mean())
        leaves = self.leaves_encoded(X)
        self.leaf_rate_ = {int(k): float(v) for k, v in pd.Series(y).groupby(leaves).mean().items()}
        self.leaf_n_ = {int(k): int(v) for k, v in pd.Series(leaves).value_counts().items()}
        self.alert_leaves_ = {leaf for leaf, r in self.leaf_rate_.items()
                              if r >= self.alert_lift * self.base_rate_}
        return self

    # --- применение: обход дерева на numpy, одинаковый после fit и после from_dict ---
    def _goes_missing_left(self, node: int) -> bool:
        """Куда идёт пропуск. Если в train у признака пропусков не было, sklearn отправляет
        пропуск в более населённого потомка; иначе — туда, куда выучено при обучении."""
        nd = self.nodes_
        if self.features_[nd["feature"][node]] in self.has_nan_:
            return nd["missing_left"][node]
        return nd["n"][nd["left"][node]] >= nd["n"][nd["right"][node]]

    def leaves_encoded(self, X: np.ndarray) -> np.ndarray:
        nd = self.nodes_
        left, right = np.array(nd["left"]), np.array(nd["right"])
        feature, thr = np.array(nd["feature"]), np.array(nd["threshold"])
        miss_left = np.array([left[i] != -1 and self._goes_missing_left(i) for i in range(len(left))])
        node = np.zeros(len(X), dtype=int)
        rows = np.arange(len(X))
        for _ in range(len(left)):
            inner = left[node] != -1
            if not inner.any():
                break
            v = X[rows, np.where(inner, feature[node], 0)]
            go_left = np.where(np.isnan(v), miss_left[node], v <= thr[node])
            node = np.where(inner, np.where(go_left, left[node], right[node]), node)
        return node

    def leaves(self, df: pd.DataFrame) -> np.ndarray:
        return self.leaves_encoded(self._encode(df))

    def encode_records(self, cats: dict, nums: dict, n: int) -> np.ndarray:
        """То же, что _encode, но без таблицы (быстрый путь сервиса, S1). cats — {колонка: список строк
        или None}, nums — {колонка: массив чисел}, как они лежали бы в таблице признаков."""
        cols = []
        for col, values in self.categories_.items():
            s = np.array(["None" if v is None else v for v in cats[col]], dtype=object)
            cols += [(s == v).astype(np.float32) for v in values]
        cols += [np.asarray(nums[col], dtype=np.float32) for col in V2_NUM]
        return np.column_stack(cols) if n else np.empty((0, len(self.features_)), dtype=np.float32)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return pd.Series(self.leaves(df)).map(self.leaf_rate_).to_numpy(dtype=float)

    def alert(self, df: pd.DataFrame) -> np.ndarray:
        return np.isin(self.leaves(df), list(self.alert_leaves_))

    # --- читаемые правила ---
    def _condition(self, node: int, go_left: bool) -> str:
        nd = self.nodes_
        name, thr = self.features_[nd["feature"][node]], nd["threshold"][node]
        if " = " in name:                       # флаг категории: <= 0.5 значит «не равно»
            col, val = name.split(" = ", 1)
            return f"{col} ≠ {val}" if go_left else f"{col} = {val}"
        if name == "has_identity":
            return "нет сессии" if go_left else "есть сессия"
        text = f"{name} ≤ {thr:g}" if go_left else f"{name} > {thr:g}"
        if name in self.has_nan_ and nd["missing_left"][node] == go_left:
            text += " (или пусто)"
        return text

    def table(self) -> pd.DataFrame:
        nd = self.nodes_
        rows = []

        def walk(node, conds):
            if nd["left"][node] == -1:
                rate = self.leaf_rate_.get(node, np.nan)
                rows.append({"leaf": node, "rule": " И ".join(conds) or "все транзакции",
                             "n_train": self.leaf_n_.get(node, 0), "fraud_rate_train": rate,
                             "lift_train": rate / self.base_rate_, "alert": node in self.alert_leaves_})
                return
            walk(nd["left"][node], conds + [self._condition(node, True)])
            walk(nd["right"][node], conds + [self._condition(node, False)])

        walk(0, [])
        return pd.DataFrame(rows).sort_values("fraud_rate_train", ascending=False, ignore_index=True)

    # --- сериализация для сервиса ---
    def to_dict(self) -> dict:
        return {
            "version": 1, "max_depth": self.max_depth, "alert_lift": self.alert_lift,
            "categories": self.categories_, "has_nan": sorted(self.has_nan_),
            "base_rate": self.base_rate_, "nodes": self.nodes_,
            "leaf_rate": {str(k): v for k, v in self.leaf_rate_.items()},
            "leaf_n": {str(k): v for k, v in self.leaf_n_.items()},
            "alert_leaves": sorted(int(x) for x in self.alert_leaves_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RuleTree":
        obj = cls(max_depth=d["max_depth"], alert_lift=d["alert_lift"])
        obj.categories_ = d["categories"]
        obj.features_ = obj._feature_names()
        obj.has_nan_ = set(d["has_nan"])
        obj.base_rate_ = d["base_rate"]
        obj.nodes_ = d["nodes"]
        obj.leaf_rate_ = {int(k): v for k, v in d["leaf_rate"].items()}
        obj.leaf_n_ = {int(k): v for k, v in d["leaf_n"].items()}
        obj.alert_leaves_ = set(d["alert_leaves"])
        return obj
