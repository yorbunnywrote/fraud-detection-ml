"""
Объяснение решения для аналитика: почему платёж попал в очередь.

Три части, от дешёвой к дорогой:
1. Положение скора в потоке — «выше, чем у 99.2% платежей» (квантили скора на val_cal из бандла).
   Это и есть смысл зоны: на проверку идёт верхняя доля потока, а не «скор больше 6%».
2. Правило v2, в лист которого попал платёж (rules.RuleTree): язык, на котором аналитик сам
   пишет правила. Если правило «на проверку» не сработало, а модель отправила платёж в очередь,
   это находка ML, которую правила пропускают.
3. Вклады признаков (TreeSHAP, встроенный в LightGBM: Booster.predict(pred_contrib=True)),
   в единицах log-odds. На 1 500 деревьях это ~0.2 с на платёж, поэтому сервис считает их
   только для control / deny и не в пути ответа (фоновая задача после /score).

Смысл признаков C*, D*, M*, id_* в IEEE-CIS скрыт организаторами; названия ниже —
официальное описание групп и общепринятая интерпретация сообщества, а не словарь Vesta.

Признаки V1–V339 (X2) — агрегаты, которые посчитал поставщик данных; их смысл не раскрыт вовсе.
Номер признака аналитику ничего не говорит, поэтому V* не входят в топ факторов, а идут отдельной
строкой «Агрегаты поставщика данных» (поле vesta) с суммарным вкладом. TreeSHAP аддитивен, поэтому
сумма вкладов группы — точный вклад группы, как и разложение на платёж и сессию. Три самых
сильных V* остаются в vesta.members для разбора.

Почему отдельной строкой, а не группой внутри топа (scripts/explain_groups.py, 400 карточек
control / deny тестового месяца): вместе V* дают в среднем 31% модуля вкладов, и группа в общем
рейтинге стояла бы первой в 57% карточек, вытесняя читаемые факторы (2.3 читаемых из трёх
вместо 2.6). Отдельная строка оставляет три читаемых фактора и не прячет долю V*.
"""

import numpy as np

from fraudscore.config import HAS_IDENTITY_COL, SESS_FEATURES

TOP_FACTORS = 3

_LABELS = {
    "TransactionAmt": "Сумма платежа",
    "ProductCD": "Продукт",
    "card1": "Карта: группа (card1)",
    "card2": "Карта: card2",
    "card3": "Карта: card3",
    "card4": "Платёжная система",
    "card5": "Карта: card5",
    "card6": "Тип карты",
    "addr1": "Регион плательщика",
    "addr2": "Страна плательщика",
    "dist1": "Расстояние dist1",
    "dist2": "Расстояние dist2",
    "P_emaildomain": "Почта плательщика",
    "R_emaildomain": "Почта получателя",
    "D1n": "День первой операции по карте",
    "DeviceType": "Тип устройства",
    "DeviceInfo": "Модель устройства",
    "id_15": "Устройство: новое / известное (id_15)",
    "id_23": "Тип прокси",
    "id_28": "Устройство: новое / известное (id_28)",
    "id_30": "Операционная система",
    "id_31": "Браузер",
    "id_33": "Разрешение экрана",
    HAS_IDENTITY_COL: "Есть данные сессии",
}

SESSION_GROUP = set(SESS_FEATURES) | {HAS_IDENTITY_COL}
_ID_LIKE = {"card1", "card2", "card3", "card5", "addr1", "addr2"}

VESTA_GROUP = "V*"
VESTA_LABEL = "Агрегаты поставщика данных (признаки V*, смысл не раскрыт)"


def is_vesta(name: str) -> bool:
    return name.startswith("V") and name[1:].isdigit()


def feature_label(name: str) -> str:
    if name in _LABELS:
        return _LABELS[name]
    if name.startswith("C") and name[1:].isdigit():
        return f"Счётчик связей {name}"
    if name.startswith("D") and name.endswith("n"):
        return f"День события {name[:-1]}"
    if name.startswith("D") and name[1:].isdigit():
        return f"Дней с события {name}"
    if name.startswith("M") and name[1:].isdigit():
        return f"Совпадение данных {name}"
    if name.startswith("id_"):
        return f"Сессия: {name}"
    if name.startswith("V") and name[1:].isdigit():
        return f"Признак Vesta {name} (смысл не раскрыт)"
    return name


def display_value(name: str, x: float, categories: dict) -> str:
    """Значение признака как его видит аналитик: категория строкой, пропуск — «пусто»."""
    if x is None or np.isnan(x):
        return "пусто"
    if name in categories:
        cats = categories[name]
        i = int(x)
        return cats[i] if 0 <= i < len(cats) else "новое значение"
    if name == HAS_IDENTITY_COL:
        return "да" if x >= 0.5 else "нет"
    if name in _ID_LIKE:            # коды, а не величины: без разделителя тысяч
        return f"{x:.0f}"
    if name.startswith("D") and name.endswith("n"):   # D{i}n = день события от начала данных
        return f"{-x:.0f} дн. до начала данных" if x < 0 else f"{x:.0f}-й день данных"
    return f"{x:,.2f}".replace(",", " ").rstrip("0").rstrip(".")


def score_percentile(score: float, quantiles: list[float] | None) -> float | None:
    """Доля платежей val_cal со скором ниже данного, в процентах (по сетке квантилей)."""
    if not quantiles:
        return None
    q = np.asarray(quantiles)
    return float(np.searchsorted(q, score, side="right") - 1) / (len(q) - 1) * 100


VESTA_MODES = ("separate", "ranked", "each")


def explain_row(contrib: np.ndarray, x: np.ndarray, features: list[str], categories: dict,
                top: int = TOP_FACTORS, vesta: str = "separate") -> dict:
    """Вклады одного платежа (len(features) + 1, последний — смещение) -> объяснение.

    factors — что сильнее всего толкает к фроду; against — что сильнее всего снижает риск;
    session / transaction — суммарный вклад групп признаков (log-odds).
    vesta (X2): "separate" — V* вне топа, отдельной строкой в поле vesta (так в сервисе);
    "ranked" — V* одной строкой внутри топа; "each" — каждый V* отдельно, как до X2.
    """
    if vesta not in VESTA_MODES:
        raise ValueError(f"vesta: {vesta!r}, ожидается одно из {VESTA_MODES}")
    phi = np.asarray(contrib[: len(features)], dtype=float)

    def item(j):
        name = features[j]
        return {"feature": name, "label": feature_label(name),
                "value": display_value(name, float(x[j]), categories),
                "contribution": round(float(phi[j]), 4)}

    is_v = np.array([vesta != "each" and is_vesta(f) for f in features], dtype=bool)
    items = [(float(phi[j]), j) for j in np.flatnonzero(~is_v)]
    group = None
    if is_v.any():
        v_idx = np.flatnonzero(is_v)
        strongest = v_idx[np.argsort(-np.abs(phi[v_idx]))[:3]]
        group = {"feature": VESTA_GROUP, "label": VESTA_LABEL,
                 "value": f"{len(v_idx)} признаков, сильнее всех {features[strongest[0]]}",
                 "contribution": round(float(phi[v_idx].sum()), 4),
                 "members": [item(j) for j in strongest]}
        if vesta == "ranked":
            items.append((float(phi[v_idx].sum()), group))
    items.sort(key=lambda t: -t[0])

    def out(entry):
        return entry if isinstance(entry, dict) else item(entry)

    is_sess = np.array([f in SESSION_GROUP for f in features])
    res = {
        "factors": [out(e) for c, e in items[:top] if c > 0],
        "against": [out(e) for c, e in items[::-1][:2] if c < 0],
        "session": round(float(phi[is_sess].sum()), 4),
        "transaction": round(float(phi[~is_sess].sum()), 4),
        "bias": round(float(contrib[-1]), 4),
    }
    if vesta == "separate" and group is not None:
        res["vesta"] = group
    return res
