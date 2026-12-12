"""
Feature engineering. Один и тот же код используется при обучении и в сервисе,
чтобы признаки не расходились (training-serving skew).

Два вида признаков:
  build_features(df)  — без состояния: смотрят только на саму строку. Считаются и в сервисе.
  add_history(df)     — по истории клиента, строго по прошлым операциям (окна 7 и 30 дней).
                        В пакетном режиме история — сама таблица; в сервисе понадобится
                        хранилище состояния (неделя 4), поэтому в бандл сервиса эти признаки
                        пока не входят. Отсутствие заглядывания в будущее проверяет
                        tests/test_data_features.py::test_history_has_no_leakage.
"""

import numpy as np
import pandas as pd

from fraudscore.config import AMOUNT_COL, D_NORMALIZE, DAY_COL, ID_COL, TIME_COL, UID_COL


# ---------------------------------------------------------------------------
# 1. Признаки без состояния
# ---------------------------------------------------------------------------
def normalize_d(df: pd.DataFrame) -> pd.DataFrame:
    """D-признаки: «дней с момента X» -> «день, когда было X».

    Внутри одного клиента D{i}n постоянен, а сырой D растёт. Но по всей выборке D{i}n
    растёт вместе с днём (EDA 2026-11-05), так что как признак модели он под вопросом —
    см. комментарий к D_NORMALIZE в config.py и абляцию в ablation.py.
    """
    new = pd.DataFrame(
        {f"D{i}n": (df[DAY_COL] - df[f"D{i}"]).astype(np.float32) for i in D_NORMALIZE},
        index=df.index,
    )
    return pd.concat([df.drop(columns=new.columns, errors="ignore"), new], axis=1)


def add_uid(df: pd.DataFrame) -> pd.DataFrame:
    """Суррогатный ID клиента (известный приём соревнования):
    карта + регион + «день первой транзакции по карте» (day - D1).
    Строка, а не category: нужен для агрегатов и срезов, моделью не используется.
    """
    d1n = np.floor(df[DAY_COL] - df["D1"])
    df[UID_COL] = (
        df["card1"].astype(str) + "_" + df["addr1"].astype(str) + "_" + d1n.astype(str)
    )
    return df


def add_time(df: pd.DataFrame) -> pd.DataFrame:
    """Час суток и день недели. Начало отсчёта TransactionDT неизвестно, поэтому день недели —
    условный (day % 7): ему нельзя давать названия, но цикличность он сохраняет."""
    df["hour"] = ((df[TIME_COL] // 3600) % 24).astype(np.int8)
    df["weekday"] = (df[DAY_COL] % 7).astype(np.int8)
    return df


# --- нормализация грязных строк (C5 в PLAN.md): тысячи редких значений -> понятные группы ---
EMAIL_PROVIDERS = {
    "gmail": "google", "googlemail": "google",
    "yahoo": "yahoo", "ymail": "yahoo", "rocketmail": "yahoo", "frontier": "yahoo",
    "hotmail": "microsoft", "outlook": "microsoft", "live": "microsoft", "msn": "microsoft",
    "icloud": "apple", "me": "apple", "mac": "apple",
    "aol": "aol", "aim": "aol",
    "anonymous": "anonymous", "protonmail": "protonmail",
    "comcast": "isp", "att": "isp", "sbcglobal": "isp", "verizon": "isp", "charter": "isp",
    "cox": "isp", "earthlink": "isp", "optonline": "isp", "centurylink": "isp", "bellsouth": "isp",
}


def email_provider(domain: str | None) -> str | None:
    if domain is None:
        return None
    return EMAIL_PROVIDERS.get(domain.split(".")[0], "other")


def email_tld(domain: str | None) -> str | None:
    """Зона домена: com, net, mx, es, co.uk, ... — косвенно страна."""
    if domain is None:
        return None
    parts = domain.split(".")
    return ".".join(parts[1:]) if len(parts) > 1 else "none"


def device_brand(info: str | None) -> str | None:
    if info is None:
        return None
    s = info.lower()
    rules = [
        (("sm-", "samsung", "gt-", "sgh-", "sch-"), "samsung"), (("ios",), "apple"),
        (("macos",), "mac"), (("windows", "trident", "rv:"), "windows"),
        (("moto", "xt1"), "motorola"), (("lg-", "lgls", "lgms", "lm-"), "lg"),
        (("huawei", "ale-", "hi6210", "-l09", "-l21", "-l23"), "huawei"),
        (("pixel", "nexus"), "google"), (("redmi", "mi "), "xiaomi"), (("blade", "zte"), "zte"),
        (("htc",), "htc"), (("linux",), "linux"), (("lenovo",), "lenovo"), (("sony",), "sony"),
    ]
    for keys, brand in rules:
        if any(k in s for k in keys):
            return brand
    return "other"


def os_family(os_name: str | None) -> str | None:
    if os_name is None:
        return None
    s = os_name.lower()
    for key in ("windows", "ios", "android", "mac", "linux"):
        if s.startswith(key):
            return key
    return "other"


def browser_family(browser: str | None) -> str | None:
    if browser is None:
        return None
    s = browser.lower()
    for key, fam in (("edge", "edge"), ("samsung", "samsung"), ("opera", "opera"), ("firefox", "firefox"),
                     ("chrome", "chrome"), ("safari", "safari"), ("ie ", "ie"), ("android", "android")):
        if key in s:
            return fam
    return "other"


STRING_MAPS = {
    "P_email_provider": ("P_emaildomain", email_provider),
    "R_email_provider": ("R_emaildomain", email_provider),
    "P_email_tld": ("P_emaildomain", email_tld),
    "device_brand": ("DeviceInfo", device_brand),
    "os_family": ("id_30", os_family),
    "browser_family": ("id_31", browser_family),
}


def _map_strings(s: pd.Series, fn) -> np.ndarray:
    """fn применяется к каждому уникальному значению один раз (кеш); без pandas-операций
    по строкам — быстро и на 590k строк, и на одном платеже в сервисе."""
    cache = {}
    out = np.empty(len(s), dtype=object)
    for i, v in enumerate(s.tolist()):
        if v is None or (isinstance(v, float) and v != v):      # None или NaN
            out[i] = None
        else:
            r = cache.get(v)
            if r is None:
                r = cache[v] = fn(str(v))
            out[i] = r
    return out


def add_string_groups(df: pd.DataFrame) -> pd.DataFrame:
    new = pd.DataFrame({name: _map_strings(df[src], fn) for name, (src, fn) in STRING_MAPS.items()},
                       index=df.index)
    return pd.concat([df.drop(columns=new.columns, errors="ignore"), new], axis=1)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Признаки без состояния — одинаковые в Kaggle и в сервисе."""
    df = normalize_d(df)
    df = add_uid(df)
    df = add_time(df)
    return add_string_groups(df)


# ---------------------------------------------------------------------------
# 2. Признаки по истории клиента (только прошлое)
# ---------------------------------------------------------------------------
HISTORY_WINDOWS_DAYS = (7, 30)


def _window_stats(keys: np.ndarray, t: np.ndarray, amt: np.ndarray, window: float):
    """Для строк, отсортированных по (ключ, время): число и сумма ПРЕДЫДУЩИХ строк того же ключа
    за последние `window` секунд, строго: (t − window, t). Текущая строка и всё, что после неё, не учитываются.

    Приём: ключ и время склеиваются в одно число (ключ · BIG + t), поэтому левая граница окна
    находится одним searchsorted по всей таблице и не выходит за пределы своего ключа.
    """
    big = float(t.max() - t.min() + window + 1)
    combo = keys.astype(np.float64) * big + (t - t.min())
    lo = np.searchsorted(combo, combo - window, side="right")   # окно (t - window, t): граница не входит
    i = np.arange(len(combo))
    cs = np.concatenate([[0.0], np.cumsum(amt)])
    return (i - lo).astype(np.float32), (cs[i] - cs[lo]).astype(np.float64)


def add_history(df: pd.DataFrame, key: str = UID_COL) -> pd.DataFrame:
    """Агрегаты по прошлым операциям клиента (uid):
    {key}_n_{w}d, {key}_amt_mean_{w}d, amt_to_{key}_mean_{w}d для w в HISTORY_WINDOWS_DAYS,
    {key}_secs_since_prev — время с предыдущей операции клиента (NaN для первой).
    Окна, а не «за всё время»: счётчик за всё время растёт вместе с днём и дрейфует, как D{i}n.
    """
    order = np.lexsort((df[ID_COL].to_numpy(), df[TIME_COL].to_numpy(),
                        pd.factorize(df[key])[0]))
    keys = pd.factorize(df[key])[0][order]
    t = df[TIME_COL].to_numpy(dtype=np.float64)[order]
    amt = df[AMOUNT_COL].to_numpy(dtype=np.float64)[order]

    out = {}
    for w in HISTORY_WINDOWS_DAYS:
        n, total = _window_stats(keys, t, amt, w * 86400.0)
        mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
        out[f"{key}_n_{w}d"] = n
        out[f"{key}_amt_mean_{w}d"] = mean.astype(np.float32)
        out[f"amt_to_{key}_mean_{w}d"] = (amt / mean).astype(np.float32)
    same_prev = np.concatenate([[False], keys[1:] == keys[:-1]])
    prev_t = np.concatenate([[np.nan], t[:-1]])
    out[f"{key}_secs_since_prev"] = np.where(same_prev, t - prev_t, np.nan).astype(np.float32)

    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    new = pd.DataFrame({name: values[inverse] for name, values in out.items()}, index=df.index)
    return pd.concat([df.drop(columns=new.columns, errors="ignore"), new], axis=1)
