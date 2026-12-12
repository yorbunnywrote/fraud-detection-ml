"""
Загрузка и подготовка таблиц IEEE-CIS: объединение transaction + identity,
типы, кеш в parquet, разбиение по времени.
"""

import glob
import os

import numpy as np
import pandas as pd

from fraudscore.config import (
    DATA_DIR_CANDIDATES, DAY_COL, HAS_IDENTITY_COL, ID_COL, IDENTITY_FILE,
    KAGGLE_COMPETITION, SPLIT_DAYS, TARGET, TIME_COL, TRANSACTION_FILE,
)


# ---------------------------------------------------------------------------
# 1. Загрузка и объединение таблиц
# ---------------------------------------------------------------------------
def find_data_dir() -> str:
    for path in DATA_DIR_CANDIDATES:
        if os.path.exists(os.path.join(path, TRANSACTION_FILE)):
            return path
    # Kaggle может смонтировать соревнование глубже (например, /kaggle/input/competitions/...)
    hits = glob.glob(f"/kaggle/input/**/{TRANSACTION_FILE}", recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    # Colab / чистое окружение: нужен kaggle.json и принятые правила соревнования
    print("[INFO] Локальные файлы не найдены, скачиваем через kagglehub...")
    import kagglehub
    return kagglehub.competition_download(KAGGLE_COMPETITION)


def merge_tables(tx: pd.DataFrame, idt: pd.DataFrame) -> pd.DataFrame:
    df = tx.merge(idt, on=ID_COL, how="left")
    df[HAS_IDENTITY_COL] = df[ID_COL].isin(idt[ID_COL]).astype(np.int8)

    # экономия памяти: float64 -> float32; copy() собирает колонки в общие блоки,
    # иначе следующие вставки колонок на 434-колоночной таблице идут медленно
    float_cols = df.select_dtypes("float64").columns
    return df.astype(dict.fromkeys(float_cols, np.float32)).copy()


def load_raw(data_dir: str | None = None) -> pd.DataFrame:
    data_dir = data_dir or find_data_dir()
    print(f"[INFO] Данные: {data_dir}")
    tx = pd.read_csv(os.path.join(data_dir, TRANSACTION_FILE))
    idt = pd.read_csv(os.path.join(data_dir, IDENTITY_FILE))
    df = merge_tables(tx, idt)
    print(
        f"[INFO] Транзакций: {len(df):,} | колонок: {df.shape[1]} | "
        f"фрод: {df[TARGET].mean():.2%} | с сессией: {df[HAS_IDENTITY_COL].mean():.1%}"
    )
    return df


# ---------------------------------------------------------------------------
# 2. Типы и кеш
# ---------------------------------------------------------------------------
def add_day(df: pd.DataFrame) -> pd.DataFrame:
    df[DAY_COL] = (df[TIME_COL] // 86400).astype(int)
    return df


def strings_to_category(df: pd.DataFrame, exclude: tuple = ()) -> pd.DataFrame:
    """Строковые колонки -> category.

    В pandas 3 строки по умолчанию имеют тип `str`, а не `object`, поэтому выбираем оба.
    Делается на всей таблице до разбиения, чтобы словарь категорий совпадал во всех частях
    (метки при этом не используются). Для сервиса словарь сохраняется отдельно (неделя 4).
    """
    cols = [c for c in df.select_dtypes(["object", "string"]).columns if c not in exclude]
    for col in cols:
        df[col] = df[col].astype("category")
    return df


def load_cached(cache_path: str, build_fn) -> pd.DataFrame:
    """Читает подготовленную таблицу из parquet или строит её и сохраняет.

    В Kaggle кеш пишется в /kaggle/working и подключается к следующим ноутбукам
    как их вход: полная сборка с CSV занимает несколько минут.
    """
    if os.path.exists(cache_path):
        print(f"[INFO] Кеш: {cache_path}")
        return pd.read_parquet(cache_path)
    df = build_fn()
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Разбиение по времени
# ---------------------------------------------------------------------------
def split_by_time(df: pd.DataFrame, verbose: bool = True) -> dict:
    parts = {}
    for name, (lo, hi) in SPLIT_DAYS.items():
        parts[name] = df[(df[DAY_COL] >= lo) & (df[DAY_COL] < hi)]
    if verbose:
        for name, part in parts.items():
            print(
                f"  {name:8s}: {len(part):>7,} | фрод {part[TARGET].mean():.2%} | "
                f"с сессией {part[HAS_IDENTITY_COL].mean():.1%}"
            )
    return parts
