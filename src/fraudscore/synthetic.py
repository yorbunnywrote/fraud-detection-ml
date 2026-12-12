"""
Синтетические таблицы со схемой IEEE-CIS: те же колонки и типы, случайные значения.

Нужны для тестов и для локального ходячего скелета сервиса: реальные данные соревнования
лежат только в Kaggle и в репозиторий не попадают. Модель на синтетике ничего не умеет,
её задача — проверить, что весь путь «платёж → признаки → модель → вердикт» работает.
"""

import os

import numpy as np
import pandas as pd

N_TX = 3000
IDENTITY_SHARE = 0.25


def make_raw(n: int = N_TX, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(1, 183, n))
    amt = np.round(rng.lognormal(4.2, 1.0, n), 2)
    # фрод чаще на крупных суммах, чтобы моделям было что выучить
    p_fraud = 0.04 + 0.10 * (amt > np.quantile(amt, 0.9))
    y = (rng.random(n) < p_fraud).astype(int)

    def maybe_nan(x, share):
        x = x.astype(float)
        x[rng.random(n) < share] = np.nan
        return x

    def cat(values, share_nan=0.0):
        s = pd.Series(rng.choice(values, n), dtype=object)
        s[rng.random(n) < share_nan] = None
        return s

    tx = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n),
        "isFraud": y,
        "TransactionDT": day * 86400 + rng.integers(0, 86400, n),
        "TransactionAmt": amt,
        "ProductCD": cat(["W", "C", "R", "H", "S"]),
        "card1": rng.integers(1000, 18000, n),
        "card2": maybe_nan(rng.integers(100, 600, n), 0.02),
        "card3": maybe_nan(rng.integers(100, 230, n), 0.01),
        "card4": cat(["visa", "mastercard", "discover", "american express"], 0.01),
        "card5": maybe_nan(rng.integers(100, 240, n), 0.01),
        "card6": cat(["debit", "credit"], 0.01),
        "addr1": maybe_nan(rng.integers(100, 540, n), 0.1),
        "addr2": maybe_nan(np.full(n, 87), 0.1),
        "dist1": maybe_nan(rng.exponential(50, n), 0.6),
        "dist2": maybe_nan(rng.exponential(200, n), 0.9),
        "P_emaildomain": cat(["gmail.com", "yahoo.com", "anonymous.com", "hotmail.com"], 0.15),
        "R_emaildomain": cat(["gmail.com", "yahoo.com", "protonmail.com"], 0.7),
    })
    extra = {}
    for i in range(1, 15):
        extra[f"C{i}"] = rng.poisson(1.5, n).astype(float)
    for i in range(1, 16):
        extra[f"D{i}"] = maybe_nan(rng.integers(0, 200, n), 0.3 if i > 1 else 0.05)
    for i in range(1, 10):
        extra[f"M{i}"] = cat(["T", "F"], 0.4)
    for i in range(1, 340):
        extra[f"V{i}"] = maybe_nan(rng.random(n), 0.5)
    tx = pd.concat([tx, pd.DataFrame(extra)], axis=1)

    has_id = rng.random(n) < IDENTITY_SHARE
    m = int(has_id.sum())
    idt = {"TransactionID": tx["TransactionID"][has_id].to_numpy()}
    str_ids = {
        "id_12": ["Found", "NotFound"], "id_15": ["New", "Found", "Unknown"],
        "id_16": ["Found", "NotFound"], "id_23": ["IP_PROXY:TRANSPARENT", "IP_PROXY:ANONYMOUS", "IP_PROXY:HIDDEN"],
        "id_27": ["Found", "NotFound"], "id_28": ["New", "Found"], "id_29": ["Found", "NotFound"],
        "id_30": ["Windows 10", "iOS 11.2.1", "Android 7.0"], "id_31": ["chrome 63.0", "mobile safari 11.0"],
        "id_33": ["1920x1080", "2208x1242"], "id_34": ["match_status:2", "match_status:1"],
        "id_35": ["T", "F"], "id_36": ["T", "F"], "id_37": ["T", "F"], "id_38": ["T", "F"],
    }
    for i in range(1, 39):
        col = f"id_{i:02d}"
        if col in str_ids:
            idt[col] = rng.choice(str_ids[col], m)
        else:
            idt[col] = rng.normal(0, 10, m)
    idt["DeviceType"] = rng.choice(["mobile", "desktop"], m)
    idt["DeviceInfo"] = rng.choice(["Windows", "iOS Device", "SM-G950U Build/NRD90M"], m)
    return tx, pd.DataFrame(idt)


def write_raw_csv(out_dir: str, n: int = N_TX, seed: int = 0) -> str:
    """CSV в формате соревнования (train_transaction.csv, train_identity.csv)."""
    os.makedirs(out_dir, exist_ok=True)
    tx, idt = make_raw(n, seed)
    tx.to_csv(os.path.join(out_dir, "train_transaction.csv"), index=False)
    idt.to_csv(os.path.join(out_dir, "train_identity.csv"), index=False)
    return out_dir
