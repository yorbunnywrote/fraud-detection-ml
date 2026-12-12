"""
EDA: каталог признаков и графики (ноутбук 01_eda).

Всё, что связано с метками, считается только по train: test не открываем до финальных таблиц.
Распределения без меток (число транзакций, доля сессий, дрейф признаков) смотрим и по test —
это нужно, чтобы увидеть сдвиг данных во времени.
"""

import os

import matplotlib

matplotlib.use("Agg")  # без окна: графики сохраняются в файлы
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraudscore.config import (
    AMOUNT_COL, D_NORMALIZE, DAY_COL, HAS_IDENTITY_COL, SESS_FEATURES, SPLIT_DAYS, TARGET,
    TXN_BASE, TXN_COUNTS, TXN_MATCHES, TXN_VESTA,
)

FRAUD_COLOR, LEGIT_COLOR = "#d62728", "#1f77b4"
CATEGORICAL_PLOTS = ["ProductCD", "card4", "card6", "DeviceType", "P_emaildomain", "id_23"]
MIN_CATEGORY_N = 500   # категории реже этого не показываем: доля фрода по ним — шум


# ---------------------------------------------------------------------------
# 1. Каталог признаков
# ---------------------------------------------------------------------------
def feature_group(col: str) -> str:
    if col in TXN_BASE:
        return "txn: платёж"
    if col in TXN_COUNTS:
        return "txn: счётчики C"
    if col.startswith("D") and col[1:].rstrip("n").isdigit():
        return "txn: дельты D"
    if col in TXN_MATCHES:
        return "txn: совпадения M"
    if col in TXN_VESTA:
        return "txn: Vesta V"
    if col in SESS_FEATURES:
        return "sess: устройство и сеть"
    return "служебные"


def feature_catalog(df: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на колонку: группа, тип, пропуски, число значений и сила связи с фродом на train.

    strength — для числовых: AUC признака как скора, приведённый к >= 0.5 (direction показывает знак);
    для категориальных: размах доли фрода между категориями с >= MIN_CATEGORY_N транзакций.
    """
    y = train[TARGET].to_numpy()
    rows = []
    for col in df.columns:
        if col in (TARGET, "TransactionID", "uid"):
            continue
        s, s_tr = df[col], train[col]
        is_cat = isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
        row = {
            "column": col,
            "group": feature_group(col),
            "type": "категориальный" if is_cat else "числовой",
            "missing_share": s.isna().mean(),
            "missing_share_fraud": s_tr[y == 1].isna().mean(),
            "missing_share_legit": s_tr[y == 0].isna().mean(),
            "n_unique": s.nunique(),
            "top_value": s.mode(dropna=True).iloc[0] if s.notna().any() else np.nan,
        }
        if is_cat:
            rates = pd.DataFrame({"v": s_tr.astype(str), "y": y}).groupby("v")["y"].agg(["mean", "size"])
            rates = rates[rates["size"] >= MIN_CATEGORY_N]
            row["strength"] = rates["mean"].max() - rates["mean"].min() if len(rates) > 1 else np.nan
            row["direction"] = ""
        else:
            x = s_tr.to_numpy(dtype=float)
            ok = ~np.isnan(x)
            if ok.sum() > 1000 and 0 < y[ok].sum() < ok.sum():
                auc = roc_auc_score(y[ok], x[ok])
                row["strength"] = max(auc, 1 - auc)
                row["direction"] = "выше -> больше фрода" if auc >= 0.5 else "ниже -> больше фрода"
            else:
                row["strength"], row["direction"] = np.nan, ""
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Дрейф D-признаков (обоснование features.normalize_d)
# ---------------------------------------------------------------------------
def d_drift_table(df: pd.DataFrame) -> pd.DataFrame:
    """Корреляция дневной медианы признака с номером дня: сырой D{i} и D{i}n = day - D{i}.

    |corr| около 1 значит, что распределение признака сдвигается со временем: в test
    его значения выходят за диапазон train, и деревьям приходится экстраполировать.
    Первый прогон (2026-11-05): сырые D почти стабильны (|corr| 0.05–0.55), а D{i}n
    растут вместе с днём (0.73–0.99) — нормализация из features.normalize_d под вопросом,
    решение принимается абляцией на неделе 2.
    """
    rows = []
    for i in range(1, 16):
        raw = f"D{i}"
        daily = df.groupby(DAY_COL)[raw].median()
        row = {"feature": raw, "normalized": i in D_NORMALIZE,
               "corr_raw_with_day": daily.corr(pd.Series(daily.index, index=daily.index))}
        norm = (df[DAY_COL] - df[raw]).groupby(df[DAY_COL]).median()
        row["corr_norm_with_day"] = norm.corr(pd.Series(norm.index, index=norm.index))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Графики
# ---------------------------------------------------------------------------
def _split_lines(ax):
    # x — в днях, y — в долях высоты панели, чтобы подписи не выходили за её границы
    for name, (lo, _) in list(SPLIT_DAYS.items())[1:]:
        ax.axvline(lo, color="grey", ls="--", lw=0.8)
        ax.text(lo + 1, 0.95, name, fontsize=8, color="grey", va="top",
                transform=ax.get_xaxis_transform())


def plot_time(df: pd.DataFrame):
    """Объём, доля сессий и доля фрода по дням. Доля фрода — только до начала test."""
    by_day = df.groupby(DAY_COL).agg(n=(TARGET, "size"), fraud=(TARGET, "mean"),
                                     sess=(HAS_IDENTITY_COL, "mean"))
    test_start = SPLIT_DAYS["test"][0]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].bar(by_day.index, by_day["n"], color=LEGIT_COLOR, width=1.0)
    axes[0].set_ylabel("Транзакций в день")
    axes[1].plot(by_day.index, by_day["sess"].rolling(7, min_periods=1).mean(), color="#2ca02c")
    axes[1].set_ylabel("Доля с сессией (7 дн.)")
    seen = by_day[by_day.index < test_start]
    axes[2].plot(seen.index, seen["fraud"].rolling(7, min_periods=1).mean(), color=FRAUD_COLOR)
    axes[2].axvspan(test_start, by_day.index.max(), color="grey", alpha=0.15)
    axes[2].text(test_start + 2, 0.5, "test:\nметки не смотрим", fontsize=9, va="center",
                 transform=axes[2].get_xaxis_transform())
    axes[2].set_ylabel("Доля фрода (7 дн.)")
    axes[2].set_xlabel("День")
    for ax in axes:
        _split_lines(ax)
    fig.suptitle("Данные во времени")
    fig.tight_layout()
    return fig


def plot_missing_by_group(catalog: pd.DataFrame):
    g = catalog.groupby("group")[["missing_share_fraud", "missing_share_legit"]].mean().sort_values(
        "missing_share_legit")
    fig, ax = plt.subplots(figsize=(10, 5))
    idx = np.arange(len(g))
    ax.barh(idx - 0.2, g["missing_share_fraud"], 0.4, color=FRAUD_COLOR, label="фрод")
    ax.barh(idx + 0.2, g["missing_share_legit"], 0.4, color=LEGIT_COLOR, label="честные")
    ax.set_yticks(idx, g.index)
    ax.set_xlabel("Средняя доля пропусков (train)")
    ax.set_title("Пропуски по группам признаков: пропуск — тоже сигнал")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_amount(train: pd.DataFrame):
    amt = np.log10(train[AMOUNT_COL].clip(lower=0.01))
    y = train[TARGET].to_numpy()
    bins = np.linspace(amt.min(), amt.max(), 80)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(amt[y == 0], bins=bins, density=True, alpha=0.55, color=LEGIT_COLOR, label="честные")
    ax.hist(amt[y == 1], bins=bins, density=True, alpha=0.55, color=FRAUD_COLOR, label="фрод")
    ticks = [1, 10, 100, 1000, 10000]
    ax.set_xticks(np.log10(ticks), [str(t) for t in ticks])
    ax.set_xlabel("Сумма платежа, $ (логарифмическая шкала)")
    ax.set_ylabel("Плотность")
    ax.set_title("Суммы платежей (train)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_categorical(train: pd.DataFrame, cols=CATEGORICAL_PLOTS, top: int = 12):
    base = train[TARGET].mean()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), cols):
        rates = (pd.DataFrame({"v": train[col].astype(str), "y": train[TARGET]})
                 .groupby("v")["y"].agg(["mean", "size"]))
        rates = rates[rates["size"] >= MIN_CATEGORY_N].sort_values("size", ascending=False).head(top)
        rates = rates.sort_values("mean")
        ax.set_title(col)
        if rates.empty:
            ax.text(0.5, 0.5, f"мало данных\n(нет категорий от {MIN_CATEGORY_N})",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            continue
        ax.barh(rates.index, rates["mean"], color=FRAUD_COLOR)
        ax.axvline(base, color="black", ls="--", lw=0.8)
        for k, (v, r) in enumerate(rates.iterrows()):
            ax.text(r["mean"], k, f" n={int(r['size']):,}", va="center", fontsize=7)
        ax.set_xlabel("Доля фрода")
    fig.suptitle(f"Доля фрода по категориям (train, категории от {MIN_CATEGORY_N} транзакций; "
                 f"пунктир — средняя {base:.1%})")
    fig.tight_layout()
    return fig


def plot_d_drift(df: pd.DataFrame, features=(1, 4, 10, 15)):
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 3.8))
    for ax, i in zip(axes, features):
        raw = df.groupby(DAY_COL)[f"D{i}"].median()
        norm = (df[DAY_COL] - df[f"D{i}"]).groupby(df[DAY_COL]).median()
        ax.plot(raw.index, raw, label=f"D{i} (сырой)", color="#9467bd")
        ax.plot(norm.index, norm, label=f"D{i}n = day - D{i}", color="#ff7f0e")
        ax.set_title(f"D{i}: медиана по дням")
        ax.set_xlabel("День")
        ax.legend(fontsize=8)
    fig.suptitle("Сырые D и D{i}n = day - D{i}: какой из них сдвигается со временем")
    fig.tight_layout()
    return fig


def plot_top_features(catalog: pd.DataFrame, top: int = 25):
    num = catalog[catalog["type"] == "числовой"].dropna(subset=["strength"])
    num = num.sort_values("strength", ascending=False).head(top).iloc[::-1]
    colors = ["#2ca02c" if g.startswith("sess") else LEGIT_COLOR for g in num["group"]]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(num["column"], num["strength"], color=colors)
    ax.axvline(0.5, color="black", lw=0.8)
    ax.set_xlim(0.45, max(0.8, num["strength"].max() + 0.02))
    ax.set_xlabel("AUC признака в одиночку (train; 0.5 — бесполезен)")
    ax.set_title("Самые сильные числовые признаки (зелёные — сессия)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Запуск
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame, output_dir: str) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    lo, hi = SPLIT_DAYS["train"]
    train = df[(df[DAY_COL] >= lo) & (df[DAY_COL] < hi)]
    not_test = df[df[DAY_COL] < SPLIT_DAYS["test"][0]]

    catalog = feature_catalog(df, train)
    drift = d_drift_table(not_test)
    catalog.to_csv(os.path.join(output_dir, "eda_feature_catalog.csv"), index=False)
    drift.to_csv(os.path.join(output_dir, "eda_d_drift.csv"), index=False)

    figures = {
        "eda_time": plot_time(df),
        "eda_missing_groups": plot_missing_by_group(catalog),
        "eda_amount": plot_amount(train),
        "eda_categorical": plot_categorical(train),
        "eda_d_drift": plot_d_drift(not_test),
        "eda_top_features": plot_top_features(catalog),
    }
    for name, fig in figures.items():
        fig.savefig(os.path.join(output_dir, f"{name}.png"), dpi=110)
        plt.close(fig)

    summary = catalog.groupby("group").agg(columns=("column", "size"),
                                           missing_share=("missing_share", "mean"),
                                           max_strength=("strength", "max"))
    print(summary.round(3).to_string())
    print(drift.round(3).to_string(index=False))
    return {"catalog": catalog, "d_drift": drift, "summary": summary}
