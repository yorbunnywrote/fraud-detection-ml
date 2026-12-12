"""
Метрики: ранжирующие (ROC-AUC, PR-AUC, Recall@FPR) и операционные —
полнота, точность и доля перехваченной суммы при фиксированной доле ручной проверки.
"""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from fraudscore.config import AMOUNT_COL, CONTROL_SHARES, FPR_TARGETS, HAS_IDENTITY_COL, TARGET, UID_COL


def top_share_mask(score: np.ndarray, share: float) -> np.ndarray:
    """Маска «отправлено на ручную проверку»: top-share транзакций по скору."""
    k = max(1, math.ceil(share * len(score)))
    idx = np.argsort(-score, kind="stable")[:k]
    mask = np.zeros(len(score), dtype=bool)
    mask[idx] = True
    return mask


def alert_metrics(y: np.ndarray, amt: np.ndarray, mask: np.ndarray) -> dict:
    fraud_amt = (amt * y).sum()
    return {
        "recall": y[mask].sum() / max(y.sum(), 1),
        "precision": y[mask].mean() if mask.any() else 0.0,
        "amount_recall": (amt[mask] * y[mask]).sum() / max(fraud_amt, 1e-9),
    }


def evaluate(model: str, part: str, y, score, amt, infer_sec: float = float("nan")) -> dict:
    res = {
        "model": model,
        "split": part,
        "ROC-AUC": roc_auc_score(y, score),
        "PR-AUC": average_precision_score(y, score),
    }
    fpr, tpr, _ = roc_curve(y, score)
    for f in FPR_TARGETS:
        res[f"Recall@{f:.0%}FPR"] = tpr[np.where(fpr <= f)[0][-1]]
    for s in CONTROL_SHARES:
        m = alert_metrics(y, amt, top_share_mask(score, s))
        res[f"Recall@{s:.0%}ctrl"] = m["recall"]
        res[f"AmtRecall@{s:.0%}ctrl"] = m["amount_recall"]
        res[f"Prec@{s:.0%}ctrl"] = m["precision"]
    # пропускная способность пакетного инференса (не задержка одного запроса — это неделя 4)
    res["throughput_us_per_txn"] = infer_sec / len(y) * 1e6
    return res


def paired_bootstrap(y, amt, score_a, score_b, groups=None, share: float = 0.03,
                     n_boot: int = 1000, seed: int = 0) -> dict:
    """Парный бутстреп разницы A − B на одних и тех же платежах: PR-AUC и доля суммы при `share`.

    groups — ключ кластера (например, uid клиента): ресемплируются клиенты целиком, а не строки.
    Платежи одного клиента зависимы, и построчный бутстреп дал бы слишком узкий интервал.
    Возвращает точечные разницы и 95% перцентильные интервалы.
    """
    y, amt = np.asarray(y), np.asarray(amt, dtype=float)
    score_a, score_b = np.asarray(score_a), np.asarray(score_b)
    codes = pd.factorize(pd.Series(groups), use_na_sentinel=False)[0] if groups is not None else np.arange(len(y))
    n_groups = codes.max() + 1
    rng = np.random.default_rng(seed)

    def deltas(idx):
        ya, am = y[idx], amt[idx]
        sa, sb = score_a[idx], score_b[idx]
        d_ap = average_precision_score(ya, sa) - average_precision_score(ya, sb)
        d_amt = (alert_metrics(ya, am, top_share_mask(sa, share))["amount_recall"]
                 - alert_metrics(ya, am, top_share_mask(sb, share))["amount_recall"])
        return d_ap, d_amt

    point = deltas(np.arange(len(y)))
    boot = np.empty((n_boot, 2))
    for b in range(n_boot):
        counts = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups))
        idx = np.repeat(np.arange(len(y)), counts[codes])      # клиент вошёл k раз -> все его платежи k раз
        boot[b] = deltas(idx)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        "dPR-AUC": point[0], "dPR-AUC_lo": lo[0], "dPR-AUC_hi": hi[0],
        f"dAmtRecall@{share:.0%}": point[1], f"dAmtRecall@{share:.0%}_lo": lo[1],
        f"dAmtRecall@{share:.0%}_hi": hi[1],
        "n_boot": n_boot, "n_groups": int(n_groups),
    }


def paired_bootstrap_masks(y, amt, mask_a, mask_b, groups=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Парный бутстреп разницы A − B для ГОТОВЫХ очередей проверки (масок).

    В отличие от paired_bootstrap, очередь не пересчитывается в каждой выборке: решение
    (порог, объединение правил и ML) зафиксировано, и бутстреп оценивает разброс его
    результата на других клиентах. Так можно сравнивать и очереди, которые не сводятся
    к одному скору (правила ИЛИ ML). Ресемплируются клиенты целиком (groups = uid).
    """
    y, amt = np.asarray(y, float), np.asarray(amt, float)
    ma, mb = np.asarray(mask_a, bool), np.asarray(mask_b, bool)
    codes = pd.factorize(pd.Series(groups), use_na_sentinel=False)[0] if groups is not None else np.arange(len(y))
    n_groups = codes.max() + 1
    # суммы по клиентам: бутстреп сводится к взвешенным суммам, без копирования строк
    def by_group(v):
        return np.bincount(codes, weights=v, minlength=n_groups)
    fa, fb = by_group(y * amt * ma), by_group(y * amt * mb)
    ra, rb = by_group(y * ma), by_group(y * mb)
    f_all, r_all = by_group(y * amt), by_group(y)

    def deltas(c):
        tot_f, tot_r = c @ f_all, c @ r_all
        return ((c @ fa - c @ fb) / max(tot_f, 1e-9), (c @ ra - c @ rb) / max(tot_r, 1e-9))

    point = deltas(np.ones(n_groups))
    rng = np.random.default_rng(seed)
    pvals = np.full(n_groups, 1.0 / n_groups)
    boot = np.array([deltas(rng.multinomial(n_groups, pvals).astype(float)) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {"dAmtRecall": point[0], "dAmtRecall_lo": lo[0], "dAmtRecall_hi": hi[0],
            "dRecall": point[1], "dRecall_lo": lo[1], "dRecall_hi": hi[1],
            "n_boot": n_boot, "n_groups": int(n_groups)}


def segment_report(model: str, test: pd.DataFrame, score: np.ndarray, train_uids: set,
                   share: float = 0.03) -> list:
    """Срезы на test при общем пороге top-share по всему test."""
    y = test[TARGET].values
    amt = test[AMOUNT_COL].values
    alert = top_share_mask(score, share)
    known = test[UID_COL].isin(train_uids).values
    segments = {
        "с сессией": test[HAS_IDENTITY_COL].values == 1,
        "без сессии": test[HAS_IDENTITY_COL].values == 0,
        "известный клиент": known,
        "новый клиент": ~known,
    }
    rows = []
    for name, seg in segments.items():
        ys = y[seg]
        m = alert_metrics(ys, amt[seg], alert[seg])
        rows.append({
            "model": model,
            "segment": name,
            "n": int(seg.sum()),
            "fraud_rate": ys.mean() if len(ys) else np.nan,
            "PR-AUC": average_precision_score(ys, score[seg]) if 0 < ys.sum() < len(ys) else np.nan,
            f"Recall@{share:.0%}ctrl(global)": m["recall"],
            f"AmtRecall@{share:.0%}ctrl(global)": m["amount_recall"],
        })
    return rows
