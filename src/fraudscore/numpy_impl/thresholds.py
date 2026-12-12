"""
Светофор: два порога по скору, t_control ≤ t_deny.
    скор ≥ t_deny            -> deny    (отклонить)
    t_control ≤ скор < t_deny -> control (ручная проверка)
    иначе                    -> allow

Потери на размеченной выборке (val_cal), допущения — в config.COSTS и в отчёте:
    пропущенный фрод (allow, y=1)    — сумма платежа (C_FN = amount);
    ручная проверка (control)        — C_ctrl за платёж; аналитик находит весь фрод в очереди;
    отклонённый легитимный (deny, y=0) — C_FP за платёж;
    отклонённый фрод и allow легитимного — 0.
Ограничения: доля control ≤ q (сколько платежей успевают проверить аналитики) и, по желанию,
доля deny ≤ d (автоматический отказ — жалобы клиентов и нагрузка на поддержку).

Сведение к накопительным суммам. Отсортируем платежи по убыванию скора. Пороги задаются
двумя позициями разреза k2 ≤ k1: deny — первые k2, control — с k2 по k1−1, allow — остальное.
С F[k] = Σ_{i<k} y_i·amt_i и G[k] = Σ_{i<k} (1 − y_i):
    L(k1, k2) = (F[n] − F[k1]) + C_ctrl·(k1 − k2) + C_FP·G[k2]
              = F[n] + [C_FP·G[k2] − C_ctrl·k2] + [C_ctrl·k1 − F[k1]].
Слагаемые по k1 и k2 разделяются. Для каждого k2 нужен минимум h(k1) = C_ctrl·k1 − F[k1]
на окне k2 ≤ k1 ≤ k2 + ⌊q·n⌋. Окно сдвигается вправо вместе с k2, поэтому минимум держим
монотонной очередью (deque): каждый k1 входит и выходит из неё один раз — O(n) после
сортировки, против O(n²) у перебора всех пар. Квота deny просто обрезает перебор k2 ≤ ⌊d·n⌋.

Разрезы разрешены только между разными значениями скора: платежи с одинаковым скором
не могут получить разные вердикты (порог в сервисе — это число, а не позиция).
"""

from collections import deque

import numpy as np


def _cuts(score_desc: np.ndarray) -> np.ndarray:
    """Допустимые позиции разреза в отсортированном по убыванию массиве: 0, n и границы ничьих."""
    n = len(score_desc)
    inner = np.nonzero(score_desc[:-1] > score_desc[1:])[0] + 1
    return np.concatenate([[0], inner, [n]]).astype(np.int64)


def threshold_loss(score, y, amount, t_control: float, t_deny: float,
                   c_ctrl: float, c_fp: float) -> dict:
    """Потери и доли зон при заданных порогах (для проверки решения на новой выборке)."""
    score, y, amount = (np.asarray(a, dtype=float) for a in (score, y, amount))
    deny = score >= t_deny
    control = (score >= t_control) & ~deny
    allow = ~(deny | control)
    fn_amt = float((y * amount)[allow].sum())
    loss = fn_amt + c_ctrl * control.sum() + c_fp * ((1 - y)[deny]).sum()
    fraud_amt = float((y * amount).sum())
    return {
        "loss": float(loss), "loss_per_txn": float(loss) / len(y),
        "control_share": float(control.mean()), "deny_share": float(deny.mean()),
        "fraud_amount_stopped": 1 - fn_amt / fraud_amt if fraud_amt > 0 else np.nan,
        "fraud_recall": float(y[~allow].sum() / max(y.sum(), 1)),
        "deny_precision": float(y[deny].mean()) if deny.any() else np.nan,
        "control_precision": float(y[control].mean()) if control.any() else np.nan,
        "legit_denied": int(((1 - y)[deny]).sum()),
    }


def optimize_thresholds(score, y, amount, c_ctrl: float, c_fp: float, max_control_share: float,
                        max_deny_share: float | None = None) -> dict:
    """Пороги (t_control, t_deny), минимизирующие потери при доле control ≤ max_control_share
    и доле deny ≤ max_deny_share (None — без ограничения)."""
    score, y, amount = (np.asarray(a, dtype=float) for a in (score, y, amount))
    n = len(score)
    order = np.argsort(-score, kind="mergesort")
    s, yy, aa = score[order], y[order], amount[order]
    F = np.concatenate([[0.0], np.cumsum(yy * aa)])
    G = np.concatenate([[0.0], np.cumsum(1.0 - yy)])
    Q = int(np.floor(max_control_share * n + 1e-9))
    D = n if max_deny_share is None else int(np.floor(max_deny_share * n + 1e-9))
    K = _cuts(s)
    h = c_ctrl * K - F[K]                      # часть потерь, зависящая от k1
    g = c_fp * G[K] - c_ctrl * K               # часть, зависящая от k2

    best = (np.inf, 0, 0)
    dq: deque[int] = deque()                   # индексы K, h по возрастанию
    right = 0
    for j2, k2 in enumerate(K):
        if k2 > D:
            break
        while right < len(K) and K[right] <= k2 + Q:           # расширяем окно справа
            while dq and h[dq[-1]] >= h[right]:
                dq.pop()
            dq.append(right)
            right += 1
        while dq[0] < j2:                                        # выкидываем k1 < k2
            dq.popleft()
        j1 = dq[0]
        total = F[n] + g[j2] + h[j1]
        if total < best[0] - 1e-9:
            best = (total, int(K[j1]), int(k2))
    loss, k1, k2 = best
    t_deny = float(s[k2 - 1]) if k2 > 0 else float("inf")
    t_control = float(s[k1 - 1]) if k1 > k2 else t_deny
    return {"t_control": t_control, "t_deny": t_deny, "loss": float(loss),
            "n_control": k1 - k2, "n_deny": k2, "n": n,
            "c_ctrl": c_ctrl, "c_fp": c_fp, "max_control_share": max_control_share,
            "max_deny_share": max_deny_share}


def brute_force_thresholds(score, y, amount, c_ctrl: float, c_fp: float, max_control_share: float,
                           max_deny_share: float | None = None) -> dict:
    """Полный перебор пар разрезов — эталон для теста (O(n²), только на малых выборках)."""
    score = np.asarray(score, dtype=float)
    s = np.sort(score)[::-1]
    K = _cuts(s)
    Q = int(np.floor(max_control_share * len(s) + 1e-9))
    D = len(s) if max_deny_share is None else int(np.floor(max_deny_share * len(s) + 1e-9))
    best = {"loss": np.inf}
    for k2 in K[K <= D]:
        for k1 in K[(K >= k2) & (K <= k2 + Q)]:
            t_deny = s[k2 - 1] if k2 > 0 else np.inf
            t_control = s[k1 - 1] if k1 > k2 else t_deny
            r = threshold_loss(score, y, amount, t_control, t_deny, c_ctrl, c_fp)
            if r["loss"] < best["loss"] - 1e-9:
                best = r | {"t_control": float(t_control), "t_deny": float(t_deny)}
    return best
