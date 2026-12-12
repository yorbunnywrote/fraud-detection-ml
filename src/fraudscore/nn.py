"""
Опция после M4: нейросеть (MLP на PyTorch) против LightGBM на тех же признаках.
Обучение — ноутбук 10_nn в Kaggle (run_nn), сравнение — локально, scripts/nn_report.py.

Протокол (записан 17.11 до прогона; методика — PLAN.md, раздел 6):

  Вопрос. Даёт ли нейросеть на признаках продукта что-то сверх LightGBM — одна или в смеси с ним.
  Ожидание до прогона: на табличных данных бустинг обычно сильнее; одна сеть ниже M_120 на несколько
  п. п., смесь — в пределах ±2 п. п. от M_120.

  Данные. Признаки продукта (FEATURE_SETS["product"], 432), обучение на днях 0–119 (train), ранняя
  остановка и выбор варианта — на val_es (120–134), сравнение — на val_cal (135–149). Те же дни, что
  у M_120 из 08_backtest: её число деревьев тоже взято из ранней остановки на val_es.

  Подготовка признаков (обучается только на train):
  - числовые — квантильное преобразование к нормальному распределению (1 000 квантилей по 200 тыс.
    строк train): сеть чувствительна к масштабу и тяжёлым хвостам (сумма от 0.25 до 30 000 $), а
    порядок значений преобразование сохраняет. Пропуск -> 0 и флаг «пусто» (флаги — для столбцов,
    где в train есть пропуски);
  - строковые и коды card1, card2, card3, card5, addr1, addr2 — эмбеддинги (обучаемые векторы):
    это номера, а не величины. Словарь по train; значения реже 20 раз и неизвестные -> «редкое»,
    пропуск -> отдельный номер. Длина вектора — min(16, (k + 1) // 2), k — размер словаря.

  Сеть. Три скрытых слоя 512–256–128 (Linear, BatchNorm, ReLU, Dropout), выход — логит. Потери —
  log-loss без весов классов, как у LightGBM. AdamW (weight decay 1e-5), пачка 2 048, до 30 эпох;
  после каждой эпохи PR-AUC на val_es, остановка после 4 эпох без улучшения, берутся веса лучшей
  эпохи. Смещение выхода стартует с логита доли фрода в train.

  Подбор. Сетка из 4 вариантов: шаг обучения 1e-3 / 3e-3 × dropout 0.1 / 0.3, seed 0, выбор по
  PR-AUC на val_es. У LightGBM перебора не было (ML6, reports/validity.md); сети он нужен, иначе
  проигрыш можно списать на настройку. Перебор работает в пользу сети, то есть против ожидаемого
  вывода «бустинг лучше».

  Итоговая сеть NN — выбранный вариант с seed 0, 1, 2; скор — среднее логитов трёх seed, разброс
  отдельных seed — в отчёте. На GPU обучение не строго детерминировано, поэтому seed три.

  Смесь — среднее логитов с весом 0.5, заданным заранее (не подбирается):
  logit = 0.5 · logit(M_120) + 0.5 · NN.

  Сравнение — на val_cal, на одних и тех же платежах; скоры M_120 — score_T120 из 08_backtest.
  Главная метрика — доля перехваченной суммы фрода при 3% на проверку (верх 3% по скору, λ = 0, как
  в бэктесте); вспомогательные — полнота при 3%, PR-AUC, ROC-AUC. Бутстреп — парный кластерный по
  клиентам (uid), 2 000 повторов.

  Правило (до прогона). Смесь идёт в продукт, если Δ доли суммы «смесь − M_120» ≥ +2 п. п. и нижняя
  граница 95% ДИ > 0. Вторая модель усложняет продукт (подготовка признаков в сервисе, тест паритета,
  объяснения, переобучение двух моделей), и по правилу Парето (раздел 6) сложность должна принести
  не меньше 2 п. п. Тогда следующий шаг — сеть на днях 0–134 и смесь с M_135, ONNX, паритет,
  объяснения; test — один раз. Иначе — исследовательский результат: отчёт и слайд, продукт не
  меняется. Сеть одна против M_120 — описательно, с ДИ; решение по ней не принимается.

  Test (дни 150+) — одна описательная таблица M_120 / NN / смесь (просмотр test № 17,
  reports/validity.md); на решение не влияет.
"""

import json
import os
import time

import numpy as np
import pandas as pd

from fraudscore.config import (
    AMOUNT_COL, DAY_COL, FEATURE_SETS, ID_COL, PRODUCT_FEATURE_SET, SPLIT_DAYS, TARGET, UID_COL,
)

CODE_COLS = ("card1", "card2", "card3", "card5", "addr1", "addr2")
MIN_COUNT = 20
N_QUANTILES = 1000
FIT_ROWS = 200_000
EMB_MAX = 16
CHUNK = 100_000

HIDDEN = (512, 256, 128)
GRID = ({"lr": 1e-3, "dropout": 0.1}, {"lr": 1e-3, "dropout": 0.3},
        {"lr": 3e-3, "dropout": 0.1}, {"lr": 3e-3, "dropout": 0.3})
SEEDS = (0, 1, 2)
BATCH = 2048
MAX_EPOCHS = 30
PATIENCE = 4
WEIGHT_DECAY = 1e-5

BLEND_W = 0.5
SHARE = 0.03
MIN_GAIN = 0.02
N_BOOT = 2000

TRAIN_END = SPLIT_DAYS["train"][1]
VAL_ES = SPLIT_DAYS["val_es"]
VAL_CAL = SPLIT_DAYS["val_cal"]
TEST = SPLIT_DAYS["test"]
LGBM_COL = "score_T120"            # M_120 из 08_backtest: вероятность
SCORES_FILE = "nn_scores.parquet"
RUNS_FILE = "nn_runs.json"


# ---------------------------------------------------------------------------
# 1. Подготовка признаков (без torch)
# ---------------------------------------------------------------------------
def _values(s: pd.Series) -> pd.Series:
    """category -> исходные значения (строки), чтобы словарь не зависел от словаря category всей таблицы."""
    return s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s


class TabularPrep:
    """Признаки -> (числа float32: квантили + флаги пропусков, номера категорий int64). Обучается на train."""

    def __init__(self, fit_rows: int = FIT_ROWS, min_count: int = MIN_COUNT, n_quantiles: int = N_QUANTILES):
        self.fit_rows, self.min_count, self.n_quantiles = fit_rows, min_count, n_quantiles

    def fit(self, train: pd.DataFrame, feats: list[str]) -> "TabularPrep":
        from sklearn.preprocessing import QuantileTransformer

        self.cat_cols = [c for c in feats if c in CODE_COLS or isinstance(train[c].dtype, pd.CategoricalDtype)]
        num = [c for c in feats if c not in self.cat_cols]
        present = train[num].notna().sum()
        self.num_cols = [c for c in num if present[c] > 0]
        self.dropped = [c for c in num if present[c] == 0]       # в train одни пропуски — сети нечему учиться
        has_nan = train[self.num_cols].isna().any()
        self.flag_cols = [c for c in self.num_cols if has_nan[c]]
        self._flag_idx = np.array([self.num_cols.index(c) for c in self.flag_cols], dtype=int)

        part = train.sample(self.fit_rows, random_state=0) if len(train) > self.fit_rows else train
        x = self._numbers(part)
        self.qt = QuantileTransformer(n_quantiles=min(self.n_quantiles, len(part)), output_distribution="normal",
                                      subsample=len(part), random_state=0).fit(x)

        self.vocab = {}
        for c in self.cat_cols:
            counts = _values(train[c]).value_counts(dropna=True)
            self.vocab[c] = sorted(counts[counts >= self.min_count].index)
        # номер 0 — пропуск, 1 — редкое или неизвестное, дальше — словарь
        self.cards = [(len(self.vocab[c]) + 2, min(EMB_MAX, (len(self.vocab[c]) + 3) // 2)) for c in self.cat_cols]
        return self

    def _numbers(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.num_cols].to_numpy(np.float64)
        x[~np.isfinite(x)] = np.nan
        return x

    @property
    def n_num(self) -> int:
        return len(self.num_cols) + len(self.flag_cols)

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n, k = len(frame), len(self.num_cols)
        num = np.empty((n, self.n_num), np.float32)
        for lo in range(0, n, CHUNK):
            x = self._numbers(frame.iloc[lo:lo + CHUNK])
            z = self.qt.transform(x)
            num[lo:lo + len(x), k:] = np.isnan(x[:, self._flag_idx])
            z[np.isnan(z)] = 0.0
            num[lo:lo + len(x), :k] = z
        cat = np.empty((n, len(self.cat_cols)), np.int64)
        for j, c in enumerate(self.cat_cols):
            s = _values(frame[c])
            codes = pd.Index(self.vocab[c], dtype=object).get_indexer(s.astype(object)).astype(np.int64)
            cat[:, j] = np.where(codes >= 0, codes + 2, np.where(s.isna().to_numpy(), 0, 1))
        return num, cat

    def summary(self) -> dict:
        return {"num": len(self.num_cols), "flags": len(self.flag_cols), "dropped": self.dropped,
                "embeddings": {c: {"tokens": k, "dim": d} for c, (k, d) in zip(self.cat_cols, self.cards)},
                "inputs": self.n_num + sum(d for _, d in self.cards)}


# ---------------------------------------------------------------------------
# 2. Сеть и обучение (torch импортируется только здесь)
# ---------------------------------------------------------------------------
def build_model(n_num: int, cards: list[tuple[int, int]], hidden=HIDDEN, dropout: float = 0.1,
                base_rate: float | None = None):
    import torch
    from torch import nn

    class TabMLP(nn.Module):
        """Числа и векторы категорий склеиваются и идут через слои Linear -> BatchNorm -> ReLU -> Dropout."""

        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList(nn.Embedding(k, d) for k, d in cards)
            layers, d_in = [], n_num + sum(d for _, d in cards)
            for h in hidden:
                layers += [nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
                d_in = h
            self.out = nn.Linear(d_in, 1)
            self.body = nn.Sequential(*layers)
            if base_rate is not None:      # старт с доли фрода: первые эпохи не тратятся на сдвиг
                nn.init.constant_(self.out.bias, float(np.log(base_rate / (1 - base_rate))))

        def forward(self, x_num, x_cat):
            parts = [x_num] + [e(x_cat[:, i]) for i, e in enumerate(self.embs)]
            return self.out(self.body(torch.cat(parts, dim=1))).squeeze(1)

    return TabMLP()


def pick_device(prefer: str | None = None):
    """GPU, если он есть и на нём реально запускаются ядра; иначе CPU."""
    import torch

    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        try:   # старые GPU (P100) новые сборки torch могут не поддерживать: ошибка — на первом ядре
            x = torch.ones(8, 8, device="cuda")
            (x @ x).sum().item()
            return torch.device("cuda")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] CUDA есть, но не работает ({e}); обучение на CPU", flush=True)
    return torch.device("cpu")


def predict_logits(model, num: np.ndarray, cat: np.ndarray, device, batch: int = 65_536) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(num), batch):
            xn = torch.as_tensor(num[lo:lo + batch], device=device)
            xc = torch.as_tensor(cat[lo:lo + batch], device=device)
            out.append(model(xn, xc).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.empty(0)


def fit_one(train: tuple, es: tuple, cards, cfg: dict, seed: int, device, hidden=HIDDEN,
            max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, batch: int = BATCH, log=print):
    """Одна сеть: обучение на train, после каждой эпохи PR-AUC на val_es, веса лучшей эпохи."""
    import torch
    from sklearn.metrics import average_precision_score

    torch.manual_seed(seed)
    np.random.seed(seed)
    num, cat, y = train
    es_num, es_cat, es_y = es
    model = build_model(num.shape[1], cards, hidden, cfg["dropout"], base_rate=float(y.mean())).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xn, xc = torch.as_tensor(num, device=device), torch.as_tensor(cat, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)

    best, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    t_start = time.time()
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(yt), generator=gen).to(device)
        total = torch.zeros((), device=device)
        for lo in range(0, len(yt), batch):
            idx = perm[lo:lo + batch]
            if len(idx) < 2:          # BatchNorm в режиме обучения не работает на одной строке
                continue
            loss = loss_fn(model(xn[idx], xc[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        ap = float(average_precision_score(es_y, predict_logits(model, es_num, es_cat, device)))
        history.append({"epoch": epoch, "train_logloss": round(float(total) / len(yt), 5),
                        "es_pr_auc": round(ap, 5), "sec": round(time.time() - t0, 1)})
        log(f"  [{cfg} seed {seed}] эпоха {epoch}: log-loss {history[-1]['train_logloss']}, "
            f"PR-AUC val_es {ap:.4f}, {history[-1]['sec']} с")
        if ap > best:
            best, best_epoch, bad = ap, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    info = {"cfg": cfg, "seed": seed, "best_epoch": best_epoch, "es_pr_auc": round(best, 5),
            "epochs_run": len(history), "minutes": round((time.time() - t_start) / 60, 2), "history": history}
    return model, info


def run_nn(df: pd.DataFrame, out_dir: str, grid=GRID, seeds=SEEDS, hidden=HIDDEN, max_epochs: int = MAX_EPOCHS,
           patience: int = PATIENCE, batch: int = BATCH, fit_rows: int = FIT_ROWS, min_count: int = MIN_COUNT,
           device: str | None = None, log=print) -> dict:
    """Ноутбук 10_nn: подготовка, сетка на seed 0, ещё seed для выбранного варианта, скоры дней 120+.

    Выгрузки: out_dir/nn/nn_scores.parquet (TransactionID, day, nn_s<seed>, nn — среднее логитов;
    данные соревнования, в git не попадают) и out_dir/reports/nn_runs.json (сетка, эпохи, время).
    """
    import torch

    t_all = time.time()
    feats = FEATURE_SETS[PRODUCT_FEATURE_SET]
    dev = pick_device(device)
    log(f"[NN] устройство: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    is_tr = (df[DAY_COL] < TRAIN_END).to_numpy()
    is_out = (df[DAY_COL] >= VAL_ES[0]).to_numpy()
    tr = df.loc[is_tr, feats + [TARGET]]
    prep = TabularPrep(fit_rows, min_count).fit(tr, feats)
    tr_num, tr_cat = prep.transform(tr)
    y_tr = tr[TARGET].to_numpy(np.float32)
    del tr
    out = df.loc[is_out, [ID_COL, DAY_COL, TARGET] + feats]
    out_num, out_cat = prep.transform(out)
    is_es = (out[DAY_COL] < VAL_ES[1]).to_numpy()
    es = (out_num[is_es], out_cat[is_es], out[TARGET].to_numpy()[is_es])
    scores = out[[ID_COL, DAY_COL]].reset_index(drop=True)
    del out
    log(f"[NN] подготовка: {prep.summary()['inputs']} входов, train {len(y_tr):,} строк, "
        f"скоринг {len(scores):,}, {round((time.time() - t_all) / 60, 1)} мин")

    grid_runs, grid_logits = [], []
    for cfg in grid:
        model, info = fit_one((tr_num, tr_cat, y_tr), es, prep.cards, cfg, seeds[0], dev, hidden,
                              max_epochs, patience, batch, log)
        grid_runs.append(info)
        grid_logits.append(predict_logits(model, out_num, out_cat, dev))
    best_i = int(np.argmax([r["es_pr_auc"] for r in grid_runs]))
    chosen = dict(grid[best_i])
    log(f"[NN] выбран вариант {chosen} (PR-AUC val_es {grid_runs[best_i]['es_pr_auc']})")

    seed_runs = [grid_runs[best_i]]
    scores[f"nn_s{seeds[0]}"] = grid_logits[best_i]
    for seed in seeds[1:]:
        model, info = fit_one((tr_num, tr_cat, y_tr), es, prep.cards, chosen, seed, dev, hidden,
                              max_epochs, patience, batch, log)
        seed_runs.append(info)
        scores[f"nn_s{seed}"] = predict_logits(model, out_num, out_cat, dev)
    scores["nn"] = scores[[f"nn_s{s}" for s in seeds]].mean(axis=1)

    data_dir, rep_dir = os.path.join(out_dir, "nn"), os.path.join(out_dir, "reports")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)
    scores.to_parquet(os.path.join(data_dir, SCORES_FILE), compression="zstd", index=False)
    n_params = sum(p.numel() for p in model.parameters())
    res = {"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
           "torch": torch.__version__, "prep": prep.summary(), "params": int(n_params),
           "rows": {"train": int(len(y_tr)), "scored": int(len(scores))},
           "protocol": {"hidden": list(hidden), "grid": [dict(g) for g in grid], "seeds": list(seeds),
                        "batch": batch, "max_epochs": max_epochs, "patience": patience,
                        "weight_decay": WEIGHT_DECAY, "min_count": min_count, "fit_rows": fit_rows},
           "grid": grid_runs, "chosen": chosen, "seed_runs": seed_runs,
           "minutes_total": round((time.time() - t_all) / 60, 1)}
    with open(os.path.join(rep_dir, RUNS_FILE), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return res


# ---------------------------------------------------------------------------
# 3. Сравнение с LightGBM (локально, без torch)
# ---------------------------------------------------------------------------
def prob_to_logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def blend(lgbm_prob, nn_logit, w: float = BLEND_W) -> np.ndarray:
    """Среднее логитов: w · logit(LightGBM) + (1 − w) · логит сети."""
    return w * prob_to_logit(lgbm_prob) + (1 - w) * np.asarray(nn_logit, dtype=float)


def join_scores(nn_scores: pd.DataFrame, backtest_scores: pd.DataFrame) -> pd.DataFrame:
    """Скоры сети + M_120 из 08_backtest на одних и тех же платежах (дни 120+)."""
    keep = [ID_COL, DAY_COL, AMOUNT_COL, TARGET, UID_COL, LGBM_COL]
    bt = backtest_scores.loc[backtest_scores[DAY_COL] >= VAL_ES[0], keep]
    m = bt.merge(nn_scores.drop(columns=[DAY_COL]), on=ID_COL, how="inner", validate="one_to_one")
    if len(m) != len(bt) or len(m) != len(nn_scores):
        raise ValueError(f"платежи не совпали: бэктест {len(bt)}, сеть {len(nn_scores)}, общих {len(m)}")
    m["lgbm"] = prob_to_logit(m[LGBM_COL])
    m["blend"] = blend(m[LGBM_COL], m["nn"])
    return m


def window(frame: pd.DataFrame, days: tuple[int, int]) -> pd.DataFrame:
    return frame[(frame[DAY_COL] >= days[0]) & (frame[DAY_COL] < days[1])]


def metrics_table(frame: pd.DataFrame, models: list[str], windows: dict, share: float = SHARE) -> pd.DataFrame:
    from sklearn.metrics import average_precision_score, roc_auc_score

    from fraudscore.metrics import alert_metrics, top_share_mask

    rows = []
    for name, days in windows.items():
        part = window(frame, days)
        y, amt = part[TARGET].to_numpy(float), part[AMOUNT_COL].to_numpy(float)
        for m in models:
            s = part[m].to_numpy(float)
            a = alert_metrics(y, amt, top_share_mask(s, share))
            rows.append({"window": name, "model": m, "n": len(part), "frauds": int(y.sum()),
                         "amount_recall": a["amount_recall"], "recall": a["recall"], "precision": a["precision"],
                         "PR-AUC": average_precision_score(y, s), "ROC-AUC": roc_auc_score(y, s)})
    return pd.DataFrame(rows)


def weight_sweep(frame: pd.DataFrame, windows: dict, weights=None, share: float = SHARE) -> pd.DataFrame:
    """После прогона, описательно: доля суммы смеси w · LightGBM + (1 − w) · сеть при разных w.

    Вес, подобранный на том же окне, завышает смесь — это верхняя оценка того, что она могла бы дать.
    """
    from sklearn.metrics import average_precision_score

    from fraudscore.metrics import alert_metrics, top_share_mask

    weights = np.round(np.arange(0, 1.0001, 0.1), 2) if weights is None else weights
    rows = []
    for name, days in windows.items():
        part = window(frame, days)
        y, amt = part[TARGET].to_numpy(float), part[AMOUNT_COL].to_numpy(float)
        for w in weights:
            s = w * part["lgbm"].to_numpy(float) + (1 - w) * part["nn"].to_numpy(float)
            rows.append({"window": name, "w_lgbm": float(w),
                         "amount_recall": alert_metrics(y, amt, top_share_mask(s, share))["amount_recall"],
                         "PR-AUC": average_precision_score(y, s)})
    return pd.DataFrame(rows)


def segment_table(frame: pd.DataFrame, known_uids: set, days: tuple[int, int], models: list[str],
                  share: float = SHARE) -> pd.DataFrame:
    """После прогона, описательно: доля суммы в срезах «клиент встречался раньше / новый».

    Очередь — общий верх share окна по скору модели, как в metrics.segment_report.
    """
    from fraudscore.metrics import alert_metrics, top_share_mask

    part = window(frame, days)
    y, amt = part[TARGET].to_numpy(float), part[AMOUNT_COL].to_numpy(float)
    known = part[UID_COL].isin(known_uids).to_numpy()
    rows = []
    for m in models:
        mask = top_share_mask(part[m].to_numpy(float), share)
        for seg, sel in (("клиент встречался раньше", known), ("новый клиент", ~known)):
            a = alert_metrics(y[sel], amt[sel], mask[sel])
            rows.append({"segment": seg, "model": m, "n": int(sel.sum()), "frauds": int(y[sel].sum()),
                         "fraud_amount_share": float((y * amt)[sel].sum() / (y * amt).sum()),
                         "amount_recall": a["amount_recall"], "recall": a["recall"]})
    return pd.DataFrame(rows)


def decide(frame_cal: pd.DataFrame, share: float = SHARE, min_gain: float = MIN_GAIN,
           n_boot: int = N_BOOT) -> dict:
    """Правило протокола на val_cal: смесь в продукт, если Δ ≥ min_gain и нижняя граница ДИ > 0."""
    from fraudscore.metrics import paired_bootstrap

    y, amt = frame_cal[TARGET].to_numpy(), frame_cal[AMOUNT_COL].to_numpy(float)
    g = frame_cal[UID_COL].to_numpy()
    res = {}
    for name in ("blend", "nn"):
        b = paired_bootstrap(y, amt, frame_cal[name].to_numpy(float), frame_cal["lgbm"].to_numpy(float),
                             groups=g, share=share, n_boot=n_boot)
        res[f"{name} − M_120"] = {k: float(v) for k, v in b.items()}
    key = f"dAmtRecall@{share:.0%}"
    b = res["blend − M_120"]
    accept = bool(b[key] >= min_gain and b[f"{key}_lo"] > 0)
    return {"bootstrap": res, "accept": accept, "gain": b[key], "gain_lo": b[f"{key}_lo"], "gain_hi": b[f"{key}_hi"],
            "rule": f"смесь − M_120 на val_cal: Δ доли суммы при {share:.0%} ≥ +{min_gain * 100:.0f} п. п. "
                    "и нижняя граница 95% ДИ > 0"}
