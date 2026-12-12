"""
Карточка модели (model_card.json): паспорт бандла и проверка его целостности при старте сервиса.

Карточка пишется последней, когда бандл уже готов: ONNX сверен со скорами обучения,
калибратор и пороги лежат рядом. В ней:
  окно данных      — дни и размеры частей train / val_es / val_cal / test и их роли;
  модель           — алгоритм, число деревьев, параметры (из model.txt, а не из кода);
  метрики          — val_cal и test из feature_spec.json, итог слоя решений на val_cal;
  пороги           — по скору и по вероятности, стоимости и квоты;
  признаки         — число и sha256 списка признаков (порядок = вход ONNX) и словарей категорий;
  файлы            — sha256 каждого файла, от которого зависит ответ сервиса, и эталона мониторинга;
  мониторинг       — есть ли эталон (reference_stats.json), главные признаки и пороги протокола;
  версии библиотек — среды обучения (Kaggle) и среды экспорта, где ONNX сверен со скорами;
  вердикты         — что происходит с платежом в allow / control / deny и срок решения аналитика (D2);
  назначение и ограничения.

Сервис (serving.Scorer) не стартует, если карточки нет или бандл с ней расходится:
другая model_version, изменён или подменён любой файл из списка, появился файл слоя
решений, которого при сборке карточки не было. samples.jsonl в проверку не входит:
это демо-платежи, на ответ сервиса они не влияют.
"""

import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
from datetime import datetime, timezone

from fraudscore.artifacts import (
    NATIVE_FILE, ONNX_FILE, RULES_FILE, SAMPLES_FILE, SPEC_FILE, load_spec,
)
from fraudscore.config import SPLIT_DAYS
from fraudscore.decision import CALIBRATOR_FILE, THRESHOLDS_FILE, DecisionLayer
from fraudscore.monitoring import REFERENCE_FILE

CARD_FILE = "model_card.json"
CARD_FORMAT = 1
# эталон мониторинга на ответ /score не влияет, но привязан к модели: подмена исказила бы мониторинг
GUARDED_FILES = (ONNX_FILE, NATIVE_FILE, SPEC_FILE, RULES_FILE, CALIBRATOR_FILE, THRESHOLDS_FILE, REFERENCE_FILE)

TRAINING_LIBS = ("numpy", "pandas", "scikit-learn", "lightgbm")
EXPORT_LIBS = ("numpy", "pandas", "lightgbm", "onnx", "onnxmltools", "onnxruntime")
# библиотеки, через которые проходит ответ сервиса: при расхождении с версиями экспорта
# сервис стартует, но пишет предупреждение (сверка ONNX со скорами делалась на версиях экспорта)
RUNTIME_LIBS = ("numpy", "pandas", "onnxruntime", "lightgbm")

LGBM_PARAMS = ("objective", "num_iterations", "learning_rate", "num_leaves", "max_depth",
               "min_data_in_leaf", "bagging_fraction", "bagging_freq", "feature_fraction",
               "lambda_l1", "lambda_l2", "seed")

SPLIT_ROLES = {
    "train": "обучение",
    "val_es": "ранняя остановка бустинга",
    "val_cal": "калибровка, пороги, выбор модели и схемы",
    "test": "только итоговая оценка",
}
TIME_UNIT = "день = TransactionDT // 86400, отсчёт от начала данных (календарные даты в соревновании не раскрыты)"

INTENDED_USE = (
    "Оценка риска онлайн-платежа в момент оплаты: скор модели -> вероятность фрода -> "
    "allow / control / deny. Control — платёж приостановлен до решения аналитика (в течение суток, "
    "в пределах дневной ёмкости проверки), deny — автоматический отказ только в зоне высокой уверенности "
    "под потолком доли. Решение о клиенте целиком модель не принимает."
)
# D2: что происходит с платежом в каждой зоне светофора. От этого зависят стоимость проверки C_ctrl
# и допущение оптимизатора порогов «аналитик находит весь фрод в очереди».
VERDICT_SEMANTICS = {
    "allow": "Платёж проводится сразу. Если это фрод, он выяснится только по чарджбэку: метка приходит "
             "с задержкой (в бэктесте принято 15 дней).",
    "control": "Платёж приостановлен: деньги не списываются, пока аналитик не решит «провести» или «отклонить». "
               "Срок решения — до конца суток. Аналитики проверяют платежи по убыванию приоритета "
               "«вероятность × сумма^λ», дневная ёмкость — около 3% потока (D1). Платёж, не проверенный к "
               "концу суток, проводится автоматически; если это фрод, он пропущен. Стоимость проверки "
               "C_ctrl включает время аналитика и задержку для клиента.",
    "deny": "Платёж отклоняется сразу, без аналитика; клиент может обратиться в поддержку. Метки у "
            "отклонённого платежа не будет никогда (смещение обратной связи, D3). Платёж виден на экране "
            "аналитика, его можно выборочно разметить.",
}
REVIEW = {
    "deadline": "конец суток",
    "unreviewed": "проводится автоматически, фрод в нём пропущен",
    "capacity": "около 3% дневного потока; что не помещается — по правилу для непроверенного (reports/step5_monitoring.md)",
    "assumption": "оптимизатор порогов считает, что аналитик находит весь фрод в проверенном control; "
                  "ошибки аналитика не моделируются",
}
LIMITATIONS = [
    "Обучена на одном наборе (IEEE-CIS, онлайн-платежи Vesta, около 6 месяцев); "
    "на другом потоке нужна переоценка метрик и порогов.",
    "Признаки V* — агрегаты поставщика данных, их смысл не раскрыт. В карточке аналитика они идут одной "
    "строкой «агрегаты поставщика данных» с суммарным вкладом, вне топа читаемых факторов; в среднем это "
    "около трети модуля вкладов (reports/explain_groups.json).",
    "Разметка соревнования: после chargeback фродом помечаются и последующие платежи, связанные "
    "с той же картой, почтой или адресом, поэтому часть пойманного фрода продолжает уже известные случаи.",
    "Калибратор и пороги подобраны на val_cal (15 дней перед test); при дрейфе потока доли зон "
    "уходят от квот, пересчитывать их нужно вместе с моделью.",
    "История клиента (агрегаты по прошлым платежам) в модель не входит: на val_cal не дала значимого прироста.",
    "Сервис не хранит состояние, потому что счётчики C*, дельты D* и признаки V* приходят в запросе "
    "готовыми: их посчитал поставщик данных. В реальном встраивании эти агрегаты должен считать "
    "источник платежей, иначе модель получит пропуски.",
    "Смещение обратной связи: у отклонённых платежей метки не будет никогда, у проведённых она приходит "
    "с задержкой, у control есть только для проверенных. Модель, переобученная на журнале без поправки, "
    "хуже узнаёт схемы, которые сама блокировала. Схема переобучения с разведкой — docs/retraining.md.",
    "Калибратор и пороги подобраны на скорах native LightGBM, а сервис считает ONNX (пороги деревьев во "
    "float32). На тестовом месяце скоры расходятся не больше чем на 2e-4 и ни один вердикт не изменился, "
    "но платёж ровно на пороге может получить другой вердикт. Строго — подбирать слой решений на ONNX-скорах.",
    "API сервиса открыт: аутентификации и ролей нет. Имя аналитика в разметке (label_by) — подпись, которую "
    "передаёт экран, а не проверенная личность. Для работы нужны ключ или вход через SSO и журнал доступа.",
    "Новая модель включается заменой бандла и перезапуском; теневого режима нет (порядок выкатки — docs/rollout.md).",
]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Хеши и версии
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    """Хеш JSON-значения; порядок элементов списка важен (порядок признаков = вход ONNX)."""
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def library_versions(libs) -> dict:
    out = {"python": platform.python_version()}
    for lib in libs:
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            out[lib] = None
    return out


def read_env_file(path: str) -> dict | None:
    """env_kaggle.txt (строки `пакет==версия`), который пишут ноутбуки Kaggle."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        pairs = [line.strip().split("==", 1) for line in f if "==" in line]
    return {k.strip(): v.strip() for k, v in pairs}


def lgbm_params(model_text_path: str) -> dict:
    """Параметры обучения из model.txt: их записал сам LightGBM, они точнее кода, который мог измениться."""
    with open(model_text_path, encoding="utf-8") as f:
        text = f.read()
    block = text[text.find("parameters:"):]
    params = dict(re.findall(r"^\[(\w+): ([^\]]*)\]$", block, flags=re.M))
    out = {}
    for k in LGBM_PARAMS:
        if k in params:
            v = params[k]
            try:
                out[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
            except ValueError:
                out[k] = v
    return out


# ---------------------------------------------------------------------------
# Окно данных
# ---------------------------------------------------------------------------
def data_window(parts: dict, day_col: str, target: str, identity_col: str,
                bounds: dict | None = None, roles: dict | None = None) -> dict:
    """Окно данных по частям разбиения (вызывается в export_bundle, пишется в spec).
    bounds / roles — другие границы и роли частей (бандл, обученный на днях [0, T), ML2)."""
    splits = {}
    for name, part in parts.items():
        lo, hi = (bounds or {}).get(name, SPLIT_DAYS[name])
        if len(part):
            hi = min(hi, int(part[day_col].max()) + 1)
        splits[name] = {
            "days": [lo, hi], "rows": int(len(part)),
            "fraud_rate": round(float(part[target].mean()), 5) if len(part) else None,
            "identity_share": round(float(part[identity_col].mean()), 4) if len(part) else None,
            "role": (roles or {}).get(name, SPLIT_ROLES[name]),
        }
    return {"time_unit": TIME_UNIT, "splits": splits, "source": "export_bundle"}


def window_from_config() -> dict:
    """Запасной вариант для бандлов, собранных до карточки: только границы дней из config."""
    splits = {name: {"days": [lo, None if hi >= 10_000 else hi], "rows": None, "fraud_rate": None,
                     "identity_share": None, "role": SPLIT_ROLES[name]}
              for name, (lo, hi) in SPLIT_DAYS.items()}
    return {"time_unit": TIME_UNIT, "splits": splits, "source": "config.SPLIT_DAYS (размеры частей не записаны)"}


_SPLIT_LINE = re.compile(r"(train|val_es|val_cal|test)\s*:\s*([\d,]+) \| фрод ([\d.]+)% \| с сессией ([\d.]+)%")


def window_from_logs(log_paths) -> dict | None:
    """Окно данных из логов ноутбуков Kaggle (split_by_time печатает размеры частей).

    Для бандлов, собранных до карточки. Разбиение детерминировано, поэтому все логи на одних
    данных должны дать одни и те же числа; если они расходятся — None (не угадываем).
    """
    seen = set()
    for path in log_paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            found = tuple(sorted(_SPLIT_LINE.findall(f.read())))
        if found:
            seen.add(tuple(sorted(set(found))))
    if len(seen) != 1:
        return None
    rows = {name: (int(n.replace(",", "")), round(float(fr) / 100, 5), round(float(ident) / 100, 4))
            for name, n, fr, ident in next(iter(seen))}
    if set(rows) != set(SPLIT_DAYS):
        return None
    window = window_from_config()
    for name, (n, fr, ident) in rows.items():
        window["splits"][name].update(rows=n, fraud_rate=fr, identity_share=ident)
    window["source"] = "логи ноутбуков Kaggle (доли округлены до 0.01 п. п.)"
    return window


# ---------------------------------------------------------------------------
# Сборка и запись
# ---------------------------------------------------------------------------
def _decision_section(bundle_dir: str, spec: dict) -> dict:
    if not DecisionLayer.exists(bundle_dir):
        return {"calibrator": None, "thresholds_score": spec["thresholds"],
                "threshold_shares": spec.get("threshold_shares"),
                "note": "слоя решений нет: пороги — квантили скора на val_cal (скелет недели 1)"}
    dl = DecisionLayer(bundle_dir, spec["model_version"])   # чужой слой решений -> ValueError
    thr, calib = dl.thr_info, dl.calib_info
    return {
        "calibrator": calib["method"],
        "calibrator_choice_rule": calib.get("choice_rule"),
        "thresholds_score": {"control": thr["t_control"], "deny": thr["t_deny"]},
        "thresholds_probability": {"control": thr.get("p_control"), "deny": thr.get("p_deny")},
        "costs": thr["costs"],
        "max_control_share": thr["max_control_share"],
        "max_deny_share": thr.get("max_deny_share"),
        "val_cal": thr["val_cal"],
        # ML1: control по приоритету «вероятность × сумма^λ», deny по-прежнему по скору
        "queue_policy": None if thr.get("policy") is None else {
            k: thr["policy"].get(k) for k in ("lambda", "t_priority", "control_share_val_cal", "rule", "choice")},
    }


def _monitoring_section(bundle_dir: str, spec: dict) -> dict:
    from fraudscore.monitoring import load_reference

    ref = load_reference(bundle_dir, spec["model_version"])   # эталон чужой модели -> ValueError
    if ref is None:
        return {"reference": None, "note": "эталона нет: проверка входа без долей пропусков train, PSI не считается"}
    return {"reference": REFERENCE_FILE, "source": ref.get("source"), "val_cal_rows": ref["rows"]["val_cal"],
            "top_features": [t["name"] for t in ref["top_features"]], "protocol": ref.get("protocol")}


def build_model_card(bundle_dir: str, fallback: dict | None = None) -> dict:
    """Карточка готового бандла. fallback — data_window / training_env для бандлов,
    в spec которых этих полей ещё нет (собраны до 15.11)."""
    spec = load_spec(bundle_dir)
    fallback = fallback or {}
    for name in (ONNX_FILE, NATIVE_FILE):
        if not os.path.exists(os.path.join(bundle_dir, name)):
            raise FileNotFoundError(f"{name} нет в бандле: карточку пишут после attach_onnx")
    samples_path = os.path.join(bundle_dir, SAMPLES_FILE)
    n_samples = None
    if os.path.exists(samples_path):
        with open(samples_path, encoding="utf-8") as f:
            n_samples = sum(1 for line in f if line.strip())
    return {
        "card_format": CARD_FORMAT,
        "model_version": spec["model_version"],
        "model_created_utc": spec.get("created_utc"),
        "card_created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": spec.get("data_source"),
        "intended_use": INTENDED_USE,
        "model": {
            "algorithm": "LightGBM, бинарная классификация isFraud; в сервисе — тот же лес в ONNX",
            "feature_set": spec.get("feature_set"),
            "n_trees": spec.get("n_trees"),
            "params": lgbm_params(os.path.join(bundle_dir, NATIVE_FILE)),
            "train_window": spec.get("train_window"),   # ML2: дни [0, T) без ранней остановки
        },
        "data_window": spec.get("data_window") or fallback.get("data_window") or window_from_config(),
        "metrics": {"val_cal": spec.get("metrics_val_cal"), "test": spec.get("metrics_test")},
        "decision_layer": _decision_section(bundle_dir, spec),
        "verdicts": {**VERDICT_SEMANTICS, "review": REVIEW},
        "monitoring": _monitoring_section(bundle_dir, spec),
        "features": {
            "n": len(spec["features"]),
            "sha256": sha256_json(spec["features"]),
            "categories_sha256": sha256_json(spec["categories"]),
            "n_raw_columns": len(spec["raw_columns"]),
        },
        "files": {name: sha256_file(os.path.join(bundle_dir, name))
                  for name in GUARDED_FILES if os.path.exists(os.path.join(bundle_dir, name))},
        "env": {
            "training": spec.get("training_env") or fallback.get("training_env"),
            "export": library_versions(EXPORT_LIBS),
        },
        "checks": {
            "onnx_vs_training_max_abs_diff": spec.get("onnx_vs_training_max_abs_diff"),
            "n_samples_checked": n_samples,
        },
        "limitations": LIMITATIONS + ([f"Модель переобучена перед запуском: {spec['train_window']['assumption']}; при более долгой задержке меток качество ниже (reports/step5_backtest.md)."]
                                      if spec.get("train_window") else []),
    }


def write_model_card(bundle_dir: str, fallback: dict | None = None) -> dict:
    card = build_model_card(bundle_dir, fallback)
    with open(os.path.join(bundle_dir, CARD_FILE), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=1)
    print(f"[INFO] {CARD_FILE} -> {bundle_dir}: {card['model_version']}, "
          f"{len(card['files'])} файлов под хешем, окно данных: {card['data_window']['source']}")
    return card


# ---------------------------------------------------------------------------
# Проверка при старте сервиса
# ---------------------------------------------------------------------------
def verify_bundle(bundle_dir: str, spec: dict) -> dict:
    """Бандл согласован с карточкой -> карточка; иначе ValueError с перечнем расхождений."""
    path = os.path.join(bundle_dir, CARD_FILE)
    if not os.path.exists(path):
        raise ValueError(f"В бандле {bundle_dir} нет {CARD_FILE}: бандл не согласован (карточку пишет "
                         f"scripts/export_bundle.py после сверки ONNX; для готового бандла — --card)")
    with open(path, encoding="utf-8") as f:
        card = json.load(f)

    problems = []
    if card.get("card_format") != CARD_FORMAT:
        problems.append(f"формат карточки {card.get('card_format')}, сервис ждёт {CARD_FORMAT}")
    if card.get("model_version") != spec.get("model_version"):
        problems.append(f"карточка для {card.get('model_version')}, а модель в бандле {spec.get('model_version')}")
    feats = card.get("features", {})
    if feats.get("sha256") != sha256_json(spec["features"]):
        problems.append("список или порядок признаков в feature_spec.json не тот, что в карточке")
    if feats.get("categories_sha256") != sha256_json(spec["categories"]):
        problems.append("словари категорий в feature_spec.json не те, что в карточке")
    files = card.get("files", {})
    for name, digest in files.items():
        p = os.path.join(bundle_dir, name)
        if not os.path.exists(p):
            problems.append(f"{name}: файла нет")
        elif sha256_file(p) != digest:
            problems.append(f"{name}: содержимое изменилось после сборки карточки")
    for name in GUARDED_FILES:
        if name not in files and os.path.exists(os.path.join(bundle_dir, name)):
            problems.append(f"{name}: файл появился после сборки карточки")
    if problems:
        raise ValueError(f"Бандл {bundle_dir} не согласован с {CARD_FILE}: " + "; ".join(problems))
    return card


def env_mismatch(card: dict) -> list[dict]:
    """Библиотеки пути ответа, версии которых отличаются от среды, где ONNX сверен со скорами."""
    export = (card.get("env") or {}).get("export") or {}
    now = library_versions(RUNTIME_LIBS)
    diff = [{"lib": lib, "bundle": export.get(lib), "runtime": now[lib]}
            for lib in RUNTIME_LIBS if export.get(lib) and now[lib] != export.get(lib)]
    for d in diff:
        log.warning("%s: бандл сверен на %s, в сервисе %s", d["lib"], d["bundle"], d["runtime"])
    return diff
