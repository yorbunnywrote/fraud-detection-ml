"""
Запуск ноутбука из notebooks/ в Kaggle и получение результатов — без веб-интерфейса.

    python scripts/kaggle_run.py push   02_baseline --user <kaggle-username>   # отправить и запустить
    python scripts/kaggle_run.py status 02_baseline --user <kaggle-username> --wait
    python scripts/kaggle_run.py output 02_baseline --user <kaggle-username>   # таблицы -> reports/kaggle/

Перед push код пакета должен быть загружен: python scripts/kaggle_push.py --user <...>.
Ноутбук запускается с подключёнными соревнованием и датасетом fraudscore-src,
приватно, без интернета. GPU включается только для ноутбуков из GPU_NOTEBOOKS (нейросеть); бустингу он не нужен.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from kaggle_push import ROOT, SLUG as SRC_SLUG, kaggle

COMPETITION = "ieee-fraud-detection"
BUILD = ROOT / "build" / "kaggle_kernels"

# Входы ноутбуков, кроме соревнования и кода. Следующие ноутбуки берут кеш признаков
# из вывода 02_baseline, чтобы не собирать таблицу из CSV заново.
EXTRA_KERNEL_SOURCES = {
    "02_baseline": [],
    "05_decision": ["02_bundle", "04_fusion"],   # модель продукта и предсказания late/early
    "06_month": ["02_bundle"],                    # модель продукта: скор каждого платежа месяца
    "08_backtest": [],                            # модели обучаются в самом ноутбуке
    "09_reference": [],                           # эталон мониторинга: только данные, модель не нужна
    "10_nn": [],                                  # сеть обучается в самом ноутбуке; M_120 — локально из 08_backtest
}
GPU_NOTEBOOKS = {"10_nn"}

# Что скачивать из вывода: таблицы, графики, версии окружения, лог и бандл модели (не parquet-кеш).
# Бандл (model.txt, samples.jsonl с реальными платежами) попадает в reports/kaggle/*/artifacts/,
# эта папка в .gitignore: данные соревнования не коммитятся.
OUTPUT_PATTERN = r"\.(csv|txt|png|json|jsonl|log)$"
# 06_month: сам месяц (parquet, ~десятки МБ) нужен локально симулятору; в git его не пускает .gitignore
OUTPUT_PATTERNS = {"06_month": r"\.(txt|log|parquet)$",
                   # 08_backtest: скоры (parquet) и бандлы M_120 / M_135; artifacts/ и parquet — в .gitignore
                   "08_backtest": r"\.(txt|log|parquet|json|jsonl)$",
                   # 10_nn: скоры сети по платежам дней 120+ (parquet, в .gitignore) и журнал обучения
                   "10_nn": r"\.(txt|log|parquet|json)$"}

# status --wait: опрос раз в POLL_SEC, пока статус не станет конечным
FINAL_STATUSES = ("complete", "error", "cancel")
POLL_SEC = 30
MAX_WAIT_SEC = 3 * 3600


def kernel_slug(name: str) -> str:
    return "fraudscore-" + name.replace("_", "-")


def stage(name: str, user: str) -> Path:
    src = ROOT / "notebooks" / f"{name}.ipynb"
    if not src.exists():
        sys.exit(f"Нет ноутбука {src}")
    out = BUILD / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(src, out / src.name)
    meta = {
        "id": f"{user}/{kernel_slug(name)}",
        "title": kernel_slug(name),
        "code_file": src.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": name in GPU_NOTEBOOKS,
        "enable_internet": False,
        "dataset_sources": [f"{user}/{SRC_SLUG}"],
        "competition_sources": [COMPETITION],
        "kernel_sources": [f"{user}/{kernel_slug(k)}" for k in EXTRA_KERNEL_SOURCES.get(name, [])],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def status(ref: str) -> str:
    res = kaggle("kernels", "status", ref, capture=True)
    return (res.stdout or res.stderr or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "output"])
    ap.add_argument("notebook", help="имя ноутбука без .ipynb, например 02_baseline")
    ap.add_argument("--user", required=True, help="имя пользователя Kaggle")
    ap.add_argument("--wait", action="store_true", help="status: ждать завершения (опрос раз в минуту)")
    args = ap.parse_args()
    ref = f"{args.user}/{kernel_slug(args.notebook)}"

    if args.action == "push":
        res = kaggle("kernels", "push", "-p", str(stage(args.notebook, args.user)))
        print(f"Страница: https://www.kaggle.com/code/{ref}")
        return res.returncode

    if args.action == "status":
        started = time.monotonic()
        while True:
            text = status(ref)
            print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)
            if not args.wait or any(s in text.lower() for s in FINAL_STATUSES):
                return 1 if "error" in text.lower() else 0
            if time.monotonic() - started > MAX_WAIT_SEC:
                print("Превышено время ожидания, ноутбук ещё выполняется")
                return 2
            time.sleep(POLL_SEC)

    dest = ROOT / "reports" / "kaggle" / args.notebook
    res = kaggle("kernels", "output", ref, "-p", str(dest), "--file-pattern",
                OUTPUT_PATTERNS.get(args.notebook, OUTPUT_PATTERN), "-o")
    print(f"Результаты: {dest}")
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
