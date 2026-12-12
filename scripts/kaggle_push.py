"""
Загружает исходники пакета fraudscore в Kaggle Dataset `<user>/fraudscore-src`.

Ноутбуки в Kaggle подключают этот датасет (Add Data) и импортируют пакет из него,
поэтому код живёт в одном месте — в этом репозитории, а не копируется в ячейки.

Требуется: `pip install kaggle` и API-токен в ~/.kaggle/kaggle.json.

    python scripts/kaggle_push.py --user <kaggle-username> -m "что изменилось"
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "fraudscore"
BUILD = ROOT / "build" / "kaggle_src"
SLUG = "fraudscore-src"


def stage(user: str) -> None:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    shutil.copytree(PACKAGE, BUILD / "fraudscore", ignore=shutil.ignore_patterns("__pycache__"))
    meta = {"title": SLUG, "id": f"{user}/{SLUG}", "licenses": [{"name": "other"}]}
    (BUILD / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# Запуск Kaggle CLI с проверкой сертификатов по хранилищу ОС (пакет truststore).
# Нужно, когда антивирус (например, Kaspersky) проверяет HTTPS и подставляет свой сертификат:
# Windows ему доверяет, а встроенный в Python список центров сертификации — нет.
CLI_BOOT = """
import sys
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass
from kaggle.cli import main
sys.argv = ["kaggle", *sys.argv[1:]]
sys.exit(main())
"""


def kaggle(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    """Вызов Kaggle CLI из того же окружения, что и python (.venv).

    По умолчанию вывод идёт прямо в терминал. capture=True — когда ответ нужно разобрать.
    PYTHONUTF8 заставляет CLI писать в UTF-8, а не в кодировке консоли Windows (cp1251),
    иначе кириллица в путях ломает чтение вывода.
    """
    cmd = [sys.executable, "-c", CLI_BOOT, *args]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    if not capture:
        return subprocess.run(cmd, env=env)
    return subprocess.run(cmd, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="имя пользователя Kaggle")
    ap.add_argument("-m", "--message", default="update", help="описание версии датасета")
    args = ap.parse_args()

    stage(args.user)
    exists = kaggle("datasets", "status", f"{args.user}/{SLUG}", capture=True).returncode == 0
    if exists:
        print(f"[INFO] Новая версия датасета {args.user}/{SLUG}")
        res = kaggle("datasets", "version", "-p", str(BUILD), "-m", args.message, "--dir-mode", "zip")
    else:
        # новый датасет создаётся приватным
        print(f"[INFO] Создаём датасет {args.user}/{SLUG}")
        res = kaggle("datasets", "create", "-p", str(BUILD), "--dir-mode", "zip")
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
