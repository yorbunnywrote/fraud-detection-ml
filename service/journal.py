"""
Журнал решений сервиса (SQLite). Пишет сервис, читает экран аналитика (app/officer.py).

Таблица decisions — одна строка на платёж:
  id             INTEGER  автоинкремент
  ts_utc         TEXT     время решения, ISO 8601 UTC
  transaction_id INTEGER
  amount         REAL     сумма платежа
  product        TEXT     ProductCD
  has_identity   INTEGER  1 — есть данные сессии
  score          REAL     сырой скор модели (по нему стоят пороги)
  probability    REAL     калиброванная вероятность фрода (calibrator.json), NULL у старых записей
  priority       REAL     приоритет в очереди проверки: вероятность × сумма^λ (политика ML1),
                          NULL — бандл без политики или старая запись
  verdict        TEXT     allow | control | deny
  latency_ms     REAL     полное время обработки запроса в сервисе
  model_version  TEXT
  analyst_label  INTEGER  разметка аналитика: 1 фрод, 0 легитимно, NULL — не размечено
  label_ts_utc   TEXT     когда поставлена разметка (NULL — не размечено)
  label_by       TEXT     кто поставил разметку (S6): имя аналитика, как его передал экран; NULL — не
                          размечено или имя не передано. Это не аутентификация: API открыт (ограничения карточки)
  percentile     REAL     доля платежей val_cal со скором ниже, %
  rule_v2        TEXT     JSON: сработавший лист правил v2 {rule, fraud_rate_train, lift_train, alert}
  explanation    TEXT     JSON: вклады признаков {factors, against, session, transaction, bias};
                          только для control / deny, дописывается фоновой задачей после ответа
  payload        TEXT     JSON: исходный запрос {transaction, identity} — для карточки платежа
  n_missing      INTEGER  качество входа (S2): сколько признаков модели пусто
  n_missing_rare INTEGER  из них признаков, почти всегда заполненных на train (NULL — в бандле нет эталона)
  n_unknown_cat  INTEGER  категорий, которых нет в словарях бандла
  n_unparsed     INTEGER  значений, не разобранных как число
  n_unknown_fields INTEGER полей запроса, которых модель не знает (след переименованного поля)
  quality        TEXT     JSON: имена этих полей и значения {unknown_fields, missing_rare, unknown_cat,
                          unparsed}; NULL, если с входом всё в порядке
"""

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

DEFAULT_PATH = os.environ.get("FRAUDSCORE_JOURNAL", "var/journal.sqlite")

COLUMN_TYPES = {
    "ts_utc": "TEXT NOT NULL",
    "transaction_id": "INTEGER",
    "amount": "REAL",
    "product": "TEXT",
    "has_identity": "INTEGER",
    "score": "REAL NOT NULL",
    "verdict": "TEXT NOT NULL",
    "latency_ms": "REAL",
    "model_version": "TEXT",
    "analyst_label": "INTEGER",
    "percentile": "REAL",
    "rule_v2": "TEXT",
    "explanation": "TEXT",
    "payload": "TEXT",
    "probability": "REAL",
    "label_ts_utc": "TEXT",
    "priority": "REAL",
    "n_missing": "INTEGER",
    "n_missing_rare": "INTEGER",
    "n_unknown_cat": "INTEGER",
    "n_unparsed": "INTEGER",
    "n_unknown_fields": "INTEGER",
    "quality": "TEXT",
    "label_by": "TEXT",
}
JSON_COLUMNS = {"rule_v2", "explanation", "payload", "quality"}
QUALITY_COUNTS = ("n_missing", "n_missing_rare", "n_unknown_cat", "n_unparsed", "n_unknown_fields")
# окно мониторинга (S3): лёгкие колонки, качество входа и запрос — по нему пересчитываются признаки
MONITOR_COLUMNS = ("id", "score", "probability", "verdict", "analyst_label") + QUALITY_COUNTS + ("quality", "payload")
# Всё, кроме JSON: это экран читает при каждом обновлении. Покрывающий индекс по этим колонкам
# позволяет не сканировать саму таблицу: в её страницах почти всё место занимает JSON запроса
# (~5 КБ на платёж). На журнале за месяц (94.6 тыс. решений, 598 МБ) чтение экраном —
# 0.6 с вместо 2.7 с; индекс строится 1.5 с. Новая колонка здесь -> новое имя индекса.
LIGHT_COLUMNS = ["id"] + [c for c in COLUMN_TYPES if c not in JSON_COLUMNS]
LIGHT_INDEX = "ix_decisions_light_v4"
OLD_LIGHT_INDEXES = ("ix_decisions_light_v1", "ix_decisions_light_v2", "ix_decisions_light_v3")


class Journal:
    """Одно соединение на процесс сервиса, операции под блокировкой (потоки uvicorn и фоновые задачи).

    Режим WAL ставится один раз, он хранится в самом файле: экран читает, пока сервис пишет.
    synchronous=NORMAL — в режиме WAL коммит без fsync (fsync — на контрольной точке); база
    остаётся целостной, при сбое питания могут пропасть последние решения. Раньше каждая запись
    открывала новое соединение с fsync, и несколько воркеров uvicorn упирались в блокировку
    файла (`database is locked` под нагрузкой, reports/latency.csv).
    """

    def __init__(self, path: str = DEFAULT_PATH):
        self.path = path
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA synchronous=NORMAL")
        cols = ",\n    ".join(f"{c} {t}" for c, t in COLUMN_TYPES.items())
        with self._connect() as con:
            con.execute(f"CREATE TABLE IF NOT EXISTS decisions (\n"
                        f"    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    {cols}\n)")
            # миграция журнала, созданного прошлой версией: недостающие колонки добавляются
            have = {r[1] for r in con.execute("PRAGMA table_info(decisions)")}
            for c, t in COLUMN_TYPES.items():
                if c not in have:
                    con.execute(f"ALTER TABLE decisions ADD COLUMN {c} {t.replace(' NOT NULL', '')}")
            con.execute("CREATE INDEX IF NOT EXISTS ix_decisions_verdict ON decisions (verdict)")
            # идемпотентность /score (S4): решение ищется по паре «платёж, версия модели»
            con.execute("CREATE INDEX IF NOT EXISTS ix_decisions_txn ON decisions (transaction_id, model_version)")
            for old in OLD_LIGHT_INDEXES:      # прежний набор лёгких колонок: индекс больше не покрывает чтение
                con.execute(f"DROP INDEX IF EXISTS {old}")
            con.execute(f"CREATE INDEX IF NOT EXISTS {LIGHT_INDEX} ON decisions ({', '.join(LIGHT_COLUMNS)})")

    @contextmanager
    def _connect(self):
        """Соединение процесса под блокировкой; блок `with` — одна транзакция (commit или rollback)."""
        with self._lock, self._con as con:
            yield con

    def close(self) -> None:
        with self._lock:
            self._con.close()

    @staticmethod
    def _encode(row: dict) -> dict:
        return {c: (json.dumps(v, ensure_ascii=False) if c in JSON_COLUMNS and v is not None else v)
                for c, v in row.items() if c in COLUMN_TYPES}

    def write(self, **row) -> int:
        """Новая строка; возвращает её id (по нему фоновая задача допишет объяснение)."""
        row.setdefault("ts_utc", datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        row = self._encode(row)
        cols = list(row)
        with self._connect() as con:
            cur = con.execute(f"INSERT INTO decisions ({', '.join(cols)}) "
                              f"VALUES ({', '.join('?' * len(cols))})", [row[c] for c in cols])
            return cur.lastrowid

    def find(self, transaction_id, model_version: str | None) -> dict | None:
        """Первое решение по платежу для этой версии модели (S4) или None."""
        if transaction_id is None:
            return None
        with self._connect() as con:
            hit = con.execute("SELECT id FROM decisions WHERE transaction_id = ? AND model_version IS ? "
                              "ORDER BY id LIMIT 1", (transaction_id, model_version)).fetchone()
        return None if hit is None else self.get(hit[0])

    def write_once(self, **row) -> tuple[int, bool]:
        """Новая строка, если по этому платежу этой версии модели решения ещё нет (S4).

        Возвращает (id, создано ли). Проверка и запись идут в одной транзакции BEGIN IMMEDIATE:
        она берёт блокировку записи на весь файл, поэтому два одновременных повтора не создадут
        двух решений и при нескольких процессах uvicorn. Без transaction_id — обычная запись."""
        tid = row.get("transaction_id")
        if tid is None:
            return self.write(**row), True
        row.setdefault("ts_utc", datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        row = self._encode(row)
        cols = list(row)
        with self._lock:
            con = self._con
            con.execute("BEGIN IMMEDIATE")
            try:
                hit = con.execute("SELECT id FROM decisions WHERE transaction_id = ? AND model_version IS ? "
                                  "ORDER BY id LIMIT 1", (tid, row.get("model_version"))).fetchone()
                if hit is None:
                    cur = con.execute(f"INSERT INTO decisions ({', '.join(cols)}) "
                                      f"VALUES ({', '.join('?' * len(cols))})", [row[c] for c in cols])
                con.commit()
            except BaseException:
                con.rollback()
                raise
        return (hit[0], False) if hit is not None else (cur.lastrowid, True)

    def update(self, decision_id: int, **fields) -> None:
        fields = self._encode(fields)
        sets = ", ".join(f"{c} = ?" for c in fields)
        with self._connect() as con:
            con.execute(f"UPDATE decisions SET {sets} WHERE id = ?", [*fields.values(), decision_id])

    def set_label(self, decision_id: int, label: int | None, analyst: str | None = None) -> dict | None:
        """Разметка аналитика: 1 — фрод, 0 — легитимно, None — снять (вместе с автором).
        Нет такого решения -> None."""
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds") if label is not None else None
        by = (analyst or None) if label is not None else None
        with self._connect() as con:
            cur = con.execute("UPDATE decisions SET analyst_label = ?, label_ts_utc = ?, label_by = ? WHERE id = ?",
                              (label, ts, by, decision_id))
        if cur.rowcount == 0:
            return None
        return {"decision_id": decision_id, "analyst_label": label, "label_ts_utc": ts, "label_by": by}

    def get(self, decision_id: int) -> dict | None:
        with self._connect() as con:
            cur = con.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,))
            names = [d[0] for d in cur.description]
            r = cur.fetchone()
        if r is None:
            return None
        return {k: (json.loads(v) if k in JSON_COLUMNS and v else v) for k, v in zip(names, r)}

    def recent(self, n: int, model_version: str | None = None) -> list[dict]:
        """Последние n решений (новые первыми) для мониторинга; только этой версии модели, если указана."""
        where, args = ("WHERE model_version = ?", [model_version]) if model_version else ("", [])
        with self._connect() as con:
            cur = con.execute(f"SELECT {', '.join(MONITOR_COLUMNS)} FROM decisions {where} "
                              f"ORDER BY id DESC LIMIT ?", [*args, int(n)])
            rows = cur.fetchall()
        return [{k: (json.loads(v) if k in JSON_COLUMNS and v else v) for k, v in zip(MONITOR_COLUMNS, r)}
                for r in rows]

    def clear(self) -> int:
        """Удалить все решения (демо-стенд: scripts/demo.py). Возвращает, сколько удалено."""
        with self._connect() as con:
            n = con.execute("DELETE FROM decisions").rowcount
            con.execute("DELETE FROM sqlite_sequence WHERE name = 'decisions'")
        return n

    def count(self) -> int:
        with self._connect() as con:
            return con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]


def main() -> None:
    """Служебные действия с журналом. Демо-стенд очищает журнал так (scripts/demo.py):
        python -m service.journal --clear                       # локально
        docker compose exec api python -m service.journal --clear
    Сервис может работать в это время: журнал в режиме WAL, удаление — одна транзакция."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", default=DEFAULT_PATH)
    ap.add_argument("--clear", action="store_true", help="удалить все решения, нумерация начнётся с 1")
    args = ap.parse_args()
    journal = Journal(args.path)
    if args.clear:
        print(f"Удалено решений: {journal.clear()}")
    print(f"Решений в журнале {args.path}: {journal.count()}")
    journal.close()


if __name__ == "__main__":
    main()
