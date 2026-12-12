"""Экран аналитика: сводка разметки очереди и переход к следующему платежу (без запуска Streamlit)."""

import math

import pandas as pd
import pytest

pytest.importorskip("streamlit")

from app.officer import label_summary, label_summary_caption, label_values, next_in_queue  # noqa: E402


def test_label_summary_counts_confirmed_fraud_by_zone():
    queue = pd.DataFrame({
        "verdict": ["control", "control", "control", "deny", "deny"],
        "analyst_label": [1, 0, None, 1, None],
    })
    s = label_summary(queue)
    assert s["queue"] == 5 and s["labeled"] == 3
    assert s["control"] == {"labeled": 2, "fraud": 1, "fraud_share": 0.5}
    assert s["deny"] == {"labeled": 1, "fraud": 1, "fraud_share": 1.0}
    assert label_summary_caption(s) == "Размечено 3 из 5. Подтверждён фрод: control — 1 из 2 (50%), deny — 1 из 1 (100%)."


def test_label_summary_without_labels_and_old_journal():
    queue = pd.DataFrame({"verdict": ["control", "deny"]})       # журнал до разметки: колонки нет
    assert label_values(queue).isna().all()
    s = label_summary(queue)
    assert s["labeled"] == 0 and s["control"]["fraud_share"] is None
    assert label_summary_caption(s) == "Размечено 0 из 2."
    # из SQLite колонка без значений приходит как object с None
    assert math.isnan(label_values(pd.DataFrame({"analyst_label": [None]})).iloc[0])


def test_next_in_queue():
    ids = [9, 7, 4]
    assert next_in_queue(ids, 9) == 7
    assert next_in_queue(ids, 4) == 7          # последний -> предыдущий
    assert next_in_queue([9], 9) is None
    assert next_in_queue(ids, 100) == 9        # выбранного уже нет в списке
    assert next_in_queue([], 1) is None


def test_journal_read_without_heavy_columns(tmp_path):
    """Экран читает журнал без JSON-колонок; карточка берёт их по id отдельным запросом."""
    import json

    from app.officer import DETAIL_COLUMNS, read_details, read_journal
    from service.journal import Journal

    path = str(tmp_path / "journal.sqlite")
    j = Journal(path)
    ids = [j.write(score=0.1 * i, verdict="control", payload={"transaction": {"TransactionID": i}, "identity": None},
                   rule_v2={"rule": f"r{i}"}) for i in range(3)]
    df = read_journal(path)
    assert len(df) == 3 and not set(DETAIL_COLUMNS) & set(df.columns)
    assert {"id", "verdict", "analyst_label", "label_ts_utc"} <= set(df.columns)
    d = read_details(path, ids[1])
    assert json.loads(d["payload"])["transaction"]["TransactionID"] == 1 and json.loads(d["rule_v2"])["rule"] == "r1"
    assert read_details(path, 999) == {} and read_journal(str(tmp_path / "нет.sqlite")).empty

    # запрос экрана читает только покрывающий индекс, а не страницы таблицы с JSON
    import sqlite3

    cols = [c for c in df.columns]
    with sqlite3.connect(path) as con:
        plan = con.execute(f"EXPLAIN QUERY PLAN SELECT {', '.join(cols)} FROM decisions ORDER BY id DESC").fetchall()
    assert "COVERING INDEX" in str(plan)


def test_queue_sorted_by_priority_then_newest():
    from app.officer import sort_queue

    q = pd.DataFrame({"id": [1, 2, 3, 4], "priority": [0.5, None, 2.0, 0.5]})
    assert sort_queue(q)["id"].tolist() == [3, 4, 1, 2]          # без приоритета — в конце
    old = pd.DataFrame({"id": [1, 2, 3]})                        # журнал до политики очереди
    assert sort_queue(old)["id"].tolist() == [3, 2, 1]
