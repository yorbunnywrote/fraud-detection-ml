"""
Экран фрод-аналитика.

Читает журнал решений SQLite в режиме только для чтения, отображает метрики потока,
очередь на проверку (control и deny), карточку выбранного платежа с объяснением модели
и правилами, а также последние решения ML scoring service.
Разметка аналитика («фрод / легитимно») уходит в сервис (PUT /decisions/{id}/label):
в журнал пишет только сервис.
Блок «Состояние модели» и предупреждение о входе берутся из GET /monitoring (S2, S3):
сервис пересчитывает признаки последних решений и сравнивает их с эталоном из бандла.

Запуск из корня репозитория:
    streamlit run app/officer.py
"""

import html
import json
import math
import os
import random
import sqlite3
import sys
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from service.simulator import load_samples, send  # noqa: E402

JOURNAL_PATH = os.environ.get("FRAUDSCORE_JOURNAL", "var/journal.sqlite")
API_URL = os.environ.get("FRAUDSCORE_API", "http://127.0.0.1:8001").rstrip("/")
ANALYST = os.environ.get("FRAUDSCORE_ANALYST", "")     # имя по умолчанию в поле «Аналитик» (S6)
SAMPLES_PATH = os.environ.get("FRAUDSCORE_SAMPLES", "artifacts/samples.jsonl")

LABEL_NAMES = {1: "фрод", 0: "легитимно"}
MONITOR_LAST = int(os.environ.get("FRAUDSCORE_MONITOR_LAST", "2000"))
STATUS_BADGES = {"ok": "🟢 норма", "warn": "🟡 внимание", "alarm": "🔴 тревога", "no_data": "⚪ мало данных"}
QUALITY_NAMES = {"unknown_fields": "незнакомые поля", "missing_rare": "пусто, хотя на train почти всегда заполнено",
                 "unknown_cat": "нет в словаре", "unparsed": "не число"}

VERDICT_COLORS = {
    "allow": "background-color: #d4edda; color: #155724; font-weight: 600;",
    "control": "background-color: #fff3cd; color: #856404; font-weight: 600;",
    "deny": "background-color: #f8d7da; color: #721c24; font-weight: 600;",
}


# JSON-колонки (запрос ~5 КБ, объяснение, правило) нужны только открытой карточке: на журнале
# за месяц (~95 тыс. решений) чтение их целиком при каждом обновлении — сотни мегабайт
DETAIL_COLUMNS = ("payload", "explanation", "rule_v2", "quality")


def _connect_ro(path: str) -> sqlite3.Connection | None:
    db_file = Path(path)
    if not db_file.is_file():
        return None
    return sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def read_journal(path: str) -> pd.DataFrame:
    """Таблица decisions без тяжёлых JSON-колонок, только чтение (URI mode=ro)."""
    try:
        con = _connect_ro(path)
        if con is None:
            return pd.DataFrame()
        with con:
            cols = [r[1] for r in con.execute("PRAGMA table_info(decisions)") if r[1] not in DETAIL_COLUMNS]
            if not cols:
                return pd.DataFrame()
            return pd.read_sql_query(f"SELECT {', '.join(cols)} FROM decisions ORDER BY id DESC", con)
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame()


def read_details(path: str, decision_id: int) -> dict:
    """JSON-колонки одного решения: запрос, объяснение, правило v2."""
    try:
        con = _connect_ro(path)
        if con is None:
            return {}
        with con:
            con.row_factory = sqlite3.Row
            r = con.execute(f"SELECT {', '.join(DETAIL_COLUMNS)} FROM decisions WHERE id = ?",
                            (decision_id,)).fetchone()
        return dict(r) if r is not None else {}
    except sqlite3.Error:
        return {}


def check_api_health(api_url: str) -> tuple[bool, str]:
    """Проверяет доступность ML scoring service по GET /health."""
    try:
        resp = httpx.get(f"{api_url}/health", timeout=2.0)
        resp.raise_for_status()
        data = resp.json()
        return True, str(data.get("model_version", "unknown"))
    except Exception as exc:
        return False, str(exc)


@st.cache_data(ttl=60, show_spinner=False)
def get_model_info(api_url: str) -> dict:
    """GET /model-info: пороги и слой решений для подписи в карточке (кеш на минуту)."""
    try:
        resp = httpx.get(f"{api_url}/model-info", timeout=2.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


@st.cache_data(ttl=30, show_spinner=False)
def get_monitoring(api_url: str, last: int) -> dict:
    """GET /monitoring: состояние модели по последним решениям (кеш 30 с: расчёт занимает ~1 с)."""
    try:
        resp = httpx.get(f"{api_url}/monitoring", params={"last": last}, timeout=30.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def _pct(x) -> str:
    return "—" if x is None else f"{x:.1%}"


def _names(items: list[dict]) -> str:
    return ", ".join(f"{i['name']} (×{i['count']})" for i in items)


def input_alert_text(mon: dict) -> str | None:
    """Текст предупреждения о входе (S2) или None, если с входом всё в порядке."""
    inp = (mon or {}).get("input") or {}
    if inp.get("status") != "alarm":
        return None
    top = inp.get("top_names") or {}
    parts = []
    if inp.get("unknown_fields_share"):
        parts.append(f"в {_pct(inp['unknown_fields_share'])} запросов есть поля, которых модель не знает: "
                     f"{_names(top.get('unknown_fields') or [])}")
    if inp.get("unparsed_share"):
        parts.append(f"значения не разобраны как число: {_names(top.get('unparsed') or [])}")
    jumps = inp.get("missing_jumps") or []
    if jumps:
        parts.append("пусто чаще, чем на train: " + ", ".join(
            f"{j['feature']} — {j['window']:.0%} против {j['train']:.0%}" for j in jumps[:5]))
    return ("Проблема со входом: " + "; ".join(parts) + ". Похоже, источник переименовал поле или перестал его "
            "присылать: сервис отвечает, но модель видит пропуски, и решения хуже.")


def health_table(mon: dict) -> pd.DataFrame:
    """Строки блока «Состояние модели»: что проверяется, значение, статус (протокол — fraudscore.monitoring)."""
    rows = []
    s = mon.get("score") or {}
    rows.append(("Скор: PSI против val_cal", "—" if s.get("psi") is None else f"{s['psi']:.3f}", s.get("status")))
    f = mon.get("features") or {}
    counted = [r for r in f.get("rows") or [] if not r["expected_drift"] and r["psi"] is not None]
    if counted:
        top = max(counted, key=lambda r: r["psi"])
        rows.append((f"Признаки: наибольший PSI из {len(counted)}", f"{top['psi']:.3f} ({top['feature']})", f.get("status")))
    inp = mon.get("input") or {}
    rows.append(("Вход: незнакомые поля / не числа / скачки пропусков",
                 f"{_pct(inp.get('unknown_fields_share'))} / {_pct(inp.get('unparsed_share'))} / "
                 f"{len(inp.get('missing_jumps') or [])}", inp.get("status")))
    z = mon.get("zones") or {}
    c, d = z.get("control") or {}, z.get("deny") or {}
    rows.append(("Зоны: control (квота) · deny (потолок)",
                 f"{_pct(c.get('share'))} ({_pct(c.get('quota'))}) · {_pct(d.get('share'))} ({_pct(d.get('quota'))})",
                 z.get("status")))
    cal = mon.get("calibration") or {}
    cal_txt = (f"размечено {cal.get('n_labeled', 0)}: ожидалось {cal['expected']:.1f} фрода, подтверждено "
               f"{cal['observed']:.0f} (O/E = {cal['ratio']:.2f}, z = {cal['z']:+.1f})"
               if cal.get("n_labeled") and cal.get("ratio") is not None else "разметки нет")
    rows.append(("Калибровка по разметке аналитика", cal_txt, cal.get("status")))
    age = mon.get("age") or {}
    rows.append(("Возраст модели", "—" if age.get("age_days") is None else
                 f"{age['age_days']} дн. с конца обучения (переобучать до 30)", age.get("status")))
    # статус первым: в узком окне правые колонки уходят за край таблицы
    return pd.DataFrame([{"статус": STATUS_BADGES.get(s_, "—"), "проверка": a, "значение": b} for a, b, s_ in rows])


def features_table(mon: dict) -> pd.DataFrame:
    rows = (mon.get("features") or {}).get("rows") or []
    return pd.DataFrame([{
        "признак": r["feature"],
        "статус": "растёт со временем" if r["expected_drift"] else STATUS_BADGES.get(r["status"], "—"),
        "PSI": None if r["psi"] is None else round(r["psi"], 3), "вклад в модель": r["gain_share"],
        "пропусков сейчас": r["missing_window"], "пропусков val_cal": r["missing_val_cal"],
    } for r in rows])


def quality_caption(quality: dict | None) -> str | None:
    """Строка о качестве входа в карточке платежа: что из запроса модель не смогла использовать."""
    if not isinstance(quality, dict):
        return None
    parts = []
    for key, title in QUALITY_NAMES.items():
        val = quality.get(key)
        if not val:
            continue
        items = [f"{k}={v!r}" for k, v in val.items()] if isinstance(val, dict) else list(val)
        parts.append(f"{title}: {', '.join(items)}")
    return ("Вход: " + "; ".join(parts) + ".") if parts else None


def fetch_explanation(api_url: str, decision_id: int) -> tuple[dict | None, str | None]:
    """GET /decisions/{id}: сервис досчитывает объяснение, если фоновая задача не успела (S5).
    Возвращает (объяснение, причина, если его нет)."""
    try:
        resp = httpx.get(f"{api_url}/decisions/{decision_id}", timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        return parse_json_col(data.get("explanation")), data.get("explanation_note")
    except Exception:
        return None, None


def put_label(api_url: str, decision_id: int, label: int | None, analyst: str | None = None) -> tuple[bool, str]:
    """PUT /decisions/{id}/label: 1 — фрод, 0 — легитимно, None — снять разметку; analyst — кто ставит."""
    body = {"label": label} | ({"analyst": analyst.strip()[:64]} if analyst and analyst.strip() else {})
    try:
        resp = httpx.put(f"{api_url}/decisions/{decision_id}/label", json=body, timeout=3.0)
        resp.raise_for_status()
        return True, ""
    except Exception as exc:
        return False, str(exc)


def label_values(df: pd.DataFrame) -> pd.Series:
    """Колонка analyst_label как числа (NaN — не размечено); в старом журнале колонки может не быть."""
    if "analyst_label" not in df:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df["analyst_label"], errors="coerce")


def label_summary(queue: pd.DataFrame) -> dict:
    """Сколько платежей очереди размечено и какая доля из размеченных — подтверждённый фрод."""
    lab = label_values(queue)
    out = {"queue": len(queue), "labeled": int(lab.notna().sum())}
    for verdict in ("control", "deny"):
        m = (queue["verdict"] == verdict).to_numpy() & lab.notna().to_numpy()
        out[verdict] = {"labeled": int(m.sum()), "fraud": int((lab[m] == 1).sum()),
                        "fraud_share": float((lab[m] == 1).mean()) if m.any() else None}
    return out


def label_summary_caption(summary: dict) -> str:
    parts = []
    for verdict in ("control", "deny"):
        z = summary[verdict]
        if z["labeled"]:
            parts.append(f"{verdict} — {z['fraud']} из {z['labeled']} ({z['fraud_share']:.0%})")
    text = f"Размечено {summary['labeled']} из {summary['queue']}."
    return text + (" Подтверждён фрод: " + ", ".join(parts) + "." if parts else "")


def sort_queue(queue: pd.DataFrame) -> pd.DataFrame:
    """Очередь по приоритету «вероятность × сумма^λ» (политика ML1), при равенстве — новые выше.
    Записи без приоритета (бандл без политики, старый журнал) — в конце, по времени."""
    if "priority" not in queue.columns or queue["priority"].isna().all():
        return queue.sort_values("id", ascending=False)
    pr = pd.to_numeric(queue["priority"], errors="coerce")
    return (queue.assign(_prio=pr)
            .sort_values(["_prio", "id"], ascending=[False, False], na_position="last")
            .drop(columns="_prio"))


def next_in_queue(ids: list[int], current: int) -> int | None:
    """Следующий платёж очереди после current, а если current последний — предыдущий."""
    if current not in ids:
        return ids[0] if ids else None
    pos = ids.index(current)
    if pos + 1 < len(ids):
        return ids[pos + 1]
    return ids[pos - 1] if pos > 0 else None


def _thresholds_caption(info: dict) -> str:
    dl = (info or {}).get("decision_layer")
    if not dl:
        return ("На проверку идут верхние 3% потока по скору, отклоняются верхние 0.5% "
                "(пороги посчитаны на исторических данных). Скор не калиброван — это не вероятность, а место в очереди.")
    p_deny = dl.get("p_deny")
    deny_txt = f"отклоняется от {p_deny:.0%}" if p_deny is not None else "автоматического отказа нет"
    pol = (info or {}).get("queue_policy")
    if pol:
        return (f"Светофор: {deny_txt} вероятности фрода. На проверку — по приоритету «вероятность × "
                f"сумма^{pol['lambda']:g}»: при той же вероятности крупный платёж стоит в очереди выше. "
                f"Порог приоритета подобран на исторических данных так, чтобы на проверку уходило столько "
                f"же платежей, сколько при пороге по вероятности ({pol['control_share_val_cal']:.1%} потока).")
    return (f"Светофор: на проверку — с вероятности {dl['p_control']:.1%}, {deny_txt}. "
            f"Пороги подобраны на исторических данных так, чтобы потери были минимальны: пропущенный фрод "
            f"стоит его суммы, проверка — {dl['costs']['c_ctrl']:.0f} $, ошибочный отказ — "
            f"{dl['costs']['c_fp']:.0f} $; проверять можно не больше {dl['max_control_share']:.0%} платежей.")


def style_verdict(val: object) -> str:
    """Возвращает CSS-стиль для ячейки вердикта (allow / control / deny)."""
    return VERDICT_COLORS.get(str(val), "")


def _is_missing(val: object) -> bool:
    """Проверяет скалярное значение на None / NaN / pd.NA."""
    if val is None or isinstance(val, (dict, list, tuple, set)):
        return val is None
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def parse_json_col(val: object) -> dict | None:
    """Безопасно разбирает JSON-строку из колонки журнала; NULL или ошибка -> None."""
    if isinstance(val, dict):
        return val
    if val is None or isinstance(val, (list, tuple, set)):
        return None
    if not isinstance(val, str):
        return None
    if not val.strip():
        return None
    try:
        parsed = json.loads(val)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _fmt_text(val: object) -> str:
    """Форматирует строковое значение для карточки; пусто/None -> '—'."""
    if _is_missing(val):
        return "—"
    text = str(val).strip()
    return text if text else "—"


def _fmt_num(val: object, decimals: int | None = None) -> str:
    """Форматирует числовое значение; None/NaN -> '—', целые float без '.0'."""
    if _is_missing(val):
        return "—"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return _fmt_text(val)
    if not math.isfinite(num):
        return "—"
    if decimals is not None:
        return f"{num:.{decimals}f}"
    if num.is_integer():
        return str(int(num))
    return f"{num:.2f}".rstrip("0").rstrip(".")


def _fmt_signed(val: object) -> str:
    """Форматирует вклад в log-odds со знаком (+0.00 / -0.00)."""
    if _is_missing(val):
        return "—"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(num):
        return "—"
    if abs(num) < 1e-9:
        num = 0.0
    return f"{num:+.2f}"


def _md_escape(text: str) -> str:
    """Экранирует спецсимволы Markdown в значениях полей."""
    return text.replace("\\", "\\\\").replace("_", "\\_").replace("*", "\\*").replace("`", "\\`")


def _selected_rows(event: object) -> list[int]:
    """Извлекает список выбранных позиций строк из события st.dataframe."""
    selection = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    rows = selection.get("rows") if isinstance(selection, dict) else getattr(selection, "rows", None)
    return list(rows) if rows else []


def _resolve_selected_row(ctrl: pd.DataFrame, selected_rows: list[int]) -> pd.Series:
    """Возвращает выбранную строку очереди, сохраняя выбор по journal id при автообновлении."""
    current_ids = [int(x) for x in ctrl["id"].tolist()]
    prev_rows = st.session_state.get("queue_prev_rows")
    prev_ids = st.session_state.get("queue_prev_ids")
    selected_id = st.session_state.get("selected_decision_id")

    if prev_rows is not None and selected_rows != prev_rows:
        if selected_rows:
            pos = selected_rows[0]
            lookup_ids = prev_ids if prev_ids is not None else current_ids
            if 0 <= pos < len(lookup_ids):
                selected_id = lookup_ids[pos]
            elif 0 <= pos < len(current_ids):
                selected_id = current_ids[pos]
        else:
            selected_id = None
    elif prev_rows is None and selected_rows:
        pos = selected_rows[0]
        if 0 <= pos < len(current_ids):
            selected_id = current_ids[pos]

    if selected_id is not None and selected_id not in current_ids:
        selected_id = None

    st.session_state["selected_decision_id"] = selected_id
    st.session_state["queue_prev_rows"] = list(selected_rows)
    st.session_state["queue_prev_ids"] = current_ids

    if selected_id is None:
        return ctrl.iloc[0]
    return ctrl[ctrl["id"] == selected_id].iloc[0]


def _render_card_header(row: pd.Series) -> None:
    """Отрисовывает шапку карточки платежа: id, вердикт, скор и положение в потоке."""
    txn_str = _fmt_num(row.get("transaction_id"))
    decision_id = _fmt_num(row.get("id"))
    ts_str = _fmt_text(row.get("ts_utc"))
    verdict = _fmt_text(row.get("verdict"))
    score_str = _fmt_num(row.get("score"), decimals=4)

    st.subheader(f"Карточка платежа · {txn_str}")
    st.caption(f"Запись № {decision_id} · {ts_str}")

    badge_style = VERDICT_COLORS.get(verdict, "background-color: #e2e3e5; color: #383d41; font-weight: 600;")
    badge_html = (
        f'<span style="{badge_style} padding: 2px 10px; border-radius: 12px; font-size: 0.9em;">'
        f"{html.escape(verdict)}</span>"
    )
    prob = row.get("probability")
    prob_html = "" if _is_missing(prob) else f" &nbsp;&nbsp; **Вероятность фрода:** `{float(prob):.1%}`"
    prio = row.get("priority")
    prio_html = "" if _is_missing(prio) else f" &nbsp;&nbsp; Приоритет: `{float(prio):.3f}`"
    st.markdown(f"Вердикт: {badge_html}{prob_html} &nbsp;&nbsp; Скор модели: `{score_str}`{prio_html}",
                unsafe_allow_html=True)

    pct = row.get("percentile")
    if not _is_missing(pct):
        try:
            pct_val = float(pct)
            if math.isfinite(pct_val):
                st.write(f"Скор выше, чем у {pct_val:.1f}% платежей")
        except (TypeError, ValueError):
            pass

    st.caption(_thresholds_caption(get_model_info(API_URL)))


def _render_quality(quality: dict | None) -> None:
    text = quality_caption(quality)
    if text:
        st.warning(text)


def _render_label_section(row: pd.Series, next_id: int | None = None) -> None:
    """Разметка аналитика: текущее состояние и кнопки «Фрод» / «Легитимно» / «Снять разметку».

    next_id — следующий неразмеченный платёж (режим «только неразмеченные»): после разметки
    карточка переходит на него, а размеченный платёж уходит из списка.
    """
    decision_id = int(row["id"])
    label = row.get("analyst_label")
    current = None if _is_missing(label) else int(float(label))
    if current is None:
        status = "не размечено"
    else:
        ts = _fmt_text(row.get("label_ts_utc"))
        when = f" · {ts[:19].replace('T', ' ')} UTC" if ts != "—" else ""
        by = _fmt_text(row.get("label_by"))
        who = f" · {_md_escape(by)}" if by != "—" else ""
        status = f"**{LABEL_NAMES.get(current, '?')}**{when}{who}"
    st.markdown(f"Решение аналитика: {status}")

    c_fraud, c_legit, c_clear = st.columns(3)
    choice = None
    if c_fraud.button("Фрод", key=f"label_fraud_{decision_id}", width="stretch",
                      type="primary" if current == 1 else "secondary"):
        choice = 1
    if c_legit.button("Легитимно", key=f"label_legit_{decision_id}", width="stretch",
                      type="primary" if current == 0 else "secondary"):
        choice = 0
    if c_clear.button("Снять разметку", key=f"label_clear_{decision_id}", width="stretch",
                      disabled=current is None):
        choice = "clear"
    if choice is None:
        return
    ok, err = put_label(API_URL, decision_id, None if choice == "clear" else choice,
                        st.session_state.get("analyst_name") or None)
    if not ok:
        st.error(f"Разметка не сохранена: {err}")
        return
    if next_id is not None and choice != "clear":
        # переход к следующему: таблица с новым ключом (без выделения), карточка — по next_id
        st.session_state["selected_decision_id"] = next_id
        st.session_state["queue_prev_rows"] = None
        st.session_state["queue_gen"] = st.session_state.get("queue_gen", 0) + 1
    st.rerun(scope="fragment")


def _render_factor_rows(items: list[dict], max_abs: float) -> None:
    """Выводит факторы объяснения в виде 'label = value' с пропорциональной полосой."""
    scale = max_abs if max_abs > 0 else 1.0
    for item in items:
        label = _fmt_text(item.get("label") or item.get("feature"))
        value = _fmt_text(item.get("value"))
        try:
            contrib = float(item.get("contribution", 0.0))
        except (TypeError, ValueError):
            contrib = 0.0
        ratio = min(1.0, max(0.0, abs(contrib) / scale))
        col_lbl, col_bar = st.columns([3, 2])
        col_lbl.markdown(f"{_md_escape(label)} = **{_md_escape(value)}**")
        col_bar.progress(ratio, text=f"{contrib:+.2f}")
        members = [m for m in (item.get("members") or []) if isinstance(m, dict)]
        if members:   # X2: группа V* одной строкой, внутри — сильнейшие признаки группы
            col_lbl.caption("в том числе: " + ", ".join(
                f"{_fmt_text(m.get('feature'))} = {_fmt_text(m.get('value'))} "
                f"({_fmt_signed(m.get('contribution'))})" for m in members))


def _render_explanation_section(explanation: dict | None, note: str | None = None) -> None:
    """Отрисовывает вклады признаков (factors, against, transaction/session log-odds)."""
    st.markdown("#### Почему модель так решила")
    if explanation is None:
        st.info(f"Объяснения нет: {note}" if note else "Объяснение считается… обновите через секунду")
        return

    factors = [x for x in (explanation.get("factors") or []) if isinstance(x, dict)]
    against = [x for x in (explanation.get("against") or []) if isinstance(x, dict)]

    contribs: list[float] = []
    for item in factors + against:
        try:
            val = float(item.get("contribution", 0.0))
            if math.isfinite(val):
                contribs.append(abs(val))
        except (TypeError, ValueError):
            pass
    max_abs = max(contribs) if contribs else 1.0

    if factors:
        _render_factor_rows(factors, max_abs)
    else:
        st.caption("Значимых факторов, повышающих риск, не выделено.")

    if against:
        st.markdown("**Снижает риск**")
        _render_factor_rows(against, max_abs)

    vesta = explanation.get("vesta")
    if isinstance(vesta, dict):   # X2: V* вне топа, одной строкой с суммарным вкладом
        try:
            v_abs = abs(float(vesta.get("contribution", 0.0)))
        except (TypeError, ValueError):
            v_abs = 0.0
        st.markdown("**Агрегаты поставщика данных**")
        row = dict(vesta, label="Признаки V* (смысл не раскрыт)")     # заголовок уже назвал группу
        _render_factor_rows([row], max(max_abs, v_abs if math.isfinite(v_abs) else 0.0))

    m1, m2 = st.columns(2)
    m1.metric("Вклад данных платежа", _fmt_signed(explanation.get("transaction")))
    m2.metric("Вклад данных сессии", _fmt_signed(explanation.get("session")))
    st.caption("Вклады указаны в единицах log-odds: положительное значение повышает риск, отрицательное — снижает.")


def _render_rule_section(rule_v2: dict | None, verdict: str) -> None:
    """Отрисовывает блок правил rule engine (v2), если правило записано в журнале."""
    if rule_v2 is None:
        return

    st.markdown("#### Правила (v2, выведены из истории)")
    rule_text = _fmt_text(rule_v2.get("rule")).replace("`", "'")
    st.markdown(f"`{rule_text}`")

    fraud_rate = rule_v2.get("fraud_rate_train")
    lift = rule_v2.get("lift_train")
    if not _is_missing(fraud_rate) and not _is_missing(lift):
        try:
            lift = float(lift)
            vs_mean = (f"в {lift:.1f} раза выше среднего" if lift >= 1.05
                       else f"в {1 / lift:.1f} раза ниже среднего" if lift <= 0.95
                       else "на уровне среднего")
            st.write(f"на истории фрод в этом сегменте: {float(fraud_rate):.1%} ({vs_mean})")
        except (TypeError, ValueError):
            pass

    alert = rule_v2.get("alert")
    if alert is True:
        st.success("Правила тоже отправили бы его на проверку")
    elif alert is False and verdict in ("control", "deny"):
        st.warning("Правила этот платёж пропустили бы: находка модели")


def _render_payload_section(row: pd.Series, payload: dict | None) -> None:
    """Отрисовывает исходные поля платежа и сессии из payload."""
    st.markdown("#### Данные платежа")
    txn = payload.get("transaction") if isinstance(payload, dict) and isinstance(payload.get("transaction"), dict) else {}
    identity = payload.get("identity") if isinstance(payload, dict) and isinstance(payload.get("identity"), dict) else None

    amt = txn.get("TransactionAmt") if "TransactionAmt" in txn else row.get("amount")
    prod = txn.get("ProductCD") if "ProductCD" in txn else row.get("product")

    txn_fields = [
        ("Сумма", _fmt_num(amt, decimals=2)),
        ("Продукт", _fmt_text(prod)),
        ("Платёжная система", _fmt_text(txn.get("card4"))),
        ("Тип карты", _fmt_text(txn.get("card6"))),
        ("Почта плательщика", _fmt_text(txn.get("P_emaildomain"))),
        ("Почта получателя", _fmt_text(txn.get("R_emaildomain"))),
        ("Регион (addr1)", _fmt_num(txn.get("addr1"))),
        ("Расстояние (dist1)", _fmt_num(txn.get("dist1"))),
    ]

    col_txn, col_sess = st.columns(2)
    with col_txn:
        st.markdown("**Платёж**")
        for label, val in txn_fields:
            st.markdown(f"- {label}: **{_md_escape(val)}**")

    with col_sess:
        st.markdown("**Сессия**")
        if identity is None:
            st.write("нет данных сессии")
        else:
            sess_fields = [
                ("Тип устройства", _fmt_text(identity.get("DeviceType"))),
                ("Модель устройства", _fmt_text(identity.get("DeviceInfo"))),
                ("ОС (id_30)", _fmt_text(identity.get("id_30"))),
                ("Браузер (id_31)", _fmt_text(identity.get("id_31"))),
                ("Прокси (id_23)", _fmt_text(identity.get("id_23"))),
            ]
            for label, val in sess_fields:
                st.markdown(f"- {label}: **{_md_escape(val)}**")


def render_card(row: pd.Series, next_id: int | None = None) -> None:
    """Отрисовывает карточку платежа: шапка, разметка, объяснение модели, правило v2 и поля запроса."""
    details = read_details(JOURNAL_PATH, int(row["id"])) if "payload" not in row else row
    explanation = parse_json_col(details.get("explanation"))
    note = None
    if explanation is None:   # фоновая задача не успела или не выполнилась: сервис посчитает сейчас
        explanation, note = fetch_explanation(API_URL, int(row["id"]))
    rule_v2 = parse_json_col(details.get("rule_v2"))
    payload = parse_json_col(details.get("payload"))
    verdict = _fmt_text(row.get("verdict"))

    with st.container(border=True):
        _render_card_header(row)
        _render_quality(parse_json_col(details.get("quality")))
        _render_label_section(row, next_id)
        st.divider()
        _render_explanation_section(explanation, note)
        if rule_v2 is not None:
            st.divider()
            _render_rule_section(rule_v2, verdict)
        st.divider()
        _render_payload_section(row, payload)


def render_sidebar() -> int | None:
    """Отрисовывает боковую панель: статус сервиса, отправку батча и автообновление."""
    with st.sidebar:
        st.header("Управление и статус")
        st.caption(f"API: `{API_URL}`")
        st.caption(f"Журнал: `{JOURNAL_PATH}`")

        ok, info = check_api_health(API_URL)
        if ok:
            st.success(f"Сервис доступен (модель: `{info}`)")
        else:
            st.error(f"Сервис недоступен: {info}")

        st.text_input("Аналитик", value=ANALYST, key="analyst_name", max_chars=64,
                      help="Имя записывается в журнал вместе с разметкой (колонка label_by). "
                           "Это подпись, а не вход в систему: API разметки открыт.")

        st.divider()
        auto_refresh = st.toggle("Автообновление (каждые 3 с)", value=False)

        st.divider()
        st.subheader("Тестовый трафик")
        n_samples = int(
            st.number_input("Количество платежей (N)", min_value=1, max_value=200, value=20, step=5)
        )
        if st.button("Отправить N тестовых платежей", width="stretch"):
            try:
                samples = load_samples(SAMPLES_PATH)
                if not samples:
                    st.error(f"Файл сэмплов пуст: {SAMPLES_PATH}")
                else:
                    max_start = max(0, len(samples) - n_samples)
                    start_idx = random.randint(0, max_start)
                    batch = samples[start_idx : start_idx + n_samples]
                    results = send(batch, API_URL, rps=0, quiet=True)
                    counts = {v: sum(r.get("verdict") == v for r in results) for v in ("allow", "control", "deny")}
                    fraud_count = sum(r.get("label") == 1 for r in results)
                    replays = sum(bool(r.get("replay")) for r in results)
                    st.session_state["last_batch_msg"] = (
                        f"Отправлено {len(results)} платежей (из них label==1: {fraud_count}). "
                        f"Вердикты: allow={counts['allow']}, control={counts['control']}, deny={counts['deny']}."
                        + (f" Повторов: {replays} — по ним вернулись прежние решения, новых записей нет."
                           if replays else "")
                    )
                    st.rerun()
            except Exception as exc:
                st.error(f"Ошибка при отправке платежей: {exc}")

        if "last_batch_msg" in st.session_state:
            st.info(st.session_state["last_batch_msg"])

    return 3 if auto_refresh else None


def render_kpis(df: pd.DataFrame) -> None:
    """Отрисовывает верхний ряд KPI по всем записям журнала."""
    total = len(df)
    vc = df["verdict"].value_counts()
    allow_pct = vc.get("allow", 0) / total * 100
    control_pct = vc.get("control", 0) / total * 100
    deny_pct = vc.get("deny", 0) / total * 100

    lat_mean = float(df["latency_ms"].mean()) if "latency_ms" in df else 0.0
    lat_p95 = float(df["latency_ms"].quantile(0.95)) if "latency_ms" in df else 0.0
    latest_model = str(df["model_version"].iloc[0]) if "model_version" in df and not df.empty else "—"

    # две строки по три: в узком окне шесть колонок обрезают числа до «9…»
    row1, row2 = st.columns(3), st.columns(3)
    row1[0].metric("Всего решений", f"{total}")
    row1[1].metric("Задержка, средняя", f"{lat_mean:.1f} мс")
    row1[2].metric("Задержка, p95", f"{lat_p95:.1f} мс")
    row2[0].metric("allow", f"{allow_pct:.1f}%")
    row2[1].metric("control", f"{control_pct:.1f}%")
    row2[2].metric("deny", f"{deny_pct:.1f}%")
    st.caption(f"Модель: `{latest_model}`")


def render_health(mon: dict) -> None:
    """Предупреждение о входе (наверху, если есть) и блок «Состояние модели»."""
    if not mon:
        st.caption("Состояние модели недоступно: сервис не ответил на /monitoring.")
        return
    if not mon.get("available"):
        st.caption(f"Состояние модели не считается: {mon.get('reason', '')}")
        return
    alert = input_alert_text(mon)
    if alert:
        st.error(alert)
    status = mon.get("status", "no_data")
    win = mon.get("window") or {}
    with st.expander(f"Состояние модели: {STATUS_BADGES.get(status, status)}", expanded=status in ("warn", "alarm")):
        st.caption(f"Последние {win.get('n', 0)} решений модели `{mon.get('model_version')}` против эталона "
                   f"val_cal из бандла. PSI < 0.10 — норма, 0.10–0.25 — внимание, ≥ 0.25 — тревога; "
                   f"статус ставится от {mon['protocol']['min_rows']} решений.")
        st.dataframe(health_table(mon), width="stretch", hide_index=True)
        st.markdown("**20 главных признаков модели**")
        st.dataframe(features_table(mon), width="stretch", hide_index=True, column_config={
            "вклад в модель": st.column_config.NumberColumn(format="%.3f"),
            "пропусков сейчас": st.column_config.NumberColumn(format="%.3f"),
            "пропусков val_cal": st.column_config.NumberColumn(format="%.3f"),
        })
        st.caption("Признаки `D*n` = день − `D*` растут вместе с календарём по построению: их сдвиг в общий статус "
                   "не входит, на него отвечает переобучение раз в 15 дней (бэктест, `reports/step5_backtest.md`).")


def render_tables_and_chart(df: pd.DataFrame) -> None:
    """Отрисовывает очередь на проверку, карточку платежа, график вердиктов и последние 50 решений."""
    col_queue, col_chart = st.container(), st.container()

    with col_queue:
        st.subheader("Очередь на проверку (control и deny)")
        queue_all = df[df["verdict"].isin(["control", "deny"])]
        only_unlabeled = st.toggle("Только неразмеченные", key="only_unlabeled")
        if not queue_all.empty:
            st.caption(label_summary_caption(label_summary(queue_all)))
        ctrl = queue_all[label_values(queue_all).isna()] if only_unlabeled else queue_all
        if "id" in ctrl.columns:
            ctrl = sort_queue(ctrl)
        ctrl = ctrl.reset_index(drop=True)

        if ctrl.empty:
            st.caption("Все платежи очереди размечены." if only_unlabeled and not queue_all.empty
                       else "Очередь на проверку пуста.")
            for k in ("selected_decision_id", "queue_prev_rows", "queue_prev_ids"):
                st.session_state.pop(k, None)
        else:
            queue_df = pd.DataFrame({
                "№": ctrl["id"],
                "время": ctrl["ts_utc"],
                "transaction_id": ctrl["transaction_id"],
                "сумма": pd.to_numeric(ctrl["amount"], errors="coerce").round(2),
                "продукт": ctrl["product"],
                "сессия": ctrl["has_identity"].map(lambda x: "да" if pd.notna(x) and int(x) == 1 else "нет"),
                "скор": pd.to_numeric(ctrl["score"], errors="coerce").round(4),
                "приоритет": pd.to_numeric(ctrl.get("priority"), errors="coerce").round(3)
                if "priority" in ctrl.columns else None,
                "вердикт": ctrl["verdict"],
                "разметка": label_values(ctrl).map(lambda x: LABEL_NAMES.get(int(x), "?") if pd.notna(x) else "—"),
            })
            styled_queue = queue_df.style.map(style_verdict, subset=["вердикт"])
            event = st.dataframe(
                styled_queue,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key=f"queue_{st.session_state.get('queue_gen', 0)}",
                column_config={
                    "№": st.column_config.NumberColumn(format="%d"),
                    "transaction_id": st.column_config.NumberColumn(format="%d"),
                    "сумма": st.column_config.NumberColumn(format="%.2f"),
                    "скор": st.column_config.NumberColumn(format="%.4f"),
                    "приоритет": st.column_config.NumberColumn(
                        format="%.3f", help="вероятность × сумма^λ: по нему очередь отсортирована"),
                },
            )
            selected_row = _resolve_selected_row(ctrl, _selected_rows(event))
            next_id = next_in_queue([int(i) for i in ctrl["id"]], int(selected_row["id"])) if only_unlabeled else None
            render_card(selected_row, next_id)

    with col_chart:
        st.subheader("Решения по вердиктам")
        verdict_counts = (
            df["verdict"]
            .value_counts()
            .reindex(["allow", "control", "deny"], fill_value=0)
            .rename_axis("вердикт")
            .rename("количество")
        )
        # явная таблица x/y: Series из pandas 3 Streamlit рисует с зеркальной отрицательной осью
        st.bar_chart(verdict_counts.reset_index(), x="вердикт", y="количество",
                     horizontal=True, height=180)

    st.subheader("Последние решения (до 50)")
    recent = df.head(50).copy()
    recent_view = pd.DataFrame({
        "время": recent["ts_utc"],
        "transaction_id": recent["transaction_id"],
        "сумма": pd.to_numeric(recent["amount"], errors="coerce").round(2),
        "продукт": recent["product"],
        "сессия": recent["has_identity"].map(lambda x: "да" if pd.notna(x) and int(x) == 1 else "нет"),
        "скор": pd.to_numeric(recent["score"], errors="coerce").round(4),
        "вердикт": recent["verdict"],
        "latency_ms": pd.to_numeric(recent["latency_ms"], errors="coerce").round(1),
        "model_version": recent["model_version"],
    })
    styled_recent = recent_view.style.map(style_verdict, subset=["вердикт"])
    st.dataframe(
        styled_recent,
        width="stretch",
        hide_index=True,
        column_config={
            "transaction_id": st.column_config.NumberColumn(format="%d"),
            "сумма": st.column_config.NumberColumn(format="%.2f"),
            "скор": st.column_config.NumberColumn(format="%.4f"),
            "latency_ms": st.column_config.NumberColumn(format="%.1f"),
        },
    )


def main() -> None:
    """Точка входа Streamlit-приложения экрана аналитика."""
    st.set_page_config(page_title="Экран аналитика", layout="wide")
    st.title("Экран фрод-аналитика")

    run_every = render_sidebar()

    @st.fragment(run_every=run_every)
    def dashboard_fragment() -> None:
        """Фрагмент чтения журнала и отрисовки дашборда с поддержкой автообновления."""
        df = read_journal(JOURNAL_PATH)
        if df.empty:
            st.info(
                "Журнал решений пока пуст или не создан. Запустите ML scoring service:\n\n"
                "`uvicorn service.main:app --port 8001`\n\n"
                "и отправьте тестовые платежи через кнопку в боковой панели или симулятор:\n\n"
                "`python -m service.simulator --n 50 --rps 10`"
            )
            return
        render_kpis(df)
        render_health(get_monitoring(API_URL, MONITOR_LAST))
        st.divider()
        render_tables_and_chart(df)

    dashboard_fragment()


if __name__ == "__main__":
    main()
