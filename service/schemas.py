"""Pydantic-схемы запроса и ответа /score."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    """Платёж в сыром виде, как в таблицах соревнования.

    transaction — поля train_transaction (TransactionID, TransactionDT, TransactionAmt, ProductCD, ...);
    identity — поля train_identity (id_01..id_38, DeviceType, DeviceInfo) или null, если сессии нет.
    Недостающие поля считаются пропусками, лишние игнорируются.
    """

    transaction: dict[str, Any] = Field(..., examples=[{
        "TransactionID": 3500000, "TransactionDT": 13_000_000, "TransactionAmt": 49.0,
        "ProductCD": "W", "card1": 13926, "card4": "visa", "card6": "debit", "D1": 0,
    }])
    identity: dict[str, Any] | None = None


class RuleHit(BaseModel):
    rule: str = Field(..., description="Лист правил v2, в который попал платёж")
    fraud_rate_train: float = Field(..., description="Доля фрода в этом листе на train")
    lift_train: float
    alert: bool = Field(..., description="Правило само отправило бы платёж на проверку")


class InputQuality(BaseModel):
    """Качество входа (S2): что из запроса модель не смогла использовать."""

    n_missing: int = Field(..., description="Сколько признаков модели пусто (пропуск, неизвестная категория, не число)")
    n_missing_rare: int | None = Field(
        None, description="Из них признаков, которые на train заполнены почти всегда; None — в бандле нет эталона")
    n_unknown_cat: int = Field(..., description="Категорий, которых нет в словарях бандла")
    n_unparsed: int = Field(..., description="Значений, не разобранных как число")
    n_unknown_fields: int = Field(..., description="Полей запроса, которых модель не знает: так выглядит переименованное поле")
    unknown_fields: list[str] = []
    missing_rare: list[str] = []
    unknown_cat: dict[str, str] = {}
    unparsed: dict[str, str] = {}


class ScoreResponse(BaseModel):
    decision_id: int
    transaction_id: int | None
    score: float = Field(..., description="Сырой скор модели: по нему ставятся пороги светофора")
    probability: float | None = Field(
        None, description="Калиброванная вероятность фрода (calibrator.json); None — бандл без слоя решений")
    priority: float | None = Field(
        None, description="Приоритет в очереди проверки: вероятность × сумма^λ (политика ML1); "
                          "None — бандл без политики, control тогда по порогу скора")
    verdict: Literal["allow", "control", "deny"]
    percentile: float | None = Field(None, description="Доля платежей val_cal со скором ниже, %")
    rule_v2: RuleHit | None = None
    quality: InputQuality | None = Field(None, description="Качество входа: пустые признаки, незнакомые поля и значения")
    explanation_pending: bool = Field(
        False, description="Вклады признаков считаются после ответа: GET /decisions/{decision_id}")
    model_version: str
    replay: bool = Field(
        False, description="Повтор: по этому TransactionID эта версия модели уже решала, возвращено прежнее "
                           "решение из журнала, новое не создано (идемпотентность)")
    latency_ms: float = Field(..., description="Полное время обработки в сервисе")
    features_ms: float
    model_ms: float


class LabelRequest(BaseModel):
    """Разметка аналитика для решения из журнала."""

    label: Literal[0, 1] | None = Field(..., description="1 — фрод, 0 — легитимно, null — снять разметку")
    analyst: str | None = Field(None, min_length=1, max_length=64,
                                description="Кто ставит разметку (S6). Сервис его не проверяет: аутентификации нет")


class LabelResponse(BaseModel):
    decision_id: int
    analyst_label: Literal[0, 1] | None
    label_ts_utc: str | None = Field(None, description="Когда поставлена разметка, ISO 8601 UTC")
    label_by: str | None = Field(None, description="Кто поставил разметку; null — не размечено или не указано")
