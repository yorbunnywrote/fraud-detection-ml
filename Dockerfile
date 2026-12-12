# Один образ для ML scoring service (FastAPI) и экрана аналитика (Streamlit).
# docker-compose.yml запускает его двумя сервисами. Бандл модели (artifacts/) в образ НЕ кладётся:
# в нём реальные платежи соревнования (samples.jsonl), он подключается томом при запуске.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1 — OpenMP для LightGBM (вклады признаков в объяснениях)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# зависимости отдельным слоем: пересобираются, только если поменялся список
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY service ./service
COPY app ./app

ENV PYTHONPATH=/app \
    FRAUDSCORE_ARTIFACTS=/app/artifacts \
    FRAUDSCORE_JOURNAL=/app/var/journal.sqlite \
    FRAUDSCORE_SAMPLES=/app/artifacts/samples.jsonl

EXPOSE 8001 8501
