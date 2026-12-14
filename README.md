# AlgoMind

**AlgoMind** — AI-агент для подготовки к алгоритмическим задачам и техническим собеседованиям.

Вместо того чтобы выдавать готовый ответ, AlgoMind помогает разобраться в логике решения: задаёт наводящие вопросы, объясняет идею и оценивает сложность, а по истории попыток находит слабые места в знаниях и предлагает, что тренировать дальше.

## Возможности

- **Пошаговый разбор задачи** - подсказки нарастающей глубины (идея -> структура данных -> алгоритм -> код), без спойлера решения по умолчанию.
- **Анализ решения пользователя** - корректность, граничные случаи, оценка временной и пространственной сложности.
- **Диагностика слабых мест** - профиль навыков по темам (графы, DP, два указателя, …) на основе истории попыток.
- **Персональный план тренировки** - подбор следующих задач под текущий уровень.

## Структура репозитория

```
.
├── docs/
│   └── ml_system_design_doc.md   # дизайн-документ ML-системы
├── eda/                          # EDA датасета Codeforces: отчёт, скрипты, графики
├── src/algomind/                 # модули и HTTP-сервис (api.py)
├── tests/                        # тесты
├── loadtest/                     # нагрузочный тест с заглушкой LLM
├── results/                      # результаты экспериментов и замеров
├── Dockerfile, docker-compose.yml
├── pyproject.toml                # зависимости и конфиг ruff/pytest
└── .pre-commit-config.yaml       # pre-commit хуки
```

## Запуск сервиса

Нужен Docker. Настройки LLM (любой OpenAI-совместимый API) лежат в `.env`:

```bash
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=~deepseek/deepseek-flash-latest
LLM_API_KEY=<ваш ключ>
LLM_EXTRA='{"reasoning":{"enabled":false}}'
```

```bash
docker compose up -d --build   # Swagger UI: http://localhost:8000/docs
curl localhost:8000/hint -H 'Content-Type: application/json' \
  -d '{"statement": "Минимум рёбер, чтобы граф стал связным", "editorial": "компоненты - 1", "topic": "graphs"}'
```

Без ключа или при недоступной LLM `/hint` отдаёт статические подсказки. Сервис без аутентификации и с учебной песочницей: не открывайте его наружу. API и результаты нагрузочного теста - в [разделе 4 дизайн-документа](docs/ml_system_design_doc.md#4-внедрение).

## Быстрый старт для разработки

Требуется Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install pre-commit pytest pyarrow httpx -e .
pre-commit install          # включить хуки на commit
pre-commit run --all-files  # прогнать вручную
pytest
```

Воспроизведение EDA и построение графиков — в [eda/README.md](eda/README.md).

## Документация

- [ML System Design Doc](docs/ml_system_design_doc.md)
- [EDA открытого набора задач Codeforces](eda/README.md)
