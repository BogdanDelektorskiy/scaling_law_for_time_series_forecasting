# Scaling law для прогнозирования временных рядов

Финальный проект курса «Глубинное обучение 1»

## О проекте

Проект посвящён воспроизведению и проверке результатов исследования scaling laws в прогнозировании временных рядов

**Статья:** [Scaling Law for Time Series Forecasting](https://arxiv.org/abs/2405.15124)

## Цель

Проверить, как ошибка прогноза зависит от объёма обучающих данных и описывается ли эта зависимость степенным законом

## План исследования

- Воспроизвести основной результат статьи
- Исследовать зависимость ошибки от доли обучающих данных
- Проверить устойчивость результата на выбранных датасетах и временных срезах
- Сравнить поведение линейных моделей и трансформеров

Основной фокус экспериментов и критерии оценки зафиксированы в `PREREGISTRATION.md`; результаты и расхождения с планом приведены в `docs/report.md` и `DECISIONS.md`.

## Структура репозитория

- `PREREGISTRATION.md` — план и гипотезы экспериментов
- `DECISIONS.md` — журнал решений и отклонений от плана
- `src/itx/` — код части 2 (данные, модель, обучение, подгонка, отчёты); `tests/itx/` — тесты
- `configs/itx/` — конфиги экспериментов; `scripts/` — загрузка данных; `tools/` — запуск экспериментов на Kaggle
- `notebooks/` — ноутбуки части 1 (`02_part1_final.ipynb` — итоговая версия)
- `results/itx/` — результаты: прогоны по сидам, логи MLflow, окружение Kaggle, анализ, данные участника 1
- `docs/report.md`, `docs/report.pdf` — отчёт группы (структура MLRC); `docs/itx/` — аудит оценки и декларация LLM

## Часть 2: iTransformer, временные срезы, аудит оценки

Код: `src/itx` (данные, модель, обучение, раннер, подгонка, отчёт), конфиги с сидами — `configs/itx`, результаты — `results/itx`, аудит кода авторов — `docs/itx/audit.md`.

### Окружение

```bash
uv venv --python 3.13 && uv pip install -r requirements.txt -r requirements-dev.txt -e .
python scripts/itx_fetch_data.py --out data/      # ETTm1.csv, проверка sha256
python -m pytest -q                               # 47 тестов; клонирует код авторов в third_party/ на закреплённый коммит
```

### Эксперименты (Tesla T4)

| Таблица отчёта | Команда | Прогонов | Обучение на T4 |
|---|---|---:|---:|
| пилот | `python -m itx.run --config configs/itx/pilot.yaml --out results/itx/pilot` | 2 | 2 мин |
| 4.1, ядро iTransformer | `python -m itx.run --config configs/itx/ettm1_itransformer.yaml --out results/itx/ettm1_itransformer` | 24 | 16 мин |
| 4.3, срезы iTransformer | `python -m itx.run --config configs/itx/ettm1_slices.yaml --out results/itx/ettm1_slices` | 18 | 8 мин |

Раннер возобновляемый: готовые прогоны из `runs.csv` пропускаются. На Kaggle то же самое запускается одной командой, она сама упаковывает код, ждёт окончания и сливает результаты:

```bash
python tools/kaggle_run.py --job core --cmd "python -m itx.run --config configs/itx/ettm1_itransformer.yaml --out results/itx/ettm1_itransformer"
```

### Таблицы, подгонка и ставки

```bash
python -m itx.report --results results/itx --out results/itx/analysis \
    --partner-slices results/itx/partner/ETTm1_NLinear_slice_and_author_summary.csv \
    --partner-core results/itx/partner/ETTm1_NLinear_core_summary.csv
```

Пишет `core_summary.csv` (таблица 4.1), `core_fit.json` и `partner_nlinear_fit.json` (подгонка и LOO), `slices.csv` (таблица 4.3), `core_itransformer.png`, `bets.md` (раздел 5.1) и `results/itx/ETTm1_iTransformer_grid.csv` для ячейки Figure 1 участника 1. Около минуты на CPU.

Логи обучения: кривые val MSE по эпохам — `results/itx/*/runs/*.json`, MLflow — `results/itx/*/mlflow/*.db` (`mlflow ui --backend-store-uri sqlite:///results/itx/ettm1_itransformer/mlflow/core.db`).
