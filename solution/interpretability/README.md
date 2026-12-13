# Как повторить анализ

В архиве сдачи команды выполняются из папки `solution`. Нужны Linux, Python 3.12 и `g++` с поддержкой C++17. Все вычисления идут на CPU. Данные, веса, таблицы и рисунки уже включены в архив. [Результаты и интерпретация](../artifacts/interpretability/REPORT.md)

## Воспроизвести графики из сохранённых признаков

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r interpretability/requirements.txt
python run_limited.py python interpretability/shap_analysis.py
python run_limited.py python interpretability/lime_analysis.py
```

Первая команда анализа пересчитывает SHAP и пишет таблицу локальных вкладов. Вторая строит LIME на тех же парах «позиция, ход» и читает таблицу SHAP для проверки совпадений. Общая матрица `artifacts/interpretability/matrices.npz` позволяет повторить сравнение без пересчёта шахматных признаков.

## Воспроизвести расчёт от позиций и меток

```bash
python run_limited.py python interpretability/baseline.py fit
python run_limited.py python interpretability/baseline.py evaluate
python run_limited.py python interpretability/prepare_matrices.py
python run_limited.py python interpretability/shap_analysis.py
python run_limited.py python interpretability/lime_analysis.py
python run_limited.py python interpretability/quality_analysis.py
```

`baseline.py fit` заново обучает базовую модель и записывает веса в `artifacts/interpretability/baseline.joblib`. `evaluate` измеряет качество базовой модели и первого этапа на всём наборе `fresh`, проверяет повторные прогнозы первого этапа и сопоставляет результаты с сохранёнными прогнозами финальной модели. Чтобы заново получить показатели финальной модели непосредственно из весов, запустите `python evaluate.py --dataset fresh`. `quality_analysis.py` соединяет прогнозы с исходными метками задач и восстанавливает позицию сбоя для каждой ошибки после верного начала.

Базовую модель можно проверить отдельно на одной позиции.

```bash
python interpretability/baseline.py predict --fen '7k/8/4N1Rp/5pn1/3K4/5rP1/8/8 w - - 1 49'
```

Ожидаемый ответ — `g6h6` (`Rxh6+`). В этой задаче финальная модель выбрала `e6g5` (`Nxg5`). [Объяснения пяти решений](../artifacts/interpretability/shap/SHAP.md)
