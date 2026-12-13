# Локальные объяснения LIME и сравнение с SHAP

На одних и тех же пяти задачах разобран ход, который выбрала двухэтапная система. Для каждого хода LIME предсказывает собственный исходный балл соответствующего CatBoost. Эти баллы используются для ранжирования ходов одной позиции.

| Модель | Общих признаков из 25 | Средний Jaccard | Совпал знак среди общих | R² на новых соседях, среднее | Сохранилось в топ-5 при смене seed | Совпало предпочтение на реальных альтернативах |
|---|---:|---:|---:|---:|---:|---:|
| Базовый | 10/25 | 0,26 | 10/10 | 0,43 | 84% | 16/20 |
| Первый этап | 10/25 | 0,26 | 9/10 | 0,63 | 80% | 18/20 |
| Второй этап | 15/25 | 0,45 | 15/15 | 0,53 | 88% | 20/20 |

Максимальное совпадение у второго ранкера составило 4 признака из пяти на примерах `4R9vF / b7b8`, `8TBSP / e3e2`. Самое низкое R² на новых соседях у задачи `owK9Z` на ходе `b6b3` (0,29). Для неё локальная регрессия воспроизвела 4 из 4 предпочтений ранкера на реальных ходах исходной позиции. [Позиции, варианты Lichess и предсказанные ходы](../local_cases.csv)

Пятёрки упорядочены по абсолютному вкладу SHAP или абсолютному коэффициенту LIME. Overlap@5 равен числу общих признаков, делённому на пять. Jaccard делит размер пересечения на размер объединения. Совпадение знака посчитано только для признаков в обеих пятёрках. SHAP отсчитывает вклад от ожидаемого балла дерева. В LIME положительный коэффициент показывает, что совпадение значения или интервала с анализируемым ходом повышает балл локальной регрессии. У методов разные точки отсчёта.

![Согласие SHAP и LIME по каждой позиции](agreement.png)

## Какие признаки выделила каждая модель

| Задача и ход | Модель | Топ-5 LIME | Общие с SHAP |
|---|---|---|---|
| 4R9vF · b7b8 | Базовый | `check_evasions`, `pinned_threat`, `captured_piece`, `checkers`, `heuristic_gap` | `check_evasions`, `heuristic_gap`, `checkers` |
| 4R9vF · b7b8 | Первый этап | `la_mate3`, `la_gap`, `la_mate_reply_fraction`, `promotion`, `pinned_threat` | `la_mate3`, `la_gap`, `la_mate_reply_fraction` |
| 4R9vF · b7b8 | Второй этап | `tree_continuation_search_min`, `root_policy_gap`, `tree_continuation_search_mean`, `discovered_check`, `root_policy_rank` | `root_policy_gap`, `tree_continuation_search_min`, `tree_continuation_search_mean`, `root_policy_rank` |
| 8TBSP · e3e2 | Базовый | `captured_piece`, `promotion`, `check_evasions`, `checkers`, `pinned_threat` | `captured_piece` |
| 8TBSP · e3e2 | Первый этап | `la_mate3`, `la_gap`, `la_mate_reply_fraction`, `pinned_threat`, `la_rank` | `la_gap`, `la_rank` |
| 8TBSP · e3e2 | Второй этап | `tree_continuation_search_min`, `root_policy_gap`, `root_policy_rank`, `tree_continuation_search_mean`, `tree_selected_reply_mate2` | `root_policy_gap`, `tree_continuation_search_min`, `root_policy_rank`, `tree_continuation_search_mean` |
| FIhsX · e6g5 | Базовый | `captured_piece`, `pinned_threat`, `check_evasions`, `checkers`, `heuristic_gap` | `captured_piece`, `heuristic_gap` |
| FIhsX · e6g5 | Первый этап | `la_mate3`, `la_gap`, `la_mate_reply_fraction`, `promotion`, `pinned_threat` | `la_gap` |
| FIhsX · e6g5 | Второй этап | `tree_continuation_search_min`, `root_policy_gap`, `tree_continuation_search_mean`, `tree_selected_reply_mate2`, `la_rank` | `root_policy_gap`, `tree_continuation_search_min`, `tree_continuation_search_mean` |
| FIhzg · e6c4 | Базовый | `captured_piece`, `check_evasions`, `checkers`, `pinned_threat`, `heuristic_gap` | `captured_piece`, `heuristic_gap` |
| FIhzg · e6c4 | Первый этап | `la_mate3`, `la_gap`, `la_mate_reply_fraction`, `promotion`, `pinned_threat` | `la_gap`, `la_mate_reply_fraction` |
| FIhzg · e6c4 | Второй этап | `tree_continuation_search_min`, `tree_continuation_search_mean`, `discovered_check`, `tree_selected_reply_mate2`, `pinned_threat` | `tree_continuation_search_min`, `tree_continuation_search_mean` |
| owK9Z · b6b3 | Базовый | `check_evasions`, `captured_piece`, `checkers`, `promotion`, `pinned_threat` | `pinned_threat`, `check_evasions` |
| owK9Z · b6b3 | Первый этап | `la_mate3`, `la_gap`, `la_mate_reply_fraction`, `pinned_threat`, `promotion` | `la_gap`, `pinned_threat` |
| owK9Z · b6b3 | Второй этап | `root_policy_gap`, `root_policy_rank`, `tree_selected_reply_mate2`, `discovered_check`, `tree_continuation_search_mean` | `root_policy_gap`, `root_policy_rank` |

![Пять условий LIME для каждого хода на втором этапе](second_stage_local.png)

В обозначениях таблицы `check_evasions` — число разрешённых ответов на шах (−1 для хода без шаха), `captured_piece` — код взятой фигуры (0 для хода без взятия). `la_gap` измеряет отставание кандидата от лучшего хода по оценке встроенного поиска. `la_mate3` показывает результат ограниченной проверки мата максимум в три хода (1 — доказан, 0 — опровергнут, −1 — исчерпан лимит поиска). `root_policy_gap` и `root_policy_rank` дают отставание по баллам и место хода в первом ранкере. `tree_continuation_search_min` и `tree_continuation_search_mean` дают минимальную и среднюю поисковые оценки нашего продолжения после рассмотренных ответов соперника.

## Как получены оценки

Для каждого из 15 сочетаний задачи и ранкера использован `LimeTabularExplainer` в режиме регрессии. Каждый из двух прогонов использует исходный ход и 4999 независимо сгенерированных строк. Фон взят из 256 отдельных обучающих позиций. База и первый этап получают все их 8062 легальных ходов, второй этап — 1259 ходов, прошедших предварительный отбор. Коды фигур, продвижение, трёхзначное доказательство мата и целочисленные признаки максимум с восемью уникальными значениями в фоне кодируются точным совпадением. Остальные числовые признаки разбиваются на квартили фона. Внутри интервала берётся значение из реальных обучающих строк с его эмпирической частотой. Благодаря этому число фигур, ходов или ответов у синтетического соседа остаётся целым. Локальная взвешенная гребневая регрессия использует все признаки. Для таблиц взяты пять самых крупных весов. Значения соседей по столбцам генерируются независимо. Это допускает сочетания признаков, которые невозможно получить из легальной шахматной позиции. [Документация LimeTabularExplainer](https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_tabular.LimeTabularExplainer)

Коэффициент R² оценивает, какую долю взвешенной вариации баллов CatBoost объясняет линейная модель из первого прогона на независимых соседях второго прогона. Исходная строка удалена из проверки. Число может быть отрицательным. Чем ниже R², тем осторожнее следует интерпретировать отдельные веса. Отдельно проверено предпочтение на легальных ходах исходной позиции. Для каждой альтернативы из шорт-листа проверялось, совпал ли знак разницы баллов между выбранным ходом и этой альтернативой у LIME и CatBoost. Равный балл CatBoost исключён, равный балл LIME при различных баллах CatBoost считается несовпадением. Доля совпавших признаков при смене seed показывает устойчивость первой пятёрки. Пять иллюстративных задач дают сравнение методов на конкретных позициях.

Для каждой пары сохранены исходный балл, оценка LIME, их абсолютная разница, R², seed и размер фона. Для каждого признака сохранены точное значение, локальное условие, коэффициент и ранг. [Качество аппроксимации](local_fit.csv) · [Все веса](local_values.csv) · [Сравнение пятёрок](shap_lime_comparison.csv) · [Сводка](summary.csv)

Расчёт выполнен с lime 0.2.0.1, scikit-learn 1.10.0 и CatBoost 1.2.8. Из каталога `solution` после подготовки матриц и таблицы локальных SHAP выполните `python interpretability/lime_analysis.py`.
