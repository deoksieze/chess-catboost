"""Explain three CatBoost rankers on the same position/move pairs with tabular LIME."""

import argparse
import csv
import hashlib
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from lime.discretize import QuartileDiscretizer
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"base": "Базовый", "s1": "Первый этап", "s2": "Второй этап"}
K = 5


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def case_seed(model_id, puzzle_id, uci, repeat):
    data = f"chess-lime-v1/{model_id}/{puzzle_id}/{uci}/{repeat}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big")


def categorical_indices(background, names):
    # Piece codes and binary/low-cardinality integer chess relations use exact
    # matches. Other numerical features use the training sample's quartiles.
    result = []
    for i, name in enumerate(names):
        values = np.unique(background[:, i])
        if name in {"piece", "captured_piece", "promotion", "la_mate3"} or (
            len(values) <= 8 and np.all(values == np.round(values))
        ):
            result.append(i)
    return result


def by_weight(names, values):
    return sorted(range(len(names)), key=lambda i: (-abs(values[i]), names[i]))


class EmpiricalQuartiles(QuartileDiscretizer):
    """Keep LIME's quartile rules and draw observed values within each interval."""

    def __init__(self, background, categorical, names, rng):
        super().__init__(background, categorical, names, random_state=rng)
        bins = self.discretize(background)
        self.observed = {
            i: {index: background[bins[:, i] == index, i] for index in np.unique(bins[:, i])}
            for i in self.to_discretize
        }

    def get_undiscretize_values(self, feature, values):
        restored = np.empty(values.shape, dtype=float)
        for index in np.unique(values):
            mask = values == index
            restored[mask] = self.random_state.choice(self.observed[feature][index], size=mask.sum())
        return restored


def fit_local(background, names, categorical, sample, model, seed, samples, validation=None):
    rng = np.random.RandomState(seed)
    explainer = LimeTabularExplainer(
        background, feature_names=names, categorical_features=categorical,
        mode="regression", discretize_continuous=True,
        discretizer=EmpiricalQuartiles(background, categorical, names, rng),
        feature_selection="none", random_state=rng,
    )
    holdout_r2 = None

    def predict(rows):
        nonlocal holdout_r2
        scores = np.asarray(model.predict(rows, thread_count=1), dtype=float).reshape(-1)
        if validation is not None:
            # LIME's discretized representation = matches to this exact instance.
            # Its first row is the original point in every independent run.
            matches = explainer.discretizer.discretize(rows[1:]) == explainer.discretizer.discretize(sample)
            distance = np.sqrt((~matches).sum(axis=1))
            intercept, coefficients = validation
            weighted_scores = intercept + matches @ coefficients
            holdout_r2 = r2_score(scores[1:], weighted_scores, sample_weight=explainer.base.kernel_fn(distance))
        return scores

    result = explainer.explain_instance(
        sample, predict, num_features=len(names), num_samples=samples, distance_metric="euclidean",
    )
    # In lime 0.2.0.1 regression, key 1 is the positive orientation of the
    # raw model output; key 0 contains the sign-flipped mirror explanation.
    weights = np.zeros(len(names))
    for index, coefficient in result.as_map()[1]:
        weights[index] = coefficient
    intercept = float(result.intercept[1])
    local_score = float(np.asarray(result.local_pred).item())
    if not np.isclose(intercept + weights.sum(), local_score, atol=1e-8):
        raise ValueError("LIME coefficients do not reconstruct its prediction.")
    conditions = dict(
        (index, label)
        for (index, _), (label, _) in zip(result.as_map()[1], result.as_list(), strict=True)
    )
    return weights, intercept, local_score, float(result.score), conditions, holdout_r2, explainer.discretizer


def explain(args):
    bundle = joblib.load(args.model)
    baseline = joblib.load(args.data / "baseline.joblib")
    models = {"s1": bundle["root"], "s2": bundle, "base": baseline}
    feature_rows, fit_rows = [], []
    with np.load(args.data / "matrices.npz", allow_pickle=False) as archive:
        ids = archive["local_puzzle_ids"].astype(str)
        moves = archive["local_moves"].astype(str)
        shortlist_ids = archive["local_shortlist_puzzle_ids"].astype(str)
        shortlist_moves = archive["local_shortlist_moves"].astype(str)
        if len(set(zip(ids, moves, strict=True))) != len(ids):
            raise ValueError("Local case keys must be unique.")
        for model_id in LABELS:
            model = models[model_id]["model"]
            names = archive[f"{model_id}_names"].astype(str).tolist()
            if names != list(models[model_id]["names"]) or len(set(names)) != len(names):
                raise ValueError(f"{model_id}: feature names differ from the fitted model.")
            background = archive[f"{model_id}_background"].astype(float)
            background_ids = archive["s2_training_puzzle_ids" if model_id == "s2" else "s1_training_puzzle_ids"]
            local = archive[f"{model_id}_local"].astype(float)
            shortlist = archive[f"{model_id}_local_shortlist"].astype(float)
            if (len(background) != len(background_ids) or len(background) < 10
                    or set(ids) & set(background_ids) or local.shape != (len(ids), len(names))
                    or background.shape[1] != len(names) or not np.isfinite(background).all()
                    or not np.isfinite(local).all()):
                raise ValueError(f"{model_id}: invalid background or local matrix.")
            categorical = categorical_indices(background, names)
            predictions = model.predict(local, thread_count=1)
            for puzzle, move, row, raw in zip(ids, moves, local, predictions, strict=True):
                key = {"model": model_id, "puzzle_id": puzzle, "move": move}
                seeds = [case_seed(model_id, puzzle, move, repeat) for repeat in range(2)]
                main = fit_local(background, names, categorical, row, model, seeds[0], args.samples)
                weights, intercept, estimate, train_r2, conditions, _, bins = main
                repeated = fit_local(
                    background, names, categorical, row, model, seeds[1], args.samples,
                    validation=(intercept, weights),
                )
                order = by_weight(names, weights)
                repeat_order = by_weight(names, repeated[0])
                common = len(set(order[:K]) & set(repeat_order[:K]))
                # Out-of-sample fidelity on the other real shortlisted moves
                # from the same board. Each is compared to the explained move.
                alternatives = shortlist[(shortlist_ids == puzzle) & (shortlist_moves != move)]
                agreeing = comparable = tied = 0
                if len(alternatives):
                    alt_scores = model.predict(alternatives, thread_count=1)
                    same_bins = bins.discretize(alternatives) == bins.discretize(row)
                    surrogate_gaps = estimate - (intercept + same_bins @ weights)
                    raw_gaps = raw - alt_scores
                    active = ~np.isclose(raw_gaps, 0, atol=1e-8, rtol=0)
                    comparable = int(active.sum())
                    ties = np.isclose(surrogate_gaps, 0, atol=1e-8, rtol=0)
                    tied = int(np.sum(ties & active))
                    agreeing = int(np.sum((np.sign(surrogate_gaps) == np.sign(raw_gaps)) & active & ~ties))
                for rank, i in enumerate(order, 1):
                    feature_rows.append({
                        **key, "feature": names[i], "feature_value": row[i],
                        "condition": conditions[i], "categorical": int(i in categorical),
                        "lime_weight": weights[i], "abs_rank": rank,
                    })
                fit_rows.append({
                    **key, "raw_score": raw, "lime_score": estimate, "intercept": intercept,
                    "abs_point_error": abs(estimate - raw), "neighborhood_train_r2": train_r2,
                    "neighborhood_holdout_r2": repeated[5], "repeat_common_top5": common,
                    "repeat_overlap_at_5": common / K, "background_rows": len(background),
                    "background_positions": len(set(background_ids)),
                    "samples_per_seed": args.samples, "seed": seeds[0], "repeat_seed": seeds[1],
                    "real_pairs_agree": agreeing, "real_pairs_compared": comparable, "real_lime_ties": tied,
                    "unseen_categorical": " ".join(
                        names[i] for i in categorical if not np.any(background[:, i] == row[i])
                    ),
                })
    write_rows(args.output / "local_values.csv", feature_rows)
    write_rows(args.output / "local_fit.csv", fit_rows)


def group(rows):
    result = {}
    for row in rows:
        key = (row["model"], row["puzzle_id"], row["move"])
        features = result.setdefault(key, {})
        if row["feature"] in features:
            raise ValueError(f"Duplicate feature {row['feature']} for {key}")
        features[row["feature"]] = row
    return result


def compare(args):
    shap = group(read_rows(args.shap / "local_values.csv"))
    lime = group(read_rows(args.output / "local_values.csv"))
    fits = read_rows(args.output / "local_fit.csv")
    if set(shap) != set(lime):
        raise ValueError("SHAP and LIME are not evaluated on identical cases.")
    comparison = []
    for fit in fits:
        key = (fit["model"], fit["puzzle_id"], fit["move"])
        if set(shap[key]) != set(lime[key]):
            raise ValueError(f"SHAP and LIME feature sets differ for {key}.")
        for name, row in shap[key].items():
            if not np.isclose(float(row["feature_value"]), float(lime[key][name]["feature_value"]),
                              rtol=1e-6, atol=1e-8):
                raise ValueError(f"SHAP and LIME inputs differ for {key}, {name}.")
        shap_first = next(iter(shap[key].values()))
        if not np.isclose(float(fit["raw_score"]), float(shap_first["raw_score"]), atol=1e-6):
            raise ValueError(f"SHAP and LIME explain different model scores for {key}.")
        s_values = {name: float(row["shap_value"]) for name, row in shap[key].items()}
        l_values = {name: float(row["lime_weight"]) for name, row in lime[key].items()}
        s_top = sorted(s_values, key=lambda n: (-abs(s_values[n]), n))[:K]
        l_top = sorted(l_values, key=lambda n: (-abs(l_values[n]), n))[:K]
        common = set(s_top) & set(l_top)
        same_sign = sum(np.sign(s_values[n]) == np.sign(l_values[n]) for n in common)
        size = len(common)
        comparison.append({
            **{name: fit[name] for name in ("model", "puzzle_id", "move")}, "top_k": K,
            "shap_top5": " ".join(s_top), "lime_top5": " ".join(l_top),
            "common_features": " ".join(n for n in s_top if n in common),
            "common_count": size, "overlap_at_5": size / K, "jaccard": size / (2 * K - size),
            "common_same_sign": int(same_sign),
            "common_sign_agreement": same_sign / size if size else "",
            **{name: float(fit[name]) for name in
               ("neighborhood_holdout_r2", "repeat_overlap_at_5", "abs_point_error")},
            **{name: int(fit[name]) for name in ("real_pairs_agree", "real_pairs_compared", "real_lime_ties")},
        })
    write_rows(args.output / "shap_lime_comparison.csv", comparison)

    aggregates = []
    for model_id in LABELS:
        subset = [r for r in comparison if r["model"] == model_id]
        common = sum(r["common_count"] for r in subset)
        same_sign = sum(r["common_same_sign"] for r in subset)
        aggregates.append({
            "model": model_id, "cases": len(subset), "common_total": common,
            "possible_total": K * len(subset), "common_same_sign_total": same_sign,
            "common_sign_agreement_pooled": same_sign / common if common else "",
            **{name: sum(r[name] for r in subset)
               for name in ("real_pairs_agree", "real_pairs_compared", "real_lime_ties")},
            **{f"mean_{name}": float(np.mean([r[name] for r in subset]))
               for name in ("overlap_at_5", "jaccard", "neighborhood_holdout_r2",
                            "repeat_overlap_at_5", "abs_point_error")},
        })
    write_rows(args.output / "summary.csv", aggregates)
    plot_agreement(comparison, args.output / "agreement.png")
    plot_second_stage(lime, args.output / "second_stage_local.png")
    make_report(args.output, comparison, aggregates, fits)


def plot_agreement(rows, path):
    cases = list(dict.fromkeys((r["puzzle_id"], r["move"]) for r in rows))
    records = {(r["model"], r["puzzle_id"], r["move"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    for ax, metric, title, low, high in [
        (axes[0], "common_count", "Общих признаков в топ-5", 0, K),
        (axes[1], "neighborhood_holdout_r2", "R² на новых соседях LIME", 0, 1),
    ]:
        matrix = np.array([[records[(m, *case)][metric] for m in LABELS] for case in cases])
        ax.imshow(matrix, vmin=low, vmax=high, cmap="Blues", aspect="auto")
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xticks(range(len(LABELS)), LABELS.values(), fontsize=9)
        ax.set_yticks(range(len(cases)), [f"{p} · {u}" for p, u in cases], fontsize=9)
        ax.tick_params(length=0)
        for (i, j), val in np.ndenumerate(matrix):
            label = str(int(val)) if metric == "common_count" else f"{val:.2f}"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if val > high * 0.55 else "#192731")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_second_stage(data, path):
    cases = [(key, features) for key, features in data.items() if key[0] == "s2"]
    fig, axes = plt.subplots(len(cases), 1, figsize=(9, 2.45 * len(cases)), sharex=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, ((_, puzzle, move), features) in zip(axes, cases, strict=True):
        top = sorted(features.values(), key=lambda row: int(row["abs_rank"]))[:K][::-1]
        weights = [float(row["lime_weight"]) for row in top]
        ax.barh(range(K), weights, color=["#167166" if w > 0 else "#bd593c" for w in weights])
        ax.axvline(0, color="#253741", linewidth=0.8)
        ax.set_yticks(range(K), [r["condition"] for r in top], fontsize=9)
        ax.set_title(f"{puzzle} · {move}", loc="left", fontsize=11)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
    axes[-1].set_xlabel("Вес условия в локальной модели, баллы второго ранкера")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_report(out, comparisons, aggregates, fits):
    number = lambda x: f"{x:.2f}".replace(".", ",")
    backgrounds = {row["model"]: int(row["background_rows"]) for row in fits}
    lines = [
        "# Локальные объяснения LIME и сравнение с SHAP", "",
        "На одних и тех же пяти задачах разобран ход, который выбрала двухэтапная система. "
        "Для каждого хода LIME предсказывает собственный исходный балл соответствующего CatBoost. "
        "Эти баллы используются для ранжирования ходов одной позиции.", "",
        "| Модель | Общих признаков из 25 | Средний Jaccard | Совпал знак среди общих "
        "| R² на новых соседях, среднее | Сохранилось в топ-5 при смене seed | "
        "Совпало предпочтение на реальных альтернативах |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {LABELS[row['model']]} | {row['common_total']}/{row['possible_total']} "
            f"| {number(row['mean_jaccard'])} | {row['common_same_sign_total']}/{row['common_total']} "
            f"| {number(row['mean_neighborhood_holdout_r2'])} "
            f"| {100 * row['mean_repeat_overlap_at_5']:.0f}% "
            f"| {row['real_pairs_agree']}/{row['real_pairs_compared']} |"
        )
    second_stage = [row for row in comparisons if row["model"] == "s2"]
    best_count = max(row["common_count"] for row in second_stage)
    tied_cases = ", ".join(f"`{row['puzzle_id']} / {row['move']}`" for row in second_stage
                          if row["common_count"] == best_count)
    weakest_fit = min(second_stage, key=lambda row: row["neighborhood_holdout_r2"])
    lines += [
        "", f"Максимальное совпадение у второго ранкера составило {best_count} признака из пяти "
        f"на примерах {tied_cases}. Самое низкое R² на новых соседях у задачи "
        f"`{weakest_fit['puzzle_id']}` на ходе `{weakest_fit['move']}` "
        f"({number(weakest_fit['neighborhood_holdout_r2'])}). Для неё локальная регрессия "
        f"воспроизвела {weakest_fit['real_pairs_agree']} из {weakest_fit['real_pairs_compared']} "
        "предпочтений ранкера на реальных ходах исходной позиции. "
        "[Позиции, варианты Lichess и предсказанные ходы](../local_cases.csv)",
        "", "Пятёрки упорядочены по абсолютному вкладу SHAP или абсолютному коэффициенту LIME. "
        "Overlap@5 равен числу общих признаков, делённому на пять. Jaccard делит размер пересечения "
        "на размер объединения. Совпадение знака посчитано только для признаков в обеих пятёрках. "
        "SHAP отсчитывает вклад от ожидаемого балла дерева. В LIME положительный коэффициент "
        "показывает, что совпадение значения или интервала с анализируемым ходом повышает "
        "балл локальной регрессии. У методов разные точки отсчёта.", "",
        "![Согласие SHAP и LIME по каждой позиции](agreement.png)", "",
        "## Какие признаки выделила каждая модель", "",
        "| Задача и ход | Модель | Топ-5 LIME | Общие с SHAP |", "|---|---|---|---|",
    ]
    for row in sorted(comparisons, key=lambda r: (r["puzzle_id"], list(LABELS).index(r["model"]))):
        terms = lambda text: ", ".join(f"`{term}`" for term in text.split()) or "—"
        lines.append(f"| {row['puzzle_id']} · {row['move']} | {LABELS[row['model']]} "
                     f"| {terms(row['lime_top5'])} | {terms(row['common_features'])} |")
    lines += [
        "", "![Пять условий LIME для каждого хода на втором этапе](second_stage_local.png)",
        "", "В обозначениях таблицы `check_evasions` — число разрешённых ответов на шах "
        "(−1 для хода без шаха), `captured_piece` — код взятой фигуры (0 для хода без взятия). "
        "`la_gap` измеряет отставание кандидата от лучшего хода по оценке встроенного поиска. "
        "`la_mate3` показывает результат ограниченной проверки мата максимум в три хода "
        "(1 — доказан, 0 — опровергнут, −1 — исчерпан лимит поиска). "
        "`root_policy_gap` и `root_policy_rank` дают отставание по баллам и место хода "
        "в первом ранкере. `tree_continuation_search_min` и `tree_continuation_search_mean` "
        "дают минимальную и среднюю поисковые оценки нашего продолжения после рассмотренных ответов соперника.",
        "", "## Как получены оценки", "",
        f"Для каждого из 15 сочетаний задачи и ранкера использован `LimeTabularExplainer` в режиме "
        f"регрессии. Каждый из двух прогонов использует исходный ход и "
        f"{int(fits[0]['samples_per_seed']) - 1} независимо сгенерированных строк. "
        f"Фон взят из {fits[0]['background_positions']} отдельных обучающих позиций. "
        f"База и первый этап получают все их {backgrounds['base']} легальных ходов, "
        f"второй этап — {backgrounds['s2']} ходов, прошедших предварительный отбор. "
        "Коды фигур, продвижение, трёхзначное доказательство мата и целочисленные "
        "признаки максимум с восемью уникальными значениями в фоне кодируются точным совпадением. "
        "Остальные числовые признаки разбиваются на квартили фона. Внутри интервала берётся "
        "значение из реальных обучающих строк с его эмпирической частотой. Благодаря этому "
        "число фигур, ходов или ответов у синтетического соседа остаётся целым. Локальная взвешенная "
        "гребневая регрессия использует все признаки. Для таблиц взяты пять самых крупных весов. "
        "Значения соседей по столбцам генерируются независимо. Это допускает сочетания признаков, "
        "которые невозможно получить из легальной шахматной позиции. "
        "[Документация LimeTabularExplainer](https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_tabular.LimeTabularExplainer)",
        "", "Коэффициент R² оценивает, какую долю взвешенной вариации баллов CatBoost объясняет "
        "линейная модель из первого прогона на независимых соседях второго прогона. "
        "Исходная строка удалена из проверки. Число может быть отрицательным. "
        "Чем ниже R², тем осторожнее следует интерпретировать отдельные веса. "
        "Отдельно проверено предпочтение на легальных ходах исходной позиции. Для каждой "
        "альтернативы из шорт-листа проверялось, совпал ли знак разницы баллов между выбранным ходом "
        "и этой альтернативой у LIME и CatBoost. Равный балл CatBoost исключён, равный балл LIME "
        "при различных баллах CatBoost считается несовпадением. "
        "Доля совпавших признаков при смене seed показывает устойчивость первой пятёрки. "
        "Пять иллюстративных задач дают сравнение методов на конкретных позициях.", "",
        "Для каждой пары сохранены исходный балл, оценка LIME, их абсолютная разница, R², "
        "seed и размер фона. Для каждого признака сохранены точное значение, локальное условие, "
        "коэффициент и ранг. [Качество аппроксимации](local_fit.csv) · [Все веса](local_values.csv) · "
        "[Сравнение пятёрок](shap_lime_comparison.csv) · [Сводка](summary.csv)", "",
        f"Расчёт выполнен с lime {version('lime')}, scikit-learn {version('scikit-learn')} "
        f"и CatBoost {version('catboost')}. Из каталога `solution` после подготовки матриц "
        "и таблицы локальных SHAP выполните `python interpretability/lime_analysis.py`.", "",
    ]
    (out / "LIME.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/interpretability")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/board_tuning/course_model.joblib")
    parser.add_argument("--shap", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--phase", choices=("all", "explain", "compare"), default="all")
    args = parser.parse_args()
    args.output = args.output or args.data / "lime"
    args.shap = args.shap or args.data / "shap"
    if args.samples < 100:
        parser.error("--samples must be at least 100")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase in {"all", "explain"}:
        explain(args)
    if args.phase in {"all", "compare"}:
        compare(args)


if __name__ == "__main__":
    main()
