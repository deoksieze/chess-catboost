"""Explain the three frozen chess rankers on identical candidates using Tree SHAP."""

import argparse
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import Pool
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
LABEL = {"base": "Базовая модель", "s1": "Первый этап", "s2": "Второй этап"}
COLOR = {"base": "#416578", "s1": "#23665F", "s2": "#54418A"}
POSITIVE, NEGATIVE = "#176457", "#B24B36"


def ranked(values, names):
    """Rank by magnitude, breaking exact ties by feature name for repeatability."""
    return np.lexsort((np.asarray(names), -np.abs(values)))


def explain(bundle, names, matrix):
    """Explain a raw score and independently verify additivity on every move."""
    if list(bundle["names"]) != names or matrix.shape[1] != len(names):
        raise ValueError("Model and dataset feature order differ")
    model = bundle["model"]
    pool = Pool(matrix, thread_count=1)
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent",
                                   model_output="raw", feature_names=names)
    contributions = np.asarray(explainer.shap_values(pool), dtype=float)
    base_value = float(np.asarray(explainer.expected_value).item())
    if contributions.shape != matrix.shape or not np.isfinite(contributions).all():
        raise ValueError("Unexpected SHAP output")
    prediction = np.asarray(model.predict(pool, thread_count=1), dtype=float)
    reconstructed = base_value + contributions.sum(axis=1)
    np.testing.assert_allclose(reconstructed, prediction, rtol=1e-8, atol=1e-8)
    return contributions, base_value, prediction, np.abs(prediction - reconstructed).max()


def global_ranking(shap_values, names, position_weights, key):
    importance = position_weights @ np.abs(shap_values)
    order = ranked(importance, names)
    total = importance.sum()
    return [{"model": key, "rank": rank, "feature": names[j],
             "mean_abs_shap": importance[j], "share_abs_shap": importance[j] / total if total else 0.0}
            for rank, j in enumerate(order, 1)]


def feature_family(name, basic_names):
    if name in basic_names:
        return "position_move"
    for prefix, family in (("la_", "lookahead"), ("root_policy_", "first_stage_output"),
                           ("tree_", "selected_branches"), ("gr_", "piece_graph")):
        if name.startswith(prefix):
            return family
    return "immediate_replies"


def compare_rankings(first, second, magnitude):
    """Compare top features in their native spaces and ranks on the intersection."""
    a = first.set_index("feature")[magnitude].abs()
    b = second.set_index("feature")[magnitude].abs()
    shared = sorted(set(a.index) & set(b.index))
    k = min(5, len(a), len(b))
    left = set(a.nlargest(k).index)
    right = set(b.nlargest(k).index)
    # CSVs are already ordered using the same alphabetical tie break as ranked().
    matches = sorted(left & right)
    correlation = (spearmanr(a.loc[shared], b.loc[shared]).statistic
                   if len(shared) > 1 and a.loc[shared].nunique() > 1 and b.loc[shared].nunique() > 1
                   else float("nan"))
    return {"shared_feature_count": len(shared), "shared_abs_spearman": correlation,
            "k": k, "intersection_count": len(matches), "top_k_overlap": len(matches)/k,
            "top_k_jaccard": len(matches)/len(left | right), "top_k_intersection": "|".join(matches)}


def model_comparisons(global_df, local_df):
    rows = []
    for left, right in combinations(LABEL, 2):
        common = {"left_model": left, "right_model": right}
        g = compare_rankings(global_df[global_df.model == left], global_df[global_df.model == right],
                             "mean_abs_shap")
        rows.append(dict(common, scope="global", puzzle_id="", move="", **g))
        for (pid, uci), frame in local_df.groupby(["puzzle_id", "move"], sort=False):
            scores = compare_rankings(frame[frame.model == left], frame[frame.model == right], "shap_value")
            rows.append(dict(common, scope="local", puzzle_id=pid, move=uci, **scores))
    return pd.DataFrame(rows)


def plot_global(frame, n_positions, n_moves, output):
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 12))
    fig.subplots_adjust(left=.39, right=.95, top=.91, bottom=.07, hspace=.74)
    fig.suptitle("Какие признаки сильнее влияют на оценку хода", x=.055, y=.983,
                 ha="left", fontsize=17, weight="bold")
    fig.text(.055, .949, f"Тестовых позиций — {n_positions} · ходов в списках первого этапа — {n_moves}",
             fontsize=11, color="#3F4A4D")
    for ax, (key, label) in zip(axes, LABEL.items()):
        subset = frame[frame.model == key]
        top = subset.head(8).iloc[::-1]
        bars = ax.barh(top.feature, top.mean_abs_shap, color=COLOR[key], height=.64)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_xlim(0, top.mean_abs_shap.max() * 1.15)
        ax.set_title(f"{label} · {len(subset)} признаков", loc="left", weight="bold")
        ax.set_xlabel("Средний |SHAP|, единицы оценки модели")
        ax.tick_params(length=0, axis="y")
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def plot_local(frame, case, output):
    pid, uci = frame.iloc[0][["puzzle_id", "move"]]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 10.8))
    fig.subplots_adjust(left=.44, right=.94, top=.885, bottom=.075, hspace=.75)
    fig.suptitle(f"{pid} · {case.predicted_san} ({uci})", x=.055, y=.982,
                 ha="left", fontsize=18, weight="bold")
    fig.text(.055, .939, f"Эталон {case.target_san} · рейтинг задачи {case.rating}", fontsize=11)
    fig.text(.055, .915, "Зелёный вклад повышает оценку, красный понижает. Показаны 6 главных признаков.",
             color="#3F4A4D", fontsize=10)
    for ax, (key, label) in zip(axes, LABEL.items()):
        group = frame[frame.model == key]
        top = group.head(6).iloc[::-1]
        signs = np.where(top.shap_value >= 0, POSITIVE, NEGATIVE)
        shown = [f"{r.feature} = {r.feature_value:.3g}" for r in top.itertuples()]
        bars = ax.barh(shown, top.shap_value, color=signs, height=.60)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in top.shap_value], fontsize=9, padding=4)
        scale = max(top.shap_value.abs().max(), 1e-6)
        ax.set_xlim(min(0, top.shap_value.min()) - .19*scale, max(0, top.shap_value.max()) + .19*scale)
        ax.axvline(0, color="#62696A", linewidth=.7)
        ax.tick_params(length=0, axis="y")
        ax.spines[["top", "right", "left"]].set_visible(False)
        first = group.iloc[0]
        base_display = f"{round(first.base_value, 2) or 0:.2f}".replace(".", ",")
        score_display = f"{first.raw_score:+.2f}".replace(".", ",")
        ax.set_title(f"{label} · фон {base_display} · балл {score_display}",
                     loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("Вклад в оценку хода, SHAP")
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    course = joblib.load(args.model)
    bundles = {"base": joblib.load(args.baseline), "s1": course["root"], "s2": course}
    global_rows, natural_rows, local_rows, checks, gap_rows = [], [], [], [], []
    with np.load(args.data, allow_pickle=False) as data:
        gids, gmoves = data["global_puzzle_ids"].astype(str), data["global_moves"].astype(str)
        lids, lmoves = data["local_puzzle_ids"].astype(str), data["local_moves"].astype(str)
        shortlist_ids = data["local_shortlist_puzzle_ids"].astype(str)
        shortlist_moves = data["local_shortlist_moves"].astype(str)
        all_ids = data["all_global_puzzle_ids"].astype(str)
        all_moves = data["all_global_moves"].astype(str)
        positions, pos_indices, counts = np.unique(gids, return_inverse=True, return_counts=True)
        weights = 1.0 / (len(positions) * counts[pos_indices])
        all_positions, all_indices, all_counts = np.unique(all_ids, return_inverse=True, return_counts=True)
        all_weights = 1.0 / (len(all_positions) * all_counts[all_indices])
        global_keys = set(zip(gids, gmoves))
        shortlist_keys = list(zip(shortlist_ids, shortlist_moves))
        if (len(global_keys) != len(gids) or len(set(lids)) != len(lids) or not len(lids)
                or not np.array_equal(positions, all_positions)
                or not global_keys.issubset(zip(all_ids, all_moves))
                or not set(zip(lids, lmoves)).issubset(shortlist_keys)
                or len(shortlist_keys) != len(set(shortlist_keys))):
            raise ValueError("Invalid position and move identifiers")
        shortlist_phi, predictions = {}, {}
        for key, bundle in bundles.items():
            names = data[f"{key}_names"].tolist()
            x_global = data[f"{key}_global"]
            x_local = data[f"{key}_local"]
            x_shortlist = data[f"{key}_local_shortlist"]
            parts = [x_global, x_local, x_shortlist]
            if len(x_global) != len(gids) or len(x_local) != len(lids) or len(x_shortlist) != len(shortlist_ids):
                raise ValueError(f"{key} matrix row count differs from candidate list")
            if key != "s2":
                x_all = data[f"{key}_all_global"]
                if len(x_all) != len(all_ids):
                    raise ValueError(f"{key} n_rows differs from count of legal moves")
                parts.append(x_all)
            matrix = np.concatenate(parts).astype(np.float32, copy=False)
            phi, base_value, scores, epsilon = explain(bundle, names, matrix)
            start = len(gids) + len(lids)
            end = start + len(shortlist_ids)
            shortlist_phi[key], predictions[key] = phi[start:end], scores[start:end]
            global_rows.extend(global_ranking(phi[:len(gids)], names, weights, key))
            if key != "s2":
                natural_rows.extend(global_ranking(phi[end:], names, all_weights, key))
            checks.append(dict(model=key, n_features=len(names), n_positions=len(positions),
                               n_global_moves=len(gids), n_local_moves=len(lids), n_rows_checked=len(matrix),
                               base_value=base_value,
                               max_abs_additivity_error=epsilon, shap_version=shap.__version__))
            for i, (pid, uci) in enumerate(zip(lids, lmoves)):
                row = len(gids) + i
                for rank, j in enumerate(ranked(phi[row], names), 1):
                    local_rows.append(dict(model=key, puzzle_id=pid, move=uci, feature=names[j],
                                           feature_value=matrix[row, j], shap_value=phi[row, j],
                                           abs_rank=rank, base_value=base_value, raw_score=scores[row]))
        for pid, uci in zip(lids, lmoves):
            # The runner-up on the shortlist is a common alternative for all three explanations.
            idx = shortlist_keys.index((pid, uci))
            alternatives = np.flatnonzero((shortlist_ids == pid) & (shortlist_moves != uci))
            if not len(alternatives):
                continue
            runner = alternatives[np.argmax(predictions["s2"][alternatives])]
            if predictions["s2"][idx] < predictions["s2"][runner] - 1e-8:
                raise ValueError(f"{pid} local move was not the reranker's first choice")
            for key, bundle in bundles.items():
                difference = shortlist_phi[key][idx] - shortlist_phi[key][runner]
                margin = predictions[key][idx] - predictions[key][runner]
                np.testing.assert_allclose(difference.sum(), margin, rtol=1e-8, atol=1e-8)
                for rank, j in enumerate(ranked(difference, bundle["names"]), 1):
                    gap_rows.append(dict(model=key, puzzle_id=pid, move=uci, alternative=shortlist_moves[runner],
                                         score_margin=margin, abs_rank=rank, feature=bundle["names"][j],
                                         shap_difference=difference[j]))

    global_df, local_df = pd.DataFrame(global_rows), pd.DataFrame(local_rows)
    global_df["feature_family"] = [feature_family(name, bundles["base"]["names"]) for name in global_df.feature]
    global_df.to_csv(args.output / "global_ranks.csv", index=False)
    pd.DataFrame(natural_rows).to_csv(args.output / "all_legal_global_ranks.csv", index=False)
    local_df.to_csv(args.output / "local_values.csv", index=False)
    pd.DataFrame(checks).to_csv(args.output / "additivity.csv", index=False)
    model_comparisons(global_df, local_df).to_csv(args.output / "model_comparisons.csv", index=False)
    if gap_rows:
        pd.DataFrame(gap_rows).to_csv(args.output / "local_score_gaps.csv", index=False)
    plot_global(global_df, len(positions), len(gids), args.output / "global_importance.png")
    cases = pd.read_csv(args.data.with_name("local_cases.csv"), dtype={"puzzle_id": str}).set_index("puzzle_id")
    for pid, frame in local_df.groupby("puzzle_id", sort=False):
        case = cases.loc[pid]
        if case.predicted_uci != frame.iloc[0]["move"]:
            raise ValueError(f"{pid} local SHAP candidate and case metadata differ")
        plot_local(frame, case, args.output / f"local_{pid}.png")
    print(pd.DataFrame(checks).to_string(index=False), flush=True)


if __name__ == "__main__":
    work = ROOT / "artifacts/interpretability"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=work / "matrices.npz")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/board_tuning/course_model.joblib")
    parser.add_argument("--baseline", type=Path, default=work / "baseline.joblib")
    parser.add_argument("--output", type=Path, default=work / "shap")
    main(parser.parse_args())
