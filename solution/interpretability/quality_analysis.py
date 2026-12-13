"""Summarise the frozen fresh test and locate the first failure in every unsolved line."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from statistics import median

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy_tree import stage1_candidates, stage1_scores
from predict import Predictor


MATERIAL = {'fork', 'pin', 'skewer', 'hangingPiece', 'trappedPiece', 'capturingDefender'}
THEME_LABELS = {'mate': 'Мат', 'material': 'Материальные тактики', 'endgame': 'Эндшпиль',
                'other': 'Вне трёх групп'}
BINS = {
    'rating': ([1200, 1600, 2000, 2400], ['<1200', '1200–1599', '1600–1999', '2000–2399', '≥2400']),
    'solver_moves': ([2, 3, 4, 5], ['1', '2', '3', '4', '≥5']),
    'popularity': ([80, 90, 95], ['<80', '80–89', '90–94', '≥95']),
    'nb_plays': ([100, 500, 2000], ['<100', '100–499', '500–1999', '≥2000']),
}
GROUP_TITLES = {'overall': 'Вся выборка', 'theme': 'Тема', 'mate_length_tag': 'Метка длины мата',
                'rating': 'Рейтинг задачи', 'solver_moves': 'Ходов решающего по эталону',
                'popularity': 'Популярность', 'nb_plays': 'Число попыток'}
INPUTS = {'sample': 'data/board_tuning/fresh.csv',
          'raw': 'data/board_tuning/source-46172596-fresh-25x100.csv.gz',
          'predictions': 'artifacts/board_tuning/eval_continuation/fresh_first.csv',
          'lines': 'artifacts/board_tuning/eval_continuation/fresh_lines_outcomes.csv',
          'stage1': 'artifacts/board_tuning/fresh_ablation/predictions.csv',
          'model': 'artifacts/board_tuning/course_model.joblib'}


def indexed(path, key='puzzle_id'):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {key} in {path}')
    return result


def accepted(board, played, expected):
    if played == expected:
        return True
    board = board.copy(stack=False)
    board.push_uci(played)
    return board.is_checkmate()


def first_failure(row, model):
    """Use recorded ranks at the root and replay the line only if the first move passed."""
    board = chess.Board(row['fen'])
    line = row['solution'].split()
    for ply in range(0, len(line), 2):
        expected = line[ply]
        if ply == 0:
            played = row['root_played_uci']
            target_rank = row['root_target_final_rank']
            stage1_rank = row['root_target_stage1_rank']
        else:
            ranking = model.ranked_moves(board.fen())
            played = ranking[0]
            target_rank = ranking.index(expected) + 1
        if played != expected:
            if accepted(board, played, expected):
                break
            if ply:
                policy = model.bundle['root']
                candidates = stage1_candidates(board, policy)
                order = np.argsort(-stage1_scores(candidates, policy), kind='stable')
                stage1_rank = [candidates[i][0] for i in order].index(expected) + 1
            k = model.bundle['k']
            if (stage1_rank <= k) != (target_rank <= k) or (stage1_rank > k and stage1_rank != target_rank):
                raise ValueError(f'Shortlist rank inconsistency for {row["puzzle_id"]}')
            return {'error_type': ('later' if ply else 'root') + ('_shortlist' if stage1_rank > k else '_rerank'),
                    'failure_solver_move': ply // 2 + 1, 'failure_fen': board.fen(),
                    'failure_target_uci': expected, 'failure_played_uci': played,
                    'failure_target_san': board.san(chess.Move.from_uci(expected)),
                    'failure_played_san': board.san(chess.Move.from_uci(played)),
                    'failure_target_stage1_rank': stage1_rank, 'failure_target_final_rank': target_rank,
                    'failure_legal_moves': board.legal_moves.count(), 'prefix_uci': ' '.join(line[:ply]),
                    'reference_from_failure_san': board.variation_san(map(chess.Move.from_uci, line[ply:]))}
        board.push_uci(expected)
        if ply + 1 < len(line):
            board.push_uci(line[ply + 1])
    raise ValueError(f'Archived failure was not reproduced for {row["puzzle_id"]}')


def load_records(paths):
    sample = indexed(paths['sample'])
    raw = indexed(paths['raw'], 'PuzzleId')
    first, lines, stage1 = (indexed(paths[k]) for k in ('predictions', 'lines', 'stage1'))
    if not sample.keys() <= raw.keys() or any(sample.keys() != data.keys() for data in (first, lines, stage1)):
        raise ValueError('Puzzle IDs do not agree across sources')
    records, errors = [], []
    with Predictor(paths['model']) as model:
        k = model.bundle['k']
        for pid, row in sample.items():
            r, p, l, s = raw[pid], first[pid], lines[pid], stage1[pid]
            board = chess.Board(r['FEN'])
            moves = r['Moves'].split()
            board.push_uci(moves[0])
            if (row['split'] != 'test' or row['game_id'] != r['GameId'][:8]
                    or board.fen() != row['fen'] or row['solution'].split() != moves[1:]
                    or row['target'] != moves[1]
                    or any((row['fen'], row['target']) != (x['fen'], x['target']) for x in (p, s))
                    or any(int(row[a]) != int(r[b]) for a, b in [('rating', 'Rating'), ('nb_plays', 'NbPlays'), ('popularity', 'Popularity')])):
                raise ValueError(f'Data or position mismatch for {pid}')
            length = len(moves) // 2
            hit, solved = int(p['new_accepted']), int(l['new'])
            final_rank, stage1_rank = int(p['new_rank']), int(s['stage1_rank'])
            legal = board.legal_moves.count()
            if (not 1 <= stage1_rank <= legal or not 1 <= final_rank <= legal
                    or hit not in (0, 1) or solved not in (0, 1) or solved > hit
                    or hit != accepted(board, p['new_first'], row['target'])
                    or length != int(l['solver_moves']) or (stage1_rank <= k) != (final_rank <= k)
                    or (final_rank == 1) != (p['new_first'] == row['target'])
                    or (stage1_rank == 1) != (s['stage1_first'] == row['target'])
                    or int(s['stage1_accepted']) != accepted(board, s['stage1_first'], row['target'])
                    or (final_rank > k and final_rank != stage1_rank)):
                raise ValueError(f'Prediction or rank mismatch for {pid}')
            tags = set(r['Themes'].split())
            mate = 'mate' in tags or any(t.startswith('mateIn') for t in tags)
            material = bool(tags & MATERIAL) and not mate
            endgame = 'endgame' in tags or any(t.endswith('Endgame') for t in tags)
            families = [n for n, present in [('mate', mate), ('material', material), ('endgame', endgame)] if present]
            record = {'puzzle_id': pid, 'themes': r['Themes'], 'theme_groups': ' '.join(families or ['other']),
                      'rating': int(row['rating']), 'solver_moves': length, 'solution_plies': len(moves) - 1,
                      'popularity': int(row['popularity']), 'nb_plays': int(row['nb_plays']),
                      'fen': row['fen'], 'solution': row['solution'], 'root_target_uci': row['target'],
                      'root_played_uci': p['new_first'], 'root_stage1_played_uci': s['stage1_first'],
                      'root_target_stage1_rank': stage1_rank, 'root_target_final_rank': final_rank,
                      'root_stage1_accepted': int(s['stage1_accepted']), 'root_accepted': hit, 'line_solved': solved}
            records.append(record)
            if not solved:
                errors.append({**record, **first_failure(record, model)})
    return records, errors


def wilson(hits, n):
    """Two-sided 95% Wilson score interval for a task-level success proportion."""
    z = 1.959963984540054
    p = hits / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    delta = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0, center - delta), min(1, center + delta)


def group_metrics(dimension, group, rows):
    result = {'dimension': dimension, 'group': group, 'n': len(rows)}
    for metric, field in [('first', 'root_accepted'), ('line', 'line_solved')]:
        hits = sum(r[field] for r in rows)
        low, high = wilson(hits, len(rows))
        result.update({metric + '_hits': hits, metric + '_accuracy': hits / len(rows),
                       metric + '_ci95_low': low, metric + '_ci95_high': high})
    return result


def make_groups(records):
    groups = [group_metrics('overall', 'Все задачи', records)]
    for key, name in THEME_LABELS.items():
        groups.append(group_metrics('theme', name, [r for r in records if key in r['theme_groups'].split()]))
    # The mateIn5 tag includes mates in five or more moves.
    for label, tags in [('Мат в 1', {'mateIn1'}), ('Мат в 2', {'mateIn2'}), ('Мат в 3 и более', {'mateIn3', 'mateIn4', 'mateIn5'})]:
        groups.append(group_metrics('mate_length_tag', label, [r for r in records if set(r['themes'].split()) & tags]))
    for dimension, (bounds, labels) in BINS.items():
        bins = [[] for _ in labels]
        for row in records:
            bins[bisect_right(bounds, row[dimension])].append(row)
        groups.extend(group_metrics(dimension, label, rows) for label, rows in zip(labels, bins))
    return groups


def select_examples(errors):
    # A typical rating per stage/timing cell, plus two difficult-to-diagnose extremes.
    selected = []
    for stage in ['root', 'later']:
        for low, high in [(6, math.inf), (2, 5), (1, 1)]:
            pool = [r for r in errors if r['error_type'].startswith(stage) and low <= r['failure_target_stage1_rank'] <= high]
            if pool:
                mid = median(r['rating'] for r in pool)
                selected.append(min(pool, key=lambda r: (abs(r['rating'] - mid), r['puzzle_id'])))
    for feature in ['failure_target_final_rank', 'failure_solver_move']:
        unused = [r for r in errors if r not in selected]
        selected.append(min(unused, key=lambda r: (-r[feature], r['puzzle_id'])))
    return selected


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot_groups(path, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), layout='constrained')
    dimensions = ['theme', 'mate_length_tag', 'rating', 'solver_moves', 'popularity', 'nb_plays']
    handles = []
    for ax, dim in zip(axes.flat, dimensions):
        subset = [r for r in groups if r['dimension'] == dim]
        y = np.arange(len(subset))
        for metric, color, marker, offset, title in [('first', '#007476', 'o', -.10, 'Первый ход'),
                                                      ('line', '#9c3d20', 'D', .10, 'Полная линия')]:
            values = np.array([r[metric + '_accuracy'] for r in subset])
            low = [r[metric + '_ci95_low'] for r in subset]
            high = [r[metric + '_ci95_high'] for r in subset]
            # Floating-point roundoff can put a bound ~1e-16 below a perfect score.
            span = np.maximum(0, np.stack((values - low, high - values)))
            points = ax.errorbar(values, y + offset, xerr=span, fmt=marker, color=color,
                                 linewidth=1.5, markersize=5, capsize=2, label=title)
            if dim == dimensions[0]:
                handles.append(points)
        ax.set_title(GROUP_TITLES[dim], loc='left', fontweight='bold', fontsize=13)
        ax.set_yticks(y, [f"{r['group']}  ({r['n']})" for r in subset], fontsize=9)
        ax.set_ylim(len(y) - .55, -.5)
        ax.set_xlim(-.02, 1.03)
        ax.set_xticks(np.arange(0, 1.01, .25))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis='x', color='#d9dfdf', alpha=.9)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle('Точность на отложенных задачах Lichess', fontsize=18, fontweight='bold')
    fig.legend(handles=handles, loc='outside lower center', ncols=2, frameon=False, fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def pct(number):
    return f'{100 * number:.1f}'.replace('.', ',') + '%'


def rates(row, metric):
    return (f"{row[metric + '_hits']}/{row['n']} · {pct(row[metric + '_accuracy'])} "
            f"[{pct(row[metric + '_ci95_low'])}–{pct(row[metric + '_ci95_high'])}]")


def write_report(out, records, errors, groups, examples):
    overall = groups[0]
    counts = Counter(r['error_type'] for r in errors)
    failed_early = sum(not r['root_accepted'] for r in errors)
    failed_late = len(errors) - failed_early
    first_exact = sum(r['root_target_final_rank'] == 1 for r in records)
    lines = ['# Где модель справляется и где обрывается решение', '',
        f"Двухэтапная модель зачла первый ход в **{overall['first_hits']} из {overall['n']}** задач ({pct(overall['first_accuracy'])}) и решила опубликованную линию в **{overall['line_hits']}** ({pct(overall['line_accuracy'])}). Из {len(errors)} незакрытых линий {failed_early} оборвались на первом ходе и {failed_late} после правильного начала.", '',
        f"Единица подсчёта — задача из дополнительной отложенной выборки Lichess `fresh`. Засчитывается ход из эталона или немедленный мат. Эталон на первом ходу совпал точно в {first_exact} случаях, ещё {overall['first_hits'] - first_exact} первых ходов дали альтернативный мат. Для полной линии модель ходит за решающую сторону на каждом её ходу, а за защиту воспроизводятся ходы из публикации. Проверка мата при всех ответах защиты вынесена в отдельный тест проекта.", '',
        '## Качество по группам', '',
        'В использованном снимке у задачи нет даты создания или отдельных дат попыток. Порядок строк, ID партии и дата выгрузки не дают хронологию решений. Поэтому вместо периодов сравниваем группы по наблюдаемым характеристикам задачи. `Popularity` — взвешенная оценка голосов от −100 до 100. `NbPlays` — записанное число сыгранных попыток, без разделения по игрокам и датам. [Описание данных Lichess](https://database.lichess.org/#puzzles)', '',
        'Для группы «Мат» берём метки `mate` и `mateIn…`. У задач на материальные тактики требуем один из шести мотивов и исключаем матовые позиции. Это воспроизводимый срез по меткам, и часть других способов выиграть материал в него не входит. В срез вошли вилка (`fork`), связка (`pin`), сквозной удар (`skewer`), незащищённая фигура (`hangingPiece`), ловля фигуры (`trappedPiece`), взятие защитника (`capturingDefender`). Эндшпиль определяем по метке `endgame` или метке с окончанием `Endgame`. Эндшпиль может сочетаться с матом или материальной тактикой. «Вне трёх групп» означает отсутствие всех трёх признаков. [Словарь тем Lichess](https://lichess.org/training/themes)', '',
        'Рейтинг характеризует сложность задачи на Lichess. Длину измеряем числом ходов решающей стороны в эталоне, исключая вводный ход соперника. Для рейтинга, длины, популярности и числа попыток каждая задача входит ровно в один интервал своего разреза. В таблице приведены число успехов, объём группы, точность и 95%-й интервал Уилсона для доли успехов. Интервалы описывают точность на отдельных задачах без поправки на выборку блоками и множественные сравнения. Группы могут различаться по составу и сложности.', '',
        '![Доля задач с верным первым ходом и зачтённой линией по группам. В скобках объём группы, отрезки показывают 95%-й интервал Уилсона.](groups.png)', '', '| Разрез | Группа | Первый ход | Полная линия |', '|---|---|---:|---:|']
    for row in groups:
        lines.append(f"| {GROUP_TITLES[row['dimension']]} | {row['group']} | {rates(row, 'first')} | {rates(row, 'line')} |")
    by_dim = {d: [r for r in groups if r['dimension'] == d] for d in GROUP_TITLES}
    length, rating = by_dim['solver_moves'], by_dim['rating']
    lines += ['', f"В задачах длиной в один ход модель решила все {length[0]['n']}. Для трёх ходов полная линия получилась в {length[2]['line_hits']} из {length[2]['n']} ({pct(length[2]['line_accuracy'])}), для пяти и более — в {length[-1]['line_hits']} из {length[-1]['n']} ({pct(length[-1]['line_accuracy'])}). В группе рейтинга ниже 1200 полная линия зачтена в {pct(rating[0]['line_accuracy'])} задач, в группе от 2400 — в {pct(rating[-1]['line_accuracy'])}.", '',
        '## Первый момент ошибки', '',
        f'Для каждой из {len(errors)} незакрытых линий определили первую позицию, где выбранный ход разошёлся с эталоном и не поставил немедленный мат. Число задач, для которых пришлось повторно пройти продолжение, — {failed_late}. Ранг 1 означает самый высокий балл среди легальных ходов в одной позиции.', '',
        '| Где оборвалась линия | Эталон вне пятёрки первого этапа | Эталон был в пятёрке, второй этап выбрал другой ход | Всего |', '|---|---:|---:|---:|',
        f"| Первый ход | {counts['root_shortlist']} | {counts['root_rerank']} | {failed_early} |",
        f"| Позднее по линии | {counts['later_shortlist']} | {counts['later_rerank']} | {failed_late} |", '',
        'Когда эталон ниже пятого места, второй этап его не оценивает. Если эталон остался в пятёрке, ошибка фиксирует окончательный выбор внутри неё. Только в части таких случаев первый этап сам ставил эталон первым.', '']
    flips_early = sum(r['failure_target_stage1_rank'] == 1 and not r['root_accepted'] for r in errors)
    flips_late = sum(r['failure_target_stage1_rank'] == 1 and r['root_accepted'] for r in errors)
    fixed = sum(not r['root_stage1_accepted'] and r['root_accepted'] for r in records)
    lost = sum(r['root_stage1_accepted'] and not r['root_accepted'] for r in records)
    lines += [f'Второй этап переставил эталон с первого места ниже в {flips_early} ошибочных стартовых позициях и в {flips_late} первых ошибочных позициях продолжений. По всей выборке число исправленных стартовых ответов составило {fixed}, а число потерянных правильных ответов — {lost}. Выигрыш в числе зачтённых первых ходов составил {fixed - lost}.', '',
        '## Восемь ошибок на доске', '',
        'В первых строках представлены позиции с ближайшим к медиане рейтингом внутри групп, заданных моментом ошибки и местом эталона на первом этапе (1, 2–5, 6 и ниже). Последние два примера дают максимальный итоговый ранг эталона и самый поздний момент ошибки среди оставшихся случаев. Ходы записаны в SAN, `+` обозначает шах, `#` мат, `x` взятие. Ранги в последней колонке относятся к позиции первого расхождения.', '',
        '| Задача | Темы | Рейтинг | Длина | Номер ошибочного хода решающего | Выбран ход | Эталон | Ранг эталона, этап 1 → финал |', '|---|---|---:|---:|---:|---|---|---:|']
    for r in examples:
        meaningful = [tag for tag in r['themes'].split() if tag not in {'short', 'long', 'veryLong', 'oneMove', 'master', 'masterVsMaster', 'advantage', 'crushing'}]
        lines.append(f"| [{r['puzzle_id']}](https://lichess.org/training/{r['puzzle_id']}) | {', '.join(meaningful)} | {r['rating']} | {r['solver_moves']} | {r['failure_solver_move']} | `{r['failure_played_san']}` | `{r['failure_target_san']}` | {r['failure_target_stage1_rank']} → {r['failure_target_final_rank']} |")
    notes = {'FIhsX': 'В FIhsX первый этап нашёл шах ладьёй `Rxh6+`. Ладейная жертва белых ведёт к вилке `Ng5+` и взятию `Nxf3` в эталонной линии. Второй этап предпочёл немедленное взятие конём `Nxg5`.',
             'G9t2a': 'В G9t2a модель предпочла взятие ладьи с шахом `Rxd8+`. В эталоне ферзь идёт на e3 и после ответа соперника забирает ладью g5. Эталон занял последнее, 39-е место среди легальных ходов, поэтому второй этап его не видел.',
             'b41mu': 'В пешечном окончании b41mu модель повторила первые четыре хода решающего, включая превращение пешки на c1 в ферзя. На пятом ходу она сыграла `Qc5`, тогда как эталон требовал шаха `Qh1+`.'}
    lines += ['', *[f'- {notes[r["puzzle_id"]]}' for r in examples if r['puzzle_id'] in notes]]
    lines += ['', 'В CSV `errors.csv` есть FEN старта и FEN в момент ошибки, длина, все исходные метки, ходы и ранги эталона на обоих этапах в обеих позициях. `prefix_uci` показывает ранее совпавшие ходы обеих сторон, `reference_from_failure_san` — оставшуюся эталонную линию с номерами ходов партии. Расхождение с эталоном описывает причину незачёта по принятой метрике. Шахматная ценность альтернативы, которая не ставит немедленный мат, отдельно не проверялась.', '']
    (out / 'quality.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, help='default: ROOT/artifacts/interpretability/quality')
    args = parser.parse_args()
    out = args.out or args.root / 'artifacts/interpretability/quality'
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: args.root / v for k, v in INPUTS.items()}
    records, errors = load_records(paths)
    groups, examples = make_groups(records), select_examples(errors)
    write_csv(out / 'groups.csv', groups)
    plot_groups(out / 'groups.png', groups)
    write_csv(out / 'errors.csv', errors)
    write_csv(out / 'error_examples.csv', examples)
    write_report(out, records, errors, groups, examples)
    summary = {'n': len(records), 'first_hits': sum(r['root_accepted'] for r in records),
               'line_hits': sum(r['line_solved'] for r in records), 'n_errors': len(errors),
               'error_counts': Counter(r['error_type'] for r in errors),
               'first_failure_solver_move': Counter(r['failure_solver_move'] for r in errors),
               'inputs_sha256': {INPUTS[k]: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"Analysed {len(records)} tasks, {len(errors)} first failures and {len(groups)} quality groups.")


if __name__ == '__main__':
    main()
