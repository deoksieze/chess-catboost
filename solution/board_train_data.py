"""Generate board-only candidate groups for training and model selection."""

import argparse
import csv
import hashlib
from pathlib import Path
import time

import chess
import numpy as np

from candidates import ROOT, move_rows, read_split


CHUNK = 400
BASE = ROOT / ".runtime/board_tuning"
AUX = ROOT / "data/board_tuning/aux_mates.csv"


def records(split):
    if split in ("train", "val"):
        return read_split(split)
    with AUX.open(newline="") as src:
        return [dict(row, puzzle_id=row["id"]) for row in csv.DictReader(src)
                if row["split"] == split.removeprefix("aux_")]


def directory(split, stage):
    key = hashlib.sha256(b"board-tuning-1")
    files = [AUX if split.startswith("aux_") else ROOT / "data/splits.csv",
             ROOT / "chess_features.py", ROOT / "candidates.py", Path(__file__)]
    if stage == "search":
        from lookahead_features import SOURCES, __file__ as wrapper
        files.append(Path(wrapper))
        files.extend(SOURCES)
    for path in files:
        key.update(path.read_bytes())
    return BASE / split / stage / key.hexdigest()[:16]


def archive_path(directory, start):
    return directory / f"{start:06}.npz"


def store(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def build_base(path, rows):
    groups, features, moves, counts, accepted, exact = [], [], [], [], [], []
    names = None
    for row in rows:
        board = chess.Board(row["fen"])
        candidates = move_rows(board, deep=True)
        if names is None:
            names = list(candidates[0][1])
        targets = set((row.get("targets") or row["target"]).split())
        labels = []
        for uci, values in candidates:
            moves.append(uci)
            exact.append(uci == row["target"])
            labels.append(uci in targets or bool(values["mate"]))
            features.append([values[n] for n in names])
        if not any(labels) or sum(exact[-len(candidates):]) != 1:
            raise ValueError(f'No valid training target for {row["puzzle_id"]}')
        accepted.extend(labels)
        counts.append(len(candidates))
        groups.append(row["puzzle_id"])
    store(path, ids=groups, names=names, X=np.asarray(features, dtype=np.float32),
          counts=counts, moves=moves, accepted=accepted, exact=exact)


def build_search(path, rows, base):
    from lookahead_features import lookahead_features

    with np.load(base) as archive:
        counts, moves, ids = archive["counts"], archive["moves"], archive["ids"].tolist()
    if ids != [r["puzzle_id"] for r in rows]:
        raise ValueError("Base cache does not match rows")
    features, start, names = [], 0, None
    for row, count in zip(rows, counts):
        mapping = lookahead_features(chess.Board(row["fen"]))
        ucis = moves[start:start+count]
        if set(ucis) != set(mapping):
            raise ValueError(f'Legal move list mismatch for {row["puzzle_id"]}')
        if names is None:
            names = list(mapping[ucis[0]])
        features.extend([mapping[uci][name] for name in names] for uci in ucis)
        start += count
    X = np.asarray(features, dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite search features")
    store(path, ids=ids, names=names, X=X, moves=moves)


def prepare(split, stage):
    rows = records(split)
    dest = directory(split, stage)
    base = directory(split, "base")
    tick = time.monotonic()
    for start in range(0, len(rows), CHUNK):
        path = archive_path(dest, start)
        if not path.is_file():
            batch = rows[start:start+CHUNK]
            if stage == "base":
                build_base(path, batch)
            else:
                build_search(path, batch, archive_path(base, start))
        print(f"{split} {stage} {min(start+CHUNK,len(rows))}/{len(rows)}, "
              f"{time.monotonic()-tick:.0f}s", flush=True)


class BoardGroups:
    def __init__(self, split, use_search=True):
        self.rows = records(split)
        base = directory(split, "base")
        extra = directory(split, "search") if use_search else None
        self.names = None
        blocks, counts, accepted, exact = [], [], [], []
        for start in range(0, len(self.rows), CHUNK):
            with np.load(archive_path(base, start)) as a:
                ids = a["ids"].tolist()
                if ids != [r["puzzle_id"] for r in self.rows[start:start+CHUNK]]:
                    raise ValueError("Cached IDs differ from split")
                X, names = a["X"], a["names"].tolist()
                counts.append(a["counts"])
                accepted.append(a["accepted"])
                exact.append(a["exact"])
                if extra:
                    with np.load(archive_path(extra, start)) as b:
                        if ids != b["ids"].tolist() or not np.array_equal(a["moves"], b["moves"]):
                            raise ValueError("Base and search feature order differs")
                        X = np.column_stack((X, b["X"]))
                        names += b["names"].tolist()
            if self.names is not None and names != self.names:
                raise ValueError("Inconsistent feature schema")
            self.names = names
            blocks.append(X)
        self.X = np.concatenate(blocks)
        self.counts = np.concatenate(counts)
        self.accepted = np.concatenate(accepted)
        self.exact = np.concatenate(exact)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("base", "search"))
    cli.add_argument("splits", nargs="+", choices=("train", "val", "aux_train", "aux_val"))
    args = cli.parse_args()
    for split in args.splits:
        prepare(split, args.stage)
