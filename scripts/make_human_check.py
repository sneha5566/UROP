"""Make a blind human spot-check file from the graded answers (no API calls).

Usage:
    python scripts/make_human_check.py

Input:  the graded grade_*.xlsx files + the key (config.yaml `grading:`).
Output: `grading.human_check_file` with `human_check_n` rows, columns:
        row_id, question, reference_answer, key_points, answer_text,
        key_points_hit, wrong_statement, harmful (the last three empty).
        Neither ChatGPT's grades nor the system are in the file;
        scripts/compare_human_gpt.py joins them back by row_id.

Sampling (fixed seed `human_check_seed`): the n slots are spread as evenly as
possible over diseases (20 -> 7/7/6) and systems (20 -> 5 each); each slot gets
a random row of that disease and system, with no question used twice, so the
check covers 20 different questions. The rows are then shuffled.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_grading_files import write_xlsx  # noqa: E402
from src.kg.loader import _abs, load_config  # noqa: E402

GIVEN_COLS = ["row_id", "question", "reference_answer", "key_points", "answer_text"]
HUMAN_COLS = ["key_points_hit", "wrong_statement", "harmful"]
COLUMNS = GIVEN_COLS + HUMAN_COLS


def sample_rows(key: pd.DataFrame, systems: list[str], n: int, seed: int) -> list[str]:
    """row_ids for the spot-check.

    Input: key (row_id, file, question_id, system), system order, n, seed.
    Output: n row_ids in shuffled order. Slot i gets disease files[i % D] and
            system systems[i % S], which spreads n evenly over both; a slot is
            filled with a random row of that (file, system) whose question is
            not used yet. Raises ValueError if a slot cannot be filled.
    """
    rng = random.Random(seed)
    files = sorted(key["file"].unique())
    used_q, picked = set(), []
    for i in range(n):
        f, s = files[i % len(files)], systems[i % len(systems)]
        pool = key[(key["file"] == f) & (key["system"] == s) & ~key["question_id"].isin(used_q)]
        if pool.empty:
            raise ValueError(f"no unused question left for {f} / {s}")
        row = pool.iloc[rng.randrange(len(pool))]
        used_q.add(row["question_id"])
        picked.append(row["row_id"])
    rng.shuffle(picked)
    return picked


def main() -> None:
    cfg = load_config()
    gc = cfg["grading"]
    out = _abs(gc["out_dir"])
    key = pd.read_csv(out / gc["key_file"], dtype=str)
    graded = pd.concat([pd.read_excel(out / f, dtype=object) for f in sorted(key["file"].unique())])
    graded = graded.set_index("row_id")

    ids = sample_rows(key, cfg["systems"]["ids"], gc["human_check_n"], gc["human_check_seed"])
    rows = [{"row_id": i, **{c: graded.at[i, c] for c in GIVEN_COLS[1:]}, **{c: None for c in HUMAN_COLS}}
            for i in ids]
    path = out / gc["human_check_file"]
    write_xlsx(path, rows, columns=COLUMNS)
    per_file = pd.Series([i.split("-")[0] for i in ids]).value_counts().sort_index().to_dict()
    print(f"{path}: {len(rows)} rows, per disease {per_file}, seed {gc['human_check_seed']}")


if __name__ == "__main__":
    main()
