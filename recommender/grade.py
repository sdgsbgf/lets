"""Grade-level popularity helpers."""
from __future__ import annotations

from typing import Dict

import pandas as pd


def grade_popularity(history: pd.DataFrame, books: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    """Return a dictionary mapping grade to popularity-ranked DataFrame."""

    if history.empty:
        return {}

    counts = (
        history.groupby(['grade', 'book_id'])['borrow_count']
        .sum()
        .reset_index()
        .sort_values(['grade', 'borrow_count'], ascending=[True, False])
    )
    enriched = counts.merge(books, on='book_id', how='left')

    result: Dict[int, pd.DataFrame] = {}
    for grade, frame in enriched.groupby('grade'):
        result[int(grade)] = frame.reset_index(drop=True)
    return result


def books_for_grade(books: pd.DataFrame, grade: int) -> pd.DataFrame:
    mask = (books['grade_min'].fillna(1) <= grade) & (grade <= books['grade_max'].fillna(9))
    return books.loc[mask].copy()
