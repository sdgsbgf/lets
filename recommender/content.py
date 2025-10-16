"""Content-based recommendation utilities using TF-IDF."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ContentConfig:
    max_features: int = 5000
    ngram_range: Tuple[int, int] = (1, 2)
    min_df: int = 1


class ContentRecommender:
    """TF-IDF based content recommender."""

    def __init__(self, books: pd.DataFrame, config: Optional[ContentConfig] = None) -> None:
        self.config = config or ContentConfig()
        self.books = books.copy()
        self.books['content'] = self.books.apply(self._combine_features, axis=1)
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.max_features,
            ngram_range=self.config.ngram_range,
            min_df=self.config.min_df,
        )
        self.matrix = self.vectorizer.fit_transform(self.books['content'])
        self.book_to_index: Dict[str, int] = {
            book_id: idx for idx, book_id in enumerate(self.books['book_id'].astype(str))
        }
        self.index_to_book: List[str] = list(self.books['book_id'].astype(str))

    @staticmethod
    def _combine_features(row: pd.Series) -> str:
        tokens = [
            str(row.get('title', '')),
            str(row.get('author', '')),
            str(row.get('genre', '')),
            str(row.get('description', '')),
        ]
        return ' '.join(filter(None, tokens))

    def profile_vector(self, book_ids: Sequence[str]) -> Optional[np.ndarray]:
        indices = [self.book_to_index[book_id] for book_id in book_ids if book_id in self.book_to_index]
        if not indices:
            return None
        profile = self.matrix[indices].mean(axis=0)
        return np.asarray(profile)

    def recommend(
        self,
        user_book_ids: Sequence[str],
        grade: Optional[int] = None,
        exclude: Optional[Iterable[str]] = None,
        top_n: int = 10,
    ) -> List[Tuple[str, float, Optional[str]]]:
        profile = self.profile_vector(user_book_ids)
        if profile is None:
            return []

        profile = profile.reshape(1, -1)
        similarities = cosine_similarity(profile, self.matrix).ravel()

        excludes = {self.book_to_index[item] for item in (exclude or []) if item in self.book_to_index}
        candidate_indices: List[int] = []
        for idx, book_id in enumerate(self.index_to_book):
            if idx in excludes:
                continue
            if grade is not None:
                row = self.books.iloc[idx]
                min_grade = int(row.get('grade_min', 1))
                max_grade = int(row.get('grade_max', 9))
                if not (min_grade <= grade <= max_grade):
                    continue
            candidate_indices.append(idx)

        scored = [
            (self.index_to_book[idx], float(similarities[idx]))
            for idx in candidate_indices
        ]
        scored.sort(key=lambda item: item[1], reverse=True)

        recommendations: List[Tuple[str, float, Optional[str]]] = []
        for book_id, score in scored[:top_n]:
            similar = self._most_similar_to_user(book_id, user_book_ids)
            recommendations.append((book_id, score, similar))
        return recommendations

    def _most_similar_to_user(self, book_id: str, user_book_ids: Sequence[str]) -> Optional[str]:
        if book_id not in self.book_to_index:
            return None
        book_idx = self.book_to_index[book_id]
        book_vec = self.matrix[book_idx]
        best_score = -1.0
        best_book: Optional[str] = None
        for user_book_id in user_book_ids:
            if user_book_id not in self.book_to_index:
                continue
            user_idx = self.book_to_index[user_book_id]
            user_vec = self.matrix[user_idx]
            sim = cosine_similarity(book_vec, user_vec).item()
            if sim > best_score:
                best_score = sim
                best_book = user_book_id
        return best_book

    def similar_books(self, book_id: str, top_n: int = 5) -> List[Tuple[str, float]]:
        if book_id not in self.book_to_index:
            return []
        book_idx = self.book_to_index[book_id]
        target = self.matrix[book_idx]
        sims = cosine_similarity(target, self.matrix).ravel()
        result = [
            (self.index_to_book[idx], float(score))
            for idx, score in enumerate(sims)
            if idx != book_idx
        ]
        result.sort(key=lambda item: item[1], reverse=True)
        return result[:top_n]
