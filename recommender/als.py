"""ALS-based collaborative filtering recommender."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ALSConfig:
    """Configuration for the ALS recommender."""

    n_factors: int = 20
    n_iters: int = 12
    reg: float = 0.1
    random_state: int = 42


class ALSRecommender:
    """Simple Alternating Least Squares model for explicit feedback.

    The implementation is intentionally lightweight so it can run in
    environments where specialised recommendation libraries such as
    ``implicit`` are not available.  It is sufficient for small to medium
    sized matrices and works well for educational demos.
    """

    def __init__(self, config: Optional[ALSConfig] = None) -> None:
        self.config = config or ALSConfig()
        self.user_to_index: Dict[str, int] = {}
        self.index_to_user: List[str] = []
        self.item_to_index: Dict[str, int] = {}
        self.index_to_item: List[str] = []
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        self.ratings: Optional[np.ndarray] = None
        self.rng = np.random.default_rng(self.config.random_state)

    def fit(
        self,
        interactions: Sequence[Tuple[str, str, float]],
        min_interactions: int = 1,
    ) -> None:
        """Fit the ALS model from a sequence of interactions.

        Parameters
        ----------
        interactions:
            Sequence of ``(user_id, item_id, weight)`` tuples.
        min_interactions:
            Users with fewer interactions than this threshold are ignored. This
            avoids ill-conditioned systems during ALS updates.
        """

        users: Dict[str, List[Tuple[str, float]]] = {}
        for user_id, item_id, weight in interactions:
            if user_id not in users:
                users[user_id] = []
            users[user_id].append((item_id, float(weight)))

        # Filter users with insufficient interactions.
        filtered_users = {
            user: items for user, items in users.items() if len(items) >= min_interactions
        }

        # Build item vocabulary.
        item_ids = sorted({item_id for items in filtered_users.values() for item_id, _ in items})
        self.item_to_index = {item_id: idx for idx, item_id in enumerate(item_ids)}
        self.index_to_item = item_ids

        user_ids = sorted(filtered_users.keys())
        self.user_to_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
        self.index_to_user = user_ids

        n_users = len(user_ids)
        n_items = len(item_ids)
        if n_users == 0 or n_items == 0:
            self.user_factors = None
            self.item_factors = None
            self.ratings = None
            return

        ratings = np.zeros((n_users, n_items), dtype=float)
        for user_id, items in filtered_users.items():
            for item_id, weight in items:
                ratings[self.user_to_index[user_id], self.item_to_index[item_id]] = weight

        self.ratings = ratings
        self._initialise_factors(n_users, n_items)
        self._run_als()

    def _initialise_factors(self, n_users: int, n_items: int) -> None:
        scale = 1.0 / self.config.n_factors
        self.user_factors = self.rng.normal(scale=scale, size=(n_users, self.config.n_factors))
        self.item_factors = self.rng.normal(scale=scale, size=(n_items, self.config.n_factors))

    def _run_als(self) -> None:
        assert self.user_factors is not None and self.item_factors is not None
        assert self.ratings is not None

        reg_matrix = self.config.reg * np.eye(self.config.n_factors)

        for _ in range(self.config.n_iters):
            # Update user factors.
            item_gram = self.item_factors.T @ self.item_factors + reg_matrix
            for u in range(self.user_factors.shape[0]):
                rating_row = self.ratings[u]
                if not np.any(rating_row):
                    continue
                rhs = self.item_factors.T @ rating_row
                self.user_factors[u] = np.linalg.solve(item_gram, rhs)

            # Update item factors.
            user_gram = self.user_factors.T @ self.user_factors + reg_matrix
            for i in range(self.item_factors.shape[0]):
                rating_col = self.ratings[:, i]
                if not np.any(rating_col):
                    continue
                rhs = self.user_factors.T @ rating_col
                self.item_factors[i] = np.linalg.solve(user_gram, rhs)

    def predict_for_user(
        self,
        user_id: str,
        top_n: int = 10,
        exclude_items: Optional[Iterable[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Return the top-N recommendations for ``user_id``.

        Parameters
        ----------
        user_id:
            Identifier used during :meth:`fit`.
        top_n:
            Number of items to return.
        exclude_items:
            Iterable of items to exclude from the result (e.g. already read).
        """

        if self.user_factors is None or self.item_factors is None:
            return []
        if user_id not in self.user_to_index:
            return []

        user_idx = self.user_to_index[user_id]
        scores = self.item_factors @ self.user_factors[user_idx]
        excludes = {self.item_to_index[item] for item in (exclude_items or []) if item in self.item_to_index}

        ranking = [
            (self.index_to_item[idx], float(score))
            for idx, score in enumerate(scores)
            if idx not in excludes
        ]
        ranking.sort(key=lambda item: item[1], reverse=True)
        return ranking[:top_n]

    def most_similar_user_item(
        self, target_item_id: str, user_item_ids: Sequence[str]
    ) -> Optional[Tuple[str, float]]:
        """Return the borrowed item with the highest similarity to ``target_item_id``."""

        if self.item_factors is None:
            return None
        if target_item_id not in self.item_to_index:
            return None

        target_vec = self.item_factors[self.item_to_index[target_item_id]]
        best_score = -1.0
        best_item: Optional[str] = None
        for item_id in user_item_ids:
            if item_id not in self.item_to_index:
                continue
            vec = self.item_factors[self.item_to_index[item_id]]
            denom = np.linalg.norm(target_vec) * np.linalg.norm(vec)
            if denom == 0.0:
                continue
            score = float(target_vec @ vec / denom)
            if score > best_score:
                best_score = score
                best_item = item_id
        if best_item is None:
            return None
        return best_item, best_score

    def known_items(self, user_id: str) -> List[str]:
        """Return a list of item ids interacted with by ``user_id``."""

        if self.ratings is None:
            return []
        if user_id not in self.user_to_index:
            return []
        user_idx = self.user_to_index[user_id]
        return [
            self.index_to_item[i]
            for i, value in enumerate(self.ratings[user_idx])
            if value > 0
        ]
