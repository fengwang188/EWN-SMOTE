"""Entropy-weighted segment sampling for imbalanced binary data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

__all__ = ["EWNSMOTE"]


@dataclass(frozen=True)
class _CandidateLineBundle:
    start_indices: np.ndarray
    end_indices: np.ndarray
    line_distances: np.ndarray
    midpoint_minority_counts: np.ndarray
    minority_samples: np.ndarray
    effective_k: int
    effective_k1: int
    effective_k2: int
    n_candidate_lines: int


class EWNSMOTE:
    """Generate minority samples on screened segments.

    Fit on training data only. Neighbor searches use min-max scaled features.
    Segment lengths and synthetic samples use the input coordinates.
    """

    def __init__(
        self,
        k: int = 5,
        k1: int = 3,
        k2: int = 5,
        sampling_strategy: float = 1.0,
        random_state: int | None = None,
        minority_label: int = 1,
        majority_label: int = 0,
        eps: float = 1e-8,
        verbose: bool = False,
    ) -> None:
        self.k = int(k)
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.sampling_strategy = float(sampling_strategy)
        self.random_state = random_state
        self.minority_label = int(minority_label)
        self.majority_label = int(majority_label)
        self.eps = float(eps)
        self.verbose = bool(verbose)

        self._validate_initial_parameters()
        self._reset_fitted_attributes()

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Append synthetic rows until the target minority-to-majority ratio is reached.

        If no segment passes the midpoint screen, return copies of the inputs.
        """
        self._reset_fitted_attributes()

        X_arr, y_arr = self._prepare_input_arrays(X, y)
        self._validate_binary_labels(y_arr)

        n_to_generate = self._compute_number_to_generate(y_arr)
        if n_to_generate <= 0:
            if self.verbose:
                print("EWN-SMOTE: no synthetic samples are required.")
            return X_arr.copy(), y_arr.copy()

        bundle = self._build_retained_candidate_lines(X_arr, y_arr)
        if bundle is None:
            if self.verbose:
                print("EWN-SMOTE: no retained candidate lines were found.")
            return X_arr.copy(), y_arr.copy()

        self.effective_k_ = bundle.effective_k
        self.effective_k1_ = bundle.effective_k1
        self.effective_k2_ = bundle.effective_k2
        self.n_candidate_lines_ = bundle.n_candidate_lines
        self.n_retained_lines_ = int(bundle.start_indices.shape[0])

        noise_knn = self._compute_midpoint_neighborhood_noise(
            bundle.midpoint_minority_counts,
            bundle.effective_k,
        )
        noise_structure = self._compute_line_structural_risk(bundle.line_distances)

        indicators = np.column_stack([noise_knn, noise_structure])
        w_knn, w_structure = self._entropy_weight(indicators)
        self.entropy_weights_ = (w_knn, w_structure)

        noise_scores = w_knn * noise_knn + w_structure * noise_structure
        noise_scores = np.clip(noise_scores, 0.0, 1.0)
        self.line_noise_scores_ = noise_scores.copy()

        alpha_min, alpha_max = self._build_adaptive_interpolation_intervals(noise_scores)
        line_probabilities = self._build_line_sampling_probabilities(noise_scores)

        X_syn = self._generate_synthetic_samples(
            bundle=bundle,
            n_to_generate=n_to_generate,
            line_probabilities=line_probabilities,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )

        if X_syn.shape[0] == 0:
            return X_arr.copy(), y_arr.copy()

        y_syn = np.full(X_syn.shape[0], self.minority_label, dtype=y_arr.dtype)
        X_resampled = np.vstack([X_arr, X_syn])
        y_resampled = np.concatenate([y_arr, y_syn])

        self.n_generated_ = int(X_syn.shape[0])

        if self.verbose:
            print(
                "EWN-SMOTE: "
                f"generated={self.n_generated_}, "
                f"candidate_lines={self.n_candidate_lines_}, "
                f"retained_lines={self.n_retained_lines_}, "
                f"effective_k={self.effective_k_}, "
                f"effective_k1={self.effective_k1_}, "
                f"effective_k2={self.effective_k2_}, "
                f"w_knn={w_knn:.4f}, "
                f"w_structure={w_structure:.4f}"
            )

        return X_resampled, y_resampled

    def _reset_fitted_attributes(self) -> None:
        self.entropy_weights_: tuple[float, float] | None = None
        self.effective_k_: int | None = None
        self.effective_k1_: int | None = None
        self.effective_k2_: int | None = None
        self.n_candidate_lines_: int = 0
        self.n_retained_lines_: int = 0
        self.n_generated_: int = 0
        self.line_noise_scores_: np.ndarray | None = None

    def _validate_initial_parameters(self) -> None:
        if self.k < 1:
            raise ValueError("k must be >= 1.")
        if self.k1 < 0:
            raise ValueError("k1 must be >= 0.")
        if self.k2 < 0:
            raise ValueError("k2 must be >= 0.")
        if self.sampling_strategy <= 0:
            raise ValueError("sampling_strategy must be > 0.")
        if self.minority_label == self.majority_label:
            raise ValueError("minority_label and majority_label must be different.")
        if self.eps <= 0:
            raise ValueError("eps must be > 0.")

    @staticmethod
    def _prepare_input_arrays(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)

        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        if y_arr.ndim != 1:
            raise ValueError("y must be a 1D array of shape (n_samples,).")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if X_arr.shape[0] == 0:
            raise ValueError("X and y must not be empty.")
        if np.any(~np.isfinite(X_arr)):
            raise ValueError("X contains NaN or infinite values.")

        return X_arr, y_arr

    def _validate_binary_labels(self, y: np.ndarray) -> None:
        allowed = {self.majority_label, self.minority_label}
        observed = set(np.unique(y).tolist())
        if observed != allowed:
            raise ValueError(
                "EWN-SMOTE currently supports binary labels only. "
                f"Expected labels {sorted(allowed)}, but got {sorted(observed)}."
            )

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.random_state)

    def _compute_number_to_generate(self, y: np.ndarray) -> int:
        n_majority = int(np.sum(y == self.majority_label))
        n_minority = int(np.sum(y == self.minority_label))
        target_minority = int(round(n_majority * self.sampling_strategy))
        return max(0, target_minority - n_minority)

    def _build_retained_candidate_lines(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> _CandidateLineBundle | None:
        n_minority = int(np.sum(y == self.minority_label))
        if n_minority < 2:
            return None

        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        minority_mask = y == self.minority_label
        X_minority_scaled = X_scaled[minority_mask]
        X_minority_original = X[minority_mask]

        effective_k = min(self.k, n_minority - 1)
        if effective_k < 1:
            return None

        effective_k1 = min(max(0, self.k1), effective_k)
        effective_k2 = min(max(effective_k1, self.k2), effective_k)

        candidate_pairs, _ = self._construct_unique_minority_pairs(
            X_minority_scaled,
            effective_k,
        )
        n_candidate_lines = len(candidate_pairs)

        if n_candidate_lines == 0:
            return None

        start_indices = np.asarray([pair[0] for pair in candidate_pairs], dtype=int)
        end_indices = np.asarray([pair[1] for pair in candidate_pairs], dtype=int)

        line_distances = np.linalg.norm(
            X_minority_original[start_indices] - X_minority_original[end_indices],
            axis=1,
        )

        midpoints_original = 0.5 * (
            X_minority_original[start_indices] + X_minority_original[end_indices]
        )
        midpoints_scaled = scaler.transform(midpoints_original)

        midpoint_minority_counts = self._count_midpoint_minority_neighbors(
            X_scaled=X_scaled,
            y=y,
            midpoints_scaled=midpoints_scaled,
            effective_k=effective_k,
        )

        keep_mask = (midpoint_minority_counts >= effective_k1) & (
            midpoint_minority_counts <= effective_k2
        )

        if not np.any(keep_mask):
            return None

        return _CandidateLineBundle(
            start_indices=start_indices[keep_mask],
            end_indices=end_indices[keep_mask],
            line_distances=line_distances[keep_mask],
            midpoint_minority_counts=midpoint_minority_counts[keep_mask],
            minority_samples=X_minority_original,
            effective_k=effective_k,
            effective_k1=effective_k1,
            effective_k2=effective_k2,
            n_candidate_lines=n_candidate_lines,
        )

    @staticmethod
    def _construct_unique_minority_pairs(
        X_minority_scaled: np.ndarray,
        effective_k: int,
    ) -> tuple[list[tuple[int, int]], list[float]]:
        """Exclude each row by index so distinct observations at equal coordinates remain eligible."""
        distances = pairwise_distances(X_minority_scaled)
        np.fill_diagonal(distances, np.inf)
        indices = np.argsort(distances, axis=1, kind="stable")[:, :effective_k]
        pairs = sorted(
            {tuple(sorted((i, int(j)))) for i, neighbors in enumerate(indices) for j in neighbors}
        )
        return pairs, [float(distances[i, j]) for i, j in pairs]

    def _count_midpoint_minority_neighbors(
        self,
        X_scaled: np.ndarray,
        y: np.ndarray,
        midpoints_scaled: np.ndarray,
        effective_k: int,
    ) -> np.ndarray:
        n_neighbors = min(effective_k, X_scaled.shape[0])
        nn_all = NearestNeighbors(n_neighbors=n_neighbors, algorithm="auto")
        nn_all.fit(X_scaled)
        _, neighbor_indices = nn_all.kneighbors(midpoints_scaled)

        counts = np.sum(y[neighbor_indices] == self.minority_label, axis=1)
        return np.asarray(counts, dtype=int)

    def _compute_midpoint_neighborhood_noise(
        self,
        midpoint_minority_counts: np.ndarray,
        effective_k: int,
    ) -> np.ndarray:
        minority_ratio = midpoint_minority_counts.astype(float) / (effective_k + self.eps)
        noise_knn = 1.0 - minority_ratio
        return np.clip(noise_knn, 0.0, 1.0)

    def _compute_line_structural_risk(self, line_distances: np.ndarray) -> np.ndarray:
        """Scale endpoint distances by the longest retained segment."""
        max_distance = float(np.max(line_distances))
        if max_distance < self.eps:
            return np.zeros_like(line_distances, dtype=float)
        return line_distances.astype(float) / (max_distance + self.eps)

    def _entropy_weight(self, indicators: np.ndarray) -> tuple[float, float]:
        """Weight the two descriptors by their dispersion across retained segments."""
        indicators = np.asarray(indicators, dtype=float)

        if indicators.ndim != 2 or indicators.shape[1] != 2:
            raise ValueError("indicators must have shape (n_samples, 2).")
        if indicators.shape[0] <= 1:
            return 0.5, 0.5

        normalized = np.zeros_like(indicators, dtype=float)

        for j in range(indicators.shape[1]):
            col = indicators[:, j]
            col_min = float(np.min(col))
            col_max = float(np.max(col))

            if col_max - col_min < self.eps:
                normalized[:, j] = 0.0
            else:
                normalized[:, j] = (col - col_min) / (col_max - col_min + self.eps)

        entropy = np.ones(indicators.shape[1], dtype=float)
        log_n = np.log(indicators.shape[0])

        if log_n < self.eps:
            return 0.5, 0.5

        for j in range(normalized.shape[1]):
            col_sum = float(np.sum(normalized[:, j]))

            if col_sum < self.eps:
                entropy[j] = 1.0
                continue

            p = normalized[:, j] / (col_sum + self.eps)
            p = np.clip(p, self.eps, None)
            entropy[j] = -float(np.sum(p * np.log(p))) / log_n

        diversity = 1.0 - entropy
        diversity = np.clip(diversity, 0.0, None)
        diversity_sum = float(np.sum(diversity))

        if diversity_sum < self.eps:
            return 0.5, 0.5

        weights = diversity / diversity_sum
        return float(weights[0]), float(weights[1])

    @staticmethod
    def _build_adaptive_interpolation_intervals(
        noise_scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        alpha_min = np.zeros_like(noise_scores, dtype=float)
        alpha_max = np.zeros_like(noise_scores, dtype=float)

        low_noise_mask = noise_scores < 0.3
        mid_noise_mask = (noise_scores >= 0.3) & (noise_scores <= 0.7)
        high_noise_mask = noise_scores > 0.7

        alpha_min[low_noise_mask] = 0.1
        alpha_max[low_noise_mask] = 0.9

        alpha_min[mid_noise_mask] = 0.2
        alpha_max[mid_noise_mask] = 0.8

        alpha_min[high_noise_mask] = 0.3
        alpha_max[high_noise_mask] = 0.7

        return alpha_min, alpha_max

    def _build_line_sampling_probabilities(self, noise_scores: np.ndarray) -> np.ndarray:
        raw_weights = 1.0 - noise_scores
        raw_weights = np.clip(raw_weights, self.eps, None)
        return raw_weights / np.sum(raw_weights)

    def _generate_synthetic_samples(
        self,
        bundle: _CandidateLineBundle,
        n_to_generate: int,
        line_probabilities: np.ndarray,
        alpha_min: np.ndarray,
        alpha_max: np.ndarray,
    ) -> np.ndarray:
        rng = self._rng()

        selected_line_indices = rng.choice(
            bundle.start_indices.shape[0],
            size=n_to_generate,
            replace=True,
            p=line_probabilities,
        )

        X_syn = np.empty((n_to_generate, bundle.minority_samples.shape[1]), dtype=float)

        for new_idx, line_idx in enumerate(selected_line_indices):
            start = bundle.minority_samples[bundle.start_indices[line_idx]]
            end = bundle.minority_samples[bundle.end_indices[line_idx]]
            alpha = rng.uniform(alpha_min[line_idx], alpha_max[line_idx])
            X_syn[new_idx] = start + alpha * (end - start)

        return X_syn
