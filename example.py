"""Resample a small binary training set."""
import numpy as np
from ewn_smote import EWNSMOTE


def main():
    rng = np.random.default_rng(8)
    X = np.r_[rng.normal(2, 0.6, (60, 2)), rng.normal(0, 0.2, (16, 2))]
    y = np.r_[np.zeros(60, dtype=int), np.ones(16, dtype=int)]
    sampler = EWNSMOTE(random_state=7)
    X_resampled, y_resampled = sampler.fit_resample(X, y)
    print("Original counts:", np.bincount(y))
    print("Resampled counts:", np.bincount(y_resampled))
    print("Generated:", sampler.n_generated_)
    assert len(X_resampled) == len(y_resampled)


if __name__ == "__main__":
    main()
