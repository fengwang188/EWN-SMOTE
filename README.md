# EWN-SMOTE

EWN-SMOTE oversamples binary training data. It screens segments between minority observations by the class counts around their midpoints. An entropy-weighted score sets the probability of selecting each retained segment and the width of its interpolation interval.

## Usage

Install the dependencies and run the example from this directory:

    python -m pip install -r requirements.txt
    python example.py

To resample a training fold:

~~~python
from ewn_smote import EWNSMOTE

sampler = EWNSMOTE(random_state=7)
X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
~~~

By default, label 1 is the minority class and label 0 is the majority class. Use the training fold for preprocessing and resampling. The default target is equal class counts. If no segment passes the screen, no samples are added. The number added is available as `n_generated_`.

## Implementation

This is the **Full** sampler evaluated in the revised paper by Jing Zhu, Wei Wang, Feng Wang and Yongzhen Ge. It includes the candidate-index correction: each minority observation excludes its own index from its neighbor search, while other observations with identical coordinates remain eligible. Distance ties follow input order. The [earlier implementation](https://github.com/Aphrissaa/EWN-SMOTE/tree/38405969940e777a749a515bbcc719d4bf079b3d) is the separate source baseline in the paper.

Neighbor searches use min-max scaled features. Segment lengths and interpolation use the coordinates supplied to `fit_resample`. The defaults are `k=5`, `k1=3`, `k2=5` and `eps=1e-8`. Scores below 0.3, from 0.3 through 0.7, and above 0.7 select the intervals [0.1, 0.9], [0.2, 0.8] and [0.3, 0.7], respectively.

## Tests

    python -m pip install -r requirements-dev.txt
    python -m pytest -q
