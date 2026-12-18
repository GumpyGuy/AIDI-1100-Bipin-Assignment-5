import numpy as np
import pandas as pd

from queens_a4.preprocessing import FeatureWinsorizer


def test_winsorizer_uses_training_quantiles_for_unseen_values():
    training = np.arange(100, dtype=float).reshape(-1, 1)
    holdout = np.array([[10000.0]])
    transformer = FeatureWinsorizer().fit(training)

    transformed = transformer.transform(holdout)

    assert transformed[0, 0] == np.quantile(training[:, 0], 0.99)
    assert transformed[0, 0] < holdout[0, 0]


def test_winsorizer_preserves_unseen_sale_quarters():
    training = pd.DataFrame(
        {"age_at_sale": [40, 50, 60, 70], "sale_season": [1, 1, 2, 2]}
    )
    holdout = pd.DataFrame({"age_at_sale": [1000], "sale_season": [4]})
    transformer = FeatureWinsorizer().fit(training)

    transformed = transformer.transform(holdout)

    assert transformed[0, 0] < holdout.iloc[0, 0]
    assert transformed[0, 1] == 4
