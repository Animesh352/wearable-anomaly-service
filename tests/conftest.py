import numpy as np
import pandas as pd
import pytest

from wearable_anomaly.features import FEATURE_COLUMNS


def make_days(n: int = 40, start: str = "2024-01-01", rhr: float = 60.0, seed: int = 0,
              bumps: dict[int, float] | None = None) -> pd.DataFrame:
    """Synthetic daily feature table with optional resting HR bumps on given day offsets."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="D", name="date")
    night = rhr + rng.normal(0, 1.0, n)
    for i, delta in (bumps or {}).items():
        night[i] += delta
    df = pd.DataFrame({
        "night_rhr": night,
        "night_hr_p10": night - 4 + rng.normal(0, 0.5, n),
        "night_hr_std": 3 + rng.normal(0, 0.3, n),
        "night_rest_minutes": np.full(n, 300.0),
        "day_rhr": night + 5 + rng.normal(0, 1.0, n),
        "steps_total": 8000 + rng.normal(0, 1000, n),
        "hr_minutes": np.full(n, 1200.0),
        "median_sample_gap_s": np.full(n, 5.0),
    }, index=idx)
    return df[FEATURE_COLUMNS]


@pytest.fixture
def days():
    return make_days
