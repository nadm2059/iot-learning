import pandas as pd

from iot.features import clean, energy_series, energy_table
from iot.models import split
from iot.simulate import simulate


def test_simulation_is_reproducible():
    pd.testing.assert_frame_equal(simulate(2, 3), simulate(2, 3))
    assert len(simulate(2, 3)) == 2 * 3 * 24 * 5


def test_clean_drops_duplicates_and_bad_values():
    r = simulate(1, 1)
    bad = r.iloc[[0]].assign(device="x", power_w=-1.0)
    assert len(clean(pd.concat([r, r.iloc[:5], bad]))) == len(r)


def test_features_use_only_the_past():
    s = energy_series(clean(simulate(1, 10)), "house_0")
    changed = s.copy()
    changed.iloc[200:] += 100
    a, b = energy_table(s), energy_table(changed)
    row = s.index[200]
    pd.testing.assert_series_equal(a.loc[row].drop("y"), b.loc[row].drop("y"))


def test_split_is_chronological():
    t = energy_table(energy_series(clean(simulate(1, 10)), "house_0"))
    train, test = split(t, t.index[20])
    assert train.index.max() < test.index.min()
