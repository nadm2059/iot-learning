"""Random Forest and ARIMA models, baselines and collaboration experiments."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .features import energy_series, energy_table, state_table


def split(table, cutoff):
    """Split by time, never randomly, so the future cannot leak into training."""
    return table[table.index < cutoff], table[table.index >= cutoff]


def fit_forest(train, kind=RandomForestRegressor):
    model = kind(n_estimators=100, min_samples_leaf=3, random_state=0, n_jobs=-1)
    return model.fit(train.drop(columns="y"), train.y)


def arima_forecast(series, cutoff):
    """One-hour-ahead forecasts; parameters are fitted on training data only."""
    model = SARIMAX(series[series.index < cutoff], order=(2, 0, 1),
                    seasonal_order=(1, 0, 0, 24), trend="c")
    fitted = model.fit(disp=False)
    return fitted.apply(series).predict()[series.index >= cutoff]


def evaluate_energy(readings, test_days=14):
    """MAE in kWh for every household and method."""
    cutoff = readings.timestamp.max().normalize() - pd.Timedelta(days=test_days - 1)
    homes = sorted(readings.household.unique())
    series = {h: energy_series(readings, h) for h in homes}
    parts = {h: split(energy_table(series[h]), cutoff) for h in homes}
    local = {h: fit_forest(parts[h][0]) for h in homes}
    pooled = fit_forest(pd.concat([parts[h][0] for h in homes]))
    rows = []
    for h in homes:
        test = parts[h][1]
        X, y = test.drop(columns="y"), test.y
        preds = {
            "last_hour": X.lag_1,
            "same_hour_yesterday": X.lag_24,
            "arima": arima_forecast(series[h], cutoff).loc[y.index],
            "forest_local": local[h].predict(X),
            "forest_pooled": pooled.predict(X),
            # Homes share trained models, not their raw readings.
            "forest_shared": np.mean([m.predict(X) for m in local.values()], axis=0),
        }
        rows.append({"household": h,
                     **{k: mean_absolute_error(y, p) for k, p in preds.items()}})
    return pd.DataFrame(rows).set_index("household")


def evaluate_new_home(readings, test_days=14, history_days=10):
    """A home with little history: own model against other homes' data."""
    cutoff = readings.timestamp.max().normalize() - pd.Timedelta(days=test_days - 1)
    homes = sorted(readings.household.unique())
    tables = {h: energy_table(energy_series(readings, h)) for h in homes}
    rows = []
    for new in homes:
        train, test = split(tables[new], cutoff)
        own = fit_forest(train[train.index >= cutoff - pd.Timedelta(days=history_days)])
        others = fit_forest(pd.concat(
            [split(tables[h], cutoff)[0] for h in homes if h != new]))
        X = test.drop(columns="y")
        rows.append({"household": new,
                     "own_short_history": mean_absolute_error(test.y, own.predict(X)),
                     "other_homes": mean_absolute_error(test.y, others.predict(X))})
    return pd.DataFrame(rows).set_index("household")


def evaluate_states(readings, test_days=14):
    """Predict each appliance's on/off state one hour ahead."""
    cutoff = readings.timestamp.max().normalize() - pd.Timedelta(days=test_days - 1)
    rows = []
    for h in sorted(readings.household.unique()):
        train, test = split(state_table(readings, h), cutoff)
        model = fit_forest(train, RandomForestClassifier)
        pred = model.predict(test.drop(columns="y"))
        rows.append({"household": h,
                     "forest_accuracy": accuracy_score(test.y, pred),
                     "forest_f1": f1_score(test.y, pred),
                     "last_state_accuracy": accuracy_score(test.y, test.lag_1),
                     "last_state_f1": f1_score(test.y, test.lag_1)})
    return pd.DataFrame(rows).set_index("household")
