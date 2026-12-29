"""Turn raw readings into model inputs that only use past information."""
import pandas as pd


def clean(readings):
    """Drop duplicate and impossible readings (MQTT can deliver twice)."""
    r = readings.drop_duplicates(["timestamp", "household", "device"])
    r = r[(r.power_w >= 0) & r.state.isin([0, 1])].copy()
    r["timestamp"] = pd.to_datetime(r.timestamp)
    return r.sort_values(["household", "device", "timestamp"])


def calendar(index):
    """Calendar values of the hour being predicted (known in advance)."""
    return pd.DataFrame({"hour": index.hour, "weekday": index.day_of_week},
                        index=index)


def energy_series(readings, household):
    """Hourly household energy in kWh. Short gaps are interpolated."""
    one = readings[readings.household == household]
    s = one.groupby("timestamp").power_w.sum() / 1000
    return s.asfreq("h").interpolate(limit=3).ffill()


def energy_table(series):
    """One row per hour: target y and features from earlier hours only."""
    t = calendar(series.index)
    for lag in (1, 2, 3, 24, 168):
        t[f"lag_{lag}"] = series.shift(lag)
    t["mean_24"] = series.shift(1).rolling(24).mean()
    t["y"] = series
    return t.dropna()


def state_table(readings, household):
    """One row per device and hour, predicting whether the device is on."""
    one = readings[readings.household == household]
    parts = []
    for device, g in one.groupby("device"):
        s = g.set_index("timestamp").state.asfreq("h")
        t = calendar(s.index)
        t["device"] = sorted(one.device.unique()).index(device)
        for lag in (1, 2, 24, 168):
            t[f"lag_{lag}"] = s.shift(lag)
        t["y"] = s
        parts.append(t.dropna())
    return pd.concat(parts).sort_index()
