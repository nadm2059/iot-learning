"""Simulate hourly smart-appliance readings for several households."""
import numpy as np
import pandas as pd

# appliance: (watts when on, hours of the day when use is likely)
APPLIANCES = {
    "fridge": (150, range(24)),
    "washer": (500, (8, 9, 10, 18, 19)),
    "ac": (1500, (13, 14, 15, 16, 17, 18)),
    "tv": (100, (7, 18, 19, 20, 21, 22)),
    "oven": (2000, (7, 12, 18, 19)),
}


def household_profile(index, seed):
    """Each home has its own schedule shift, usage level and power draw."""
    rng = np.random.default_rng([seed, index])
    return {
        "id": f"house_{index}",
        "shift": int(rng.integers(-2, 3)),
        "activity": float(rng.uniform(0.7, 1.2)),
        "scale": {a: float(rng.uniform(0.8, 1.25)) for a in APPLIANCES},
    }


def simulate(households=5, days=60, seed=42):
    """Return rows of (timestamp, household, device, state, power_w)."""
    stamps = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    rows = []
    for h in range(households):
        home = household_profile(h, seed)
        rng = np.random.default_rng([seed, h, 1])
        for device, (watts, busy) in APPLIANCES.items():
            state = 0
            for ts in stamps:
                likely = (ts.hour - home["shift"]) % 24 in busy
                p = 0.6 * home["activity"] if likely else 0.04
                if ts.day_of_week >= 5 and device != "fridge":
                    p *= 1.2
                if state:  # appliances tend to stay on once started
                    p += 0.15
                if device == "fridge":
                    p = 0.9
                state = int(rng.random() < min(p, 0.97))
                noise = rng.normal(1, 0.08)
                power = watts * home["scale"][device] * noise if state else 2.0
                rows.append((ts, home["id"], device, state, round(power, 1)))
    return pd.DataFrame(rows, columns=["timestamp", "household", "device",
                                       "state", "power_w"])
