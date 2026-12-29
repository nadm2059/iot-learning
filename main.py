"""Run the whole pipeline: simulate, (optionally) stream, train and evaluate."""
import argparse
from pathlib import Path

from iot.features import clean
from iot.models import evaluate_energy, evaluate_new_home, evaluate_states
from iot.simulate import simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--households", type=int, default=5)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mqtt", metavar="HOST", help="send readings through a broker")
    p.add_argument("--port", type=int, default=1883)
    args = p.parse_args()
    if args.households < 2 or args.days < 36:
        p.error("need at least 2 households and 36 days")

    readings = simulate(args.households, args.days, args.seed)
    if args.mqtt:
        from iot.mqtt import collect
        readings = collect(readings, args.mqtt, args.port)
        print(f"Received {len(readings)} readings over MQTT")
    readings = clean(readings)

    out = Path("results")
    out.mkdir(exist_ok=True)
    for name, title, table in (
            ("energy_mae", "Next-hour energy, MAE in kWh (lower is better)",
             evaluate_energy(readings)),
            ("new_home_mae", "Home with 10 days of history, MAE in kWh",
             evaluate_new_home(readings)),
            ("device_state", "Next-hour device state (higher is better)",
             evaluate_states(readings))):
        table.to_csv(out / f"{name}.csv")
        print(f"\n{title}\n{table.round(3)}\nAverage:\n{table.mean().round(3)}")


if __name__ == "__main__":
    main()
