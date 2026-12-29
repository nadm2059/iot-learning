# Collaborative IoT Learning and Multi-Device Modeling

Forecasts next-hour energy use and appliance on/off states for several households,
using Random Forest and ARIMA models. **All data is simulated.**

## Run

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python main.py                     # no broker needed
    python -m pytest

To stream the readings over MQTT (needs Docker, or any local MQTT broker):

    docker compose up -d
    python main.py --mqtt localhost

Results are printed and saved to `results/`.

## Layout

| File | Purpose |
|---|---|
| `iot/simulate.py` | Five appliances in each of several homes, hourly |
| `iot/mqtt.py` | One virtual node per home publishes; a collector subscribes |
| `iot/features.py` | Cleaning, lag and calendar features |
| `iot/models.py` | Random Forest, ARIMA, baselines, collaboration experiments |

## Method

- The last 14 days are held out. Splits are by time, and features use past values only.
- Each forecast is one hour ahead.
- **Local:** a home's own model. **Pooled:** one model trained on all homes' data.
  **Shared:** average of all homes' local models, without exchanging raw readings.
  This is model sharing, not federated training of a single model.

## Results (5 homes, 60 days, seed 42)

Next-hour energy, average MAE in kWh (lower is better):

| Method | MAE |
|---|---|
| Last hour (baseline) | 0.717 |
| Same hour yesterday (baseline) | 0.650 |
| ARIMA | 0.675 |
| Random Forest, local | 0.570 |
| Random Forest, pooled | 0.575 |
| Random Forest, shared | 0.628 |

For a home with only 10 days of history, models from other homes scored 0.607
against 0.619 for its own model, a small difference that varied by home.

Device state: 86.6% accuracy (F1 0.793), against 80.1% (F1 0.706) for repeating
the last state.

## Limits

Simulated behaviour is more regular than real homes, so these numbers do not show
real-world performance. The broker setup has no authentication or encryption and is
for local testing only.
