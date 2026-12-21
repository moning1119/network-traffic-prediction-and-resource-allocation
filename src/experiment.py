"""One-step-ahead traffic forecasting and capacity-allocation benchmark.

All features are based on observations before the target time.
Train/validation/test are chronological. Validation sets reserves; test is held out.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
STEPS_PER_DAY = 288
SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("csv", type=Path)
args = parser.parse_args()
raw = pd.read_csv(args.csv)
if not {"step", "traffic"}.issubset(raw.columns):
    raise ValueError("CSV requires step and traffic columns.")
raw = raw[["step", "traffic"]].apply(pd.to_numeric, errors="raise")
if (not np.isfinite(raw.to_numpy()).all()
        or not np.array_equal(raw["step"].to_numpy(), np.arange(len(raw)))
        or (raw["traffic"] < 0).any()):
    raise ValueError("Need ordered, consecutive steps starting at zero and finite nonnegative traffic.")
if len(raw) < STEPS_PER_DAY * 5:
    raise ValueError("At least five days of 5-minute data required.")

# Forecast target is traffic[t]; only t-1 and earlier values are used.
data = raw.copy()
for lag in [1, 3, 12, STEPS_PER_DAY]:
    data[f"lag_{lag}"] = data["traffic"].shift(lag)
for window in [3, 12]:
    data[f"mean_{window}"] = data["traffic"].shift(1).rolling(window).mean()
data["hour_sin"] = np.sin(2 * np.pi * data["step"] / STEPS_PER_DAY)
data["hour_cos"] = np.cos(2 * np.pi * data["step"] / STEPS_PER_DAY)
data = data.dropna().reset_index(drop=True)
feature_cols = [c for c in data.columns if c not in ("step", "traffic")]

# Split by original time, before dropping lag warm-up.
train_end = int(len(raw) * 0.60)
val_end = int(len(raw) * 0.80)
train = data[data["step"] < train_end]
val = data[(data["step"] >= train_end) & (data["step"] < val_end)]
test = data[data["step"] >= val_end]
assert train["step"].max() < val["step"].min() < test["step"].min()
print(f"Samples after lag warm-up: train={len(train)}, validation={len(val)}, test={len(test)}")
print(f"Dataset: {args.csv.name}")

models = {
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(n_estimators=120, max_depth=12,
                                           random_state=SEED, n_jobs=1),
}
for model in models.values():
    model.fit(train[feature_cols], train["traffic"])

def forecast(frame):
    predictions = {
        "Persistence": frame["lag_1"].to_numpy(),
        "Moving average": frame["mean_12"].to_numpy(),
        "Seasonal naive": frame[f"lag_{STEPS_PER_DAY}"].to_numpy(),
    }
    for name, model in models.items():
        predictions[name] = np.maximum(model.predict(frame[feature_cols]), 0)
    return predictions

val_pred = forecast(val)
test_pred = forecast(test)
actual = test["traffic"].to_numpy()
val_actual = val["traffic"].to_numpy()
forecast_metrics = pd.DataFrame([
    {"model": name, "MAE": mean_absolute_error(actual, pred),
     "RMSE": np.sqrt(mean_squared_error(actual, pred))}
    for name, pred in test_pred.items()
]).sort_values("RMSE")

# All strategies share an illustrative capacity ceiling, set using training data.
# Reserve is the nonnegative 90th percentile of validation forecast residuals.
# This targets roughly 90% validation coverage, not a guarantee on test data.
ceiling = float(raw.loc[raw["step"] < train_end, "traffic"].max() * 1.2)
fixed = float(raw.loc[raw["step"] < train_end, "traffic"].quantile(0.90))
capacities = {"Fixed (train P90)": np.full(len(test), fixed)}
reserves = {}
for name, pred in test_pred.items():
    reserve = max(0.0, float(np.quantile(val_actual - val_pred[name], 0.90)))
    strategy = "Reactive (last observed)" if name == "Persistence" else f"Predictive ({name})"
    reserves[strategy] = reserve
    capacities[strategy] = np.clip(pred + reserve, 0, ceiling)

def capacity_metrics(name, capacity):
    served = np.minimum(actual, capacity)
    unmet = np.maximum(actual - capacity, 0)
    idle = np.maximum(capacity - actual, 0)
    return {
        "strategy": name,
        "reserve": reserves.get(name, 0.0),
        "mean_allocation": np.mean(capacity),
        "unmet_demand_pct": 100 * unmet.sum() / actual.sum() if actual.sum() else 0.0,
        "shortage_intervals_pct": 100 * np.mean(unmet > 0),
        "utilization_pct": 100 * served.sum() / capacity.sum() if capacity.sum() else 0.0,
        "mean_idle_capacity": np.mean(idle),
    }

allocation_metrics = pd.DataFrame([capacity_metrics(n, c) for n, c in capacities.items()])
output = ROOT / "outputs" / args.csv.stem
output.mkdir(parents=True, exist_ok=True)
forecast_metrics.to_csv(output / "forecast_metrics.csv", index=False)
allocation_metrics.to_csv(output / "allocation_metrics.csv", index=False)
pred_table = pd.DataFrame({"step": test["step"].to_numpy(), "actual": actual})
for name, pred in test_pred.items():
    pred_table[f"prediction_{name}"] = pred
for name, cap in capacities.items():
    pred_table[f"capacity_{name}"] = cap
pred_table.to_csv(output / "predictions.csv", index=False)
print("\nForecast metrics (test):")
print(forecast_metrics.round(3).to_string(index=False))
print("\nAllocation metrics (test):")
print(allocation_metrics.round(3).to_string(index=False))
print(f"Shared capacity ceiling: {ceiling:.3f} relative units")

label = "SYNTHETIC DEMO ONLY" if args.csv.stem.startswith("demo_") else args.csv.stem
# Choose a model based ONLY on validation RMSE.
selected = min(val_pred, key=lambda n: mean_squared_error(val_actual, val_pred[n]))
selected_strategy = "Reactive (last observed)" if selected == "Persistence" else f"Predictive ({selected})"
fig, axes = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
fig.suptitle(f"Forecast and allocation benchmark | {label}", fontweight="bold")
count = min(STEPS_PER_DAY, len(test))
x = (test["step"].to_numpy()[:count] - test["step"].iloc[0]) / 12
axes[0].plot(x, actual[:count], color="#24344a", label="Actual demand")
axes[0].plot(x, test_pred[selected][:count], color="#008f83", label=f"Forecast: {selected}")
axes[0].plot(x, capacities["Fixed (train P90)"][:count], linestyle="--", label="Fixed")
axes[0].plot(x, capacities["Reactive (last observed)"][:count], color="#8c6bb1", linestyle=":", alpha=.8, label="Reactive")
if selected_strategy != "Reactive (last observed)":
    axes[0].plot(x, capacities[selected_strategy][:count], color="#d17b20", alpha=.85, label=selected_strategy)
axes[0].set(title="First 24 hours of held-out test period",
            xlabel="Elapsed test hours", ylabel="Traffic / capacity (relative units)")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=.25)
for _, row in allocation_metrics.iterrows():
    short = row["strategy"]
    axes[1].scatter(row["mean_allocation"], row["unmet_demand_pct"], s=60, label=short)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9)
axes[1].set(title="Allocation trade-off (lower-left is preferable)",
            xlabel="Mean allocated capacity (relative units)", ylabel="Unmet demand (%)")
axes[1].grid(alpha=.25)
fig.savefig(output / "benchmark.png", dpi=150)
plt.close(fig)
print(f"Saved results: {output}")


