"""Run the existing single-series benchmark for all ten operator Internet series."""
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "outputs"
manifest = pd.read_csv(DATA / "internet_manifest.csv")
if list(manifest["series"]) != [f"s{i}" for i in range(1, 11)]:
    raise ValueError("Expected all ten Internet series; run prepare_data.py first.")

all_forecasts = []
all_allocations = []
for row in manifest.itertuples(index=False):
    path = DATA / row.csv
    print(f"Running {row.series} ({row.samples} samples)...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / "experiment.py"), str(path)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    result = OUTPUT / path.stem
    forecasts = pd.read_csv(result / "forecast_metrics.csv").assign(series=row.series)
    allocations = pd.read_csv(result / "allocation_metrics.csv").assign(series=row.series)
    all_forecasts.append(forecasts)
    all_allocations.append(allocations)
    print(f"Completed {row.series}", flush=True)

forecast_df = pd.concat(all_forecasts, ignore_index=True)
allocation_df = pd.concat(all_allocations, ignore_index=True)
out = OUTPUT / "internet_summary"
out.mkdir(parents=True, exist_ok=True)

# Each individually scaled time series has equal weight; these are not pooled bps.
forecast_summary = forecast_df.groupby("model")[["MAE", "RMSE"]].mean().sort_values("RMSE")
forecast_summary["best_RMSE_series_count"] = (
    forecast_df.loc[forecast_df.groupby("series")["RMSE"].idxmin(), "model"]
    .value_counts().reindex(forecast_summary.index, fill_value=0)
)
allocation_summary = allocation_df.groupby("strategy")[
    ["mean_allocation", "unmet_demand_pct", "shortage_intervals_pct", "utilization_pct", "mean_idle_capacity"]
].mean()
forecast_df.to_csv(out / "forecast_by_series.csv", index=False)
allocation_df.to_csv(out / "allocation_by_series.csv", index=False)
forecast_summary.to_csv(out / "forecast_macro_average.csv")
allocation_summary.to_csv(out / "allocation_macro_average.csv")
print("\nForecast mean across ten series:")
print(forecast_summary.round(3).to_string())
print("\nAllocation mean across ten series:")
print(allocation_summary.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained")
fig.suptitle("Operator Internet KPI benchmark | 10 independently scaled series", fontweight="bold")
scores = forecast_df.pivot(index="series", columns="model", values="RMSE")
order = list(forecast_summary.index)
axes[0].barh(order, forecast_summary.loc[order, "RMSE"], color="#297f85", alpha=0.8)
for pos, name in enumerate(order):
    axes[0].scatter(scores[name], [pos] * len(scores), marker="|", s=75, color="#16373a")
axes[0].invert_yaxis()
axes[0].set_xlabel("RMSE (relative units)")
axes[0].set_title("Mean (bars) and individual series (ticks)")
axes[0].grid(axis="x", alpha=.25)

labels = {
    "Fixed (train P90)": "Fixed",
    "Reactive (last observed)": "Reactive",
    "Predictive (Linear regression)": "Linear regression",
    "Predictive (Random forest)": "Random forest",
    "Predictive (Moving average)": "Moving average",
    "Predictive (Seasonal naive)": "Seasonal naive",
}
for name, row in allocation_summary.iterrows():
    axes[1].scatter(row["mean_allocation"], row["unmet_demand_pct"], s=75, label=labels.get(name, name))
axes[1].set_xlabel("Mean allocated capacity (relative units)")
axes[1].set_ylabel("Mean unmet demand (%)")
axes[1].set_title("Allocation trade-off (equal series weights)")
axes[1].grid(alpha=.25)
axes[1].legend(fontsize=9)
fig.savefig(out / "internet_benchmark_summary.png", dpi=170)
plt.close(fig)
print(f"Saved aggregate results in {out}")
