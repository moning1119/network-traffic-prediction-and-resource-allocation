"""Validate and visualize one regularly sampled, standardized traffic series."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERVALS_PER_DAY = 288

parser = argparse.ArgumentParser()
parser.add_argument("csv", type=Path, help="CSV with step and traffic columns")
args = parser.parse_args()
df = pd.read_csv(args.csv)

if not {"step", "traffic"}.issubset(df.columns):
    raise ValueError("Expected columns: step, traffic")
df = df[["step", "traffic"]].apply(pd.to_numeric, errors="raise")
if len(df) < 2 or not np.isfinite(df.to_numpy()).all():
    raise ValueError("Traffic data must contain at least two finite rows")
if not np.array_equal(df["step"].to_numpy(), np.arange(len(df))):
    raise ValueError("step must be ordered, unique, and consecutive from zero")
if (df["traffic"] < 0).any():
    raise ValueError("Traffic values must be nonnegative")

print(df.head())
print(df["traffic"].describe())
print(f"Number of samples: {len(df)}")
print(f"Duration: {len(df) / INTERVALS_PER_DAY:.2f} days")

fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
label = "SYNTHETIC DEMO ONLY" if args.csv.stem.startswith("demo_") else args.csv.stem
fig.suptitle(f"Traffic overview | {label}", fontweight="bold")
axes[0].plot(df["step"] / INTERVALS_PER_DAY, df["traffic"], linewidth=0.7)
axes[0].set(xlabel="Elapsed days", ylabel="Traffic (relative units)",
            title="Complete time series")
daily = df.assign(day_slot=df["step"] % INTERVALS_PER_DAY).groupby("day_slot")["traffic"].mean()
axes[1].plot(daily.index / 12, daily.values, color="#188577")
axes[1].set(xlabel="Hours within 24-hour data cycle", ylabel="Mean traffic (relative units)",
            title="Mean daily pattern (relative time)")
for ax in axes:
    ax.grid(alpha=0.25)
output = ROOT / "outputs" / f"{args.csv.stem}_overview.png"
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=150)
plt.close(fig)
print(f"Saved overview: {output}")
