"""Generate SYNTHETIC traffic for testing the data pipeline only."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERVALS_PER_DAY = 24 * 60 // 5
DAYS = 14
rng = np.random.default_rng(42)
step = np.arange(DAYS * INTERVALS_PER_DAY)
hour = (step % INTERVALS_PER_DAY) / 12

# Daily traffic pattern, random variation, and several artificial spikes.
daily = 400 + 250 * np.cos((hour - 18) * 2 * np.pi / 24)
noise = rng.normal(0, 35, len(step))
traffic = np.maximum(daily + noise, 0)
for start in rng.choice(len(step) - 6, size=12, replace=False):
    traffic[start:start + 6] += 150

output = ROOT / "data" / "processed" / "demo_traffic.csv"
output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"step": step, "traffic": traffic.round(3)}).to_csv(output, index=False)
print(f"SYNTHETIC DEMO ONLY: {len(step)} rows -> {output}")
