"""Causal equal-total-budget allocation and synthetic burst stress tests.

Train/validation/test: chronological 60/20/20, same features and models as
experiment.py. Calibrate allocation offsets on clean validation predictions.
Each policy uses the same training-derived budget and peak capacity. The
feedback ledger observes only past spending, never future test demand.
"""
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
DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "advanced"
STEPS_PER_DAY = 288
SEED = 42
BUDGET_RATIOS = (0.90, 1.00, 1.10, 1.20)
SCENARIOS = {"original": 0.0, "burst_25pct": 0.25, "burst_50pct": 0.50}
BURST_LENGTH = 6
N_BURSTS = 6
FEEDBACK_HORIZON = 288
STRATEGIES = {
    "Persistence": "Reactive",
    "Moving average": "Moving average",
    "Seasonal naive": "Seasonal naive",
    "Linear regression": "Linear regression",
    "Random forest": "Random forest",
}
COLORS = {"Fixed": "#737e8c", "Reactive": "#db8a2d",
          "Moving average": "#9b72bc", "Seasonal naive": "#b95d79",
          "Linear regression": "#16877d", "Random forest": "#3f75c1"}


def features(traffic):
    """Predict demand at step t using only values at t-1 or earlier."""
    df = pd.DataFrame({"step": np.arange(len(traffic)), "traffic": traffic})
    for lag in (1, 3, 12, STEPS_PER_DAY):
        df[f"lag_{lag}"] = df.traffic.shift(lag)
    for window in (3, 12):
        df[f"mean_{window}"] = df.traffic.shift(1).rolling(window).mean()
    df["hour_sin"] = np.sin(2 * np.pi * df.step / STEPS_PER_DAY)
    df["hour_cos"] = np.cos(2 * np.pi * df.step / STEPS_PER_DAY)
    return df.dropna().reset_index(drop=True)


def train_models(frame, train_end):
    cols = [c for c in frame if c not in ("step", "traffic")]
    train = frame[frame.step < train_end]
    models = {"Linear regression": LinearRegression(),
              "Random forest": RandomForestRegressor(n_estimators=120, max_depth=12,
                                                       random_state=SEED, n_jobs=1)}
    for model in models.values():
        model.fit(train[cols], train.traffic)
    return models, cols


def predict(frame, models, cols):
    result = {"Persistence": frame.lag_1.to_numpy(),
              "Moving average": frame.mean_12.to_numpy(),
              "Seasonal naive": frame[f"lag_{STEPS_PER_DAY}"].to_numpy()}
    for name, model in models.items():
        result[name] = np.maximum(model.predict(frame[cols]), 0)
    return result


def calibrate_offset(pred, budget, ceiling):
    """Validation-only additive offset yielding the planned mean allocation."""
    if not 0 <= budget <= ceiling:
        raise ValueError("Budget must be feasible.")
    lo, hi = -float(np.max(pred)) - ceiling, ceiling
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.mean(np.clip(pred + mid, 0, ceiling)) < budget:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def allocate_online(prediction, offset, budget, ceiling, horizon=FEEDBACK_HORIZON):
    """Exact total budget, known horizon, causal feedback + feasibility bounds.

    Correction uses only cumulative past spending. The feasibility bounds
    ensure the remaining budget can be spent within the shared peak ceiling.
    End-of-horizon spending is therefore a simulator constraint, not a claim
    about actual network controllers.
    """
    n = len(prediction)
    caps = np.empty(n)
    forced = np.zeros(n, dtype=bool)
    spent = 0.0
    total = budget * n
    for t, p in enumerate(prediction):
        periods_left = n - t
        credit = budget * t - spent
        proposed = np.clip(p + offset + credit / min(horizon, periods_left), 0, ceiling)
        remaining = max(0.0, total - spent)
        low = max(0.0, remaining - ceiling * (periods_left - 1))
        high = min(ceiling, remaining)
        # Tiny float error near last step must not invert clipping bounds.
        low = min(low, high)
        cap = float(np.clip(proposed, low, high))
        forced[t] = abs(cap - proposed) > 1e-7
        caps[t] = cap
        spent += cap
    assert np.isclose(caps.sum(), total, atol=1e-6, rtol=1e-10)
    assert np.all((caps >= 0) & (caps <= ceiling + 1e-7))
    return caps, forced


def inject_bursts(traffic, test_start, starts, amplitude):
    result = traffic.copy()
    mask = np.zeros(len(traffic) - test_start, dtype=bool)
    onset = np.zeros_like(mask)
    if amplitude:
        for start in starts:
            result[test_start + start:test_start + start + BURST_LENGTH] += amplitude
            mask[start:start + BURST_LENGTH] = True
            onset[start] = True
    assert np.array_equal(result[:test_start], traffic[:test_start])
    return result, mask, onset


def burst_starts(n, series_number):
    # One independently randomized onset in each of six nonoverlapping blocks.
    # Locations depend only on test length and seed, never its actual values.
    rng = np.random.default_rng(SEED + series_number)
    edges = np.linspace(0, n, N_BURSTS + 1, dtype=int)
    return np.array([rng.integers(a + 12, b - BURST_LENGTH - 12)
                     for a, b in zip(edges[:-1], edges[1:])])


def ratio_pct(num, den):
    return 100 * float(num) / float(den) if den else np.nan


def metrics(actual, capacity, burst_mask, onset_mask, forced):
    unmet = np.maximum(actual - capacity, 0)
    served = np.minimum(actual, capacity)
    return {
        "mean_allocation": capacity.mean(),
        "unmet_demand_pct": ratio_pct(unmet.sum(), actual.sum()),
        "shortage_intervals_pct": 100 * np.mean(unmet > 0),
        "utilization_pct": ratio_pct(served.sum(), capacity.sum()),
        "mean_idle_capacity": np.maximum(capacity - actual, 0).mean(),
        "burst_unmet_pct": ratio_pct(unmet[burst_mask].sum(), actual[burst_mask].sum()),
        "onset_unmet_pct": ratio_pct(unmet[onset_mask].sum(), actual[onset_mask].sum()),
        "forced_intervals_pct": 100 * forced.mean(),
    }


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(DATA / "internet_manifest.csv")
    assert list(manifest.series) == [f"s{i}" for i in range(1, 11)]
    allocation_rows, forecast_rows, events, traces = [], [], [], []
    for row in manifest.itertuples(index=False):
        print(f"Running {row.series}...", flush=True)
        raw = pd.read_csv(DATA / row.csv)
        traffic = raw.traffic.to_numpy(dtype=float)
        assert np.array_equal(raw.step, np.arange(len(raw)))
        assert np.isfinite(traffic).all() and np.all(traffic >= 0)
        n = len(traffic)
        train_end, test_start = int(n * .60), int(n * .80)
        clean = features(traffic)
        models, cols = train_models(clean, train_end)
        validation = clean[(clean.step >= train_end) & (clean.step < test_start)]
        val_pred = predict(validation, models, cols)
        clean_pred = predict(clean[clean.step >= test_start], models, cols)
        train_mean = float(traffic[:train_end].mean())
        train_p90 = float(np.quantile(traffic[:train_end], .90))
        ceiling = float(traffic[:train_end].max() * 1.2)
        starts = burst_starts(n - test_start, int(row.series[1:]))
        for scenario, strength in SCENARIOS.items():
            stressed, burst_mask, onset_mask = inject_bursts(traffic, test_start, starts, strength * train_p90)
            test = features(stressed)
            test = test[test.step >= test_start]
            actual = test.traffic.to_numpy()
            pred = predict(test, models, cols)
            if strength:
                assert burst_mask.sum() == N_BURSTS * BURST_LENGTH and onset_mask.sum() == N_BURSTS
                # Strictly causal: the first injected demand cannot affect its own forecast.
                for name in pred:
                    assert np.allclose(pred[name][:starts[0] + 1], clean_pred[name][:starts[0] + 1])
                for start in starts:
                    events.append({"series": row.series, "scenario": scenario,
                                   "test_offset": start, "absolute_step": test_start + start,
                                   "length_intervals": BURST_LENGTH,
                                   "added_demand": strength * train_p90})
            for model_name, p in pred.items():
                forecast_rows.append({"series": row.series, "scenario": scenario, "model": model_name,
                                      "MAE": mean_absolute_error(actual, p),
                                      "RMSE": np.sqrt(mean_squared_error(actual, p))})
            for factor in BUDGET_RATIOS:
                budget = train_mean * factor
                assert budget <= ceiling
                policies = {"Fixed": (np.full(len(actual), budget), np.zeros(len(actual), dtype=bool), 0.0)}
                for name, p in pred.items():
                    offset = calibrate_offset(val_pred[name], budget, ceiling)
                    # No stress labels or test outcomes enter this rule.
                    c, forced = allocate_online(p, offset, budget, ceiling)
                    policies[STRATEGIES[name]] = (c, forced, offset)
                for name, (c, forced, offset) in policies.items():
                    assert abs(c.mean() - budget) < 1e-7
                    allocation_rows.append({"series": row.series, "scenario": scenario, "budget_ratio": factor,
                                            "strategy": name, "target_budget": budget, "capacity_ceiling": ceiling,
                                            "validation_offset": offset, **metrics(actual, c, burst_mask, onset_mask, forced)})
                if row.series == "s1" and scenario == "burst_50pct" and factor == 1.0:
                    trace = pd.DataFrame({"test_offset": np.arange(len(actual)), "original_demand": traffic[test_start:],
                                          "stressed_demand": actual, "burst": burst_mask, "onset": onset_mask})
                    for name, (c, forced, offset) in policies.items():
                        trace[name] = c
                    traces.append(trace)
    alloc = pd.DataFrame(allocation_rows)
    forecasts = pd.DataFrame(forecast_rows)
    assert len(alloc) == 10 * len(SCENARIOS) * len(BUDGET_RATIOS) * 6
    assert np.max(np.abs(alloc.mean_allocation - alloc.target_budget)) < 1e-7
    alloc.to_csv(OUT / "allocation_by_series.csv", index=False)
    forecasts.to_csv(OUT / "forecast_by_series.csv", index=False)
    metric_cols = ["target_budget", "mean_allocation", "unmet_demand_pct", "shortage_intervals_pct",
                   "utilization_pct", "mean_idle_capacity", "burst_unmet_pct", "onset_unmet_pct",
                   "forced_intervals_pct"]
    avg = alloc.groupby(["scenario", "budget_ratio", "strategy"], as_index=False)[metric_cols].mean()
    avg.to_csv(OUT / "allocation_macro_average.csv", index=False)
    f_avg = forecasts.groupby(["scenario", "model"], as_index=False)[["MAE", "RMSE"]].mean()
    f_avg.to_csv(OUT / "forecast_macro_average.csv", index=False)
    pd.DataFrame(events).to_csv(OUT / "burst_events.csv", index=False)
    trace = pd.concat(traces, ignore_index=True)
    trace.to_csv(OUT / "example_burst_trace.csv", index=False)
    print("\nExact-budget comparison (100% of training mean):")
    print(avg[np.isclose(avg.budget_ratio, 1.0)][
        ["scenario", "strategy", "target_budget", "unmet_demand_pct", "utilization_pct",
         "burst_unmet_pct", "onset_unmet_pct", "forced_intervals_pct"]].round(3).to_string(index=False))
    print("\nMean RMSE per scenario:")
    print(f_avg.pivot(index="model", columns="scenario", values="RMSE").round(3).to_string())
    print(f"Validated {len(alloc)} equal-budget policy runs; maximum budget error {np.max(np.abs(alloc.mean_allocation - alloc.target_budget)):.2e}")
    plot_results(avg, trace)
    print(f"Saved results to {OUT}")


def plot_results(avg, trace):
    focus = ["Fixed", "Reactive", "Linear regression", "Random forest"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    fig.suptitle("Equal total resource budget | 10 operator series", fontweight="bold")
    for ax, scenario, title in zip(axes, ("original", "burst_50pct"),
                                   ("Original test data", "Injected bursts (+50% training P90)")):
        for name in focus:
            d = avg[(avg.scenario == scenario) & (avg.strategy == name)].sort_values("budget_ratio")
            ax.plot(d.budget_ratio * 100, d.unmet_demand_pct, color=COLORS[name], marker="o", label=name)
        ax.set(title=title, xlabel="Budget (% of training mean)", ylabel="Mean unmet demand (%)")
        ax.grid(alpha=.25)
        ax.set_xticks([90, 100, 110, 120])
    axes[0].legend(fontsize=9)
    fig.savefig(OUT / "fair_budget_comparison.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    x = np.arange(len(focus))
    for i, (scenario, label) in enumerate([("burst_25pct", "+25%"), ("burst_50pct", "+50%")]):
        d = avg[(avg.scenario == scenario) & np.isclose(avg.budget_ratio, 1.0)].set_index("strategy")
        bars = ax.bar(x + (i - .5)*.35, d.loc[focus, "burst_unmet_pct"], width=.35, label=label)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=focus, ylabel="Unmet demand during injected bursts (%)",
           title="Burst robustness at equal 100% budget (macro-average)")
    ax.legend(title="Added training P90")
    ax.grid(axis="y", alpha=.25)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    fig.savefig(OUT / "burst_robustness.png", dpi=170)
    plt.close(fig)

    onset = int(trace.loc[trace.onset, "test_offset"].iloc[0])
    d = trace[(trace.test_offset >= onset - 12) & (trace.test_offset < onset + 24)]
    t = (d.test_offset - onset) * 5
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.axvspan(0, BURST_LENGTH * 5, alpha=.12, color="#d65b43", label="Injected burst")
    ax.plot(t, d.original_demand, color="#8c949c", linestyle="--", label="Original demand")
    ax.plot(t, d.stressed_demand, color="#222b3b", linewidth=2.2, label="Stressed demand")
    for name in focus:
        ax.plot(t, d[name], color=COLORS[name], label=name)
    ax.set(title="Example: first injected burst in s1, +50%, equal 100% budget",
           xlabel="Minutes relative to burst onset", ylabel="Demand / capacity (relative units)")
    ax.grid(alpha=.25)
    ax.legend(ncol=2, fontsize=9)
    fig.savefig(OUT / "example_burst_trace.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    run()
