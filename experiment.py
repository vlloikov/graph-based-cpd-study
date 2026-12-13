"""Reproducible simulation of streaming change detection on bivariate data."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.spatial import cKDTree
import scipy

SEED = 20261202
N_CAL = 500
N_TEST = 500
T, TAU, HALF, STRIDE, HORIZON, K = 600, 300, 100, 20, 140, 5
ALPHA = 0.05
ENDPOINTS = np.arange(2 * HALF, T + 1, STRIDE)
METHODS = ("mean", "pearson", "knn")
SCENARIOS = ("null", "rho_0.6", "rho_0.9", "mixture_pm0.95")


def stream(rng, scenario):
    """Every coordinate has N(0,1) marginal distribution in every regime."""
    z = rng.standard_normal((T, 2))
    rho = np.zeros(T)
    if scenario == "rho_0.6":
        rho[TAU:] = 0.6
    elif scenario == "rho_0.9":
        rho[TAU:] = 0.9
    elif scenario == "mixture_pm0.95":
        rho[TAU:] = 0.95 * rng.choice([-1, 1], size=T - TAU)
    elif scenario != "null":
        raise ValueError(scenario)
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    return z


def scores(window):
    """Two equal samples; no observations beyond the end of the window."""
    a, b = window[:HALF], window[HALF:]
    mean = np.max(np.abs(a.mean(axis=0) - b.mean(axis=0)))
    pearson = abs(np.corrcoef(a.T)[0, 1] - np.corrcoef(b.T)[0, 1])
    # Directed kNN graph. Observations are distinct with probability one.
    _, neighbors = cKDTree(window).query(window, k=K + 1)
    neighbors = neighbors[:, 1:]
    labels = np.arange(2 * HALF) >= HALF
    same = np.mean(labels[:, None] == labels[neighbors])
    return np.array([mean, pearson, same])


def trajectory(x):
    return np.array([scores(x[t - 2 * HALF:t]) for t in ENDPOINTS])


def first_alarms(trajectory_scores, thresholds):
    alarms = trajectory_scores > thresholds
    return np.array([ENDPOINTS[np.flatnonzero(col)[0]] if col.any() else -1
                     for col in alarms.T])


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(SEED).spawn(1 + len(SCENARIOS))
    rng = np.random.default_rng(seeds[0])
    maxima = np.array([trajectory(stream(rng, "null")).max(axis=0)
                       for _ in range(N_CAL)])
    # Conservative empirical upper quantile; strict > also handles ties.
    thresholds = np.quantile(maxima, 1 - ALPHA, axis=0, method="higher")
    np.savetxt(output / "calibration_maxima.csv", maxima, delimiter=",",
               header=",".join(METHODS), comments="")
    results = []
    with (output / "alarms.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "replicate", *METHODS])
        for scenario, seed in zip(SCENARIOS, seeds[1:]):
            rng = np.random.default_rng(seed)
            alarms = np.array([first_alarms(trajectory(stream(rng, scenario)), thresholds)
                               for _ in range(N_TEST)])
            for j, row in enumerate(alarms):
                writer.writerow([scenario, j, *row])
            for i, method in enumerate(METHODS):
                arr = alarms[:, i]
                detected = (arr > TAU) & (arr <= TAU + HORIZON)
                delays = arr[detected] - TAU
                results.append(dict(scenario=scenario, method=method,
                                    alarm_pct=float(100 * np.mean(arr != -1)),
                                    premature_pct=float(100 * np.mean((arr != -1) & (arr <= TAU))),
                                    detection_pct=None if scenario == "null" else float(100 * detected.mean()),
                                    median_delay=None if scenario == "null" or not len(delays) else float(np.median(delays))))
            print(scenario, results[-3:], flush=True)
    metadata = dict(seed=SEED, n_cal=N_CAL, n_test=N_TEST, T=T, tau=TAU,
                    half=HALF, stride=STRIDE, horizon=HORIZON, k=K, alpha=ALPHA,
                    numpy=np.__version__, scipy=scipy.__version__,
                    thresholds=dict(zip(METHODS, thresholds.tolist())))
    (output / "summary.json").write_text(json.dumps({"metadata": metadata, "results": results}, indent=2))
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(metadata, flush=True)


if __name__ == "__main__":
    run(Path(__file__).parent / "results")
