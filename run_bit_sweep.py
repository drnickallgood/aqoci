"""
Bit-Resolution Sweep for AQOCI (R1.2)
=====================================
Varies the binary encoding resolution (bits) on a target config to
characterize the trade-off between encoding precision, QUBO size,
solver runtime, and clustering quality.

Demonstrates that the V-measure plateau is an encoding-resolution
artifact, not a fundamental limit of the formulation.

Usage:
  python run_bit_sweep.py <sweep_name> <config_name>
  e.g. python run_bit_sweep.py sweep_separation well_separated
"""

import numpy as np
import json
import os
import csv
import sys
import time
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
)

import qubo

DATASET_DIR = "synthetic_datasets"
RESULTS_DIR = "experiment_results"
RANDOM_SEED = 0

N_INIT = 10
MAX_ITER = 10000
TOL = 1e-4

DELTA1 = 50
DELTA2 = 100
NUM_SWEEPS = 2000
NUM_READS = 2000
TABU_TIMEOUT = 10000

# Bit values to sweep
BIT_VALUES = [3, 6]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def aqoci_centroids_bits(X, k, bits, solver="sim"):
    """
    AQOCI centroid computation with a parameterized bit resolution.

    Returns (centroids, qubo_size, solve_time) or (None, qubo_size, solve_time)
    on shape failure. prec_list is derived from bits so the encoding stays
    consistent with bits_no.
    """
    v = np.transpose(X)
    upper_limit = float(v.max())
    lower_limit = float(v.min())

    # prec_list MUST track bits: exponents from (bits-1) down to 0
    prec_list = list(range(bits - 1, -1, -1))

    qubo_vars = qubo.Parser(v, k)
    v_dict, x_dict, x_dict_rev, p, n, w_dict = qubo_vars.get_vars()

    if n <= 50:
        adaptive_iter = 4
    elif n <= 100:
        adaptive_iter = 6
    else:
        adaptive_iter = 8

    qubo_size = None
    t0 = time.perf_counter()
    try:
        myqubo = qubo.QuboA(
            v, v_dict, x_dict, x_dict_rev, prec_list,
            k, p, n, DELTA1, DELTA2,
            upper_limit, lower_limit, bits,
            NUM_SWEEPS, NUM_READS, TABU_TIMEOUT,
            solver, adaptive_iter
        )

        qubo_size = len(myqubo.Q_total)

        qcenters = myqubo.get_quantum_centers()
        centroids = np.array(qcenters)
        solve_time = time.perf_counter() - t0

		# Scale-evidence logging — captured by tee
        print(f"    [scale] bits={bits} final scale_list={myqubo.scale_list}")
        print(f"    [offset] bits={bits} final offset_list={myqubo.offset_list}")

        if centroids.shape != (k, X.shape[1]):
            print(f"    WARNING: centroid shape {centroids.shape} "
                  f"!= expected ({k}, {X.shape[1]})")
            return None, qubo_size, solve_time

        return centroids, qubo_size, solve_time

    except Exception as e:
        solve_time = time.perf_counter() - t0
        print(f"    AQOCI failed (bits={bits}): {e}")
        return None, qubo_size, solve_time


def compute_metrics(X, y_true, labels, km):
    return {
        "inertia": round(km.inertia_, 4),
        "iterations": km.n_iter_,
        "silhouette": round(silhouette_score(X, labels), 4),
        "homogeneity": round(homogeneity_score(y_true, labels), 4),
        "completeness": round(completeness_score(y_true, labels), 4),
        "v_measure": round(v_measure_score(y_true, labels), 4),
    }


def run_bit_sweep(sweep_name, config_name):
    config_path = os.path.join(DATASET_DIR, sweep_name, config_name)
    if not os.path.isdir(config_path):
        print(f"Config not found: {config_path}")
        return

    X = np.load(os.path.join(config_path, "X.npy"))
    y = np.load(os.path.join(config_path, "y.npy"))
    with open(os.path.join(config_path, "metadata.json")) as f:
        meta = json.load(f)
    k = meta["k"]

    print(f"Bit sweep on {sweep_name}/{config_name} "
          f"(n={meta['n']}, k={k}, d={meta['d']})")
    print("=" * 50)

    all_rows = []
    for bits in BIT_VALUES:
        print(f"\n  bits={bits} ...", flush=True)
        centroids, qubo_size, solve_time = aqoci_centroids_bits(
            X, k, bits, solver="sim"
        )

        row = {
            "sweep": sweep_name,
            "config": config_name,
            "n": meta["n"], "k": k, "d": meta["d"], "sigma": meta["sigma"],
            "bits": bits,
            "qubo_size": qubo_size,
            "solve_time_s": round(solve_time, 3),
        }

        if centroids is None:
            print(f"    FAILED (qubo_size={qubo_size}, "
                  f"time={solve_time:.1f}s)")
            row.update({m: None for m in
                        ["inertia", "iterations", "silhouette",
                         "homogeneity", "completeness", "v_measure"]})
        else:
            km = KMeans(n_clusters=k, init=centroids, n_init=1,
                        max_iter=MAX_ITER, tol=TOL,
                        random_state=RANDOM_SEED)
            km.fit(X)
            metrics = compute_metrics(X, y, km.labels_, km)
            row.update(metrics)
            print(f"    V={metrics['v_measure']:.3f}  "
                  f"inertia={metrics['inertia']:.1f}  "
                  f"qubo_size={qubo_size}  time={solve_time:.1f}s")

        all_rows.append(row)

        # Incremental save after every bit value (survives OOM / crashes)
        ensure_dir(RESULTS_DIR)
        out = os.path.join(RESULTS_DIR,
                           f"bit_sweep_{sweep_name}_{config_name}.csv")
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\nResults saved: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python run_bit_sweep.py <sweep_name> <config_name>")
        print("  e.g. python run_bit_sweep.py sweep_separation well_separated")
        sys.exit(1)
    run_bit_sweep(sys.argv[1], sys.argv[2])


