"""
Synthetic Dataset Generator for AQOCI Expanded Experiments
==========================================================
Generates four experimental sweeps for the AQOCI paper:
  1. Cluster separation sweep (fixed k=3, d=2)
  2. k sweep (fixed separation, d=2)
  3. Dimensionality sweep (fixed k=3, fixed separation)
  4. Sample size sweep (fixed k=3, d=2, for classical solvers)

Each sweep varies one factor while holding the others constant.
Datasets are saved as .npy files with accompanying metadata JSON.
"""

import numpy as np
import json
import os
from sklearn.datasets import make_blobs


OUTPUT_DIR = "synthetic_datasets"
RANDOM_SEED = 0


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_dataset(X, y, centers, name, sweep_dir, metadata):
    """Save dataset arrays and metadata."""
    path = os.path.join(sweep_dir, name)
    ensure_dir(path)
    np.save(os.path.join(path, "X.npy"), X)
    np.save(os.path.join(path, "y.npy"), y)
    np.save(os.path.join(path, "centers.npy"), centers)
    with open(os.path.join(path, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved: {name} | X shape: {X.shape}, k={len(centers)}")


# ============================================================
# SWEEP 1: Cluster Separation
# Fixed: k=3, d=2, n=250, sigma=0.5
# Varied: distance between cluster centers
# ============================================================
def generate_separation_sweep():
    print("\n=== Sweep 1: Cluster Separation ===")
    sweep_dir = os.path.join(OUTPUT_DIR, "sweep_separation")
    ensure_dir(sweep_dir)

    k, d, n, sigma = 3, 2, 250, 0.5

    configs = {
        # Heavy overlap — centers very close, sigma dominates
        "heavy_overlap": {
            "centers": np.array([[1.0, 1.0], [1.5, 2.0], [2.0, 1.5]]),
            "description": "Heavy overlap: center spacing ~1.0, sigma=0.5",
        },
        # Moderate overlap — your current paper setup
        "moderate_overlap": {
            "centers": np.array([[1.0, 6.0], [2.0, 4.0], [3.0, 5.0]]),
            "description": "Moderate overlap (original paper setup)",
        },
        # Mild separation — clusters distinguishable but some boundary mixing
        "mild_separation": {
            "centers": np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]]),
            "description": "Mild separation: center spacing ~7.0, sigma=0.5",
        },
        # Well separated — clusters clearly distinct
        "well_separated": {
            "centers": np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]]),
            "description": "Well separated: center spacing ~14-20, sigma=0.5",
        },
        # Extreme separation — no overlap at all
        "extreme_separation": {
            "centers": np.array([[0.0, 0.0], [50.0, 50.0], [100.0, 0.0]]),
            "description": "Extreme separation: center spacing ~50-100, sigma=0.5",
        },
    }

    for name, cfg in configs.items():
        X, y = make_blobs(
            n_samples=n,
            centers=cfg["centers"],
            cluster_std=sigma,
            random_state=RANDOM_SEED,
        )
        metadata = {
            "sweep": "separation",
            "n": n, "k": k, "d": d, "sigma": sigma,
            "centers": cfg["centers"].tolist(),
            "description": cfg["description"],
        }
        save_dataset(X, y, cfg["centers"], name, sweep_dir, metadata)


# ============================================================
# SWEEP 2: Number of Clusters (k)
# Fixed: d=2, n=500, well-separated (centers on circle)
# Varied: k in {3, 5, 7, 10}
# ============================================================
def generate_k_sweep():
    print("\n=== Sweep 2: Number of Clusters (k) ===")
    sweep_dir = os.path.join(OUTPUT_DIR, "sweep_k")
    ensure_dir(sweep_dir)

    d, n, sigma, radius = 2, 500, 0.5, 10.0
    k_values = [3, 5, 7, 10]

    for k in k_values:
        # Place centers evenly on a circle of given radius
        angles = np.linspace(0, 2 * np.pi, k, endpoint=False)
        centers = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])

        X, y = make_blobs(
            n_samples=n,
            centers=centers,
            cluster_std=sigma,
            random_state=RANDOM_SEED,
        )
        name = f"k{k}"
        metadata = {
            "sweep": "k",
            "n": n, "k": k, "d": d, "sigma": sigma,
            "radius": radius,
            "centers": centers.tolist(),
            "description": f"k={k} clusters on circle of radius {radius}",
        }
        save_dataset(X, y, centers, name, sweep_dir, metadata)


# ============================================================
# SWEEP 3: Dimensionality
# Fixed: k=3, n=500, well-separated
# Varied: d in {2, 5, 10, 20}
# Centers placed along axis-aligned directions for clarity
# ============================================================
def generate_dimensionality_sweep():
    print("\n=== Sweep 3: Dimensionality ===")
    sweep_dir = os.path.join(OUTPUT_DIR, "sweep_dimensionality")
    ensure_dir(sweep_dir)

    k, n, sigma, spacing = 3, 500, 0.5, 10.0
    d_values = [2, 5, 10 ]

    for d in d_values:
        # Place k centers along the first axis, zero elsewhere
        # This keeps inter-center distance constant across dimensions
        centers = np.zeros((k, d))
        for i in range(k):
            centers[i, 0] = i * spacing  # [0, 10, 20] along dim 0

        X, y = make_blobs(
            n_samples=n,
            centers=centers,
            cluster_std=sigma,
            random_state=RANDOM_SEED,
        )
        name = f"d{d}"
        metadata = {
            "sweep": "dimensionality",
            "n": n, "k": k, "d": d, "sigma": sigma,
            "spacing": spacing,
            "centers": centers.tolist(),
            "description": f"d={d} dimensions, k={k}, spacing={spacing} along axis 0",
        }
        save_dataset(X, y, centers, name, sweep_dir, metadata)


# ============================================================
# SWEEP 4: Sample Size (classical solvers only)
# Fixed: k=3, d=2, moderate separation
# Varied: n in {50, 100, 250, 500, 1000, 2500}
# ============================================================
def generate_sample_size_sweep():
    print("\n=== Sweep 4: Sample Size ===")
    sweep_dir = os.path.join(OUTPUT_DIR, "sweep_sample_size")
    ensure_dir(sweep_dir)

    k, d, sigma = 3, 2, 0.5
    # Use moderate separation (similar to MOTIF-like complexity)
    centers = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]])
    n_values = [50, 100, 250, 500]

    for n in n_values:
        X, y = make_blobs(
            n_samples=n,
            centers=centers,
            cluster_std=sigma,
            random_state=RANDOM_SEED,
        )
        name = f"n{n}"
        metadata = {
            "sweep": "sample_size",
            "n": n, "k": k, "d": d, "sigma": sigma,
            "centers": centers.tolist(),
            "description": f"n={n} samples, moderate separation",
        }
        save_dataset(X, y, centers, name, sweep_dir, metadata)


# ============================================================
# Summary manifest
# ============================================================
def write_manifest():
    manifest = {
        "sweep_separation": {
            "description": "Vary inter-cluster distance; fixed k=3, d=2, n=250",
            "configs": ["heavy_overlap", "moderate_overlap", "mild_separation",
                        "well_separated", "extreme_separation"],
        },
        "sweep_k": {
            "description": "Vary number of clusters; fixed d=2, n=500, centers on circle",
            "configs": ["k3", "k5", "k7", "k10"],
        },
        "sweep_dimensionality": {
            "description": "Vary feature dimensions; fixed k=3, n=500, axis-aligned centers",
            "configs": ["d2", "d5", "d10", "d20"],
        },
        "sweep_sample_size": {
            "description": "Vary n for classical solver scaling; fixed k=3, d=2",
            "configs": ["n50", "n100", "n250", "n500", "n1000", "n2500"],
        },
    }
    with open(os.path.join(OUTPUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written to {OUTPUT_DIR}/manifest.json")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("Generating synthetic datasets for AQOCI experiments")
    print("=" * 55)

    ensure_dir(OUTPUT_DIR)
    generate_separation_sweep()
    generate_k_sweep()
    generate_dimensionality_sweep()
    generate_sample_size_sweep()
    write_manifest()

    print("\n✓ All datasets generated.")
    print(f"  Output directory: {OUTPUT_DIR}/")
    print("\nNext step: run your AQOCI pipeline on each dataset directory.")
    print("Load with: X = np.load('X.npy'); y = np.load('y.npy')")



