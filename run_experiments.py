#!/usr/bin/env python3
"""
Numerical experiments for multi-source regression under response heterogeneity.

Runs the Monte Carlo setups used in the manuscript (phase boundary, phase diagram,
Wasserstein threshold convergence). No figures are written; optional JSON under
--output-dir is gitignored by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from simulation import (
    run_single_trial,
    theoretical_threshold_balanced,
    wasserstein_estimation_error,
)


def experiment_phase_boundary(seeds: int, C_tau: float = 2.0) -> dict:
    K, n, d, sigma = 5, 500, 10, 1.0
    mu_vals = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0]
    out = {}
    for mu in mu_vals:
        rows = {k: [] for k in ("global", "local", "detector")}
        for s in range(seeds):
            r = run_single_trial(K, n, d, mu, sigma, seed=s, C_tau=C_tau)
            for key in rows:
                rows[key].append(r[key])
        out[str(mu)] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in rows.items()}
    out["delta_star"] = theoretical_threshold_balanced(K, d, n, sigma)
    return out


def experiment_phase_diagram(seeds: int, C_tau: float = 2.0) -> dict:
    n, d, sigma = 500, 10, 1.0
    mu_grid = np.linspace(0, 1.5, 16).tolist()
    K_list = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 20]
    grid = []
    for K in K_list:
        row = {"K": K, "delta_star": theoretical_threshold_balanced(K, d, n, sigma), "cells": []}
        for mu in mu_grid:
            gl, lo = [], []
            for s in range(seeds):
                r = run_single_trial(K, n, d, float(mu), sigma, seed=s, C_tau=C_tau)
                gl.append(r["global"])
                lo.append(r["local"])
            row["cells"].append(
                {
                    "mu": float(mu),
                    "log10_global_over_local": float(np.log10((np.mean(gl) + 1e-9) / (np.mean(lo) + 1e-9))),
                }
            )
        grid.append(row)
    return {"mu_grid": mu_grid, "grid": grid}


def experiment_convergence(seeds: int) -> dict:
    K, d, sigma, mu_test = 5, 10, 1.0, 0.5
    n_vals = [100, 200, 500, 1000, 2000, 5000, 10000, 30000]
    series = []
    for nv in n_vals:
        errs = [
            wasserstein_estimation_error(K, nv, d, mu_test, sigma, seed=s * 10_000 + nv)
            for s in range(seeds)
        ]
        series.append({"n": nv, "mean_error": float(np.mean(errs)), "std_error": float(np.std(errs))})
    return {"K": K, "mu": mu_test, "series": series}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run manuscript numerical experiments (no plots).")
    ap.add_argument(
        "--experiments",
        nargs="+",
        choices=("phase_boundary", "phase_diagram", "convergence", "all"),
        default=["all"],
    )
    ap.add_argument("--seeds", type=int, default=50, help="Monte Carlo replicates per setting")
    ap.add_argument("--output-dir", type=str, default="results", help="Optional local JSON output")
    ap.add_argument("--C-tau", type=float, default=2.0, help="Threshold rule multiplier")
    args = ap.parse_args()

    exps = args.experiments
    if "all" in exps:
        exps = ["phase_boundary", "phase_diagram", "convergence"]

    results = {}
    if "phase_boundary" in exps:
        print("Running phase boundary experiment...")
        results["phase_boundary"] = experiment_phase_boundary(args.seeds, args.C_tau)
    if "phase_diagram" in exps:
        print("Running phase diagram experiment...")
        results["phase_diagram"] = experiment_phase_diagram(max(10, args.seeds // 5), args.C_tau)
    if "convergence" in exps:
        print("Running Wasserstein convergence experiment...")
        results["convergence"] = experiment_convergence(args.seeds)

    out_dir = Path(args.output_dir)
    if args.output_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "experiment_summary.json"
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {path}")

    print("Done.")


if __name__ == "__main__":
    main()
