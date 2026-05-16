# pooling-cliff

Reference implementation for numerical experiments on **minimax-optimal interpolation** between pooled and source-specific regression under response heterogeneity.

This repository contains **Python simulation code only** (no manuscript, figures, or precomputed result files).

## Requirements

- Python 3.9+
- NumPy, SciPy

```bash
pip install -r requirements.txt
```

## Quick check

```bash
python run_experiments.py --experiments phase_boundary --seeds 5
```

## Full experiment suite

```bash
python run_experiments.py --experiments all --seeds 50
```

Optional local summary JSON (not tracked in git):

```bash
python run_experiments.py --experiments all --seeds 50 --output-dir results
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--experiments` | `all` | `phase_boundary`, `phase_diagram`, `convergence`, or `all` |
| `--seeds` | `50` | Monte Carlo replicates per setting |
| `--output-dir` | `results` | Directory for optional JSON (gitignored) |
| `--C-tau` | `2.0` | Threshold-rule multiplier |

## Layout

- `simulation.py` — Gaussian multi-source model, estimators, threshold rule
- `run_experiments.py` — experiment drivers matching the paper setups
