from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DriftConfig:
    psi_threshold: float = 0.25
    n_buckets: int = 10


def population_stability_index(reference: pd.Series, current: pd.Series, n_buckets: int = 10) -> float:
    quantiles = np.linspace(0, 1, n_buckets + 1)
    bins = np.unique(np.quantile(reference, quantiles))

    # If values are constant, no distributional movement can be measured.
    if len(bins) < 2:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)

    ref_perc = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, 1)
    cur_perc = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, 1)

    psi = np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc))
    return float(psi)


def should_trigger_retraining(psi_value: float, threshold: float) -> bool:
    return psi_value > threshold


def run_sample_monitor(config: DriftConfig) -> None:
    rng = np.random.default_rng(42)
    reference_confidence = pd.Series(rng.normal(loc=0.78, scale=0.06, size=2000))
    current_confidence = pd.Series(rng.normal(loc=0.64, scale=0.10, size=800))

    psi_value = population_stability_index(
        reference=reference_confidence,
        current=current_confidence,
        n_buckets=config.n_buckets,
    )

    triggered = should_trigger_retraining(psi_value, config.psi_threshold)

    print(f"PSI: {psi_value:.4f}")
    print(f"Threshold: {config.psi_threshold:.2f}")
    print(f"Retraining alert: {'YES' if triggered else 'NO'}")


if __name__ == "__main__":
    run_sample_monitor(DriftConfig())
