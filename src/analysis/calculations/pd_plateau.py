# SPDX-License-Identifier: GPL-2.0-only
"""Raw-PD fragmentation and energy stabilisation diagnostics.

Uses the simulation's *recorded* physical-bar recoverable energy, fracture
energy, external work and RAW fragment count. Never uses PD filtered fragments.
The plateau assessment describes the observed tail, not future convergence.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_HISTORY = (
    "step", "time", "elastic_energy", "kinetic_energy", "fracture_energy",
    "external_work", "energy_error",
)
REQUIRED_DIAGNOSTICS = ("step", "raw_num_fragments", "elastic_energy_breakable")


def prepare_pd_plateau(history: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Join both PD histories by exact timestep; compute physical interface energy.

    ``elastic_energy_breakable`` in the fixed solver represents interior
    physical–physical bonds. The difference to ``elastic_energy`` is the
    physical contribution of physical–ghost interface bonds; those interface
    bonds are now *breakable*, despite an old diagnostic script naming them
    'nonbreakable'.
    """
    for key in REQUIRED_HISTORY:
        if key not in history:
            raise ValueError(f"results.out is missing {key!r}")
    for key in REQUIRED_DIAGNOSTICS:
        if key not in diagnostics:
            raise ValueError(f"pd_diagnostics.out is missing {key!r}")

    h = history.loc[:, list(REQUIRED_HISTORY)].copy()
    d = diagnostics.loc[:, list(REQUIRED_DIAGNOSTICS)].copy()
    for name, table in (("results.out", h), ("pd_diagnostics.out", d)):
        if table["step"].duplicated().any():
            raise ValueError(f"{name} has duplicate timestep records")
    # Do not fabricate time interpolation between saved diagnostic snapshots.
    result = h.merge(d, how="inner", on="step", validate="one_to_one")
    if result.empty:
        raise ValueError("results.out and pd_diagnostics.out have no common steps")
    result = result.sort_values("step").reset_index(drop=True)
    numeric = [c for c in result.columns if c != "step"]
    for col in numeric:
        result[col] = pd.to_numeric(result[col], errors="raise")
    if not np.isfinite(result[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite energy, time, or fragment count in PD output")
    if len(result) > 1 and (result["time"].diff().iloc[1:] <= 0).any():
        raise ValueError("Recorded times are not strictly increasing")
    counts = result["raw_num_fragments"].to_numpy(dtype=float)
    if (counts < 1).any() or not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-9):
        raise ValueError("raw_num_fragments must be positive integer counts")
    result["raw_num_fragments"] = np.rint(counts).astype(np.int64)
    result["time_us"] = result["time"] * 1e6
    result["elastic_energy_interface"] = result["elastic_energy"] - result["elastic_energy_breakable"]
    if (result["elastic_energy_interface"] < -1e-8 * max(1., result["elastic_energy"].abs().max())).any():
        raise ValueError("Interior recoverable energy exceeds total physical recoverable energy")
    result["new_raw_cuts_since_previous_record"] = result["raw_num_fragments"].diff().fillna(0).astype(int)
    result["fracture_energy_increment_J"] = result["fracture_energy"].diff().fillna(0.)
    result["external_work_increment_J"] = result["external_work"].diff().fillna(0.)
    return result


def _relative_span(values: np.ndarray, reference: np.ndarray) -> float:
    # Absolute drift over the tail, compared with the energy scale reached
    # *throughout this simulation*, not a near-zero last increment.
    denominator = max(float(np.max(np.abs(reference))), float(np.ptp(reference)), 1e-12)
    return float(np.ptp(values) / denominator)


def assess_pd_plateau(
    frame: pd.DataFrame,
    *,
    stable_checks: int = 30,
    energy_tolerance: float = 0.01,
    work_tolerance: float = 0.01,
    min_window_us: float = 0.,
) -> dict[str, Any]:
    """Check last recorded observations for a *joint* plateau.

    Conditions: >= stable_checks diagnostic records with unchanged raw count,
    fracture-energy span <= energy_tolerance of its overall scale, and external
    work span <= work_tolerance of its overall scale. The final requirement
    detects ongoing imposed loading. It is a diagnostic, not a physical theorem.
    """
    if stable_checks < 2:
        raise ValueError("stable_checks must be >= 2")
    if not (0 <= energy_tolerance < 1 and 0 <= work_tolerance < 1):
        raise ValueError("tolerances must be in [0, 1)")
    if min_window_us < 0:
        raise ValueError("min_window_us must be >= 0")
    if frame.empty:
        raise ValueError("Missing PD data")

    count = frame["raw_num_fragments"].to_numpy(dtype=np.int64)
    last_count = int(count[-1])
    idx = len(count) - 1
    while idx > 0 and count[idx - 1] == last_count:
        idx -= 1
    consecutive = len(count) - idx
    # A suffix of constant raw counts: detected start is a recorded *upper
    # bound* on the last cut time, rather than exact fracture initiation.
    tail = frame.iloc[-stable_checks:] if len(frame) >= stable_checks else frame
    duration_us = float(tail["time_us"].iloc[-1] - tail["time_us"].iloc[0])
    last_fracture_drift = _relative_span(
        tail["fracture_energy"].to_numpy(), frame["fracture_energy"].to_numpy()
    )
    last_work_drift = _relative_span(
        tail["external_work"].to_numpy(), frame["external_work"].to_numpy()
    )
    enough = len(frame) >= stable_checks and duration_us >= min_window_us
    count_stable = enough and consecutive >= stable_checks
    fracture_stable = enough and last_fracture_drift <= energy_tolerance
    work_stable = enough and last_work_drift <= work_tolerance
    latest = frame.iloc[-1]

    report = {
        "fragment_definition": "raw_physical_gaps_only",
        "assessment_scope": "last_recorded_observations_not_proof_of_future_convergence",
        "n_diagnostic_rows": int(len(frame)),
        "last_time_us": float(latest["time_us"]),
        "last_raw_fragments": last_count,
        "count_decreases_observed": int(np.sum(np.diff(count) < 0)),
        "last_constant_count_start_us": float(frame["time_us"].iloc[idx]),
        "last_constant_count_records": int(consecutive),
        "stable_checks_required": stable_checks,
        "assessment_window_us": duration_us,
        "minimum_window_us": min_window_us,
        "energy_tolerance": energy_tolerance,
        "work_tolerance": work_tolerance,
        "enough_samples": bool(enough),
        "raw_count_stable": bool(count_stable),
        "fracture_energy_stable": bool(fracture_stable),
        "external_work_stable": bool(work_stable),
        "joint_plateau_observed": bool(count_stable and fracture_stable and work_stable),
        "fracture_energy_tail_relative_span": last_fracture_drift,
        "external_work_tail_relative_span": last_work_drift,
        "last_elastic_energy_mJ": float(latest["elastic_energy"] * 1e3),
        "last_interface_elastic_energy_mJ": float(latest["elastic_energy_interface"] * 1e3),
        "last_interior_elastic_energy_mJ": float(latest["elastic_energy_breakable"] * 1e3),
        "last_kinetic_energy_mJ": float(latest["kinetic_energy"] * 1e3),
        "last_fracture_energy_mJ": float(latest["fracture_energy"] * 1e3),
        "last_external_work_mJ": float(latest["external_work"] * 1e3),
        "last_energy_error_mJ": float(latest["energy_error"] * 1e3),
    }
    return report
