# SPDX-License-Identifier: GPL-2.0-only
"""Select PD raw-fragment snapshots at the beginning of stable count plateaux.

A stable check is a *comparison* between two consecutive raw-fragment counts
recorded exactly ``check_frequency`` solver steps apart.  With ``N`` stable
checks, ``N+1`` consecutive equal observations are required.  This is a
post-processing analogue of the solver's stopping condition, but intentionally
uses RAW rather than horizon-filtered fragments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RawPlateau:
    """A raw PD fragment snapshot and its stability-check provenance."""

    fragments: pd.DataFrame
    start_step: int
    start_time_s: float
    confirmation_step: int
    confirmation_time_s: float
    raw_count: int
    stable_checks: int
    check_frequency: int
    changed_after_confirmation: bool


def select_pd_raw_plateau(
    case,
    *,
    stable_checks: int = 30,
    check_frequency: int | None = None,
) -> RawPlateau:
    """Select the earliest raw PD plateau sustained for ``stable_checks``.

    Parameters
    ----------
    case:
        An already loaded ``PDCase`` (``src.analysis.io.load_case('PD', path)``).
    stable_checks:
        Number of consecutive *unchanged comparisons*, e.g. 30 means 31
        equally spaced, identical raw-count observations.
    check_frequency:
        Number of solver steps between checks. Defaults to the run's recorded
        ``check_frequency`` parameter. Both this and the diagnostic sampling
        must allow every required check to be observed; missing records break
        a plateau.

    Returns
    -------
    RawPlateau
        Raw fragments at the first observation of the first eligible plateau.

    Raises
    ------
    ValueError
        If counts, required check cadence, or matching raw fragment snapshots
        are missing, or no qualifying plateau exists.
    """
    if case.method.upper() != "PD":
        raise ValueError("Raw PD plateau selection requires a PD case")
    if not isinstance(stable_checks, int) or stable_checks < 1:
        raise ValueError("stable_checks must be a positive integer")

    if check_frequency is None:
        check_frequency = case.parameters.get("check_frequency")
    if check_frequency is None:
        raise ValueError("Missing check_frequency; supply --check-frequency")
    if isinstance(check_frequency, bool):
        raise ValueError("check_frequency must be a positive integer")
    try:
        check_frequency_int = int(check_frequency)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid check_frequency") from exc
    if check_frequency_int < 1 or check_frequency_int != float(check_frequency):
        raise ValueError("check_frequency must be a positive integer")
    check_frequency = check_frequency_int

    diagnostics = case.diagnostics
    if diagnostics is None or diagnostics.empty:
        raise ValueError("Missing pd_diagnostics.out; no raw-count history")
    required = {"step", "time", "raw_num_fragments"}
    if not required.issubset(diagnostics.columns):
        raise ValueError(f"pd_diagnostics.out missing {sorted(required - set(diagnostics))}")

    # Only checks at the solver's specified cadence count towards a plateau.
    records = diagnostics.loc[:, ["step", "time", "raw_num_fragments"]].copy()
    for col in ("step", "time", "raw_num_fragments"):
        records[col] = pd.to_numeric(records[col], errors="raise")
    if records.isna().any().any() or not np.isfinite(records.to_numpy(dtype=float)).all():
        raise ValueError("Raw diagnostic data contain non-finite values")
    if not np.all(records["step"] == records["step"].astype(np.int64)):
        raise ValueError("Raw diagnostic steps must be integers")
    if not np.all(records["raw_num_fragments"] == records["raw_num_fragments"].astype(np.int64)):
        raise ValueError("Raw fragment counts must be integers")
    if not records["step"].is_unique:
        raise ValueError("Duplicate steps in pd_diagnostics.out")
    records = records.sort_values("step").reset_index(drop=True)
    records["step"] = records["step"].astype(np.int64)
    records["raw_num_fragments"] = records["raw_num_fragments"].astype(np.int64)
    records = records.loc[records["step"] % check_frequency == 0].reset_index(drop=True)
    if records.empty:
        raise ValueError("No raw diagnostic records align with check_frequency")

    steps = records["step"].to_numpy(dtype=np.int64)
    counts = records["raw_num_fragments"].to_numpy(dtype=np.int64)
    if np.any(counts < 1):
        raise ValueError("Raw fragment counts must be positive")

    unchanged = 0
    start_index = None
    confirmation_index = None
    for i in range(1, len(steps)):
        if (steps[i] - steps[i - 1] == check_frequency
                and counts[i] == counts[i - 1] and counts[i] > 1):
            unchanged += 1
            if unchanged == stable_checks:
                start_index = i - stable_checks
                confirmation_index = i
                break
        else:
            unchanged = 0

    if start_index is None or confirmation_index is None:
        raise ValueError(
            f"No plateau of {stable_checks} consecutive unchanged raw-count "
            f"checks at {check_frequency}-step intervals. "
            "The run may be too short or its diagnostic dumps too sparse."
        )

    start_step = int(steps[start_index])
    confirmation_step = int(steps[confirmation_index])
    count = int(counts[start_index])
    raw = case.raw_fragments
    if raw is None or raw.empty:
        raise ValueError("Missing raw_fragments.out; cannot plot raw distribution")
    if "step" not in raw.columns or "size" not in raw.columns:
        raise ValueError("raw_fragments.out must contain 'step' and 'size'")
    snapshot = raw.loc[raw["step"] == start_step].copy()
    if snapshot.empty:
        raise ValueError(
            f"No raw-fragment snapshot at plateau start step {start_step}. "
            "Do not substitute the final snapshot; rerun with dump_freq aligned "
            "to check_frequency or use a different check cadence."
        )
    if len(snapshot) != count:
        raise ValueError(
            f"Count mismatch at step {start_step}: diagnostics report {count} "
            f"raw fragments but raw_fragments.out has {len(snapshot)} rows"
        )
    if "time" in snapshot.columns:
        snapshot_times = snapshot["time"].to_numpy(dtype=float)
        expected = float(records.iloc[start_index]["time"])
        if not np.allclose(snapshot_times, expected, rtol=1e-8, atol=1e-14):
            raise ValueError("Snapshot times disagree with raw-count diagnostics")

    return RawPlateau(
        fragments=snapshot,
        start_step=start_step,
        start_time_s=float(records.iloc[start_index]["time"]),
        confirmation_step=confirmation_step,
        confirmation_time_s=float(records.iloc[confirmation_index]["time"]),
        raw_count=count,
        stable_checks=stable_checks,
        check_frequency=check_frequency,
        changed_after_confirmation=bool(
            np.any(counts[confirmation_index + 1:] != count)
        ),
    )
