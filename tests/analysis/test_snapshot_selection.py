"""Tests for selecting raw PD fragmentation plateaux, including late fracture."""

from types import SimpleNamespace

import pandas as pd
import pytest

from src.analysis.calculations.snapshot_selection import select_pd_raw_plateau


def _case(*, late_change: bool = True, remove_step: int | None = None):
    rows, fragments = [], []
    for i in range(37):
        step = i * 800
        time = step * 5e-11
        # Main raw fragmentation occurs by check i=3, with a 30-check plateau.
        count = 1 if i < 2 else (5 if i < 3 else 7)
        if late_change and i >= 35:
            count = 8
        rows.append({"step": step, "time": time, "raw_num_fragments": count})
        if step != remove_step:
            for j in range(count):
                fragments.append({
                    "step": step, "time": time, "fragment_id": j,
                    "size": 0.005 / count,
                })
    return SimpleNamespace(
        method="PD",
        parameters={"check_frequency": 800},
        diagnostics=pd.DataFrame(rows),
        raw_fragments=pd.DataFrame(fragments),
    )


def test_selects_beginning_not_confirmation_or_final():
    plateau = select_pd_raw_plateau(_case(), stable_checks=30)
    assert plateau.start_step == 2400
    assert plateau.confirmation_step == 26400
    assert plateau.raw_count == len(plateau.fragments) == 7
    assert plateau.changed_after_confirmation
    assert plateau.fragments["step"].unique().tolist() == [2400]


def test_requires_30_unchanged_comparisons_not_30_rows():
    with pytest.raises(ValueError, match="No plateau"):
        select_pd_raw_plateau(_case(), stable_checks=33)


def test_missing_plateau_snapshot_is_error():
    with pytest.raises(ValueError, match="No raw-fragment snapshot"):
        select_pd_raw_plateau(_case(remove_step=2400), stable_checks=30)


def test_broken_cadence_is_not_silent():
    case = _case()
    case.diagnostics = case.diagnostics[case.diagnostics["step"] != 16000]
    with pytest.raises(ValueError, match="No plateau"):
        select_pd_raw_plateau(case, stable_checks=30)


def test_no_late_change_flag():
    plateau = select_pd_raw_plateau(_case(late_change=False), stable_checks=30)
    assert not plateau.changed_after_confirmation
