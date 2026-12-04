# SPDX-License-Identifier: GPL-2.0-only
"""Regression tests: PD strain-rate scaling must never use filtered fragments."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.cli import create_parser


def _args(directory: Path, output: Path):
    return create_parser().parse_args(
        [
            "strain-rate", "--method", "PD", "--input", str(directory),
            "--output", str(output), "--no-show",
        ]
    )


def test_pd_strain_rate_uses_last_raw_snapshot_not_filtered(
    tmp_path, monkeypatch, make_case
):
    rates = (1e4, 1e5, 1e6)
    raw_counts = (5, 10, 20)
    for rate in rates:
        folder = tmp_path / f"rate_{rate:g}"
        folder.mkdir()
        (folder / "summary.out").write_text("completed\n", encoding="utf-8")

    def loader(method, folder):
        case = make_case(method, Path(folder))
        rate = float(Path(folder).name.removeprefix("rate_"))
        count = raw_counts[rates.index(rate)]
        case.parameters["strain_rate"] = rate
        # Deliberately different from raw topology: filtered data has 2 pieces.
        case.fragments = pd.DataFrame(
            {"step": [800, 800], "time": [8e-7, 8e-7], "size": [0.002, 0.002]}
        )
        # Earlier raw snapshot (3 pieces) is also deliberately different.
        case.raw_fragments = pd.DataFrame(
            [
                {"step": 400, "time": 4e-7, "size": 0.004 / 3}
                for _ in range(3)
            ] + [
                {"step": 800, "time": 8e-7, "size": 0.004 / count}
                for _ in range(count)
            ]
        )
        case.diagnostics = pd.DataFrame(
            {"step": [400, 800], "raw_num_fragments": [3, count]}
        )
        return case

    module = importlib.import_module("src.analysis.workflows.strain_rate")
    monkeypatch.setattr(module, "load_case", loader)
    monkeypatch.setattr(
        module, "find_case_directories",
        lambda root, pattern: sorted(Path(root).glob(pattern)),
    )
    output = tmp_path / "raw_rates.png"
    with pytest.warns(UserWarning, match="RAW fragment snapshot"):
        table = module.run_strain_rate(_args(tmp_path, output))
    assert table["num_fragments"].tolist() == list(raw_counts)
    np.testing.assert_allclose(
        table["mean_fragment_size"], [0.004 / n for n in raw_counts]
    )
    assert table["size_source"].tolist() == ["raw_fragments_last_saved"] * 3
    assert table["fragment_snapshot_step"].tolist() == [800] * 3
    assert table["snapshot_selection"].tolist() == [
        "last_saved_raw_unverified"
    ] * 3
    assert output.is_file()
    assert (tmp_path / "raw_rates_summary.csv").is_file()


def test_pd_strain_rate_never_falls_back_when_raw_missing(
    tmp_path, monkeypatch, make_case
):
    for rate in (1e4, 1e5):
        folder = tmp_path / f"rate_{rate:g}"
        folder.mkdir()
        (folder / "summary.out").write_text("completed\n", encoding="utf-8")

    def loader(method, folder):
        case = make_case(method, Path(folder))
        case.parameters["strain_rate"] = float(Path(folder).name.removeprefix("rate_"))
        case.raw_fragments = None
        # Filtered data is present but must never be used as a fallback.
        assert case.fragments is not None
        return case

    module = importlib.import_module("src.analysis.workflows.strain_rate")
    monkeypatch.setattr(module, "load_case", loader)
    monkeypatch.setattr(
        module, "find_case_directories",
        lambda root, pattern: sorted(Path(root).glob(pattern)),
    )
    with pytest.warns(UserWarning, match="Skipping rate_"):
        with pytest.raises(ValueError, match="No completed, readable"):
            module.run_strain_rate(_args(tmp_path, tmp_path / "should_not_exist.png"))
