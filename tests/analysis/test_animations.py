# SPDX-License-Identifier: GPL-2.0-only
"""Unit tests for the animated 1D fragmentation visualisation."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.animations import (
    BarFrame,
    BarSequence,
    _index_at_time,
    _new_crack_mask,
    animate_sequences,
    common_time_range,
    load_sequence,
)


def _seq(method="PD"):
    cuts = [[], [-0.001], [-0.001, 0.001]]
    frames = []
    for i, xs in enumerate(cuts, 1):
        edges = np.array([-0.0025, *xs, 0.0025])
        frames.append(BarFrame(
            time_s=i * 0.1e-6, step=i * 100,
            left_m=-0.0025, right_m=0.0025,
            cracks_m=np.array(xs), lengths_m=np.diff(edges),
        ))
    return BarSequence(method=method, label=method, source="synthetic", frames=tuple(frames))


def test_cracks_new_only_after_appearance():
    previous = np.array([-0.001, 0.001])
    current = np.array([-0.001 + 1e-10, 0.001, 0.002])
    assert _new_crack_mask(previous, current).tolist() == [False, False, True]


def test_at_or_before_selection():
    case = _seq()
    assert _index_at_time(case, 0.199e-6) == 0
    assert _index_at_time(case, 0.2e-6) == 1
    assert _index_at_time(case, 0.3e-6) == 2


def test_shared_time_range():
    seq = _seq()
    shifted = BarSequence(
        method="CZM", label="CZM", source="synthetic",
        frames=seq.frames[1:],
    )
    start, end = common_time_range([seq, shifted], until_us=0.3)
    assert start == pytest.approx(0.2e-6)
    assert end == pytest.approx(0.3e-6)


def test_reject_invalid_time_range():
    with pytest.raises(ValueError, match="No overlapping"):
        common_time_range([_seq()], from_us=0.8, until_us=0.9)


def test_load_pd_uses_raw_only(monkeypatch, tmp_path):
    """The other, filtered table must never affect animation input."""
    frame_rows = []
    for step, time, cuts in [(100, 0.1e-6, []), (200, 0.2e-6, [0.0])]:
        edges = [-0.0025, *cuts, 0.0025]
        for j, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            frame_rows.append(dict(
                step=step, time=time, fragment_id=j,
                x_left=left, x_right=right, centre=0.5 * (left + right),
                size=right - left,
            ))
    case = SimpleNamespace(
        path=tmp_path, method="PD", parameters={"length": 0.005},
        raw_fragments=pd.DataFrame(frame_rows),
        fragments=pd.DataFrame({"step": [200], "time": [0.2e-6],
                                "fragment_id": [0], "size": [0.005]}),
    )
    monkeypatch.setattr("src.analysis.animations.load_case", lambda method, directory: case)
    seq = load_sequence("PD", tmp_path)
    assert len(seq.frames) == 2
    assert seq.frames[-1].nfragments == 2
    assert seq.frames[-1].cracks_m.tolist() == [0.0]


def test_czm_reference_cuts(monkeypatch, tmp_path):
    frame_rows = []
    for time, sizes in [(0.1e-6, [0.005]), (0.2e-6, [0.002, 0.003])]:
        left = -0.0025
        for j, size in enumerate(sizes):
            frame_rows.append(dict(time=time, fragment_id=j, size=size,
                                   centre=left + size / 2))
            left += size
    case = SimpleNamespace(
        path=tmp_path, method="CZM", parameters={"bar_length": 0.005},
        fragments=pd.DataFrame(frame_rows), raw_fragments=None,
    )
    monkeypatch.setattr("src.analysis.animations.load_case", lambda method, directory: case)
    seq = load_sequence("CZM", tmp_path)
    assert seq.frames[-1].nfragments == 2
    assert seq.frames[-1].cracks_m == pytest.approx([-0.0005])


def test_render_gif(tmp_path, monkeypatch):
    # Small enough to run as a regular fast regression test.
    out = animate_sequences(
        [_seq()], tmp_path / "animation.gif", max_frames=3,
        fps=3, dpi=50, bins=8, kind="cdf",
    )
    assert out.is_file()
    assert out.stat().st_size > 2000


def test_reject_unknown_extension(tmp_path):
    with pytest.raises(ValueError, match=".mp4 or .gif"):
        animate_sequences([_seq()], tmp_path / "movie.pdf")
