# SPDX-License-Identifier: GPL-2.0-only
"""Plots of phase-field nodal and integration-point snapshots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_NODAL = {"damage", "displacement", "velocity", "acceleration"}
_MATERIAL = {"stress", "strain"}
_LABELS = {
    "damage": "Damage d [–]",
    "displacement": "Axial displacement [mm]",
    "velocity": "Axial velocity [m/s]",
    "acceleration": "Axial acceleration [m/s²]",
    "stress": "Axial stress [MPa]",
    "strain": "Axial strain [–]",
}
_FACTORS = {
    "damage": 1.0,
    "displacement": 1e3,
    "velocity": 1.0,
    "acceleration": 1.0,
    "stress": 1e-6,
    "strain": 1.0,
}


def plot_pf_snapshot(
    nodal: pd.DataFrame | None,
    material: pd.DataFrame | None,
    *,
    quantity: str,
    time_s: float | None,
    step: int,
    damage_limit: float = 0.95,
):
    """Plot recorded axial fields against undeformed position along the bar.

    The two data sources have different spatial sampling: nodal fields versus
    material integration points. We never pair their rows or interpolate them
    onto one another. The ``all`` view uses four separate axes.
    """
    if quantity == "all":
        fields = ("damage", "stress", "strain", "displacement")
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), constrained_layout=True)
        axes = axes.ravel()
    else:
        if quantity not in (_NODAL | _MATERIAL):
            raise ValueError(f"Unknown PF quantity: {quantity}")
        fields = (quantity,)
        fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
        axes = (ax,)

    for ax, key in zip(axes, fields):
        table = nodal if key in _NODAL else material
        if table is None:
            raise ValueError(f"Missing {'nodal' if key in _NODAL else 'material'} snapshot for {key}")
        if "x" not in table.columns or key not in table.columns:
            raise KeyError(f"PF field missing 'x' or '{key}'; columns={list(table.columns)}")
        coords = pd.to_numeric(table["x"], errors="raise").to_numpy(dtype=float)
        values = pd.to_numeric(table[key], errors="raise").to_numpy(dtype=float)
        if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(values)):
            raise ValueError(f"PF snapshot contains non-finite {key} or x values")
        ordered = np.argsort(coords, kind="stable")
        ax.plot(coords[ordered] * 1e3, values[ordered] * _FACTORS[key], lw=1.8)
        ax.set_xlabel("Reference position x [mm]")
        ax.set_ylabel(_LABELS[key])
        ax.grid(alpha=0.25)
        if key == "damage":
            ax.axhline(damage_limit, ls="--", lw=1.2, color="tab:red",
                       label=f"Fragment threshold d = {damage_limit:g}")
            ax.set_ylim(-0.04, 1.05)
            ax.legend(fontsize=9)

    when = f"t = {time_s * 1e6:.6g} µs" if time_s is not None else "time unavailable"
    fig.suptitle(f"PF bar fields · step {step} · {when}", fontsize=13)
    return fig
