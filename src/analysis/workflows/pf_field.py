# SPDX-License-Identifier: GPL-2.0-only
"""Read and plot spatial fields from a saved PF timestep."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..io import load_case
from ..plots.pf_field import plot_pf_snapshot
from .common import display_or_close, output_path, save_csv, save_figure, save_json


def _available_steps(directory: Path, kind: str) -> set[int]:
    pattern = re.compile(rf"{re.escape(kind)}_(\d+)\.out$")
    return {
        int(match.group(1))
        for entry in (directory / "fields").glob(f"{kind}_*.out")
        if (match := pattern.fullmatch(entry.name)) is not None
    }


def _choose_step(case, *, quantity: str, step: int | None, at_us: float | None):
    """Select an actual saved snapshot; never pretend data were saved at an arbitrary time."""
    if step is not None and at_us is not None:
        raise ValueError("Specify --step or --at-us, not both")
    kinds = ("nodal", "material") if quantity == "all" else (
        "material",) if quantity in {"stress", "strain"} else ("nodal",)
    available = set.intersection(*(_available_steps(case.path, k) for k in kinds))
    if not available:
        raise FileNotFoundError(f"No matching PF {', '.join(kinds)} snapshots in {case.path / 'fields'}")

    if step is not None:
        if step not in available:
            raise ValueError(f"Step {step} not saved; available: {sorted(available)[:15]}"
                            + (" ..." if len(available) > 15 else ""))
        selected = step
    elif at_us is None:
        selected = max(available)
    else:
        if not np.isfinite(at_us) or at_us < 0:
            raise ValueError("--at-us must be finite and non-negative")
        history = case.history
        valid = history.loc[history["step"].isin(available), ["step", "time"]]
        if valid.empty:
            raise ValueError("Cannot select by time: no saved PF snapshot has a matching history row")
        nearest_index = np.argmin(np.abs(valid["time"].to_numpy(dtype=float) - at_us * 1e-6))
        selected = int(valid.iloc[nearest_index]["step"])

    rows = case.history.loc[case.history["step"] == selected, "time"]
    selected_time = float(rows.iloc[-1]) if not rows.empty else None
    return selected, selected_time


def run_pf_field(args) -> pd.DataFrame:
    """Plot the requested PF snapshot and export exact raw field values."""
    case_dir = Path(args.input).expanduser().resolve()
    case = load_case("PF", case_dir)
    step, actual_time = _choose_step(case, quantity=args.quantity,
                                     step=args.step, at_us=args.at_us)
    need_nodal = args.quantity == "all" or args.quantity in {
        "damage", "displacement", "velocity", "acceleration"
    }
    need_material = args.quantity == "all" or args.quantity in {"stress", "strain"}
    nodal = case.load_nodal_field(step=step) if need_nodal else None
    material = case.load_material_field(step=step) if need_material else None
    damage_limit = float(case.parameters.get("damage_limit", 0.95))
    fig = plot_pf_snapshot(nodal, material, quantity=args.quantity,
                           step=step, time_s=actual_time,
                           damage_limit=damage_limit)

    # Exports retain the original physical units; separate files preserve the
    # distinct sampling coordinates of nodes and material integration points.
    report = {
        "method": "PF", "source_directory": str(case_dir),
        "selected_step": step, "selected_time_s": actual_time,
        "requested_time_us": args.at_us, "quantity": args.quantity,
        "damage_limit": damage_limit,
    }
    if nodal is not None and "damage" in nodal:
        values = nodal["damage"].to_numpy(dtype=float)
        report.update({"min_damage": float(np.min(values)),
                       "max_damage": float(np.max(values)),
                       "mean_damage": float(np.mean(values)),
                       "fraction_nodes_above_damage_limit": float(np.mean(values >= damage_limit))})

    print(f"PF snapshot: step={step}, t={actual_time * 1e6:.6g} µs" if actual_time is not None
          else f"PF snapshot: step={step} (time unavailable)")
    print(f"Input: {case_dir}")
    if args.at_us is not None:
        print("Requested time was matched to the nearest genuinely saved snapshot.")
    if args.save or args.output is not None:
        path = output_path("PF", case_dir, args.output,
                           f"pf_{args.quantity}_step_{step}")
        save_figure(fig, path)
        if nodal is not None:
            print(f"Nodal values: {save_csv(nodal, path, suffix='_nodal')}")
        if material is not None:
            print(f"Material values: {save_csv(material, path, suffix='_material')}")
        print(f"Figure: {path}")
        print(f"Summary: {save_json(report, path)}")

    display_or_close(fig, no_show=args.no_show)
    return nodal if nodal is not None else material
