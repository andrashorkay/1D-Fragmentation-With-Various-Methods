#!/usr/bin/env python3
"""Plot early PF damage against the actually generated material zones."""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parameter(path, name):
    text = path.read_text()
    match = re.search(rf"^\s*{re.escape(name)}\s*=\s*([+\-\d.eE]+)", text, re.M)
    if match is None:
        raise ValueError(f"Missing {name} in {path}")
    return float(match.group(1))


def generated_materials(path):
    text = path.read_text()
    materials = {}
    for match in re.finditer(r"phasefield\s+linear\s+no_split\s*\[(.*?)\]", text, re.S):
        block = match.group(1)
        name = re.search(r"\bname\s*=\s*pf_zone_(\d+)", block)
        l0 = re.search(r"\bl0\s*=\s*([+\-\d.eE]+)", block)
        gc = re.search(r"\bgc\s*=\s*([+\-\d.eE]+)", block)
        if name and l0 and gc:
            materials[int(name.group(1))] = (float(l0.group(1)), float(gc.group(1)))
    indices = sorted(materials)
    if not indices or indices != list(range(len(indices))):
        raise ValueError(f"Expected consecutively numbered phase-field zones in {path}")
    return np.array([materials[i] for i in indices], dtype=float)


def nodal_damage(path):
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[1] < 5:
        raise ValueError(f"Expected x, displacement, velocity, acceleration, damage: {path}")
    # Collapse duplicate nodal x positions (extruded mesh/boundary duplicates).
    positions, inverse = np.unique(np.round(data[:, 0], 10), return_inverse=True)
    counts = np.bincount(inverse)
    damage = np.bincount(inverse, weights=data[:, 4]) / counts
    return positions * 1e3, damage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobid", help="e.g. 42331298")
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 20, 30])
    args = parser.parse_args()

    root = Path.cwd()
    output = root / "data" / "PF" / f"test_{args.jobid}"
    material_file = root / "runs" / "PF" / f"test_{args.jobid}" / "src" / "PF" / "material_generated.dat"
    if not output.is_dir():
        parser.error(f"Simulation output not found: {output}")
    if not material_file.is_file():
        parser.error(f"Saved generated material file not found: {material_file}")

    young = parameter(output / "parameters_used.dat", "E")
    materials = generated_materials(material_file)
    strength_mpa = np.sqrt(3 * young * materials[:, 1] / (8 * materials[:, 0])) * 1e-6
    weakest = int(np.argmin(strength_mpa))
    n_zones = len(materials)

    history = np.loadtxt(output / "energies.out", comments="#", ndmin=2)
    time_by_step = {int(row[0]): float(row[1]) * 1e6 for row in history}
    profiles = {}
    for step in args.steps:
        path = output / "fields" / f"nodal_{step}.out"
        if not path.is_file():
            parser.error(f"Nodal snapshot not found: {path}")
        profiles[step] = nodal_damage(path)

    all_x = np.concatenate([pair[0] for pair in profiles.values()])
    edges = np.linspace(all_x.min(), all_x.max(), n_zones + 1)
    centre = (edges[weakest] + edges[weakest + 1]) / 2

    fig, (ax_d, ax_s) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]},
                                      constrained_layout=True)
    for step, (x_mm, damage) in profiles.items():
        label = f"step {step} ({time_by_step[step]:.4f} µs)" if step in time_by_step else f"step {step}"
        ax_d.plot(x_mm, damage, linewidth=2, label=label)
        interior = (x_mm > edges[0] + 1e-8) & (x_mm < edges[-1] - 1e-8)
        heavily_damaged = 100 * np.mean(damage[interior] >= 0.95)
        active = x_mm[(damage > 0.05) & interior]
        position = f"[{active.min():.3f}, {active.max():.3f}] mm" if active.size else "none"
        print(f"Step {step:3d}: max(d)={damage.max():.4f}, "
              f"interior d>=0.95: {heavily_damaged:5.1f}%, "
              f"x with d>0.05: {position}")

    for ax in (ax_d, ax_s):
        ax.axvspan(edges[weakest], edges[weakest + 1], color="orange", alpha=0.17,
                   label=f"weakest zone {weakest}" if ax is ax_d else None)
        ax.axvline(centre, color="orange", linestyle=":", linewidth=1.3)
        ax.grid(alpha=0.25)
    ax_d.axhline(0.95, color="grey", linestyle="--", linewidth=1,
                 label="fragment threshold (d=0.95)")
    ax_d.set(ylabel="Damage d", ylim=(-0.05, 1.06),
             title=f"PF damage initiation vs material strength — job {args.jobid}")
    ax_d.legend(loc="best")

    ax_s.step(edges, np.r_[strength_mpa, strength_mpa[-1]], where="post", color="black", linewidth=1.8)
    ax_s.set(xlabel="Reference position x (mm)", ylabel="Strength σc (MPa)")
    print(f"Weakest zone: {weakest} (x={edges[weakest]:+.3f} to "
          f"{edges[weakest + 1]:+.3f} mm; centre {centre:+.3f} mm), "
          f"strength={strength_mpa[weakest]:.2f} MPa")

    save_path = output / "early_damage_vs_strength.png"
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
