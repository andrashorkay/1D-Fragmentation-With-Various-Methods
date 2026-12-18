#!/usr/bin/env python3
"""Analyse completed free-end PD horizon/spacing/packing sensitivity array.

Run on JED from project root:
    python3 pd_free_end_sensitivity_analyse.py --array-job <SLURM_ARRAY_JOB_ID>

Requires: numpy, pandas, matplotlib.
Outputs: pd_free_end_sensitivity_<ID>.png and .csv in current directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CASES = [
    ("coarse_fixed_delta", 4000, 50.15, "fixed_delta"),
    ("fine_fixed_delta", 16000, 50.15, "fixed_delta"),
    ("small_delta_fixed_dx", 8000, 25.075, "fixed_dx"),
    ("large_delta_fixed_dx", 8000, 100.3, "fixed_dx"),
    ("coarse_fixed_m", 4000, 100.3, "fixed_m"),
    ("fine_fixed_m", 16000, 25.075, "fixed_m"),
]
BASELINE = ("baseline", 8000, 50.15)
LATE_START_US = 1.5
LATE_END_US = 4.0


def read_out(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as f:
        header = f.readline().lstrip("#").split()
    assert "time" in header and "elastic_energy" in header and "kinetic_energy" in header, path
    df = pd.read_csv(path, sep=r"\s+", comment="#", names=header)
    if df.empty:
        raise ValueError(f"Empty results: {path}")
    return df.sort_values("time").reset_index(drop=True)


def summarise(name: str, n: int, delta_um: float, d: pd.DataFrame) -> dict:
    t = d.time.to_numpy() * 1e6
    late = (t >= LATE_START_US) & (t <= LATE_END_US)
    if np.count_nonzero(late) < 10:
        raise ValueError(f"Insufficient late-time records for {name}")
    u = d.elastic_energy.to_numpy()[late] * 1e3
    k = d.kinetic_energy.to_numpy()[late] * 1e3
    total = d.total_energy.to_numpy()[late] * 1e3
    return {
        "case": name,
        "N": n,
        "dx_um": 5000 / n,
        "delta_um": delta_um,
        "m_delta_over_dx": delta_um / (5000 / n),
        "fragments": int(d.num_fragments.iloc[-1]),
        "late_U_mean_mJ": np.mean(u),
        "late_U_std_mJ": np.std(u),
        "late_U_peak_to_peak_mJ": np.ptp(u),
        "late_K_peak_to_peak_mJ": np.ptp(k),
        "late_Etotal_peak_to_peak_mJ": np.ptp(total),
        "final_energy_error_mJ": float(d.energy_error.iloc[-1] * 1e3),
        "final_time_us": float(t[-1]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--array-job", required=True,
                   help="SLURM array job ID from sbatch (not a child task ID)")
    p.add_argument("--project", type=Path, default=Path.cwd())
    args = p.parse_args()
    root = args.project.expanduser().resolve()
    baseline_dir = root / "data/PD/free_end_1e5_42777631"
    run_root = root / "data/PD/free_end_sensitivity" / f"job_{args.array_job}"

    runs = {"baseline": read_out(baseline_dir / "results.out")}
    missing = []
    for name, *_ in CASES:
        file = run_root / name / "results.out"
        if file.is_file():
            runs[name] = read_out(file)
        else:
            missing.append(str(file))
    if missing:
        raise SystemExit("Not all array tasks have finished:\n" + "\n".join(missing))

    summary = [summarise(*BASELINE, runs["baseline"])]
    summary += [summarise(name, n, delta, runs[name]) for name, n, delta, _ in CASES]
    stats = pd.DataFrame(summary)
    print("\nFree-end PD spatial/horizon study (late interval 1.5–4 us):\n")
    print(stats.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    outbase = Path(f"pd_free_end_sensitivity_{args.array_job}")
    stats.to_csv(outbase.with_suffix(".csv"), index=False)

    group_names = [
        ("Fixed horizon δ = 50.15 µm (vary N and m)",
         ["coarse_fixed_delta", "baseline", "fine_fixed_delta"]),
        ("Fixed spacing Δx = 0.625 µm (vary δ and m)",
         ["small_delta_fixed_dx", "baseline", "large_delta_fixed_dx"]),
        ("Fixed packing m = 80.24 (vary N and δ together)",
         ["coarse_fixed_m", "baseline", "fine_fixed_m"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    for row, (title, keys) in enumerate(group_names):
        for key in keys:
            df = runs[key]
            t = df.time.to_numpy() * 1e6
            mask = (t >= LATE_START_US) & (t <= LATE_END_US)
            N = next((n for name, n, _, _ in CASES if name == key), 8000)
            delta = next((val for name, _, val, _ in CASES if name == key), 50.15)
            label = f"N={N:,}, δ={delta:g} µm"
            u = df.elastic_energy.to_numpy()[mask] * 1e3
            k = df.kinetic_energy.to_numpy()[mask] * 1e3
            axes[row, 0].plot(t[mask], u, label=label, linewidth=1)
            axes[row, 1].plot(t[mask], k - k.mean(), label=label, linewidth=1)
        axes[row, 0].set_title(title)
        axes[row, 1].set_title(title)
        axes[row, 0].set_ylabel("Recoverable elastic energy (mJ)")
        axes[row, 1].set_ylabel("Kinetic deviation from late mean (mJ)")
        for ax in axes[row]:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Time (µs)")
    fig.suptitle("Free-end PD: residual vibrations under spatial and horizon refinement", y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(outbase.with_suffix(".png"), dpi=180)
    print(f"\nSaved {outbase.with_suffix('.csv')} and {outbase.with_suffix('.png')}")
    print("Caution: changes in fragmentation topology can alter vibration amplitudes physically;")
    print("use the final fragment counts when interpreting convergence.")


if __name__ == "__main__":
    main()
