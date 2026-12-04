# SPDX-License-Identifier: GPL-2.0-only
"""Reusable PD raw-fragment/energy convergence workflow.

Integrated CLI: python3 -m src.analysis pd-plateau --method PD --input CASE --save
Standalone CLI: python3 -m src.analysis.workflows.pd_plateau --input CASE --save
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..calculations.pd_plateau import prepare_pd_plateau, assess_pd_plateau
from ..plots.pd_plateau import plot_pd_plateau
from .common import display_or_close, output_path, save_bundle


def run_pd_plateau(args):
    if getattr(args, "method", "PD").upper() != "PD":
        raise ValueError("pd-plateau supports PD only")
    from ..io import load_case

    case_dir = Path(args.input).expanduser().resolve()
    case = load_case("PD", case_dir)
    if case.diagnostics is None or case.diagnostics.empty:
        raise ValueError("pd_diagnostics.out is missing or empty")
    table = prepare_pd_plateau(case.history, case.diagnostics)
    report = assess_pd_plateau(
        table,
        stable_checks=args.stable_checks,
        energy_tolerance=args.energy_tolerance,
        work_tolerance=args.work_tolerance,
        min_window_us=args.min_window_us,
    )
    report["source_directory"] = str(case_dir)
    report["simulation_completed"] = (case_dir / "summary.out").is_file()
    report["max_time_us"] = float(table["time_us"].iloc[-1])

    print("\nPD raw fragmentation/energy plateau diagnostic")
    print(f"Case: {case_dir}")
    print(f"Last recorded: {report['last_time_us']:.6g} µs; "
          f"raw fragments: {report['last_raw_fragments']}")
    print(f"Constant raw count: {report['last_constant_count_records']} recorded checks "
          f"(from {report['last_constant_count_start_us']:.6g} µs)")
    print(f"Assessment window: {report['assessment_window_us']:.6g} µs")
    print(f"Raw count stable: {report['raw_count_stable']}")
    print(f"Fracture energy stable: {report['fracture_energy_stable']} "
          f"(relative tail span {report['fracture_energy_tail_relative_span']:.4g})")
    print(f"External work stable: {report['external_work_stable']} "
          f"(relative tail span {report['external_work_tail_relative_span']:.4g})")
    print(f"Joint plateau observed in recorded tail: {report['joint_plateau_observed']}")
    print("A plateau in the saved tail does NOT prove eventual convergence.")
    if report["count_decreases_observed"]:
        print(f"WARNING: Raw fragment count decreased on "
              f"{report['count_decreases_observed']} recorded intervals.")

    fig, _ = plot_pd_plateau(table, report)
    if args.save or args.output is not None:
        path = output_path("PD", case_dir, args.output, "pd_raw_fragmentation_plateau")
        save_bundle(fig=fig, analysed=table, report=report, path=path)
    display_or_close(fig, no_show=args.no_show)
    return table


def add_pd_plateau_arguments(parser):
    parser.add_argument("--method", default="PD", choices=("PD",), help="PD only")
    parser.add_argument("--input", type=Path, required=True, help="PD simulation directory")
    parser.add_argument("--output", type=Path, default=None, help="Figure path (.png/.pdf/.svg)")
    parser.add_argument("--save", action="store_true", help="Save figure, CSV, JSON")
    parser.add_argument("--no-show", action="store_true", help="Do not open figure")
    parser.add_argument("--stable-checks", type=int, default=30, help="Consecutive saved diagnostic rows required for count plateau (default 30)")
    parser.add_argument("--energy-tolerance", type=float, default=0.01, help="Maximum fracture-energy tail span / overall energy scale (default 0.01)")
    parser.add_argument("--work-tolerance", type=float, default=0.01, help="Maximum external-work tail span / overall work scale (default 0.01)")
    parser.add_argument("--min-window-us", type=float, default=0., help="Minimum physical duration covered by the assessed tail in µs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_pd_plateau_arguments(parser)
    run_pd_plateau(parser.parse_args())


if __name__ == "__main__":
    main()
