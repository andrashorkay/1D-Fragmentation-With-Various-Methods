"""Command line entry point: python -m pd_visualisation."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import warnings
import pandas as pd

from .io import DEFAULT_RELATIVE_PATHS, load_cases, read_metadata
from .plots import (compare_histories, stress_heatmaps, stress_profiles,
                    bond_event_maps, bond_count_evolution, connectivity_heatmap)
from .movies import particle_movie, stress_movie, synchronised_movie


def audit(cases, out):
    rows = []
    for c in cases:
        meta = read_metadata(c.path)
        field = c.path / "material_field_used.dat"
        sha = hashlib.sha256(field.read_bytes()).hexdigest() if field.is_file() else "MISSING"
        row = {"case": c.name, "path": str(c.path), "material_sha256": sha}
        for key in ["strain_rate", "length", "area", "E", "density", "toughness", "dx", "horizon", "time_step_factor", "max_time", "num_points", "num_bonds", "ghost_interface_bonds_can_break", "ghost_only_bonds_removed"]:
            row[key] = meta.get(key, "")
        row["results_found"] = (c.path / "results.out").is_file()
        row["point_snapshots"] = len(list((c.path / "fields").glob("points_*.out")))
        row["connectivity_snapshots"] = len(list((c.path / "connectivity").glob("connectivity_*.out")))
        rows.append(row)
    df = pd.DataFrame(rows)
    dest = out / "run_verification.csv"
    df.to_csv(dest, index=False)
    hashes = set(df.loc[df["material_sha256"] != "MISSING", "material_sha256"])
    print(f"Wrote run verification: {dest}")
    if len(hashes) > 1:
        warnings.warn("Material field hashes differ! These are not matched-field runs.")
    if (df["material_sha256"] == "MISSING").any():
        warnings.warn("Some runs are missing material_field_used.dat; identity is not verified")
    print(df[["case", "dx", "horizon", "num_points", "point_snapshots", "material_sha256"]].to_string(index=False))


def build_parser():
    p = argparse.ArgumentParser(description="PD particle motion, stress and bond evolution visualisations")
    p.add_argument("--project", type=Path, default=Path.cwd(), help="Local project root")
    p.add_argument("--cases", nargs="+", default=list(DEFAULT_RELATIVE_PATHS),
                   help="Names: baseline matlab mesh horizon, or NAME=/absolute/case/path")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: PROJECT/figures/pd_visualisation)")
    p.add_argument("--czm", type=Path, default=None, help="Optional CZM independent case directory")
    p.add_argument("--movie-format", choices=("gif", "mp4"), default="mp4")
    p.add_argument("--frames", type=int, default=65, help="Maximum frames per movie")
    p.add_argument("--snapshots", type=int, default=100, help="Maximum time snapshots per heatmap")
    p.add_argument("--max-points", type=int, default=2500, help="Particle markers plotted per movie frame")
    p.add_argument("--nx", type=int, default=450, help="Spatial samples for heatmaps")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--times-us", nargs="+", type=float, default=[.1, .5, 1., 2., 4.], help="Stress profile times in microseconds")
    p.add_argument("--skip-movies", action="store_true")
    p.add_argument("--skip-bonds", action="store_true")
    p.add_argument("--skip-connectivity", action="store_true")
    p.add_argument("--skip-stress", action="store_true")
    p.add_argument("--skip-comparison", action="store_true")
    p.add_argument("--strict", action="store_true", help="Abort on first missing input/failed plot")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    project = args.project.expanduser().resolve()
    cases = load_cases(project, args.cases)
    out = (args.out or project / "figures" / "pd_visualisation").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.frames < 2 or args.snapshots < 2 or args.max_points < 2 or args.nx < 5:
        raise ValueError("Need --frames/--snapshots ≥ 2, --max-points ≥ 2, --nx ≥ 5")
    print(f"Results directory: {out}")
    audit(cases, out)
    failed = []
    def run(label, function, *pos, **kwargs):
        try:
            result = function(*pos, **kwargs)
            print(f"[OK] {label}: {result}", flush=True)
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            if args.strict:
                raise
            failed.append((label, str(e)))
            print(f"[SKIP] {label}: {e}", flush=True)
    if not args.skip_comparison:
        czm = args.czm.expanduser().resolve() if args.czm else project / "data/CZM/paired_PD_independent_1e5/N_10000/rate_1e5"
        run("Energy/fragment comparison", compare_histories, cases, out / "comparison_energy_fragments.png", czm=czm)
    if not args.skip_stress:
        run("Stress space–time", stress_heatmaps, cases, out / "stress_spacetime_all_cases.png", max_snapshots=args.snapshots, nx=args.nx)
        run("Damage space–time", stress_heatmaps, cases, out / "damage_spacetime_all_cases.png", max_snapshots=args.snapshots, nx=args.nx, field="damage")
        run("Stress/damage profiles", stress_profiles, cases, out / "stress_profiles", args.times_us)
    for case in cases:
        caseout = out / case.name
        caseout.mkdir(exist_ok=True)
        if not args.skip_bonds:
            run(f"{case.name}: bond event maps", bond_event_maps, case, caseout / "bond_events_spacetime.png")
            run(f"{case.name}: bond counts", bond_count_evolution, case, caseout / "bond_count_evolution.png")
        if not args.skip_connectivity:
            run(f"{case.name}: connectivity", connectivity_heatmap, case, caseout / "connectivity_spacetime.png", max_snapshots=args.snapshots, nx=args.nx)
        if not args.skip_movies:
            run(f"{case.name}: particle movie", particle_movie, case,
                caseout / f"particle_motion.{args.movie_format}", max_frames=args.frames,
                max_points=args.max_points, fps=args.fps)
            run(f"{case.name}: stress movie", stress_movie, case,
                caseout / f"stress_damage.{args.movie_format}", max_frames=args.frames,
                max_points=args.max_points, fps=args.fps)
    if len(cases) > 1 and not args.skip_movies:
        run("Synchronised particle movie", synchronised_movie, cases,
            out / f"all_cases_particle_motion.{args.movie_format}",
            max_frames=args.frames, max_points=args.max_points, fps=args.fps)
    if failed:
        (out / "skipped_outputs.txt").write_text("\n".join(f"{key}: {msg}" for key, msg in failed) + "\n")
        print(f"{len(failed)} output(s) skipped; see {out / 'skipped_outputs.txt'}")
    else:
        print("All requested outputs created.")
    return 1 if args.strict and failed else 0
