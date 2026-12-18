#!/usr/bin/env python3
"""Before/after phase.savePreviousState() PF comparison.

Run in the project root:
    python pf_savepreviousstate_compare.py
    python pf_savepreviousstate_compare.py --project .

Reads 4 new cases + their exact original control cases. Saves numerical results,
energy figures, fragment histories and damage fields to figures/pf_saveprev_comparison/.
No new simulation or modification of input data is performed.
"""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

J_TO_REFERENCE_MJ = (
    1000.0 / 50.0
)  # PF N=200 transverse width=50µm vs 1 mm² reference
WEAK_CENTRES_MM = (-1.25, 0.0, 1.25)
WEAK_WIDTH_MM = 0.20

CASES = [
    dict(
        key="lowrate",
        title="100 s⁻¹; 200 / 700 MPa",
        before="localised_lowrate_42627357",
        after="localised_lowrate_42632103",
        unit="µs",
        scale=1e6,
        times=(4.0, 5.5, 7.0, 24.9),
        bands=True,
    ),
    dict(
        key="strong700",
        title="10⁵ s⁻¹; 200 / 700 MPa",
        before="localised_42625642",
        after="localised_42632104",
        unit="ns",
        scale=1e9,
        times=(7.8, 15.0, 30.0, 99.8),
        bands=True,
    ),
    dict(
        key="strong500",
        title="10⁵ s⁻¹; 200 / 500 MPa",
        before="localised_42625006",
        after="localised_42632285",
        unit="ns",
        scale=1e9,
        times=(7.8, 15.0, 30.0, 99.8),
        bands=True,
    ),
    dict(
        key="original",
        title="10⁵ s⁻¹; original material field",
        before="damage_onset_42613226",
        after="damage_onset_42631858",
        unit="ns",
        scale=1e9,
        times=(6.4, 7.5, 8.5, 15.0),
        bands=False,
    ),
]


def load_energies(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}\nCopy the original and new PF results from JED to data/PF/."
        )
    with path.open(encoding="utf-8") as f:
        header = next((line for line in f if line.strip()), "")
    if not header.lstrip().startswith("#"):
        raise ValueError(f"{path}: expected # header")
    columns = header.lstrip().lstrip("#").split()
    d = pd.read_csv(path, sep=r"\s+", comment="#", names=columns, header=None)
    required = {
        "step",
        "time",
        "kinetic_energy",
        "elastic_energy",
        "fracture_energy",
        "external_work",
        "total_energy",
        "num_fragments",
    }
    if missing := required - set(d.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if d.empty:
        raise ValueError(f"{path} contains no data")
    d = d.sort_values("time").reset_index(drop=True)
    d["time_us"] = d["time"] * 1e6
    d["time_ns"] = d["time"] * 1e9
    for name, col in [
        ("kin", "kinetic_energy"),
        ("pot", "elastic_energy"),
        ("phase", "fracture_energy"),
        ("work", "external_work"),
        ("total", "total_energy"),
    ]:
        d[f"{name}_mJ"] = d[col] * J_TO_REFERENCE_MJ
        d[f"d{name}_mJ"] = (d[col] - d[col].iloc[0]) * J_TO_REFERENCE_MJ
    d["R_mJ"] = d["dtotal_mJ"] - d["dwork_mJ"]
    if "energy_error" in d:
        d["R_solver_mJ"] = -d["energy_error"] * J_TO_REFERENCE_MJ
    return d


def manifest_first_hash(folder: Path):
    path = folder / "input_checksums.txt"
    if not path.is_file():
        return None
    words = path.read_text().split()
    return (
        words[0] if words and re.fullmatch(r"[0-9a-f]{64}", words[0]) else None
    )


def compare_settings(before: Path, after: Path):
    keys = (
        "number_elements",
        "strain_rate",
        "time_step_factor",
        "max_time",
        "dump_freq",
        "degrade_mass",
        "increment_displacement",
    )

    def read(path):
        if not path.is_file():
            return None
        content = path.read_text()
        found = {}
        for key in keys:
            m = re.search(rf"(?m)^\s*{key}\s*=\s*([^\s#]+)", content)
            found[key] = m.group(1) if m else None
        return found

    b = read(before / "parameters_used.dat")
    a = read(after / "parameters_used.dat")
    if b is None or a is None:
        return "not verifiable (parameters file missing)"
    different = []
    for key in keys:
        v1, v2 = b[key], a[key]
        try:
            same = float(v1) == float(v2)
        except (ValueError, TypeError):
            same = v1 == v2
        if not same:
            different.append(f"{key}: {v1} -> {v2}")
    return "match" if not different else "; ".join(different)


def sha256(path: Path):
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_nodal(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    a = np.loadtxt(path, comments="#", ndmin=2)
    if a.shape[1] < 5:
        raise ValueError(
            f"{path}: expected at least five columns (x, disp, vel, accel, damage), got {a.shape[1]}"
        )
    x = a[:, 0]
    dmg = a[:, 4]
    # Extruded mesh can have multiple nodes at the same x; average duplicates.
    xu, ii = np.unique(np.round(x, decimals=12), return_inverse=True)
    dmean = np.bincount(ii, weights=dmg) / np.bincount(ii)
    return xu * 1e3, dmean


def nodal_files(folder: Path):
    entries = []
    for p in (folder / "fields").glob("nodal_*.out"):
        match = re.fullmatch(r"nodal_(\d+)\.out", p.name)
        if match:
            entries.append((int(match.group(1)), p))
    return sorted(entries)


def damage_history(
    folder: Path, energy: pd.DataFrame, bands: bool
) -> pd.DataFrame:
    time_by_step = dict(
        zip(energy["step"].astype(int), energy["time"].astype(float))
    )
    records = []
    for step, p in nodal_files(folder):
        if step not in time_by_step:
            continue
        x, d = load_nodal(p)
        rec = dict(
            step=step,
            time=time_by_step[step],
            mean_damage=float(np.mean(d)),
            max_damage=float(np.max(d)),
            frac_damage_ge_0p95=float(np.mean(d >= 0.95)),
        )
        if bands:
            weak = np.zeros(len(x), bool)
            for c in WEAK_CENTRES_MM:
                weak |= np.abs(x - c) <= WEAK_WIDTH_MM / 2 + 1e-9
            rec["mean_strong_damage"] = (
                float(np.mean(d[~weak])) if (~weak).any() else np.nan
            )
            rec["strong_frac_ge_0p95"] = (
                float(np.mean(d[~weak] >= 0.95)) if (~weak).any() else np.nan
            )
        records.append(rec)
    r = pd.DataFrame(records)
    if r.empty:
        warnings.warn(
            f"No nodal snapshots found in {folder}; damage comparison omitted"
        )
        return pd.DataFrame(
            columns=[
                "step",
                "time",
                "mean_damage",
                "max_damage",
                "frac_damage_ge_0p95",
            ]
        )
    return r.sort_values("time").reset_index(drop=True)


def metrics(d, damage):
    frag = d[d["num_fragments"] > 1]
    first_damage = (
        damage[damage["max_damage"] > 1e-5]
        if not damage.empty
        else pd.DataFrame()
    )
    return {
        "saved_rows": len(d),
        "final_t_us": float(d.time_us.iloc[-1]),
        "dt_ns": float(d["dt"].iloc[0] * 1e9) if "dt" in d else np.nan,
        "first_multiple_fragments_us": float(frag.time_us.iloc[0])
        if len(frag)
        else np.nan,
        "first_detected_damage_us": float(first_damage.time.iloc[0] * 1e6)
        if len(first_damage)
        else np.nan,
        "final_fragments": int(d.num_fragments.iloc[-1]),
        "final_phase_mJ": float(d.phase_mJ.iloc[-1]),
        "final_R_mJ": float(d.R_mJ.iloc[-1]),
        "min_R_mJ": float(d.R_mJ.min()),
        "max_R_mJ": float(d.R_mJ.max()),
        "peak_abs_R_mJ": float(np.abs(d.R_mJ).max()),
        "min_R_t_us": float(d.time_us.loc[d.R_mJ.idxmin()]),
        "final_kin_change_mJ": float(d.dkin_mJ.iloc[-1]),
        "final_pot_change_mJ": float(d.dpot_mJ.iloc[-1]),
        "final_total_change_mJ": float(d.dtotal_mJ.iloc[-1]),
        "final_work_change_mJ": float(d.dwork_mJ.iloc[-1]),
        "final_mean_damage": float(damage.mean_damage.iloc[-1])
        if len(damage)
        else np.nan,
        "final_strong_mean_damage": float(damage.mean_strong_damage.iloc[-1])
        if len(damage) and "mean_strong_damage" in damage
        else np.nan,
        "max_solver_R_mJ": float(np.abs(d.R_solver_mJ).max())
        if "R_solver_mJ" in d
        else np.nan,
    }


def interpolate_difference(
    before: pd.DataFrame, after: pd.DataFrame, field: str
):
    t = after.time.to_numpy()
    mask = (t >= before.time.iloc[0]) & (t <= before.time.iloc[-1])
    if not mask.any():
        return np.nan, np.nan
    interpolated = np.interp(t[mask], before.time, before[field])
    delta = after.loc[mask, field].to_numpy() - interpolated
    return float(np.max(np.abs(delta))), float(delta[-1])


def draw_weak_bands(ax):
    for c in WEAK_CENTRES_MM:
        ax.axvspan(
            c - WEAK_WIDTH_MM / 2,
            c + WEAK_WIDTH_MM / 2,
            color="gray",
            alpha=0.13,
        )


def plot_two_rows(
    case, before, after, variable, output, ylabel, filename, zero=False
):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True, sharey=True)
    for ax, version, d in zip(axes, ["Before", "After"], [before, after]):
        ax.plot(d["time"] * case["scale"], d[variable], label=version)
        if zero:
            ax.axhline(0, lw=0.8, color="black")
        ax.set(title=version, xlabel=f"Time ({case['unit']})", ylabel=ylabel)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{case['title']}: {ylabel}")
    fig.tight_layout()
    fig.savefig(output / filename, dpi=170)
    plt.close(fig)


def plot_damage_profiles(case, dataset, output):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, (ver, run) in zip(axs, dataset.items()):
        energy = run["energy"]
        folder = run["folder"]
        available = {s: p for s, p in nodal_files(folder)}
        for i, target in enumerate(case["times"]):
            row = energy.iloc[
                np.abs(energy.time.to_numpy() * case["scale"] - target).argmin()
            ]
            step = int(row.step)
            if step not in available:
                if not available:
                    continue
                step = min(available, key=lambda val: abs(val - step))
                row = energy.iloc[
                    np.abs(energy["step"].to_numpy() - step).argmin()
                ]
            x, d = load_nodal(available[step])
            ax.plot(
                x,
                d,
                color=cmap((i + 0.7) / (len(case["times"]) + 0.5)),
                label=f"{row.time * case['scale']:.2f} {case['unit']}",
            )
        if case["bands"]:
            draw_weak_bands(ax)
        ax.set(
            xlabel="Position along bar (mm)",
            ylabel="Damage d",
            ylim=(-0.03, 1.05),
            title=ver,
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle(f"{case['title']}: damage localisation")
    fig.tight_layout()
    fig.savefig(output / f"damage_profiles_{case['key']}.png", dpi=170)
    plt.close(fig)


def plot_final_damage(case, dataset, output):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for ver, run in dataset.items():
        files = nodal_files(run["folder"])
        if not files:
            continue
        x, d = load_nodal(files[-1][1])
        ax.plot(
            x,
            d,
            label=f"{ver} (t≈{run['energy'].time.iloc[-1] * case['scale']:.2f} {case['unit']})",
        )
    if case["bands"]:
        draw_weak_bands(ax)
    ax.set(
        xlabel="Position (mm)",
        ylabel="Damage d",
        ylim=(-0.03, 1.05),
        title=f"{case['title']}: final spatial damage",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / f"final_damage_{case['key']}.png", dpi=170)
    plt.close(fig)


def plot_overlays(cases_data, output, name, field, ylabel, zero=False):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (case, dset) in zip(axes.flat, cases_data):
        for version, item in dset.items():
            d = item["energy"]
            ax.plot(d.time * case["scale"], d[field], label=version)
        if zero:
            ax.axhline(0, color="black", lw=0.8)
        ax.set(
            title=case["title"], xlabel=f"Time ({case['unit']})", ylabel=ylabel
        )
        ax.grid(alpha=0.25)
        ax.legend()
    for ax in list(axes.flat)[len(cases_data) :]:
        ax.axis("off")
    fig.suptitle(name)
    fig.savefig(
        output / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".png"),
        dpi=170,
    )
    plt.close(fig)


def plot_energy_breakdown(cases_data, output):
    for case, dset in cases_data:
        fig, axs = plt.subplots(
            1, 2, figsize=(13, 4.6), sharex=True, sharey=True
        )
        for ax, (version, item) in zip(axs, dset.items()):
            d = item["energy"]
            t = d.time * case["scale"]
            for field, label in [
                ("dkin_mJ", "Δ kinetic"),
                ("dpot_mJ", "Δ elastic"),
                ("dphase_mJ", "Δ phase"),
                ("dwork_mJ", "Δ external work"),
                ("R_mJ", "Residual"),
            ]:
                ax.plot(t, d[field], label=label)
            ax.set(
                title=version,
                xlabel=f"Time ({case['unit']})",
                ylabel="mJ, equivalent 1 mm²",
            )
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle(case["title"] + ": energy changes")
        fig.tight_layout()
        fig.savefig(output / f"energy_changes_{case['key']}.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=".")
    parser.add_argument("--out", default="figures/pf_saveprev_comparison")
    args = parser.parse_args()
    project = Path(args.project).resolve()
    output = project / args.out
    output.mkdir(parents=True, exist_ok=True)
    results = []
    datasets = []
    checks = []
    valid_cases = []
    skipped = []
    for case in CASES:
        bdir = project / "data/PF" / case["before"]
        adir = project / "data/PF" / case["after"]
        # Reject non-matched cases, notably the 500 MPa high-rate run that
        # may inadvertently have used 100/s instead of 100000/s.
        check = compare_settings(bdir, adir)
        # Also catch two runs with matching settings but the wrong target rate.
        expected_rate = 100.0 if case["key"] == "lowrate" else 1e5
        for version, folder in [("Before", bdir), ("After", adir)]:
            p = folder / "parameters_used.dat"
            if p.exists():
                match = re.search(
                    r"(?m)^\s*strain_rate\s*=\s*([0-9.eE+-]+)", p.read_text()
                )
                if match and not np.isclose(
                    float(match.group(1)), expected_rate, rtol=1e-12
                ):
                    check = f"strain_rate: {version}={match.group(1)} expected={expected_rate:g}"
        if check != "match":
            reason = f"{case['key']}: settings verification: {check}"
            if "strain_rate:" in check:
                print("SKIPPING INVALID RATE PAIR:", reason)
                skipped.append(reason)
                continue
            print("WARNING:", reason)
        valid_cases.append(case)
        data = {}
        for ver, directory in [
            ("Before", case["before"]),
            ("After", case["after"]),
        ]:
            folder = project / "data/PF" / directory
            energy = load_energies(folder / "energies.out")
            damage = damage_history(folder, energy, case["bands"])
            data[ver] = dict(folder=folder, energy=energy, damage=damage)
            damage.to_csv(
                output / f"damage_stats_{case['key']}_{ver.lower()}.csv",
                index=False,
            )
            # output truncated to useful columns to simplify reuse.
            energy[
                [
                    "step",
                    "time",
                    "R_mJ",
                    "phase_mJ",
                    "num_fragments",
                    "dkin_mJ",
                    "dpot_mJ",
                    "dphase_mJ",
                    "dwork_mJ",
                ]
            ].to_csv(
                output / f"energy_{case['key']}_{ver.lower()}.csv", index=False
            )
            row = dict(
                case=case["key"],
                version=ver,
                directory=directory,
                **metrics(energy, damage),
            )
            results.append(row)
        datasets.append((case, data))
        b, a = data["Before"], data["After"]
        bf = sha256(b["folder"] / "material_field_used.dat")
        af = sha256(a["folder"] / "material_field_used.dat")
        hash_match = bf == af if bf and af else None
        max_difference, final_difference = interpolate_difference(
            b["energy"], a["energy"], "R_mJ"
        )
        max_phase_diff, final_phase_diff = interpolate_difference(
            b["energy"], a["energy"], "phase_mJ"
        )
        hash_before = manifest_first_hash(b["folder"])
        hash_after = manifest_first_hash(a["folder"])
        checks.append(
            dict(
                case=case["key"],
                material_sha_before=bf,
                material_sha_after=af,
                material_field_same=hash_match,
                binary_hash_before=hash_before,
                binary_hash_after=hash_after,
                executable_changed=(hash_before != hash_after)
                if hash_before and hash_after
                else None,
                settings_check=compare_settings(b["folder"], a["folder"]),
                max_abs_R_curve_difference_mJ=max_difference,
                final_R_curve_difference_mJ=final_difference,
                max_abs_phase_curve_difference_mJ=max_phase_diff,
                final_phase_curve_difference_mJ=final_phase_diff,
                fragments_before=int(b["energy"].num_fragments.iloc[-1]),
                fragments_after=int(a["energy"].num_fragments.iloc[-1]),
            )
        )
        plot_damage_profiles(case, data, output)
        plot_final_damage(case, data, output)

    if not valid_cases:
        raise SystemExit(
            "No valid comparison pairs; inspect run parameters and transfer data first"
        )
    pd.DataFrame(results).to_csv(output / "comparison_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "difference_summary.csv", index=False)
    plot_overlays(
        datasets,
        output,
        "Energy residual comparison",
        "R_mJ",
        "Residual (mJ, equivalent 1 mm²)",
        zero=True,
    )
    plot_overlays(
        datasets,
        output,
        "Phase-field energy comparison",
        "phase_mJ",
        "Phase-field energy (mJ, equivalent 1 mm²)",
    )
    plot_overlays(
        datasets,
        output,
        "Fragment counts comparison",
        "num_fragments",
        "Number of fragments",
    )
    plot_energy_breakdown(datasets, output)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (case, data) in zip(axes.flat, datasets):
        b = data["Before"]["energy"]
        a = data["After"]["energy"]
        t = a.time.to_numpy()
        valid = (t >= b.time.iloc[0]) & (t <= b.time.iloc[-1])
        if valid.any():
            delta_R = a.R_mJ.to_numpy()[valid] - np.interp(
                t[valid], b.time, b.R_mJ
            )
            delta_P = a.phase_mJ.to_numpy()[valid] - np.interp(
                t[valid], b.time, b.phase_mJ
            )
            ax.plot(
                t[valid] * case["scale"],
                delta_R,
                label="Δ residual (after − before)",
            )
            ax.plot(
                t[valid] * case["scale"],
                delta_P,
                label="Δ phase energy (after − before)",
            )
        ax.axhline(0, color="black", lw=0.8)
        ax.set(
            title=case["title"],
            xlabel=f"Time ({case['unit']})",
            ylabel="Difference (mJ, equivalent 1 mm²)",
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(datasets) :]:
        ax.axis("off")
    fig.suptitle("Changes caused by savePreviousState()")
    fig.savefig(output / "difference_histories.png", dpi=170)
    plt.close(fig)

    # Damage mean and (for localised runs) background damage.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (case, data) in zip(axes.flat, datasets):
        for version, run in data.items():
            df = run["damage"]
            if df.empty:
                continue
            ax.plot(df.time * case["scale"], df.mean_damage, label=version)
            if "mean_strong_damage" in df.columns:
                ax.plot(
                    df.time * case["scale"],
                    df.mean_strong_damage,
                    ":",
                    label=f"{version}: outside weak bands",
                )
        ax.set(
            title=case["title"],
            xlabel=f"Time ({case['unit']})",
            ylabel="Mean damage",
            ylim=(-0.03, 1.05),
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(datasets) :]:
        ax.axis("off")
    fig.suptitle("Damage localisation: before / after savePreviousState")
    fig.savefig(output / "mean_damage_comparison.png", dpi=170)
    plt.close(fig)

    rows = pd.DataFrame(results).set_index(["case", "version"])
    diff = pd.DataFrame(checks).set_index("case")
    report = [
        "PF: EFFECT OF phase.savePreviousState()",
        "Reference area: 1 mm²; PF effective area for N=200: 50 mm²; energies divided by 50.",
        "Residual R = (E_total(t)-E_total(first saved)) - (W(t)-W(first saved)).",
        "Comparison is meaningful only if material field hashes match and numerical parameters are unchanged.",
        "The result can rule in/out this specific code change; it does not prove the underlying energy balance is correct.",
        "",
    ]
    for case in valid_cases:
        before = rows.loc[(case["key"], "Before")]
        after = rows.loc[(case["key"], "After")]
        c = diff.loc[case["key"]]
        report.extend(
            [
                f"=== {case['title']} ===",
                f"Before: {case['before']} | After: {case['after']}",
                f"Field SHA256 match: {c.material_field_same}"
                + (
                    " [WARNING: CHECK INPUTS]"
                    if not bool(c.material_field_same)
                    else ""
                ),
                f"Executable hash changed: {c.executable_changed}"
                + (
                    " [WARNING: REBUILD MAY NOT HAVE BEEN USED]"
                    if c.executable_changed is False
                    else ""
                ),
                f"Numerical settings: {c.settings_check}",
                f"Final fragments: {before.final_fragments} -> {after.final_fragments}",
                f"First damage (µs): {before.first_detected_damage_us:.9g} -> {after.first_detected_damage_us:.9g}",
                f"Final mean damage: {before.final_mean_damage:.7g} -> {after.final_mean_damage:.7g}",
                f"Final phase-field energy (mJ): {before.final_phase_mJ:.9g} -> {after.final_phase_mJ:.9g}",
                f"Final residual (mJ): {before.final_R_mJ:+.9g} -> {after.final_R_mJ:+.9g}",
                f"Peak |residual| (mJ): {before.peak_abs_R_mJ:.9g} -> {after.peak_abs_R_mJ:.9g}",
                f"Minimum residual (mJ): {before.min_R_mJ:+.9g} -> {after.min_R_mJ:+.9g}",
                f"Max |R_after(t)-R_before(t)| over overlap (mJ): {c.max_abs_R_curve_difference_mJ:.9g}",
                f"Max |Ephase_after(t)-Ephase_before(t)| over overlap (mJ): {c.max_abs_phase_curve_difference_mJ:.9g}",
                f"Final total-energy change (mJ): {before.final_total_change_mJ:.9g} -> {after.final_total_change_mJ:.9g}",
                f"Final boundary-work change (mJ): {before.final_work_change_mJ:.9g} -> {after.final_work_change_mJ:.9g}",
                "",
            ]
        )
    report.extend(
        ["SKIPPED CASES:"] + (skipped if skipped else ["None"]) + [""]
    )
    report.extend(
        [
            "INTERPRETATION:",
            "- If before/after energy and damage histories overlap, savePreviousState() does not fix the observed residual.",
            "- If they differ, inspect how damage onset and phase energy change; do not assume that a smaller residual alone validates the formulation.",
            "- If field hashes differ or simulation settings differ, do not attribute changes solely to savePreviousState().",
            "- The high-rate original case is a 15 ns onset diagnostic; the low-rate case covers 25 µs.",
            "",
            f"Figures and CSV files saved in: {output}",
        ]
    )
    text = "\n".join(report) + "\n"
    (output / "comparison_report.txt").write_text(text, encoding="utf-8")
    print(text)
    print("Output figures:")
    for p in sorted(output.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
