"""PD comparison, stress, bond-event, and connectivity plots."""
from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from .io import Case, point_frame, read_metadata, read_table, select_files, snapshot_files, snapshot_time, frame_at_or_before


def save(fig, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return dest


def compare_histories(cases: list[Case], out: Path, czm: Path | None = None):
    """Compare energy, fragments and boundary forces, without inferring energy totals."""
    fig, axs = plt.subplots(3, 2, figsize=(13.5, 11.5), sharex=True)
    axes = axs.ravel()
    ylabels = ["Δ total energy (mJ)", "External work (mJ)",
               "Energy-balance residual (mJ)", "Fracture energy (mJ)",
               "Number of fragments", "Mean |boundary reaction| (N)"]
    all_cases = [(c.label, c.path, True) for c in cases]
    if czm is not None and (czm / "energies.out").is_file():
        all_cases.append(("CZM · independent", czm, False))
    for label, directory, is_pd in all_cases:
        source = directory / ("results.out" if is_pd else "energies.out")
        if not source.is_file():
            warnings.warn(f"Skipping missing {source}")
            continue
        h = read_table(source)
        t = h["time"].to_numpy() * 1e6
        def curve(ax_index, y, **kwargs):
            axes[ax_index].plot(t, y, label=label, lw=1.15, **kwargs)
        if "total_energy" in h:
            e = h["total_energy"].to_numpy()
            curve(0, (e - e[0]) * 1e3)
        if "external_work" in h:
            w = h["external_work"].to_numpy()
            curve(1, (w - w[0]) * 1e3)
            if "total_energy" in h:
                curve(2, ((e - e[0]) - (w - w[0])) * 1e3)
        if "fracture_energy" in h:
            curve(3, h["fracture_energy"].to_numpy() * 1e3)
        if "reaction_left" in h and "reaction_right" in h:
            reaction = 0.5 * (h["reaction_left"].abs() + h["reaction_right"].abs())
            curve(5, reaction.to_numpy())
        if is_pd and (directory / "pd_diagnostics.out").is_file():
            diag = read_table(directory / "pd_diagnostics.out")
            if "raw_num_fragments" in diag:
                axes[4].plot(diag["time"] * 1e6, diag["raw_num_fragments"], label=label, lw=1.15)
        elif "num_fragments" in h:
            curve(4, h["num_fragments"].to_numpy())
    for i, ax in enumerate(axes):
        ax.set_ylabel(ylabels[i]); ax.grid(alpha=0.2)
        ax.set_xlabel("Time (µs)" if i >= 4 else "")
        if i == 4:
            ax.set_title("PD raw topology; CZM cohesive fragments", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(.5, 1.0))
    fig.suptitle("Independent-field experiments: energy and fragmentation", y=1.035)
    fig.tight_layout(rect=(0, 0, 1, .97))
    return save(fig, out)


def _sample_scalar_matrix(directory: Path, files: list[Path], column: str,
                          *, nx: int = 500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(files) == 0:
        raise FileNotFoundError(f"No suitable snapshots in {directory}")
    if column not in {"stress", "strain", "damage", "velocity", "displacement"}:
        raise ValueError(f"Unknown field: {column}")
    first = point_frame(files[0]); x = np.linspace(first.x.min(), first.x.max(), nx)
    t, rows = [], []
    for file in files:
        f = point_frame(file)
        y = getattr(f, column)
        valid = np.isfinite(y) & np.isfinite(f.x)
        if np.count_nonzero(valid) < 2:
            rows.append(np.full(nx, np.nan))
        else:
            rows.append(np.interp(x, f.x[valid], y[valid]))
        t.append(f.time * 1e6)
    return x * 1e3, np.asarray(t), np.asarray(rows)


def stress_heatmaps(cases: list[Case], out: Path, *, max_snapshots=110, nx=500,
                    field="stress"):
    """A consistent common colour scale for comparisons across PD cases."""
    data = []
    for c in cases:
        files = select_files(snapshot_files(c.path), max_snapshots)
        if not files:
            warnings.warn(f"Missing points snapshots: {c.path}")
            continue
        x, t, z = _sample_scalar_matrix(c.path, files, field, nx=nx)
        data.append((c, x, t, z))
    if not data:
        raise ValueError("No particle snapshot files were found")
    multiplier = 1e-6 if field == "stress" else 1
    unit = "MPa" if field == "stress" else ("m/s" if field == "velocity" else "dimensionless")
    all_abs = np.concatenate([np.abs(z[np.isfinite(z)]) for _, _, _, z in data])
    limit = float(np.percentile(all_abs, 99)) if all_abs.size else 1.0
    if limit <= 0: limit = 1.0
    ncols = 2 if len(data) > 1 else 1
    nrows = int(np.ceil(len(data) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13 if ncols == 2 else 9, 4.3 * nrows), squeeze=False, sharex=True, sharey=True)
    for ax, (case, x, t, z) in zip(axes.flat, data):
        if field == "damage":
            image = ax.pcolormesh(x, t, z, shading="auto", cmap="viridis", vmin=0, vmax=1)
        else:
            image = ax.pcolormesh(x, t, z * multiplier, shading="auto", cmap="coolwarm", vmin=-limit * multiplier, vmax=limit * multiplier)
        ax.set_title(case.label); ax.set_xlabel("Reference position (mm)")
        ax.set_ylabel("Time (µs)")
    for ax in list(axes.flat)[len(data):]: ax.set_visible(False)
    fig.colorbar(image, ax=[ax for ax in axes.flat if ax.get_visible()], shrink=.85,
                 label=f"{field.capitalize()} ({unit})", pad=.03)
    fig.suptitle(f"PD {field} space–time fields · same colour scale", y=.995)
    fig.subplots_adjust(top=.93, right=.88, hspace=.33, wspace=.22)
    return save(fig, out)


def stress_profiles(cases: list[Case], outdir: Path, times_us: list[float]):
    cache = []
    for case in cases:
        files = snapshot_files(case.path)
        if not files:
            continue
        times = np.array([snapshot_time(f) for f in files])
        cache.append((case, files, times))
    outputs = []
    for t_us in times_us:
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        for case, files, ts in cache:
            if t_us * 1e-6 < ts[0] - 1e-15:
                continue
            f = point_frame(frame_at_or_before(files, ts, min(t_us * 1e-6, ts[-1])))
            axes[0].plot(f.x * 1e3, f.stress * 1e-6, lw=.9, label=f"{case.label} ({f.time*1e6:.3f} µs)")
            axes[1].plot(f.x * 1e3, f.damage, lw=.9, label=case.label)
        axes[0].set_ylabel("PD stress estimate (MPa)")
        axes[1].set_ylabel("Local damage indicator"); axes[1].set_xlabel("Reference position (mm)")
        for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=8)
        axes[1].set_ylim(-.05, 1.05)
        fig.suptitle(f"Stress and damage at requested t ≈ {t_us:g} µs (last saved snapshot)")
        fig.tight_layout()
        outputs.append(save(fig, outdir / f"stress_damage_profiles_t{t_us:g}us.png"))
    return outputs


def bond_event_maps(case: Case, out: Path, *, bins_x=180, bins_t=180, chunk_size=120_000):
    """Accumulate all logged transition events in streaming chunks (no RAM blow-up)."""
    path = case.path / "bond_events.out"
    if not path.is_file():
        raise FileNotFoundError(path)
    meta = read_metadata(case.path)
    if "num_points" not in meta or "length" not in meta:
        raise ValueError("Need num_points and length in pd_metadata.out")
    n_points = int(meta["num_points"])
    L = float(meta["length"])
    delta = float(meta.get("horizon", 0.0))
    time_hist = read_table(case.path / "results.out")
    max_t = float(time_hist["time"].max()) * 1e6
    # Bond midpoints can lie just outside the physical bar for G–P bonds.
    xedges = np.linspace(-L * 500 - .5*delta*1e3, L * 500 + .5*delta*1e3, bins_x + 1)
    tedges = np.linspace(0, max_t if max_t > 0 else 1, bins_t + 1)
    names = ["softening_started", "fully_broken"]
    counts = {(ev, typ): np.zeros((bins_t, bins_x), dtype=np.int64)
              for ev in names for typ in ("PP", "GP")}
    totals = {(ev, typ): 0 for ev in names for typ in ("PP", "GP")}
    columns = ["time", "i", "j", "x_mid", "event"]
    for chunk in pd.read_csv(path, sep=r"\s+", comment="#", header=None,
                             names=["step", "time", "bond_id", "i", "j", "x_i", "x_j", "x_mid", "length", "event", "stretch", "max_stretch", "health", "s_elastic", "s_break", "dissipated_increment"],
                             usecols=columns, chunksize=chunk_size):
        is_i = (chunk["i"] >= 0) & (chunk["i"] < n_points)
        is_j = (chunk["j"] >= 0) & (chunk["j"] < n_points)
        # These i,j are PHYSICAL-INDEX-RELATIVE (not global particle IDs).
        for ev in names:
            for typ, mask in (("PP", is_i & is_j), ("GP", is_i ^ is_j)):
                selection = chunk[(chunk["event"] == ev) & mask]
                totals[(ev, typ)] += len(selection)
                if len(selection):
                    h, _, _ = np.histogram2d(selection["time"] * 1e6,
                                              selection["x_mid"] * 1e3,
                                              bins=(tedges, xedges))
                    counts[(ev, typ)] += h.astype(np.int64)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    for i, ev in enumerate(names):
        for j, typ in enumerate(("PP", "GP")):
            ax = axes[i, j]
            mat = counts[(ev, typ)]
            im = ax.pcolormesh(xedges, tedges, np.log10(mat + 1), cmap="magma", shading="auto", vmin=0)
            ax.set_title(f"{ev.replace('_',' ')} · {typ}: {totals[(ev, typ)]:,} events")
            ax.set_xlabel("Reference bond midpoint (mm)"); ax.set_ylabel("Time (µs)")
            ax.axvline(-L * 500, ls="--", color="cyan", alpha=.5, lw=.8)
            ax.axvline(L * 500, ls="--", color="cyan", alpha=.5, lw=.8)
    fig.colorbar(im, ax=axes.ravel().tolist(), label="log10(1 + events per space–time bin)", shrink=.75)
    fig.suptitle(f"{case.label}: bond softening and breaking events (all recorded events)", y=.99)
    fig.subplots_adjust(top=.92, right=.89, hspace=.28, wspace=.15)
    return save(fig, out)


def bond_count_evolution(case: Case, out: Path):
    diag = read_table(case.path / "pd_diagnostics.out")
    t = diag["time"] * 1e6
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for name, label in (("num_intact_bonds", "Intact"), ("num_softening_bonds", "Softening"),
                        ("num_broken_bonds", "Fully broken")):
        if name in diag:
            ax.plot(t, diag[name], label=label)
    ax.set_xlabel("Time (µs)"); ax.set_ylabel("Number of bonds")
    ax.set_title(f"{case.label}: bond state evolution")
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    return save(fig, out)


def connectivity_heatmap(case: Case, out: Path, *, max_snapshots=105, nx=500):
    files = select_files(snapshot_files(case.path, "connectivity"), max_snapshots)
    if not files:
        raise FileNotFoundError(f"No connectivity snapshots in {case.path}")
    first = np.loadtxt(files[0], comments="#", usecols=(3, 5, 7, 8), ndmin=2)
    x = np.linspace(np.min(first[:, 0]), np.max(first[:, 0]), nx)
    times, active, health, cuts = [], [], [], []
    for path in files:
        frame = np.loadtxt(path, comments="#", usecols=(3, 5, 7, 8), ndmin=2)
        times.append(snapshot_time(path) * 1e6)
        active.append(np.interp(x, frame[:, 0], frame[:, 1]))
        health.append(np.interp(x, frame[:, 0], frame[:, 2]))
        cuts.append(np.interp(x, frame[:, 0], frame[:, 3]))
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, sharey=True)
    titles = ["Active crossing bonds / initial count", "Health-weighted connectivity / initial", "Raw disconnected gaps (interpolated indicator)"]
    for ax, mat, title in zip(axes, (active, health, cuts), titles):
        im = ax.pcolormesh(x*1e3, times, np.clip(mat, 0, 1), shading="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_ylabel("Time (µs)"); ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=.02, pad=.015)
    axes[-1].set_xlabel("Reference position (mm)")
    fig.suptitle(f"{case.label}: spatial bond connectivity", y=.995)
    fig.tight_layout()
    return save(fig, out)
