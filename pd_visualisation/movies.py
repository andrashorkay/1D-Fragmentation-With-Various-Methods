"""Real particle-motion, stress/damage and synchronised PD animations."""
from __future__ import annotations

from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.colors import Normalize

from .io import Case, PointFrame, RawFragments, frame_at_or_before, point_frame, snapshot_files, snapshot_time, select_files


def _writer(path: Path, fps: int):
    if path.suffix.lower() == ".gif":
        return PillowWriter(fps=fps)
    if path.suffix.lower() == ".mp4":
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("MP4 output requires ffmpeg; use --movie-format gif instead")
        return FFMpegWriter(fps=fps, codec="libx264", bitrate=1900)
    raise ValueError("Movie output must end in .gif or .mp4")


def _save_movie(fig, animation, out: Path, fps: int):
    out.parent.mkdir(parents=True, exist_ok=True)
    animation.save(str(out), writer=_writer(out, fps), dpi=115)
    plt.close(fig)
    return out


def _sampled_points(case: Case, max_frames: int, max_points: int):
    files = select_files(snapshot_files(case.path), max_frames)
    if not files:
        raise FileNotFoundError(f"No points_*.out files found in {case.path / 'fields'}")
    first = point_frame(files[0])
    keep_every = max(1, int(np.ceil(len(first.x) / max_points)))
    frames = [point_frame(path, keep_every=keep_every) for path in files]
    return frames


def _limits(frames: list[PointFrame]):
    xmin = min(float(f.current_x.min()) for f in frames) * 1e3
    xmax = max(float(f.current_x.max()) for f in frames) * 1e3
    pad = .07 * max(xmax-xmin, .001)
    return xmin-pad, xmax+pad


def particle_movie(case: Case, out: Path, *, max_frames=70, max_points=3000,
                   fps=12, colour="fragments"):
    """Show *deformed* positions and displacement, not just fracture markers."""
    frames = _sampled_points(case, max_frames, max_points)
    fragments = RawFragments(case.path / "raw_fragments.out")
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 5.8))
    top, bottom = axes
    top.set_ylim(-.3, .3); top.set_yticks([])
    top.set_xlim(*_limits(frames)); top.set_xlabel("Current position x + u (mm)")
    top.set_title("Physical particles · colours identify current raw fragments")
    top.axhline(0, color="0.75", lw=1)
    f0 = frames[0]
    indices = fragments.labels(f0.step, f0.x)
    colors = (indices % 20).astype(float)
    dots = top.scatter(f0.current_x * 1e3, np.zeros(len(f0.x)), c=colors,
                       cmap="tab20", vmin=0, vmax=19, s=5, linewidths=0)
    line, = bottom.plot(f0.x * 1e3, f0.displacement * 1e6, lw=1.0)
    bottom.set_xlim(f0.x.min()*1e3, f0.x.max()*1e3)
    displacement_max = max(float(np.nanmax(np.abs(f.displacement))) for f in frames) * 1e6
    bottom.set_ylim(-max(.1, displacement_max*1.08), max(.1, displacement_max*1.08))
    bottom.set_ylabel("Displacement u (µm)"); bottom.set_xlabel("Reference position (mm)")
    bottom.grid(alpha=.2)
    title = fig.suptitle("")
    fig.tight_layout()

    def update(i):
        f = frames[i]
        positions = np.column_stack((f.current_x * 1e3, np.zeros(len(f.x))))
        dots.set_offsets(positions)
        if colour == "velocity":
            dots.set_array(f.velocity)
            dots.set_clim(min(np.min(fr.velocity) for fr in frames),
                          max(np.max(fr.velocity) for fr in frames))
            dots.set_cmap("coolwarm")
        else:
            dots.set_array((fragments.labels(f.step, f.x) % 20).astype(float))
        line.set_data(f.x * 1e3, f.displacement * 1e6)
        n = int(np.max(fragments.labels(f.step, f.x)) + 1)
        title.set_text(f"{case.label} · t = {f.time*1e6:.3f} µs · {n} raw fragments")
        return dots, line, title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=False)
    return _save_movie(fig, anim, out, fps)


def stress_movie(case: Case, out: Path, *, max_frames=70, max_points=3000, fps=12):
    frames = _sampled_points(case, max_frames, max_points)
    max_stress = max(float(np.nanpercentile(np.abs(f.stress[np.isfinite(f.stress)]), 99))
                     for f in frames if np.any(np.isfinite(f.stress))) * 1e-6
    max_stress = max(max_stress, 1.0)
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.5), sharex=True)
    f0 = frames[0]
    stress_line, = axes[0].plot(f0.x*1e3, f0.stress*1e-6, lw=1)
    damage_line, = axes[1].plot(f0.x*1e3, f0.damage, lw=1.1)
    axes[0].set_ylim(-max_stress*1.15, max_stress*1.15)
    axes[1].set_ylim(-.05, 1.05)
    axes[0].set_ylabel("Nonlocal PD stress estimate (MPa)")
    axes[1].set_ylabel("Damage"); axes[1].set_xlabel("Reference position (mm)")
    for ax in axes: ax.grid(alpha=.2)
    title = fig.suptitle("")
    fig.tight_layout()
    def update(i):
        f = frames[i]
        stress_line.set_data(f.x*1e3, f.stress*1e-6)
        damage_line.set_data(f.x*1e3, f.damage)
        title.set_text(f"{case.label} · stress and damage at t = {f.time*1e6:.3f} µs")
        return stress_line, damage_line, title
    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=False)
    return _save_movie(fig, anim, out, fps)


def synchronised_movie(cases: list[Case], out: Path, *, max_frames=60,
                        max_points=2400, fps=12):
    """Animate the same nominal physical time for all cases, last saved state ≤ t."""
    if len(cases) < 2:
        raise ValueError("At least two PD cases are needed for synchronised animation")
    all_files = [snapshot_files(c.path) for c in cases]
    if any(not f for f in all_files):
        raise FileNotFoundError("All cases need fields/points_<step>.out")
    all_times = [np.array([snapshot_time(file) for file in files]) for files in all_files]
    start = max(times[0] for times in all_times)
    end = min(times[-1] for times in all_times)
    if end <= start:
        raise ValueError("No overlapping simulation time interval")
    global_times = np.linspace(start, end, max_frames)
    each_frames = []
    each_labels = []
    for case, files, times in zip(cases, all_files, all_times):
        paths = [frame_at_or_before(files, times, t) for t in global_times]
        n = len(point_frame(paths[0]).x)
        keep_every = max(1, int(np.ceil(n / max_points)))
        frames = [point_frame(path, keep_every=keep_every) for path in paths]
        raw = RawFragments(case.path / "raw_fragments.out")
        each_frames.append(frames)
        each_labels.append(raw)
    fig, axes = plt.subplots(len(cases), 1, figsize=(11.5, max(3.5, len(cases)*1.8)), sharex=True)
    axes = np.atleast_1d(axes)
    markers = []
    all_frames = [frame for frames in each_frames for frame in frames]
    limits = _limits(all_frames)
    for ax, case, frames, raw in zip(axes, cases, each_frames, each_labels):
        f = frames[0]
        marker = ax.scatter(f.current_x*1e3, np.zeros(len(f.x)),
                            c=(raw.labels(f.step, f.x) % 20),
                            cmap="tab20", vmin=0, vmax=19, s=5, linewidths=0)
        ax.set_ylim(-.22, .22); ax.set_yticks([]); ax.set_xlim(*limits)
        ax.set_ylabel(case.label, rotation=0, fontsize=9, labelpad=100, va="center")
        ax.axhline(0, color="0.85", lw=.8)
        markers.append(marker)
    axes[-1].set_xlabel("Current physical-particle position (mm)")
    title = fig.suptitle("")
    fig.subplots_adjust(left=.23, top=.91, bottom=.1, hspace=.45)
    def update(k):
        for marker, frames, raw in zip(markers, each_frames, each_labels):
            f = frames[k]
            marker.set_offsets(np.column_stack((f.current_x*1e3, np.zeros(len(f.x)))))
            marker.set_array((raw.labels(f.step, f.x) % 20).astype(float))
        title.set_text(f"Independent field: physical particle motion · t = {global_times[k]*1e6:.3f} µs")
        return [*markers, title]
    anim = FuncAnimation(fig, update, frames=max_frames, interval=1000/fps, blit=False)
    return _save_movie(fig, anim, out, fps)
