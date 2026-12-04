# SPDX-License-Identifier: GPL-2.0-only
"""Animation workflow for energy histories and fragment evolution."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from ..animations import (
    COLORS,
    _bin_edges,
    _display_values,
    _index_at_time,
    _theme,
    animate_sequences,
    common_time_range,
    load_sequence,
)
from ..calculations.energy import energy_components
from ..io import load_case
from .common import FIGURES_DIR, DATA_DIR


def _animation_output_path(
    method: str,
    source_dir: Path,
    explicit: Path | None,
    filename: str,
    *,
    suffix: str,
) -> Path:
    """Return a default animation path, mirroring the figures directory layout."""
    if explicit is not None:
        path = Path(explicit).expanduser()
    else:
        source_dir = Path(source_dir).expanduser().resolve()
        try:
            relative = source_dir.relative_to((DATA_DIR / method).resolve())
        except ValueError:
            relative = Path(source_dir.name)
        path = FIGURES_DIR / method / relative / f"{filename}{suffix}"
    if path.suffix.lower() not in {".mp4", ".gif"}:
        raise ValueError("--output must end in .mp4 or .gif")
    return path


def _save_animation(animation: FuncAnimation, output: Path, *, fps: int, dpi: int) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".mp4":
        if not matplotlib.animation.writers.is_available("ffmpeg"):
            raise RuntimeError(
                "MP4 export requires ffmpeg. Install it or save as .gif instead"
            )
        writer = FFMpegWriter(
            fps=fps,
            bitrate=2200,
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
    else:
        writer = PillowWriter(fps=fps)
    animation.save(str(output), writer=writer, dpi=dpi)
    return output


def _series_index_at_time(times: np.ndarray, time_s: float) -> int:
    index = bisect_right(times, time_s + 1e-15) - 1
    return max(index, 0)


def _energy_column(quantity: str) -> str:
    mapping = {
        "kinetic": "kinetic_energy",
        "recoverable": "recoverable_energy",
        "fracture": "fracture_energy",
        "contact": "contact_energy",
        "total": "total_energy",
        "external_work": "external_work",
    }
    try:
        return mapping[quantity]
    except KeyError as exc:
        raise ValueError(f"Unsupported animated energy quantity: {quantity}") from exc


def _energy_label(column: str) -> str:
    labels = {
        "kinetic_energy": "Kinetic energy",
        "recoverable_energy": "Recoverable energy",
        "fracture_energy": "Fracture / phase-field energy",
        "contact_energy": "Contact energy",
        "total_energy": "Recorded total energy",
        "external_work": "External work",
    }
    return labels[column]


def _energy_scale(unit: str) -> tuple[float, str]:
    scales = {"J": (1.0, "J"), "mJ": (1e3, "mJ"), "uJ": (1e6, "µJ"), "kJ": (1e-3, "kJ")}
    try:
        return scales[unit]
    except KeyError as exc:
        raise ValueError(f"Unknown energy unit: {unit}") from exc


def _time_scale(unit: str) -> tuple[float, str]:
    scales = {"s": (1.0, "s"), "ms": (1e3, "ms"), "us": (1e6, "µs"), "ns": (1e9, "ns")}
    try:
        return scales[unit]
    except KeyError as exc:
        raise ValueError(f"Unknown time unit: {unit}") from exc


def _prepare_energy_sequence(method: str, case_dir: Path, column: str) -> dict:
    case = load_case(method, case_dir)
    table = energy_components(case.history)
    if column not in table.columns:
        raise KeyError(f"{method} energy history does not contain '{column}'")
    time = pd.to_numeric(table["time"], errors="raise").to_numpy(dtype=float)
    values = pd.to_numeric(table[column], errors="raise").to_numpy(dtype=float)
    if time.size == 0 or np.any(np.diff(time) < 0):
        raise ValueError(f"{method} energy history has invalid time ordering")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{method} energy history contains non-finite values")
    return {
        "method": method,
        "label": method,
        "time": time,
        "values": values,
        "source": str(case_dir),
    }


def _animate_energy(
    sequences: list[dict],
    *,
    column: str,
    output: Path,
    fps: int,
    max_frames: int,
    dpi: int,
    time_unit: str,
    energy_unit: str,
) -> Path:
    if not 1 <= len(sequences) <= 2:
        raise ValueError("Energy animations support one or two simulations")
    start = max(seq["time"][0] for seq in sequences)
    end = min(seq["time"][-1] for seq in sequences) if len(sequences) == 2 else sequences[0]["time"][-1]
    if end <= start:
        raise ValueError("The selected simulations have no overlapping saved energy interval")

    tscale, tlabel = _time_scale(time_unit)
    escale, elabel = _energy_scale(energy_unit)
    frames_time = np.linspace(start, end, max_frames)
    ymin = min(np.min(seq["values"]) for seq in sequences) * escale
    ymax = max(np.max(seq["values"]) for seq in sequences) * escale
    if np.isclose(ymin, ymax):
        padding = 0.05 * (abs(ymax) if ymax != 0 else 1.0)
    else:
        padding = 0.06 * (ymax - ymin)

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    fig.patch.set_facecolor("#101826")
    ax.set_facecolor("#172236")
    for spine in ax.spines.values():
        spine.set_color("#36465D")
    ax.tick_params(colors="#A9B7C9", labelsize=10)
    ax.xaxis.label.set_color("#CFD9E5")
    ax.yaxis.label.set_color("#CFD9E5")
    ax.title.set_color("#F4F7FC")
    ax.grid(color="#93A6BA", alpha=0.15, linewidth=0.8)

    ax.set_xlim(start * tscale, end * tscale)
    ax.set_ylim(ymin - padding, ymax + padding)
    ax.set_xlabel(f"Simulation time [{tlabel}]")
    ax.set_ylabel(f"{_energy_label(column)} [{elabel}]")
    title = _energy_label(column)
    if len(sequences) == 2:
        title += " — comparison"
    ax.set_title(title, fontsize=14, pad=16, fontweight="bold")

    time_text = fig.text(0.12, 0.94, "", color="#F4F7FC", fontsize=13, weight="bold")
    info_text = fig.text(0.12, 0.90, "", color="#D7E6F5", fontsize=10)
    cursor = ax.axvline(start * tscale, lw=1.4, color="#F5BA70", alpha=0.7)

    line_artists = []
    marker_artists = []
    colors = [COLORS.get(seq["method"], f"C{i}") for i, seq in enumerate(sequences)]
    linestyles = ["-", "--"]
    for seq, colour, style in zip(sequences, colors, linestyles):
        static_line, = ax.plot([], [], lw=2.6, color=colour, linestyle=style, label=seq["label"])
        marker, = ax.plot([], [], marker="o", markersize=7, color=colour, markeredgecolor="white", linestyle="None")
        line_artists.append(static_line)
        marker_artists.append(marker)
    ax.legend(facecolor="#172236", edgecolor="none", labelcolor="#D8E4F0")

    def update(frame_number: int):
        current_time = frames_time[frame_number]
        cursor.set_xdata([current_time * tscale, current_time * tscale])
        time_text.set_text(f"t = {current_time * tscale:0.4f} {tlabel}")
        labels = []
        for i, seq in enumerate(sequences):
            idx = _series_index_at_time(seq["time"], current_time)
            x = seq["time"][: idx + 1] * tscale
            y = seq["values"][: idx + 1] * escale
            line_artists[i].set_data(x, y)
            marker_artists[i].set_data([x[-1]], [y[-1]])
            labels.append(f"{seq['label']}: {y[-1]:.5g} {elabel} @ {x[-1]:.4f} {tlabel}")
        info_text.set_text("   |   ".join(labels))
        return [cursor, time_text, info_text, *line_artists, *marker_artists]

    ani = FuncAnimation(fig, update, frames=len(frames_time), interval=1000 / fps, blit=False, repeat=False)
    try:
        return _save_animation(ani, output, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def _animate_fragment_count(
    sequences,
    *,
    output: Path,
    fps: int,
    max_frames: int,
    dpi: int,
    from_us: float | None,
    until_us: float | None,
) -> Path:
    sequences = tuple(sequences)
    start, end = common_time_range(sequences, from_us=from_us, until_us=until_us)
    frames_time = np.linspace(start, end, max_frames)
    max_count = max(frame.nfragments for seq in sequences for frame in seq.frames if frame.time_s <= end + 1e-15)

    fig, ax = plt.subplots(figsize=(10.8, 6.1))
    _theme(fig, [ax])
    ax.set_title("Fragment count evolution", color="#F4F7FC", fontsize=14, fontweight="bold", pad=16)
    ax.set_xlabel("Simulation time [µs]")
    ax.set_ylabel("Number of fragments")
    ax.set_xlim(start * 1e6, end * 1e6)
    ax.set_ylim(0, max_count * 1.10 + 1)

    line_artists = []
    marker_artists = []
    for seq in sequences:
        timeline = np.array([(fr.time_s, fr.nfragments) for fr in seq.frames if fr.time_s <= end + 1e-15], dtype=float)
        if timeline.size == 0:
            continue
        line, = ax.step([], [], where="post", lw=2.6, color=COLORS[seq.method], label=seq.label)
        marker, = ax.plot([], [], marker="o", markersize=7, color=COLORS[seq.method], markeredgecolor="white", linestyle="None")
        line_artists.append((seq, line))
        marker_artists.append(marker)
    ax.legend(frameon=False, labelcolor="#D8E4F0")
    time_text = fig.text(0.12, 0.94, "", color="#F4F7FC", fontsize=13, weight="bold")
    info_text = fig.text(0.12, 0.90, "", color="#D7E6F5", fontsize=10)
    cursor = ax.axvline(start * 1e6, lw=1.4, color="#F5BA70", alpha=0.65)

    def update(frame_number: int):
        current_time = frames_time[frame_number]
        cursor.set_xdata([current_time * 1e6, current_time * 1e6])
        time_text.set_text(f"t = {current_time * 1e6:0.4f} µs")
        info = []
        for (seq, line), marker in zip(line_artists, marker_artists):
            idx = _index_at_time(seq, current_time)
            shown = seq.frames[: idx + 1]
            x = np.array([fr.time_s * 1e6 for fr in shown], dtype=float)
            y = np.array([fr.nfragments for fr in shown], dtype=float)
            line.set_data(x, y)
            marker.set_data([x[-1]], [y[-1]])
            info.append(f"{seq.label}: {int(y[-1])} fragments")
        info_text.set_text("   |   ".join(info))
        return [cursor, time_text, info_text, *[ln for _, ln in line_artists], *marker_artists]

    ani = FuncAnimation(fig, update, frames=len(frames_time), interval=1000 / fps, blit=False, repeat=False)
    try:
        return _save_animation(ani, output, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def _animate_fragment_distribution(
    sequences,
    *,
    output: Path,
    fps: int,
    max_frames: int,
    dpi: int,
    from_us: float | None,
    until_us: float | None,
    bins: int,
    normalised: bool,
    distribution_kind: str,
) -> Path:
    sequences = tuple(sequences)
    start, end = common_time_range(sequences, from_us=from_us, until_us=until_us)
    frames_time = np.linspace(start, end, max_frames)
    edges = _bin_edges(sequences, start=start, end=end, bins=bins, normalised=normalised)

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    _theme(fig, [ax])
    ax.set_title("Fragment size distribution evolution", color="#F4F7FC", fontsize=14, fontweight="bold", pad=16)
    ax.set_xscale("log")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(r"Length / current mean $\ell/\overline{\ell}$" if normalised else "Fragment length [µm]")
    if distribution_kind == "hist":
        ax.set_ylabel("Fraction of fragments / log-size bin")
    else:
        ax.set_ylabel("Fraction of fragments ≤ length")
        ax.set_ylim(0, 1.03)

    handles = []
    line_artists = []
    time_text = fig.text(0.12, 0.94, "", color="#F4F7FC", fontsize=13, weight="bold")
    info_text = fig.text(0.12, 0.90, "", color="#D7E6F5", fontsize=10)
    for seq in sequences:
        colour = COLORS[seq.method]
        if distribution_kind == "hist":
            line, = ax.plot([], [], lw=2.4, color=colour, label=seq.label)
        else:
            line, = ax.step([], [], where="post", lw=2.8, color=colour, label=seq.label)
        line_artists.append((seq, line))
        handles.append(line)
    ax.legend(handles=handles, frameon=False, labelcolor="#D8E4F0")

    def update(frame_number: int):
        current_time = frames_time[frame_number]
        time_text.set_text(f"t = {current_time * 1e6:0.4f} µs")
        info = []
        hist_peak = 0.0
        artists = [time_text, info_text]
        for seq, line in line_artists:
            idx = _index_at_time(seq, current_time)
            frame = seq.frames[idx]
            data = _display_values(frame, normalised=normalised)
            if distribution_kind == "hist":
                frequency, _ = np.histogram(data, bins=edges)
                frequency = frequency / len(data)
                line.set_data(edges[:-1], frequency)
                hist_peak = max(hist_peak, float(np.max(frequency)))
            else:
                sorted_data = np.sort(data)
                cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
                line.set_data(sorted_data, cdf)
            info.append(f"{seq.label}: {frame.nfragments} fragments · mean {np.mean(frame.lengths_m) * 1e6:.3g} µm")
            artists.append(line)
        if distribution_kind == "hist":
            ax.set_ylim(0, max(0.1, 1.15 * hist_peak))
        info_text.set_text("   |   ".join(info))
        return artists

    ani = FuncAnimation(fig, update, frames=len(frames_time), interval=1000 / fps, blit=False, repeat=False)
    try:
        return _save_animation(ani, output, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def run_animate(args) -> None:
    """Dispatch the animation CLI to energy or fragment animations."""
    mode = args.mode
    method = args.method.upper()
    case_dir = Path(args.input).expanduser().resolve()
    compare_method = getattr(args, "compare_method", None)
    compare_input = getattr(args, "compare_input", None)
    output = args.output

    if mode == "energy":
        column = _energy_column(args.quantity)
        sequences = [_prepare_energy_sequence(method, case_dir, column)]
        if compare_method is not None:
            sequences.append(
                _prepare_energy_sequence(compare_method.upper(), Path(compare_input).expanduser().resolve(), column)
            )
        if output is None:
            comparison_label = f"_vs_{compare_method.lower()}" if compare_method else ""
            output = _animation_output_path(
                method,
                case_dir,
                None,
                f"energy_{args.quantity}_animation{comparison_label}",
                suffix=".mp4",
            )
        else:
            output = Path(output).expanduser().resolve()
        path = _animate_energy(
            sequences,
            column=column,
            output=output,
            fps=args.fps,
            max_frames=args.max_frames,
            dpi=args.dpi,
            time_unit=args.time_unit,
            energy_unit=args.energy_unit,
        )
    else:
        sequences = [load_sequence(method, case_dir)]
        if compare_method is not None:
            sequences.append(load_sequence(compare_method.upper(), Path(compare_input).expanduser().resolve()))
        view = getattr(args, "fragment_view", "combined")
        if output is None:
            comparison_label = f"_vs_{compare_method.lower()}" if compare_method else ""
            output = _animation_output_path(
                method,
                case_dir,
                None,
                f"fragments_{view}_animation{comparison_label}",
                suffix=".mp4",
            )
        else:
            output = Path(output).expanduser().resolve()

        if view == "combined":
            path = animate_sequences(
                sequences,
                output,
                fps=args.fps,
                max_frames=args.max_frames,
                until_us=args.until_us,
                from_us=args.from_us,
                bins=args.bins,
                normalised=args.normalised,
                kind=args.distribution_kind,
                dpi=args.dpi,
                matching_tolerance_um=args.match_tol_um,
            )
        elif view == "count":
            path = _animate_fragment_count(
                sequences,
                output=output,
                fps=args.fps,
                max_frames=args.max_frames,
                dpi=args.dpi,
                from_us=args.from_us,
                until_us=args.until_us,
            )
        elif view == "distribution":
            path = _animate_fragment_distribution(
                sequences,
                output=output,
                fps=args.fps,
                max_frames=args.max_frames,
                dpi=args.dpi,
                from_us=args.from_us,
                until_us=args.until_us,
                bins=args.bins,
                normalised=args.normalised,
                distribution_kind=args.distribution_kind,
            )
        else:
            raise ValueError(f"Unknown fragment animation view: {view}")

    print(f"Animation: {path}")
