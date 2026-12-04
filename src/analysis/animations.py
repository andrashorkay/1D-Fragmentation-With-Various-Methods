# SPDX-License-Identifier: GPL-2.0-only
"""Presentation-quality animation of 1D dynamic fragmentation.

This module intentionally lives outside ``workflows``: it combines spatial
fracture maps, distributions and scalar histories into a single presentation
without changing the existing CLI. Run with::

    python3 -m src.analysis.animations --method PD --input CASE --output movie.mp4

For PD, all quantities here use *raw* fragment topology; filtered PD
fragments are never consulted. Each animation frame displays the latest
actual saved snapshot at or before its nominal time. New crack markers mean
"new since the preceding displayed snapshot", not precisely timed events.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from .calculations.fracture_locations import fracture_snapshots
from .io import load_case


COLORS = {"PD": "#66D9D0", "CZM": "#F5BA70", "PF": "#BAABF1"}
NEW_CRACK_COLOR = "#FF687F"


@dataclass(frozen=True)
class BarFrame:
    """One exact output snapshot, in undeformed reference coordinates."""

    time_s: float
    step: int | None
    left_m: float
    right_m: float
    cracks_m: np.ndarray
    lengths_m: np.ndarray

    @property
    def nfragments(self) -> int:
        return int(self.lengths_m.size)


@dataclass(frozen=True)
class BarSequence:
    """Time-ordered, solver-produced snapshots for one simulation."""

    method: str
    label: str
    source: str
    frames: tuple[BarFrame, ...]

    @property
    def times(self) -> np.ndarray:
        return np.array([frame.time_s for frame in self.frames], dtype=float)


def load_sequence(method: str, directory: str | Path, *, label: str | None = None) -> BarSequence:
    """Read all saved fragmentation snapshots using established case readers.

    ``PD`` always uses ``raw_fragments.out``. No fallback to filtered data is
    made. CZM/PF use ``fragments.out``. A record without a time is rejected.
    """

    method = method.upper()
    if method not in COLORS:
        raise ValueError(f"Unsupported method: {method}")
    case = load_case(method, directory)
    table = case.raw_fragments if method == "PD" else case.fragments
    if table is None or table.empty:
        source = "raw_fragments.out" if method == "PD" else "fragments.out"
        raise ValueError(f"Missing {source} in {directory}")

    group_col = "step" if method == "PD" and "step" in table else "time"
    n_saved = int(table[group_col].nunique())
    positions = fracture_snapshots(
        case, raw=method == "PD", all_snapshots=True, max_snapshots=n_saved,
    )
    frames: list[BarFrame] = []
    for snap in positions:
        if snap.time_s is None or not np.isfinite(snap.time_s):
            raise ValueError("Animation requires finite saved snapshot times")
        boundaries = np.array(
            [snap.left_m, *snap.positions_m, snap.right_m], dtype=float
        )
        lengths = np.diff(boundaries)
        if np.any(lengths <= 0):
            raise ValueError("Fragment boundaries must increase strictly")
        frames.append(BarFrame(
            time_s=snap.time_s,
            step=snap.step,
            left_m=snap.left_m,
            right_m=snap.right_m,
            cracks_m=np.asarray(snap.positions_m, dtype=float),
            lengths_m=lengths,
        ))

    frames.sort(key=lambda frame: frame.time_s)
    if np.any(np.diff([frame.time_s for frame in frames]) <= 0):
        raise ValueError("Snapshot times must be strictly increasing")
    if not frames:
        raise ValueError("No fragment snapshots found")
    return BarSequence(
        method=method,
        label=label or ("PD · RAW" if method == "PD" else method),
        source=str(Path(directory).expanduser().resolve()),
        frames=tuple(frames),
    )


def common_time_range(
    sequences: Sequence[BarSequence],
    *,
    until_us: float | None = None,
    from_us: float | None = None,
) -> tuple[float, float]:
    """Return the shared physical-time interval with actual saved snapshots."""

    if not sequences:
        raise ValueError("Provide at least one sequence")
    start = max(seq.frames[0].time_s for seq in sequences)
    end = min(seq.frames[-1].time_s for seq in sequences)
    if from_us is not None:
        start = max(start, float(from_us) * 1e-6)
    if until_us is not None:
        end = min(end, float(until_us) * 1e-6)
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        raise ValueError(
            "No overlapping saved time interval; check --from-us/--until-us "
            "and the available snapshots"
        )
    return start, end


def _index_at_time(seq: BarSequence, time_s: float) -> int:
    index = bisect_right(seq.times, time_s + 1e-15) - 1
    if index < 0:
        raise ValueError(f"No {seq.method} snapshot at or before {time_s:g} s")
    return index


def _new_crack_mask(
    previous_m: np.ndarray,
    current_m: np.ndarray,
    *,
    tolerance_m: float = 1e-8,
) -> np.ndarray:
    """Flag current cuts absent from the preceding displayed snapshot."""

    if current_m.size == 0:
        return np.zeros(0, dtype=bool)
    if previous_m.size == 0:
        return np.ones(current_m.size, dtype=bool)
    previous_m = np.sort(previous_m)
    idx = np.searchsorted(previous_m, current_m)
    left = np.maximum(idx - 1, 0)
    right = np.minimum(idx, previous_m.size - 1)
    nearest = np.minimum(
        np.abs(current_m - previous_m[left]),
        np.abs(current_m - previous_m[right]),
    )
    return nearest > tolerance_m


def _display_values(frame: BarFrame, *, normalised: bool) -> np.ndarray:
    values = frame.lengths_m * 1e6
    if normalised:
        values = values / np.mean(values)
    return values


def _bin_edges(
    sequences: Sequence[BarSequence],
    *,
    start: float,
    end: float,
    bins: int,
    normalised: bool,
) -> np.ndarray:
    if bins < 4:
        raise ValueError("Use at least four histogram bins")
    bounds: list[tuple[float, float]] = []
    for seq in sequences:
        for frame in seq.frames:
            if start - 1e-15 <= frame.time_s <= end + 1e-15:
                v = _display_values(frame, normalised=normalised)
                bounds.append((float(np.min(v)), float(np.max(v))))
        # The state that is displayed at the starting time also matters.
        v = _display_values(seq.frames[_index_at_time(seq, start)], normalised=normalised)
        bounds.append((float(np.min(v)), float(np.max(v))))
    minimum = min(b[0] for b in bounds)
    maximum = max(b[1] for b in bounds)
    if minimum <= 0 or not np.isfinite(minimum + maximum):
        raise ValueError("Fragment lengths must be positive and finite")
    if maximum <= minimum:
        maximum = minimum * 1.05
    return np.geomspace(minimum * 0.94, maximum * 1.07, bins + 1)


def _theme(fig, axes) -> None:
    fig.patch.set_facecolor("#101826")
    for ax in axes:
        ax.set_facecolor("#172236")
        for spine in ax.spines.values():
            spine.set_color("#36465D")
        ax.tick_params(colors="#A9B7C9", labelsize=10)
        ax.xaxis.label.set_color("#CFD9E5")
        ax.yaxis.label.set_color("#CFD9E5")
        ax.title.set_color("#F4F7FC")
        ax.grid(color="#93A6BA", alpha=0.12, linewidth=0.8)


def animate_sequences(
    sequences: Sequence[BarSequence],
    output: str | Path,
    *,
    fps: int = 16,
    max_frames: int = 96,
    until_us: float | None = None,
    from_us: float | None = None,
    bins: int = 32,
    normalised: bool = False,
    kind: str = "cdf",
    dpi: int = 145,
    matching_tolerance_um: float = 0.01,
) -> Path:
    """Render an MP4 or GIF with cracks, evolving distribution and count.

    All panels use the *same nominal physical frame time* when comparing
    simulations, showing the latest actual saved snapshot at or before it.
    Histogram bins are fixed across methods and time; each bin contains the
    fraction of fragments falling within that (logarithmic) length interval.
    """

    sequences = tuple(sequences)
    if kind not in {"cdf", "hist"}:
        raise ValueError("kind must be cdf or hist")
    if not 1 <= len(sequences) <= 2:
        raise ValueError("Pass one or two simulation sequences")
    if fps < 1 or max_frames < 2 or dpi < 40:
        raise ValueError("fps, max_frames and dpi must be positive and valid")
    if not np.isfinite(matching_tolerance_um) or matching_tolerance_um < 0:
        raise ValueError("matching_tolerance_um must be non-negative and finite")
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() not in {".mp4", ".gif"}:
        raise ValueError("--output must end in .mp4 or .gif")

    start, end = common_time_range(
        sequences, until_us=until_us, from_us=from_us
    )
    frames_time = np.linspace(start, end, max_frames)
    edges = _bin_edges(
        sequences, start=start, end=end, bins=bins, normalised=normalised
    )
    all_lengths = [frame.lengths_m for seq in sequences for frame in seq.frames]
    bar_left = min(frame.left_m for seq in sequences for frame in seq.frames) * 1e3
    bar_right = max(frame.right_m for seq in sequences for frame in seq.frames) * 1e3
    bar_width = bar_right - bar_left
    max_count = max(
        frame.nfragments for seq in sequences for frame in seq.frames
        if frame.time_s <= end + 1e-15
    )
    if not all_lengths or bar_width <= 0:
        raise ValueError("Bar geometry cannot be determined")

    fig = plt.figure(figsize=(13.6, 7.65))
    grid = fig.add_gridspec(
        3, 1, height_ratios=(1.10, 1.62, 1.08),
        left=0.093, right=0.96, top=0.837, bottom=0.078, hspace=0.64,
    )
    ax_bar = fig.add_subplot(grid[0, 0])
    ax_dist = fig.add_subplot(grid[1, 0])
    ax_count = fig.add_subplot(grid[2, 0])
    _theme(fig, (ax_bar, ax_dist, ax_count))

    fig.suptitle(
        "FRAGMENTATION   /   FRACTURE EVOLUTION",
        x=0.093, y=0.97, ha="left", fontsize=20, fontweight="bold", color="#F6F8FC",
    )
    subtitle = (
        "PD raw topology  •  reference coordinates  •  saved simulation snapshots"
        if len(sequences) == 1 and sequences[0].method == "PD"
        else "Reference-coordinate cracks  •  saved simulation snapshots"
    )
    fig.text(0.094, 0.918, subtitle, ha="left", color="#8FA2B8", fontsize=10)
    time_label = fig.text(
        0.955, 0.935, "", ha="right", color="#F5BA70",
        fontsize=16, fontweight="bold",
    )

    ax_bar.set_title("01   FRACTURE MAP", loc="left", fontsize=11, fontweight="bold", pad=10, color="#F4F7FC")
    ax_dist.set_title(
        "02   FRAGMENT-SIZE DISTRIBUTION", loc="left", fontsize=11,
        fontweight="bold", pad=10, color="#F4F7FC",
    )
    ax_count.set_title(
        "03   FRAGMENT COUNT", loc="left", fontsize=11,
        fontweight="bold", pad=10, color="#F4F7FC",
    )

    ax_bar.set_xlim(bar_left - 0.045 * bar_width, bar_right + 0.045 * bar_width)
    ax_bar.set_ylim(-0.5, len(sequences) - 0.5)
    ax_bar.set_yticks(range(len(sequences)))
    ax_bar.set_yticklabels([seq.label for seq in sequences], color="#F4F7FC")
    ax_bar.set_xlabel("Reference position along bar [mm]")
    ax_bar.grid(axis="x", alpha=0.13)
    ax_bar.grid(axis="y", visible=False)
    for n, seq in enumerate(sequences):
        ax_bar.plot(
            [bar_left, bar_right], [n, n], color="#4B5C73",
            linewidth=8, solid_capstyle="round", zorder=1,
        )
    # Keep the figure readable when the crack markers become very dense.

    ax_dist.set_xscale("log")
    ax_dist.set_xlim(edges[0], edges[-1])
    ax_dist.set_ylim(0, 1.04)
    ax_dist.set_ylabel(
        "Fraction of fragments ≤ length" if kind == "cdf"
        else "Fraction of fragments / log-size bin"
    )
    ax_dist.set_xlabel(
        r"Length / current mean $\ell/\overline{\ell}$"
        if normalised else "Fragment length [µm]"
    )
    handles = [
        Line2D([0], [0], color=COLORS[s.method], lw=3, label=s.label)
        for s in sequences
    ]
    ax_dist.legend(
        handles=handles, loc="upper right", frameon=False,
        labelcolor="#D8E4F0", ncol=len(sequences), fontsize=10,
    )

    ax_count.set_xlim(start * 1e6, end * 1e6)
    ax_count.set_ylim(0, max_count * 1.10 + 1)
    ax_count.set_ylabel("Number of fragments")
    ax_count.set_xlabel("Simulation time [µs]")
    for seq in sequences:
        timeline = [(fr.time_s * 1e6, fr.nfragments) for fr in seq.frames
                    if fr.time_s <= end + 1e-15]
        timeline = [(start * 1e6, seq.frames[_index_at_time(seq, start)].nfragments),
                    *[(t, n) for t, n in timeline if t >= start * 1e6]]
        ax_count.step(
            [p[0] for p in timeline], [p[1] for p in timeline],
            where="post", lw=2, color=COLORS[seq.method], alpha=0.7,
        )
    count_cursor = ax_count.axvline(start * 1e6, lw=1.4, color="#F5BA70", alpha=0.65)

    # Artists updated on each rendered frame; static background remains in place.
    bar_artists: list = []
    distribution_artists: list = []
    count_artists: list = []
    previous_indices = [-1] * len(sequences)
    history_max_bin = 0.0
    for seq in sequences:
        for fr in seq.frames:
            if fr.time_s > end + 1e-15:
                continue
            data = _display_values(fr, normalised=normalised)
            h, _ = np.histogram(data, bins=edges)
            history_max_bin = max(history_max_bin, float(h.max() / len(data)))
    if kind == "hist":
        # A sqrt ordinate reveals late-stage peaks without altering their values.
        # Tick labels remain the true probability fractions.
        ax_dist.set_yscale(
            "function", functions=(
                lambda y: np.sqrt(np.maximum(y, 0)),
                lambda z: z * z,
            ),
        )
        ax_dist.set_yticks([0, .01, .05, .10, .25, .50, 1.0])
        ax_dist.set_ylim(0, max(0.12, 1.13 * history_max_bin))
    else:
        ax_dist.set_ylim(0, 1.025)

    def update(frame_number: int):
        current_time = frames_time[frame_number]
        time_label.set_text(f"t = {current_time * 1e6:0.4f} µs")
        count_cursor.set_xdata([current_time * 1e6, current_time * 1e6])
        for collection in (bar_artists, distribution_artists, count_artists):
            for artist in collection:
                artist.remove()
            collection.clear()

        for row, seq in enumerate(sequences):
            index = _index_at_time(seq, current_time)
            snapshot = seq.frames[index]
            prev = seq.frames[previous_indices[row]] if previous_indices[row] >= 0 else None
            prev_cracks = prev.cracks_m if prev is not None else np.empty(0)
            mask_new = _new_crack_mask(
                prev_cracks, snapshot.cracks_m,
                tolerance_m=matching_tolerance_um * 1e-6,
            ) if index != previous_indices[row] else np.zeros(snapshot.cracks_m.size, bool)
            positions_mm = snapshot.cracks_m * 1e3
            colour = COLORS[seq.method]
            if positions_mm.size:
                old_scatter = ax_bar.scatter(
                    positions_mm[~mask_new],
                    np.full((~mask_new).sum(), row),
                    color=colour, marker="|", s=175,
                    linewidths=1.15, alpha=0.80, zorder=3,
                )
                fresh_scatter = ax_bar.scatter(
                    positions_mm[mask_new],
                    np.full(mask_new.sum(), row),
                    color=NEW_CRACK_COLOR, marker="|", s=290,
                    linewidths=2.0, zorder=5,
                )
                bar_artists.extend((old_scatter, fresh_scatter))
            display = _display_values(snapshot, normalised=normalised)
            frequency, _ = np.histogram(display, bins=edges)
            frequency = frequency / len(display)
            if kind == "hist":
                distribution_artist = ax_dist.stairs(
                    frequency, edges, color=colour, lw=2.3,
                    fill=True, alpha=0.26 if len(sequences) > 1 else 0.34,
                    zorder=2,
                )
            else:
                sorted_data = np.sort(display)
                cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
                distribution_artist = ax_dist.step(
                    sorted_data, cdf, where="post", color=colour,
                    lw=2.8, alpha=0.95, zorder=2,
                )[0]
            distribution_artists.append(distribution_artist)
            marker = ax_count.scatter(
                [snapshot.time_s * 1e6], [snapshot.nfragments],
                s=72, color=colour, edgecolor="#FFFFFF", linewidth=0.8,
                zorder=6,
            )
            count_artists.append(marker)
            # Record actual data time: it may differ from nominal animation time.
            tag = (f"{seq.label}: {snapshot.nfragments:,} fragments  "
                   f"·  +{int(mask_new.sum()):,} new  "
                   f"·  data @ {snapshot.time_s * 1e6:.4f} µs")
            annotation = ax_bar.text(
                bar_right - 0.025 * bar_width, row + 0.19, tag,
                fontsize=9, color="#D7E6F5", va="bottom", ha="right",
            )
            bar_artists.append(annotation)
            previous_indices[row] = index

        return [*bar_artists, *distribution_artists, *count_artists, count_cursor, time_label]

    ani = FuncAnimation(
        fig, update, frames=len(frames_time), interval=1000 / fps,
        blit=False, repeat=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if output.suffix.lower() == ".mp4":
            if not matplotlib.animation.writers.is_available("ffmpeg"):
                raise RuntimeError(
                    "MP4 export requires ffmpeg. Install it or use an output .gif"
                )
            writer = FFMpegWriter(
                fps=fps, bitrate=2000,
                extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            )
        else:
            writer = PillowWriter(fps=fps)
        ani.save(str(output), writer=writer, dpi=dpi)
    finally:
        plt.close(fig)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Animate 1D fracture positions, sizes and fragment counts."
    )
    parser.add_argument("--method", required=True, choices=["PD", "CZM", "PF"])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--compare-method", choices=["PD", "CZM", "PF"])
    parser.add_argument("--compare-input", type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="Destination .mp4 or .gif (ffmpeg needed for MP4)")
    parser.add_argument("--from-us", type=float, default=None)
    parser.add_argument("--until-us", type=float, default=None)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--bins", type=int, default=32)
    parser.add_argument("--kind", choices=["cdf", "hist"], default="cdf",
                        help="Animated distribution: empirical CDF or histogram")
    parser.add_argument("--dpi", type=int, default=145)
    parser.add_argument("--normalised", action="store_true",
                        help="Show fragment sizes relative to instantaneous mean")
    parser.add_argument("--match-tol-um", type=float, default=0.01,
                        help="Tolerance for recognising a pre-existing crack [µm]")
    args = parser.parse_args(argv)
    if bool(args.compare_input) != bool(args.compare_method):
        parser.error("Provide --compare-method and --compare-input together")
    sequences = [load_sequence(args.method, args.input)]
    if args.compare_input is not None:
        sequences.append(load_sequence(args.compare_method, args.compare_input))
    path = animate_sequences(
        sequences, args.output, fps=args.fps, max_frames=args.max_frames,
        bins=args.bins, dpi=args.dpi, kind=args.kind, from_us=args.from_us,
        until_us=args.until_us, normalised=args.normalised,
        matching_tolerance_um=args.match_tol_um,
    )
    print(f"Animation saved: {path}")
    for seq in sequences:
        print(f"  {seq.label}: {len(seq.frames)} real saved snapshots; "
              f"time range {seq.frames[0].time_s * 1e6:.5g}–"
              f"{seq.frames[-1].time_s * 1e6:.5g} µs")
    print("Red markers = cracks first visible since preceding displayed snapshot.")
    print("No fracture initiation times are inferred between diagnostic dumps.")


if __name__ == "__main__":
    main()
