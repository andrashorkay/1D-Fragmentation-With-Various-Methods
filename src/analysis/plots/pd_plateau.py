# SPDX-License-Identifier: GPL-2.0-only
"""Visual assessment of raw PD fragmentation, stored energy and work."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_pd_plateau(frame: pd.DataFrame, report: dict):
    t = frame["time_us"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    ax = axes.flat

    ax[0].step(t, frame["raw_num_fragments"], where="post", label="Raw fragments")
    ax[0].set_title("Raw physical fragment count")
    ax[0].set_ylabel("Fragments")
    ax[0].legend(loc="best")

    ax[1].plot(t, frame["fracture_energy"] * 1e3, label="Fracture energy")
    ax[1].set_title("Accumulated fracture dissipation")
    ax[1].set_ylabel("mJ")

    ax[2].plot(t, frame["elastic_energy"] * 1e3, label="Total physical elastic")
    ax[2].plot(t, frame["elastic_energy_breakable"] * 1e3, label="Interior bonds")
    ax[2].plot(t, frame["elastic_energy_interface"] * 1e3, label="Ghost-interface bonds")
    ax[2].set_title("Recoverable energy decomposition")
    ax[2].set_ylabel("mJ")
    ax[2].legend(loc="best", fontsize=9)

    ax[3].plot(t, frame["kinetic_energy"] * 1e3, label="Kinetic")
    ax[3].plot(t, frame["external_work"] * 1e3, label="Cumulative external work")
    ax[3].set_title("Motion and continued boundary loading")
    ax[3].set_ylabel("mJ")
    ax[3].legend(loc="best", fontsize=9)

    ax[4].step(t, frame["new_raw_cuts_since_previous_record"], where="post", label="Δ raw fragments")
    ax[4].set_title("Change in raw count between saved diagnostics")
    ax[4].set_ylabel("Count change")

    ax[5].plot(t, frame["energy_error"] * 1e3, label="Energy-balance residual")
    ax[5].axhline(0, lw=0.8, color="0.5")
    ax[5].set_title("Energy-balance error")
    ax[5].set_ylabel("mJ")

    # Mark the assessed tail, never claim that the *whole* run is converged.
    checks = report["stable_checks_required"]
    if len(frame) >= checks:
        start = float(frame["time_us"].iloc[-checks])
        for axis in ax:
            axis.axvspan(start, t.iloc[-1], color="0.5", alpha=0.08)
    for axis in ax:
        axis.grid(alpha=0.23)
        axis.set_xlabel("Time (µs)")

    status = "observed" if report["joint_plateau_observed"] else "not observed"
    fig.suptitle(
        f"PD · raw fragmentation and energy histories · joint tail plateau {status}",
        fontsize=14,
    )
    fig.tight_layout()
    return fig, axes
