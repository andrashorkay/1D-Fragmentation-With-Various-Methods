"""Readers for the outputs emitted by src/PD/pd_diagnostic_writer.cc."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import pandas as pd

DEFAULT_RELATIVE_PATHS = {
    "baseline": "data/PD/paired_CZM_independent_1e5/dx_6p25e-7/rate_1e5",
    "matlab": "data/PD/matlab_ghosts_independent_1e5/dx_6p25e-7/rate_1e5",
    "mesh": "data/PD/refinement_independent_1e5/fixed_horizon/dx_3p125e-7/rate_1e5",
    "horizon": "data/PD/refinement_independent_1e5/scaled_horizon/dx_3p125e-7/rate_1e5",
}
LABELS = {
    "baseline": "PD · original",
    "matlab": "PD · MATLAB ghost bonds",
    "mesh": "PD · refined mesh, fixed horizon",
    "horizon": "PD · refined mesh + horizon",
}


@dataclass(frozen=True)
class Case:
    name: str
    path: Path

    @property
    def label(self) -> str:
        return LABELS.get(self.name, self.name)


@dataclass(frozen=True)
class PointFrame:
    step: int
    time: float
    point_id: np.ndarray
    x: np.ndarray
    current_x: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    damage: np.ndarray
    strain: np.ndarray
    stress: np.ndarray


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        header = next((s.strip() for s in file if s.strip()), "")
    if not header.startswith("#"):
        raise ValueError(f"Expected '# column names' header in {path}")
    columns = header[1:].split()
    return pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=columns)


def read_metadata(directory: Path) -> dict:
    result = {}
    for filename in ("pd_metadata.out", "case_info.txt"):
        path = Path(directory) / filename
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                key, value = parts
            try:
                result[key.strip()] = float(value.strip())
            except ValueError:
                result[key.strip()] = value.strip()
    return result


def snapshot_files(directory: Path, prefix: str = "points") -> list[Path]:
    path = Path(directory) / ("fields" if prefix == "points" else "connectivity")
    files = list(path.glob(f"{prefix}_*.out"))
    def numeric_step(p):
        match = re.fullmatch(rf"{prefix}_(\d+)\.out", p.name)
        return int(match.group(1)) if match else -1
    return sorted((p for p in files if numeric_step(p) >= 0), key=numeric_step)


def select_files(files: list[Path], maximum: int) -> list[Path]:
    if maximum < 2:
        raise ValueError("At least two frames/snapshots are required")
    if len(files) <= maximum:
        return files
    indices = np.unique(np.linspace(0, len(files) - 1, maximum, dtype=int))
    return [files[i] for i in indices]


def point_frame(path: Path, *, keep_every: int = 1) -> PointFrame:
    # Source columns: step time point_id x current_x displacement velocity
    #                 acceleration damage strain stress.
    cols = np.loadtxt(path, comments="#", usecols=(2, 3, 4, 5, 6, 8, 9, 10), ndmin=2)
    if cols.size == 0:
        raise ValueError(f"Empty point snapshot: {path}")
    if keep_every > 1:
        indices = np.r_[np.arange(0, len(cols), keep_every), len(cols)-1]
        cols = cols[np.unique(indices)]
    with path.open() as f:
        f.readline()  # header
        first = f.readline().split()
    return PointFrame(
        step=int(first[0]), time=float(first[1]), point_id=cols[:, 0].astype(int),
        x=cols[:, 1], current_x=cols[:, 2], displacement=cols[:, 3],
        velocity=cols[:, 4], damage=cols[:, 5], strain=cols[:, 6], stress=cols[:, 7],
    )


def snapshot_time(path: Path) -> float:
    with path.open() as f:
        f.readline()
        first = f.readline().split()
    if len(first) < 2:
        raise ValueError(f"Missing time in {path}")
    return float(first[1])


def frame_at_or_before(files: list[Path], times: np.ndarray, t: float) -> Path:
    index = int(np.searchsorted(times, t + 1e-15, side="right") - 1)
    if index < 0:
        raise ValueError("No saved frame at or before requested time")
    return files[index]


class RawFragments:
    """Reference-space fragment intervals recorded at discrete timesteps."""

    def __init__(self, path: Path):
        self.by_step: dict[int, np.ndarray] = {}
        if not path.is_file():
            return
        table = read_table(path)
        if table.empty:
            return
        for step, group in table.groupby("step", sort=False):
            arr = group.sort_values("x_left")["x_right"].to_numpy(dtype=float)
            self.by_step[int(step)] = arr[:-1]
        self.steps = sorted(self.by_step)

    def labels(self, step: int, x: np.ndarray) -> np.ndarray:
        if not self.by_step:
            return np.zeros(len(x), dtype=int)
        idx = int(np.searchsorted(self.steps, step, side="right") - 1)
        if idx < 0:
            return np.zeros(len(x), dtype=int)
        return np.searchsorted(self.by_step[self.steps[idx]], x, side="left")


def load_cases(project: Path, names: list[str]) -> list[Case]:
    result = []
    for name in names:
        if "=" in name:
            label, raw_path = name.split("=", 1)
            path = Path(raw_path).expanduser().resolve()
            case = Case(label, path)
        else:
            if name not in DEFAULT_RELATIVE_PATHS:
                raise ValueError(f"Unknown case {name}; supply NAME=/path/to/run")
            case = Case(name, (project / DEFAULT_RELATIVE_PATHS[name]).resolve())
        if not case.path.is_dir():
            raise FileNotFoundError(f"Simulation directory missing: {case.path}")
        result.append(case)
    return result
