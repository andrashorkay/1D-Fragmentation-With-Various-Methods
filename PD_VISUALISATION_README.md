# PD visualisation add-on — dynamic fragmentation

A standalone Python package for the actual output format written by
`src/PD/pd_diagnostic_writer.cc` in the **December 2026** C++ implementation.
No simulator changes or reruns are needed. It does **not** replace or modify
`src/analysis`.

## 1. Retrieve completed JED simulations

From the **laptop** terminal:

```bash
cd ~/Documents/MA3/project
HOST=horkay@jed.hpc.epfl.ch
ROOT=/home/horkay/Fragmentation/project
rsync -avhP "$HOST:$ROOT/data/PD/matlab_ghosts_independent_1e5/" data/PD/matlab_ghosts_independent_1e5/
rsync -avhP "$HOST:$ROOT/data/PD/refinement_independent_1e5/" data/PD/refinement_independent_1e5/
find data/PD -name results.out -print
```

Previously confirmed completed jobs:
- 42441166 — MATLAB ghost-bond rules
- 42441691 — half spacing, fixed horizon
- 42441701 — half spacing, half horizon

Original PD and CZM runs should already be present **locally**. The remote
`data/` folder was previously cleared, so they might not be available on JED.

## 2. Install the add-on

Extract the ZIP so the project root contains
`pd_visualisation/__main__.py` and `pd_visualisation/cli.py`, then:

```bash
cd ~/Documents/MA3/project
python -m pip install -r pd_visualisation_requirements.txt
```

(Or install `numpy pandas matplotlib pillow` in your existing Python environment.)

For MP4 animation, make sure `ffmpeg` is installed (`ffmpeg -version`). If it
is unavailable, choose GIF output with `--movie-format gif`.

## 3. First compare the four PD runs with CZM

This is **fast** and creates the numerical overview before any lengthy movies:

```bash
python -m pd_visualisation --project . --skip-movies --skip-stress --skip-bonds --skip-connectivity
```

It creates `figures/pd_visualisation/comparison_energy_fragments.png` and
`run_verification.csv`. The latter checks the independent material-field
SHA-256 and records the actual `dx`, horizon, number of particles, etc. Confirm
that all four hashes agree before interpreting the comparison.

The comparison includes `CZM_ind` by default if its local directory exists:
`data/CZM/paired_PD_independent_1e5/N_10000/rate_1e5/`.
Override with `--czm /path/to/czm` as necessary.

## 4. Make all recommended visualisations

```bash
python -m pd_visualisation --project . --cases baseline matlab mesh horizon \
  --out figures/pd_visualisation --movie-format mp4 \
  --frames 65 --snapshots 100 --max-points 2500 --fps 12
```

This generates:

| Output | Meaning |
|---|---|
| `comparison_energy_fragments.png` | Total energy change, external work, energy residual, fracture energy, raw fragments, reactions for all runs (CZM optional) |
| `stress_spacetime_all_cases.png` | Nonlocal PD stress estimates over position and time for four runs, *common colour scale* |
| `damage_spacetime_all_cases.png` | Spatial evolution of the PD damage indicator |
| `stress_profiles/stress_damage_profiles_t*us.png` | Stress and damage profiles at specified physical times |
| `<case>/particle_motion.mp4` | **Deformed** physical-particle positions, coloured by raw fragment ID, with displacement below |
| `<case>/stress_damage.mp4` | Animated stress and damage profiles |
| `all_cases_particle_motion.mp4` | Four cases synchronised to the same physical time (last saved snapshot at or before frame time) |
| `<case>/bond_events_spacetime.png` | **All** recorded starts of softening and complete failures, distinguished P–P versus G–P |
| `<case>/bond_count_evolution.png` | Intact, softening, broken bond counts over time |
| `<case>/connectivity_spacetime.png` | Active and health-weighted bonds crossing reference gaps, and disconnected regions |

The per-case directories are `baseline`, `matlab`, `mesh`, `horizon`.

**Large data:** `bond_events.out` is parsed in chunks and accumulated into
space–time bins; the complete event table is never loaded into memory.
Movies sample a configurable number of snapshots and a subset of display
particles; their coordinates are read from the actual saved C++ output.
The source snapshots remain unmodified.

If only selected plots are needed, use `--skip-movies`, `--skip-stress`,
`--skip-bonds`, or `--skip-connectivity`. These can also be combined.

If a result directory is in another location, replace a case name with
`NAME=/absolute/path/to/run` in `--cases`.

## 5. Scientific cautions

- Particle animation uses `current_x = x + u`, i.e. real **deformed** positions.
  No artificial displacement magnification is applied. A coloured region
  represents raw topological fragments at its most recently recorded step.
- Stress is the C++ code's **nonlocal stress estimate**; do not automatically
  interpret it as the same local Cauchy stress as CZM.
- PD bond indices `i` and `j` in `bond_events.out` are **physical-particle-relative**:
  `0 <= index < num_points` is physical; negative or larger indices are ghosts.
  The event maps distinguish P–P from G–P accordingly.
- Event maps use individual `softening_started` / `fully_broken` transitions.
  They do **not** reconstruct intermediate per-bond health at arbitrary times.
  The connectivity maps *do* use continuously valued health-weighted quantities
  at the saved output times.
- Only physical particles are shown in movement animations. Ghosts are
  prescribed externally and are not present in `points_*.out`.
- Raw fragment counting for PD uses `pd_diagnostics.out`/`raw_fragments.out`,
  not the horizon-filtered fragment count. CZM count uses its own output.
- Field hashes establish identical input realisations; mesh and horizon
  refinements may still sample/interpolate the field differently because their
  particle positions differ.
- Mesh refinement at fixed horizon tests discretisation convergence towards
  the nonlocal PD model. Shrinking horizon and spacing together changes the
  nonlocal model; agreement with CZM is not guaranteed.
- When choosing reduced horizon, changes in the local strength calibration and
  the numerical propagation of bond damage should be examined independently.

## 6. Diagnostics for missing files

```bash
find data/PD -name 'points_*.out' | head
find data/PD -name 'bond_events.out'
find data/PD -name 'connectivity_*.out' | head
python -m pd_visualisation --help
```

A missing optional output is reported and written to `skipped_outputs.txt`.
Use `--strict` to stop on the first error. If a script was run with a different
output layout, pass the exact directory using `NAME=/path`.
