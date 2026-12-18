# 1-D peridynamics with contact: two independently selectable C++ executables

This folder is an **additive component** for your existing EPFL project. It does **not** replace or modify `src/PD`, `src/common`, your original CMake targets or any old results. It comes from the uploaded `pd1d_contact.zip` source (copies under `reference_matlab`).

## The two executable versions

| Executable | What it preserves | Material assignment |
|---|---|---|
| `fragmentation_pd_contact_matlab` | The uploaded MATLAB `pd1d_build.m` + `pd1d_run.m` mechanics, MATLAB geometry convention by default, correlated node property generation | MATLAB's **endpoint average** for each bond |
| `fragmentation_pd_contact_field` | **Exactly the same contact, bond, ghost and integration code**, with the user's original C++ `MaterialField` loader | The existing `MaterialField::GetSigmac()` and `GetGc()` at each **bond midpoint**, with the physical field centred at `x=0` |

**Both retain the uploaded MATLAB ghost convention:** G–G and G–P are present and unbreakable; P–P bonds may break. Both include contact and ghost-bond energy in their full energy balance. The only intended difference between executables is their *material-property source* and *bond material-property sampling rule*.

### Notes about 1-to-1 fidelity

The reference solver reproduces the mathematical and discrete time-stepping rules in the uploaded MATLAB source: its one-horizon ghost layers; volume correction and optional modulus renormalisation; kernel `n=1/2`; bilinear triangular and PMB damage; bond failure and dissipated energy; short-range contact springs; explicit velocity Verlet; boundary reactions/work; fracture counting and minimum-fragment-length merging; and optional saturation stopping. It also supports the MATLAB `endpull` and `pullright` loading modes and break-plane tests.

The MATLAB `custom` loading mode (user-provided MATLAB function handles), and MATLAB plotting/post-processing `.m` scripts are **not translated**. The C++ code saves ASCII outputs instead. The MATLAB `RandStream('mt19937ar', ...)` Gaussian noise sequence is **not bit-for-bit reproducible** with C++'s `std::normal_distribution` even when using the same integer seed, so random-field realisations are *statistically equivalent*, not pointwise identical. For exact cross-model material values, use the shared-field executable and the same saved `.dat` file, or export MATLAB's nodal random field.

The uploaded MATLAB **contact is not unrestricted collision detection**: it activates a repulsive force only between pairs present in the **original reference bond list**, including broken bonds. The contact threshold is `ds=min(ds_frac*L0,1.35*dx)`, with repulsive spring coefficient `csr=factor*cb*volume*fac`. Do not interpret this as general contact between arbitrary distant fragments.

## Install, without touching the existing code

Extract the ZIP at your project's root. You should then have:

```text
project/src/PD_contact_cpp/
    CMakeLists.txt
    contact_pd.hh
    parameters.cc  build_model.cc  run_model.cc
    main_reference.cc  main_field.cc  main_common.cc
    configs/
    scripts/
    tests/
    reference_matlab/
```

The build reuses your **existing** `src/common/material_field.cc` + `.hh`. A standalone CMake build avoids changing your project's root `CMakeLists.txt` or introducing an Akantu dependency.

```bash
cd ~/Documents/MA3/project
cmake -S src/PD_contact_cpp -B build/pd_contact -DCMAKE_BUILD_TYPE=Release
cmake --build build/pd_contact -j 2
python src/PD_contact_cpp/tests/smoke_test.py build/pd_contact
```

## Run MATLAB-reference mechanics

The **unaltered `pd1d_base.m` parameter setup** is encoded in `configs/reference_base.ini`: 50 mm, 500 particles, ceramic 275 GPa/2750 kg/m³, 100 J/m², kernel `n=1`, and short-range contact ON. Unless `geom.area` is set, its area is MATLAB's `dx^2`.

```bash
build/pd_contact/fragmentation_pd_contact_matlab \
  src/PD_contact_cpp/configs/reference_base.ini
```

For the MATLAB single-centre-crack validation (longer run):

```bash
build/pd_contact/fragmentation_pd_contact_matlab \
  src/PD_contact_cpp/configs/reference_single_crack.ini
python src/PD_contact_cpp/tests/validate_matlab_single_crack.py \
  data/PD/contact_matlab_single_crack/results.out
```

The latter requires `numpy` + `scipy`. The supplied MATLAB `.mat` file is bundled under `reference_matlab/`.

**Verified benchmark** (`run_single_crack.m`, bilinear branch): `dt=1.1674205125e-10 s`, first failure `t=5.681952376e-6 s`. The kinetic, recoverable, fracture and external-work *final energies per unit area* match the supplied `.mat` values to relative errors of roughly `1e-9` or better.

## Run with your independent material field

This input uses the original 5 mm bar, cross-section `A=1e-6 m²`, `dx=6.25e-7 m`, `delta=5.015e-5 m`, `E=370 GPa`, `rho=3900`, `Gc=50 J/m²`, strain rate `1e5 s^-1`, and a 4 µs run.

```bash
ls data/material_fields/independent_reference_1e5.dat
build/pd_contact/fragmentation_pd_contact_field \
  src/PD_contact_cpp/configs/field_independent_1e5.ini
```

For a **same-geometry homogeneous control**, run `fragmentation_pd_contact_matlab` with `configs/reference_matched_homogeneous_1e5.ini` (also 5 mm and `A=1e-6 m²`), instead of comparing directly against the unrelated 50 mm MATLAB base-case defaults.

**This new simulation has contact ON**, unlike the original PD no-contact benchmark. It is not otherwise a drop-in replacement for the old PD solver: it follows the newly uploaded MATLAB mechanics (including G–P unbreakable), so its behaviour must be compared rather than assumed equivalent.

### Running on JED

Sync only the new source folder from your laptop:

```bash
rsync -avhP src/PD_contact_cpp/ \
  horkay@jed.hpc.epfl.ch:/home/horkay/Fragmentation/project/src/PD_contact_cpp/
```

On JED:

```bash
cd ~/Fragmentation/project
cmake -S src/PD_contact_cpp -B build/pd_contact -DCMAKE_BUILD_TYPE=Release
cmake --build build/pd_contact -j 2
sbatch src/PD_contact_cpp/scripts/run_contact_field_independent_1e5.sh
# OR for original MATLAB pd1d_base setup:
sbatch src/PD_contact_cpp/scripts/run_contact_matlab_reference.sh
```

The field job checks `data/material_fields/independent_reference_1e5.dat` exists and creates a fresh job-ID output directory. **No assumption is made that the previously deleted JED `data/` outputs still exist.** The two scripts produce separate result folders. Copy only the desired result folder back to your laptop afterwards.

## Results produced

Each result folder has:

- `results.out`: `step`, `time`, `kinetic_energy`, `elastic_energy`, `elastic_PP`, `elastic_GP`, `elastic_GG`, `contact_energy`, `fracture_energy`, `total_energy`, `external_work`, `energy_balance_residual`, `reaction_left`, `reaction_right`, `num_fragments`, `raw_num_fragments`, `ncontact`, `debris_fraction`, `nfrag_phi`, `max_stretch`.
- `fragments.out`, `raw_fragments.out`, `summary.out`, `model_used.dat`, `material_nodes.out`.
- `fields/points_<step>.out` if `out.save_points=true`. The `stress` column is an explicit **bond-force-based nonlocal stress diagnostic**, not a strict Cauchy-stress implementation; the `strain` column is a reference-space displacement gradient. The other particle fields are the actual numerical state.
- `bond_events.out` optionally, if `out.save_events=true` (may be large at fine resolutions).

All energies are in **joules**, not J/m². The original MATLAB `run_single_crack.m` normalises by its area `dx^2`; do the same before comparing with `single_crack_results.mat`.

The full-system energy expression is `E_total = KE_physical + elastic_PP + elastic_GP + elastic_GG + contact_energy + DISS`. `external_work` includes **all ghost reaction work**, consistently with MATLAB. It is incorrect to subtract just `elastic_GG` from total and still expect it to balance against the same `external_work`.

For a quick visual comparison of two run outputs:

```bash
python src/PD_contact_cpp/plot_energy.py path/to/reference/results.out path/to/field/results.out
```

## Why material fields matter for the ghost-bond problem

In both codes, ghost-bond elastic stiffness depends on `E`, geometry, horizon, neighbour weights and volume correction, **not** directly on local `sigma_u` or `G0`. Since ghost bonds do not break in the MATLAB convention, changing the strength field cannot directly remove or create their elastic energy. It *can* alter physical crack timing and displacements and hence indirectly change ghost–physical bond stretch and boundary work.

There are two precise field-related differences to control:

1. MATLAB independently generates nodewise `sigma_u` *and* `G0` and averages endpoint values; the shared-field class interpolates `sigma_c(x)` and `G_c(x)` directly at a **bond midpoint**. A sharp strength transition can give different bond thresholds.
2. The shared `MaterialField` is defined on `[-L/2,L/2]` and **clamps** values outside its tabulated span. The code therefore evaluates it at `(MATLAB_X - L/2)`; ghost nodes outside the physical bar use endpoint values. The MATLAB correlated generator extends over the ghost layer itself. This does not change ghost stiffness but matters if you compare local material properties.

A strong controlled test is to run both versions with a **homogeneous** `sigma_u,Gc` field and identical `geom.area`, `geom.ndivx`, `geom.delta`, etc. `tests/smoke_test.py` does that and verifies matching numerical results.

## Recommended development order

1. Run the supplied homogeneous single-crack benchmark and confirm the saved `.mat` agreement.
2. Run `field_independent_1e5.ini` using your existing identical independent field.
3. Compare G–P and G–G energy *separately*, boundary reactions and fragment locations; the default MATLAB rule keeps ghost bonds unbreakable, so it may reproduce your earlier boundary artefact.
4. Only then consider changing boundary laws or full contact detection, creating additional controlled versions rather than editing this validated port.
