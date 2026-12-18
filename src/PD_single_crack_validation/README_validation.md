# Controlled fixed-left/free-right single-crack test

This independent copy of the MATLAB-reference C++ solver provides `load.mode=fixedleft_free` for a controlled test of the velocity-Verlet integration and damage.

- Contact OFF. Homogeneous material. Only centre-crossing bonds break.
- The **left ghost layer** is fixed at zero displacement; the **right ghost layer** has **no bonds** (traction-free).
- Physical particle velocities start at `v(x)=edot*x`, using physical x in [0,L]. After t=0 no boundary motion/work is imposed.
- At any t>0 only the central bonds may fracture, though individual bonds crossing the centre can break at different times.
- `out.save_events=true` keeps bond events; `out.save_points=false` avoids large field dumps. Both implementations sample 501 energy/fragments snapshots.
- MATLAB source is the reference from `PD_contact_cpp/reference_matlab` with **only** added support for this new boundary/loading case.
- This is a **no-contact test** and not a validation of collision physics.
- It does not use the existing heterogeneous material field because the first objective is numerical equivalence.

On JED: `cmake -S src/PD_single_crack_validation -B build/pd_single_crack_validation -DCMAKE_BUILD_TYPE=Release; cmake --build build/pd_single_crack_validation -j 2; sbatch src/PD_single_crack_validation/scripts/fixedleft_free_single_crack.sbatch`.

On laptop MATLAB, after transferring the folder, run `run_fixedleft_free_single_crack` from the folder `src/PD_single_crack_validation/reference_matlab`. Compare MATLAB CSV against C++ `results.out` using `python src/PD_single_crack_validation/compare_fixedleft_free.py ...`.
