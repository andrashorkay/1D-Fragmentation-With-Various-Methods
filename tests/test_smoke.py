"""Source-format smoke test using small synthetic PD outputs; not a physics validation."""
import tempfile
from pathlib import Path
import numpy as np

from pd_visualisation.cli import main


def write(path: Path, header: str, rows: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# " + header + "\n" + "\n".join(rows) + "\n")


def case_fixture(directory: Path, *, style=0):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pd_metadata.out").write_text(
        "num_points 11\nlength 0.005\nhorizon 5.015e-5\ndx 5e-4\nnum_bonds 36\n")
    (directory / "material_field_used.dat").write_text("0 260000000 50\n")
    h = []
    diag = []
    frags = []
    events = []
    for step in range(4):
        t = step * 1e-7
        h.append(f"{step} {t} 1e-8 0 0 0 0 0 0 0 0 0 0 {step*.001} 0 2 0 0 0 0 0 0 0 0 0 0")
        diag.append(f"{step} {t} 0 {1+int(step>=2)} {36-step} 1 {step} 0 0 0 1 1 0 0 0 0")
        n = 1 + int(step >= 2)
        if n == 1:
            frags.append(f"{step} {t} 0 -0.0025 0.0025 0 0.005")
        else:
            frags.extend([f"{step} {t} 0 -0.0025 0  -0.00125 0.0025",
                          f"{step} {t} 1 0 0.0025  0.00125 0.0025"])
        pts = []
        gap_rows = []
        for j, x in enumerate(np.linspace(-.0025, .0025, 11)):
            u = x * (step*.02) + (step>=2)*(j>5)*.00005
            stress = (1-0.3*step) * 3e8 * np.cos(x * 200) * (1 + style*.1)
            damage = float(step>=2 and j==5)
            pts.append(f"{step} {t} {j} {x} {x+u} {u} {x*1e5} 0 {damage} 0.02 {stress}")
            if j < 10:
                gap_rows.append(f"{step} {t} {j} {x+.00025} {3-step} {1-step*.2} {3-step} {1-step*.2} {int(step>=2 and j==5)}")
        write(directory / f"fields/points_{step}.out",
              "step time point_id x current_x displacement velocity acceleration damage strain stress", pts)
        write(directory / f"connectivity/connectivity_{step}.out",
              "step time gap_id gap_x active_crossing_bonds active_connectivity_normalised health_connectivity health_connectivity_normalised raw_cut", gap_rows)
    events.append("2 2e-7 0 3 4 -0.001 -0.0005 -0.00075 0.0005 softening_started 0.01 0.01 0.5 0.002 0.05 0.0001")
    events.append("3 3e-7 0 3 4 -0.001 -0.0005 -0.00075 0.0005 fully_broken 0.04 0.04 0 0.002 0.05 0.0001")
    events.append("3 3e-7 1 -1 0 -0.003 -0.0025 -0.00275 0.0005 fully_broken 0.04 0.04 0 0.002 0.05 0.0001")
    write(directory / "results.out",
          "step time dt displacement strain reaction_left reaction_right kinetic_energy elastic_energy reversible_cohesive_energy fracture_energy contact_energy external_work total_energy energy_error num_fragments mean_fragment_size min_fragment_size max_fragment_size momentum average_stress max_stress average_strain max_strain simulation_wall_time simulation_wall_time_since_last_dump", h)
    write(directory / "pd_diagnostics.out",
          "step time elastic_energy_breakable raw_num_fragments num_intact_bonds num_softening_bonds num_broken_bonds fraction_broken new_softening_bonds new_broken_bonds mean_health min_health mean_damage max_damage max_current_stretch max_historical_stretch", diag)
    write(directory / "raw_fragments.out", "step time fragment_id x_left x_right centre size", frags)
    write(directory / "bond_events.out",
          "step time bond_id i j x_i x_j x_mid length event stretch max_stretch health s_elastic s_break dissipated_increment", events)


def test_complete_pipeline():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        case_fixture(root / "baseline")
        case_fixture(root / "matlab", style=1)
        argv = ["--project", str(root), "--cases", f"baseline={root/'baseline'}", f"matlab={root/'matlab'}",
                "--out", str(root / "figures"), "--movie-format", "gif", "--frames", "3",
                "--snapshots", "3", "--nx", "25", "--max-points", "6", "--times-us", "0.1", "0.2", "--strict"]
        assert main(argv) == 0
        expected = ["run_verification.csv", "comparison_energy_fragments.png",
                    "stress_spacetime_all_cases.png", "damage_spacetime_all_cases.png",
                    "baseline/particle_motion.gif", "baseline/stress_damage.gif",
                    "baseline/bond_events_spacetime.png", "baseline/bond_count_evolution.png",
                    "baseline/connectivity_spacetime.png", "all_cases_particle_motion.gif",
                    "stress_profiles/stress_damage_profiles_t0.1us.png"]
        for name in expected:
            path = root / "figures" / name
            assert path.is_file() and path.stat().st_size > 100, name

if __name__ == "__main__":
    test_complete_pipeline()
    print("Smoke test passed")
