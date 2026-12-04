import numpy as np
import pandas as pd
import pytest

from src.analysis.calculations.pd_plateau import prepare_pd_plateau, assess_pd_plateau
from src.analysis.plots.pd_plateau import plot_pd_plateau


def make_case(n=50, stable=True):
    t = np.arange(n) * 1e-8
    count = np.r_[np.arange(1, 21), np.full(n - 20, 20)] if stable else np.arange(1, n + 1)
    h = pd.DataFrame({
        'step': np.arange(n), 'time': t,
        'elastic_energy': np.linspace(0, .01, n),
        'kinetic_energy': np.linspace(0, .02, n),
        'fracture_energy': np.r_[np.linspace(0, .02, 21), np.full(n - 21, .02)] if stable else np.linspace(0, .02, n),
        'external_work': np.r_[np.linspace(0, .1, 21), np.full(n - 21, .1)] if stable else np.linspace(0, .1, n),
        'energy_error': np.zeros(n),
    })
    d = pd.DataFrame({'step': np.arange(n), 'raw_num_fragments': count,
                      'elastic_energy_breakable': h.elastic_energy * .7})
    return h, d


def test_complete_tail():
    h, d = make_case()
    frame = prepare_pd_plateau(h, d)
    report = assess_pd_plateau(frame, stable_checks=20)
    assert report['joint_plateau_observed']
    assert report['last_raw_fragments'] == 20
    assert np.allclose(frame['elastic_energy_interface'], h.elastic_energy*.3)


def test_continuing_fracture():
    h, d = make_case(stable=False)
    report = assess_pd_plateau(prepare_pd_plateau(h, d), stable_checks=20)
    assert not report['joint_plateau_observed']
    assert not report['raw_count_stable']


def test_count_plateau_but_work_continues():
    h, d = make_case()
    h['external_work'] = np.linspace(0, 0.1, len(h))
    report = assess_pd_plateau(prepare_pd_plateau(h, d), stable_checks=20)
    assert report['raw_count_stable']
    assert not report['external_work_stable']
    assert not report['joint_plateau_observed']


def test_no_faking_on_missing_steps():
    h, d = make_case()
    d = d.iloc[::2]
    frame = prepare_pd_plateau(h, d)
    assert len(frame) == len(d)


def test_plot_without_output(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h, d = make_case()
    f = prepare_pd_plateau(h, d)
    fig, _ = plot_pd_plateau(f, assess_pd_plateau(f, stable_checks=20))
    fig.savefig(tmp_path / 'plot.png')
    assert (tmp_path / 'plot.png').is_file()
    plt.close(fig)
