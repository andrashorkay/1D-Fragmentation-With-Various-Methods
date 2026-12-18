#!/usr/bin/env python3
"""Analyse PF low-rate reassembly probe, job 42630891.

Run from the laptop project root:
    python pf_energy_cache_probe_analysis.py

Reads energy_cache_probe.csv and energies.out, optionally the original
low-rate run's energies.out. Produces plots, a numerical report, and a CSV.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MILLIJOULES_PER_JOULE_EQUIVALENT_AREA = 1000.0 / 50.0


def load_energies(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Missing energy history: {path}')
    with path.open(encoding='utf-8') as f:
        header = next((line for line in f if line.strip()), '')
    if not header.lstrip().startswith('#'):
        raise ValueError(f'Expected # column header in {path}')
    names = header.lstrip().lstrip('#').split()
    data = pd.read_csv(path, sep=r'\s+', header=None, names=names, comment='#')
    required = {'time', 'total_energy', 'external_work', 'fracture_energy'}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f'{path}: missing energy columns {sorted(missing)}; found {names}')
    if data.empty:
        raise ValueError(f'Empty energy history: {path}')
    return data.sort_values('time').reset_index(drop=True)


def rescale_energies(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d['time_us'] = d['time'] * 1e6
    d['residual_mJ'] = (
        (d['total_energy'] - d['total_energy'].iloc[0])
        - (d['external_work'] - d['external_work'].iloc[0])
    ) * MILLIJOULES_PER_JOULE_EQUIVALENT_AREA
    d['phase_mJ'] = d['fracture_energy'] * MILLIJOULES_PER_JOULE_EQUIVALENT_AREA
    if 'energy_error' in d.columns:
        # In existing PF implementation: energy_error = W - (E - E_initial).
        d['solver_residual_mJ'] = -d['energy_error'] * MILLIJOULES_PER_JOULE_EQUIVALENT_AREA
    return d


def t_at_max_abs(x: pd.Series, t: pd.Series):
    i = int(np.argmax(np.abs(x.to_numpy())))
    return float(np.abs(x.iloc[i])), float(t.iloc[i]), float(x.iloc[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobid', default='42630891')
    parser.add_argument('--project', default='.')
    args = parser.parse_args()
    project = Path(args.project).resolve()
    folder = project / f'data/PF/energy_cache_probe_{args.jobid}'
    probe_file = folder / 'energy_cache_probe.csv'
    if not probe_file.is_file():
        raise SystemExit(f'Missing {probe_file}. Transfer the results from JED first.')
    p = pd.read_csv(probe_file)
    expected = {'step', 'time_s', 'Epot_before_J', 'Epot_after_J',
                'left_before_N', 'left_after_N', 'right_before_N', 'right_after_N'}
    if missing := expected - set(p.columns):
        raise ValueError(f'Missing probe columns: {sorted(missing)}')
    if p.empty:
        raise ValueError('Probe CSV contains no rows')
    p = p.sort_values('time_s').reset_index(drop=True)
    p['time_us'] = p['time_s'] * 1e6
    p['Epot_before_mJ'] = p['Epot_before_J'] * MILLIJOULES_PER_JOULE_EQUIVALENT_AREA
    p['Epot_after_mJ'] = p['Epot_after_J'] * MILLIJOULES_PER_JOULE_EQUIVALENT_AREA
    p['delta_Epot_mJ'] = p['Epot_after_mJ'] - p['Epot_before_mJ']
    p['delta_left_N'] = p['left_after_N'] - p['left_before_N']
    p['delta_right_N'] = p['right_after_N'] - p['right_before_N']

    e = rescale_energies(load_energies(folder / 'energies.out'))
    original_file = project / 'data/PF/localised_lowrate_42627357/energies.out'
    original = rescale_energies(load_energies(original_file)) if original_file.is_file() else None

    out = project / 'figures' / f'pf_energy_cache_probe_{args.jobid}'
    out.mkdir(parents=True, exist_ok=True)
    p.to_csv(out / 'probe_differences.csv', index=False)

    energy_max, energy_t, energy_signed = t_at_max_abs(p['delta_Epot_mJ'], p['time_us'])
    left_max, left_t, left_signed = t_at_max_abs(p['delta_left_N'], p['time_us'])
    right_max, right_t, right_signed = t_at_max_abs(p['delta_right_N'], p['time_us'])
    rel_diff = np.abs(p['delta_Epot_mJ']) / np.maximum(np.abs(p['Epot_after_mJ']), 1e-12)
    active = p[(p.time_us >= 5) & (p.time_us <= 8)]

    lines = [
        'PF LOW-RATE ENERGY-CACHE PROBE',
        f'Job: {args.jobid} | reference: 42627357 | strain rate: 100 s^-1',
        'Reassembly is a DIAGNOSTIC intervention; probe trajectory is not a baseline.',
        'Energy converted from J to mJ for equivalent 1 mm^2 cross-section (/50).',
        f'Probe rows: {len(p)} | saved energy records: {len(e)}',
        f'Time covered by probe (us): {p.time_us.min():.6f} to {p.time_us.max():.6f}',
        '',
        'REASSEMBLY AT THE SAME DISPLACEMENT / DAMAGE STATE',
        f'Max absolute change in potential energy: {energy_max:.10g} mJ at {energy_t:.6f} us (signed {energy_signed:+.10g} mJ)',
        f'Max relative potential-energy change: {rel_diff.max():.8g}',
        f'Max absolute left-reaction change: {left_max:.10g} N at {left_t:.6f} us (signed {left_signed:+.10g} N)',
        f'Max absolute right-reaction change: {right_max:.10g} N at {right_t:.6f} us (signed {right_signed:+.10g} N)',
        f'5-8 us: max |delta Epot|: {np.abs(active.delta_Epot_mJ).max():.10g} mJ' if not active.empty else '5-8 us: no probe records',
        '',
        'ENERGY-BALANCE RESIDUAL OF INSTRUMENTED RUN',
        f'Final first-saved-reference residual: {e.residual_mJ.iloc[-1]:+.9g} mJ',
        f'Peak |first-saved-reference residual|: {np.abs(e.residual_mJ).max():.9g} mJ',
        f'Final phase-field energy: {e.phase_mJ.iloc[-1]:.9g} mJ',
    ]
    if 'solver_residual_mJ' in e.columns:
        lines.append(f'Final solver-reference residual: {e.solver_residual_mJ.iloc[-1]:+.9g} mJ')
    if original is not None:
        interp = np.interp(original.time_us, e.time_us, e.residual_mJ)
        overlap = (original.time_us >= e.time_us.min()) & (original.time_us <= e.time_us.max())
        max_diff = np.abs(interp[overlap] - original.residual_mJ[overlap]).max() if overlap.any() else float('nan')
        lines += [
            '', 'ORIGINAL LOW-RATE RUN (REFERENCE ONLY)',
            'Original saved every ~75 ns; probe records are finer.',
            f'Max |probe residual - original residual| at original sample times (overlap): {max_diff:.9g} mJ',
            'Warning: the reassembly may itself change the subsequently integrated trajectory.',
        ]
    else:
        lines += ['', 'Original low-rate energies.out not found locally; original overlay omitted.']

    if energy_max < 1e-8 and max(left_max,right_max) < 1e-6:
        lines += ['', 'DIAGNOSTIC: reassembly did not measurably change potential energy or support reactions. This argues AGAINST a simple stale-internal-force cache as the origin of the residual. It does NOT validate the phase energy/coupler.']
    elif energy_max >= 1e-8 or max(left_max,right_max) >= 1e-6:
        lines += ['', 'DIAGNOSTIC: forced reassembly changed energy or support reactions. Inspect its timing against damage initiation. This is evidence of different pre/post assembly states, not proof by itself of a physical energy defect.']
    text = '\n'.join(lines) + '\n'
    print(text)
    (out / 'probe_report.txt').write_text(text, encoding='utf-8')

    fig, ax = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    ax[0, 0].plot(p.time_us, p.Epot_before_mJ, label='Before reassembly')
    ax[0, 0].plot(p.time_us, p.Epot_after_mJ, '--', label='After reassembly')
    ax[0, 0].set(title='Potential energy: pre / post reassembly', ylabel='Potential energy (mJ)')
    ax[0, 0].legend()

    ax[0, 1].plot(p.time_us, p.delta_Epot_mJ)
    ax[0, 1].axhline(0, lw=.8, color='black')
    ax[0, 1].set(title='Potential-energy cache difference', ylabel='After − before (mJ)')

    ax[1, 0].plot(p.time_us, p.delta_left_N, label='Left reaction')
    ax[1, 0].plot(p.time_us, p.delta_right_N, label='Right reaction')
    ax[1, 0].axhline(0, lw=.8, color='black')
    ax[1, 0].set(title='Reaction changes caused by reassembly', ylabel='After − before (N)', xlabel='Time (µs)')
    ax[1, 0].legend()

    ax[1, 1].plot(e.time_us, e.residual_mJ, label='Probe run')
    if original is not None:
        orig_overlap = original[original.time_us <= e.time_us.max()]
        ax[1, 1].plot(orig_overlap.time_us, orig_overlap.residual_mJ, '--', label='Original low-rate run')
    ax[1, 1].axhline(0, lw=.8, color='black')
    ax[1, 1].set(title='Energy residual (relative to first saved record)', ylabel='Residual (mJ)', xlabel='Time (µs)')
    ax[1, 1].legend()

    for axis in ax.ravel():
        axis.grid(alpha=.25)
    fig.suptitle('PF low-rate: energy and boundary-reaction reassembly probe')
    fig.tight_layout()
    fig.savefig(out/'probe_comparison.png', dpi=175)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(10, 4.5))
    ax2.plot(e.time_us, e.phase_mJ, label='Phase-field energy')
    ax2.plot(e.time_us, e.residual_mJ, label='Energy residual')
    ax2.axhline(0, lw=.8, color='black')
    ax2.set(xlabel='Time (µs)', ylabel='Energy (mJ, equivalent 1 mm²)',
            title='Damage and energy balance during crack formation')
    ax2.legend(); ax2.grid(alpha=.25)
    fig2.tight_layout()
    fig2.savefig(out/'phase_energy_and_residual.png', dpi=175)
    plt.close(fig2)

    print(f'Plots and report saved to: {out}')


if __name__ == '__main__':
    main()
