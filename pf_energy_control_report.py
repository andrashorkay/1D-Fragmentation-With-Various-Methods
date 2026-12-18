#!/usr/bin/env python3
"""Compare original damaged PF and isolated elastic PF control.

Prints a copyable numerical report, writes it to a text file, and plots
area-normalised energy evolution/residuals. Does not modify simulations.

Usage:
 python pf_energy_control_report.py --project . --elastic data/PF/elastic_control_JOBID
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REFERENCE_AREA = 1e-6
PF_AREA = 5e-5  # Confirmed from N=200 and width=2L/N, unit thickness
AREA_FACTOR = PF_AREA / REFERENCE_AREA


def read_table(path):
    with path.open('r', encoding='utf-8') as f:
        headline = next((l for l in f if l.strip()), None)
    if headline is None or not headline.lstrip().startswith('#'):
        raise ValueError(f'Expected a # column-header line: {path}')
    columns = headline.lstrip().lstrip('#').split()
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=columns)
    if df.empty:
        raise ValueError(f'No output rows: {path}')
    return df.sort_values('time').reset_index(drop=True) if 'time' in df.columns else df


def snap_damage(directory):
    files = list((directory / 'fields').glob('nodal_*.out'))
    if not files:
        return float('nan'), None
    f = max(files, key=lambda p: int(p.stem.split('_')[-1]))
    return float(pd.to_numeric(read_table(f)['damage']).max()), f


def make_info(name, df, path):
    area = AREA_FACTOR
    time = df['time'].to_numpy()
    energy = df['total_energy'].to_numpy()
    work = df['external_work'].to_numpy()
    residual = (energy - energy[0] - (work - work[0])) / area * 1e3
    # Using E(t)-E(first saved) gives zero at first sample and avoids
    # hiding initial energy offsets. The energy_error column uses the true
    # solver E_0 reference, so retain both diagnostics.
    native_error = -df['energy_error'].to_numpy()/area*1e3  # energy_error = W - (E-E0)
    dE = (energy[-1] - energy[0])/area*1e3
    dW = (work[-1] - work[0])/area*1e3
    max_damage, snap = snap_damage(path)
    return {
        'name': name, 'df': df, 'path': path,
        'duration_us': time[-1]*1e6,
        'first_saved_us': time[0]*1e6,
        'num_rows': len(df),
        'kinetic_init_J': float(df['kinetic_energy'].iloc[0]),
        'phase_init_mJ': float(df['fracture_energy'].iloc[0]/area*1e3),
        'phase_final_mJ': float(df['fracture_energy'].iloc[-1]/area*1e3),
        'energy_change_mJ': dE,
        'work_change_mJ': dW,
        'final_residual_mJ': float(residual[-1]),
        'max_abs_residual_mJ': float(np.max(np.abs(residual))),
        'final_native_residual_mJ': float(native_error[-1]),
        'max_abs_native_residual_mJ': float(np.max(np.abs(native_error))),
        'residual': residual, 'native_error':native_error,
        'max_saved_damage': max_damage, 'damage_snapshot': snap,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', default='.')
    ap.add_argument('--damaged', default='data/PF/test_42331039')
    ap.add_argument('--elastic', required=True,
                    help='Path to the downloaded elastic_control_JOBID directory')
    ap.add_argument('--out', default='figures/pf_elastic_control')
    args = ap.parse_args()
    project = Path(args.project).resolve()
    resolve = lambda s: (Path(s) if Path(s).is_absolute() else project/Path(s)).resolve()
    damaged = resolve(args.damaged); elastic = resolve(args.elastic)
    out = resolve(args.out); out.mkdir(parents=True, exist_ok=True)

    cases = [make_info('Damaged AT1', read_table(damaged/'energies.out'),damaged),
             make_info('Elastic control',read_table(elastic/'energies.out'),elastic)]
    lines = [
        'PF HIGH-RATE ENERGY CONTROL — COPYABLE REPORT',
        'Strain rate: 1e5 s^-1 | Mesh parameter N: 200 | duration: ~0.1 us',
        f'Area-normalisation: PF A = {PF_AREA:.4g} m2; reference A = {REFERENCE_AREA:.4g} m2; divide J by {AREA_FACTOR:g}',
        'Note: energies below are changes from first SAVED sample unless noted.',
        '',
    ]
    for c in cases:
        lines += [
          f'[{c["name"]}]',
          f'  path = {c["path"]}',
          f'  saved rows = {c["num_rows"]}',
          f'  first saved time (us) = {c["first_saved_us"]:.8f}',
          f'  final time (us) = {c["duration_us"]:.8f}',
          f'  first saved kinetic energy (J, unnormalised) = {c["kinetic_init_J"]:.8f}',
          f'  total energy change (mJ, equivalent 1 mm2) = {c["energy_change_mJ"]:.6f}',
          f'  external work change (mJ, equivalent 1 mm2) = {c["work_change_mJ"]:.6f}',
          f'  final residual from first saved row (mJ) = {c["final_residual_mJ"]:.6f}',
          f'  max |residual from first saved row| (mJ) = {c["max_abs_residual_mJ"]:.6f}',
          f'  final solver-reference residual (mJ) = {c["final_native_residual_mJ"]:.6f}',
          f'  max |solver-reference residual| (mJ) = {c["max_abs_native_residual_mJ"]:.6f}',
          f'  phase-field energy final (mJ, equivalent 1 mm2) = {c["phase_final_mJ"]:.6f}',
          f'  max damage in last saved nodal snapshot = {c["max_saved_damage"]:.8e}',
          f'  last nodal snapshot = {c["damage_snapshot"]}',
          '',
        ]
    e=cases[1]
    lines += [
      'ELASTIC CONTROL VALIDATION',
      f'  phase energy <=1e-8 mJ? {e["phase_final_mJ"]<=1e-8}',
      f'  max final damage <=1e-10? {np.isfinite(e["max_saved_damage"]) and e["max_saved_damage"]<=1e-10}',
      '',
      'INTERPRETATION GUIDE',
      '- If elastic control residual is small compared with damaged AT1, investigate damage coupling/work integration.',
      '- If both residuals are similar, investigate the boundary-work and explicit dynamics calculation.',
      '- A small elastic residual does not by itself validate full AT1 fracture-energy accounting.',
      '- The solver-reference residual includes any first-step offset; the first-saved residual removes that offset.',
    ]
    txt='\n'.join(lines)+'\n'
    print(txt)
    (out/'pf_elastic_control_report.txt').write_text(txt)

    fig,axs=plt.subplots(3,1,figsize=(10,11),sharex=True)
    for c in cases:
        d=c['df']; t=d['time'].to_numpy()*1e6
        axs[0].plot(t, c['native_error'],label=c['name'])
        axs[1].plot(t, c['residual'],label=c['name'])
        axs[2].plot(t, d['fracture_energy'].to_numpy()/AREA_FACTOR*1e3,label=c['name'])
    for ax in axs:
        ax.grid(alpha=.2);ax.legend()
    axs[0].set_ylabel('Solver-reference residual (mJ)')
    axs[1].set_ylabel('First-saved residual (mJ)')
    axs[2].set_ylabel('Phase-field energy (mJ)')
    axs[2].set_xlabel('Time (us)')
    fig.suptitle('PF damaged versus elastic control — equivalent 1 mm2 area')
    fig.tight_layout()
    fig.savefig(out/'pf_elastic_control_comparison.png',dpi=180)
    plt.close(fig)
    print(f'Wrote: {out / "pf_elastic_control_report.txt"}')
    print(f'Wrote: {out / "pf_elastic_control_comparison.png"}')

if __name__=='__main__':
    main()
