#!/usr/bin/env python3
"""Numerical comparison of the two independent-field high-resolution CZM runs.

Run on the laptop from the root of the EPFL fragmentation project:
    python czm_highres_compare.py

Reads existing outputs; does not modify simulation inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

L_M = 0.005
N = 10000
DX_UM = (L_M / N) * 1e6
CASES = {
    'No contact': ('no_contact', '42620173'),
    'Contact': ('contact', '42620172'),
}
ENERGIES = {
    'kinetic_energy': 'Kinetic',
    'elastic_energy': 'Elastic',
    'reversible_cohesive_energy': 'Reversible cohesive',
    'fracture_energy': 'Dissipated fracture',
    'contact_energy': 'Contact',
}


def read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Missing file: {path}\nTransfer the two runs from JED first.')
    with path.open() as handle:
        first_line = handle.readline().strip()
    if not first_line.startswith('#'):
        raise ValueError(f'Expected a commented column header in {path}: {first_line!r}')
    cols = first_line.lstrip('#').split()
    table = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=cols)
    if table.empty:
        raise ValueError(f'No data in {path}')
    return table


def read_case(path: Path):
    energy = read_table(path / 'energies.out').sort_values('time').reset_index(drop=True)
    required = set(ENERGIES) | {
        'time', 'dt', 'external_work', 'total_energy', 'energy_error',
        'num_fragments', 'reaction_left', 'reaction_right', 'average_stress', 'step'
    }
    missing = sorted(required.difference(energy.columns))
    if missing:
        raise ValueError(f'{path}/energies.out missing columns: {missing}')
    frag = read_table(path / 'fragments.out')
    need_frag = {'time', 'fragment_id', 'size', 'centre', 'mass', 'mean_velocity'}
    missing_frag = sorted(need_frag.difference(frag.columns))
    if missing_frag:
        raise ValueError(f'{path}/fragments.out missing columns: {missing_frag}')
    frag = frag.sort_values(['time', 'centre']).reset_index(drop=True)
    tlast = frag['time'].max()
    final = frag.loc[np.isclose(frag['time'], tlast, rtol=0, atol=1e-16)].copy()
    final['size_um'] = final['size'] * 1e6
    final['centre_mm'] = final['centre'] * 1e3
    energy['time_us'] = energy['time'] * 1e6
    energy['solver_residual_mJ'] = -energy['energy_error'] * 1e3
    energy['first_saved_residual_mJ'] = (
        energy['total_energy'].sub(energy['total_energy'].iloc[0])
        - energy['external_work'].sub(energy['external_work'].iloc[0])
    ) * 1e3
    for k in list(ENERGIES) + ['external_work', 'total_energy']:
        energy[k + '_mJ'] = energy[k] * 1e3
        energy['d_' + k + '_mJ'] = (energy[k] - energy[k].iloc[0]) * 1e3
    info = {}
    if (path / 'case_info.txt').exists():
        for line in (path / 'case_info.txt').read_text().splitlines():
            if '=' in line:
                k, v = line.split('=', 1)
                info[k] = v
    return energy, frag, final, info


def first_fragment_time(e: pd.DataFrame):
    hit = e.loc[e.num_fragments > 1, 'time_us']
    return float(hit.iloc[0]) if len(hit) else np.nan


def final_count_reached(e: pd.DataFrame):
    last = int(e.num_fragments.iloc[-1])
    different = np.flatnonzero(e.num_fragments.to_numpy() != last)
    first = different[-1] + 1 if len(different) else 0
    return float(e.time_us.iloc[first])


def stats(e: pd.DataFrame, f: pd.DataFrame) -> dict:
    sizes = f.size_um.to_numpy()
    w = float(e.external_work.iloc[-1])
    r = float(e.solver_residual_mJ.iloc[-1])
    return {
        'final_time_us': float(e.time_us.iloc[-1]),
        'saved_rows': len(e),
        'timestep_ns': float(e.dt.median() * 1e9),
        'final_fragments': int(e.num_fragments.iloc[-1]),
        'first_multiple_fragments_us': first_fragment_time(e),
        'final_count_first_stable_us': final_count_reached(e),
        'fragment_size_mean_um': float(sizes.mean()),
        'fragment_size_median_um': float(np.median(sizes)),
        'fragment_size_std_um': float(sizes.std(ddof=0)),
        'fragment_size_min_um': float(sizes.min()),
        'fragment_size_p10_um': float(np.percentile(sizes, 10)),
        'fragment_size_p90_um': float(np.percentile(sizes, 90)),
        'fragment_size_max_um': float(sizes.max()),
        'fragment_length_sum_mm': float(sizes.sum()/1000),
        'small_fragments_less_5_dx': int((sizes < 5*DX_UM).sum()),
        'small_fragments_less_10_dx': int((sizes < 10*DX_UM).sum()),
        'final_kinetic_mJ': float(e.kinetic_energy_mJ.iloc[-1]),
        'final_elastic_mJ': float(e.elastic_energy_mJ.iloc[-1]),
        'final_reversible_cohesive_mJ': float(e.reversible_cohesive_energy_mJ.iloc[-1]),
        'final_fracture_mJ': float(e.fracture_energy_mJ.iloc[-1]),
        'final_contact_mJ': float(e.contact_energy_mJ.iloc[-1]),
        'max_abs_contact_mJ': float(e.contact_energy_mJ.abs().max()),
        'final_external_work_mJ': w*1e3,
        'total_energy_change_first_saved_mJ': float(e.d_total_energy_mJ.iloc[-1]),
        'final_solver_residual_mJ': r,
        'max_abs_solver_residual_mJ': float(e.solver_residual_mJ.abs().max()),
        'final_residual_per_external_work_pct': abs(r/(w*1e3))*100 if abs(w)>1e-15 else np.nan,
        'final_left_reaction_N': float(e.reaction_left.iloc[-1]),
        'final_right_reaction_N': float(e.reaction_right.iloc[-1]),
        'max_avg_stress_MPa': float(e.average_stress.max()*1e-6),
    }


def fig_finish(fig, target: Path):
    fig.tight_layout()
    fig.savefig(target, dpi=175, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('data/CZM/independent_highres_1e5'))
    ap.add_argument('--out', type=Path, default=Path('figures/czm_highres_independent_1e5'))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    records = {}
    for label, (mode, job) in CASES.items():
        path = args.root / mode / f'N_{N}' / 'rate_1e5' / f'job_{job}'
        e, hist, final, info = read_case(path)
        records[label] = (e, hist, final, info)
        final.to_csv(out / f'final_fragments_{mode}.csv', index=False)
        print(f'{label}: {path}; final fragment rows: {len(final)}; saved energy rows: {len(e)}')

    hashes = {label: data[3].get('material_field_sha256') for label, data in records.items()}
    print('Material field hashes:', hashes)
    if any(not hash_ for hash_ in hashes.values()):
        print('WARNING: Missing material-field hash; compare material_field_used.dat manually.')
    elif len(set(hashes.values())) != 1:
        print('WARNING: The two cases DID NOT use identical material fields.')
    else:
        print('[OK] The two cases have identical material-field hashes.')
    for key in ('number_elements','strain_rate','max_time','time_step_factor','dump_freq','bar_length'):
        values = {label: rec[3].get(key) for label,rec in records.items()}
        if len(set(values.values())) != 1:
            print(f'WARNING: Input mismatch {key}: {values}')

    summary = pd.DataFrame({label: stats(e, f) for label,(e,_,f,_) in records.items()}).T
    summary.index.name = 'mode'
    summary.to_csv(out/'comparison_summary.csv')
    formatter = {c:lambda x: f'{x:.7g}' for c in summary.columns if c not in {'saved_rows','final_fragments','small_fragments_less_5_dx','small_fragments_less_10_dx'}}
    report = ('HIGH-RESOLUTION CZM: CONTACT VERSUS NO CONTACT\n'
              'Independent material field, N=10000, 1e5/s, 0.5 us, dt factor 0.05\n'
              'Energies in mJ; fragment sizes in um; h = 0.5 um\n'
              'Solver residual sign convention: (Etotal-Einitial)-W = -energy_error\n\n'
              + summary.T.to_string(float_format=lambda x:f'{x: .7g}') + '\n')

    # Comparison at fixed physical times, not fixed row indices.
    checkpoints = []
    for label,(e,_,_,_) in records.items():
        for t_us in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
            row = e.iloc[(e.time_us-t_us).abs().argmin()]
            checkpoints.append({
                'mode':label, 'requested_time_us':t_us, 'actual_time_us':float(row.time_us),
                'num_fragments':int(row.num_fragments),
                'kinetic_change_mJ':float(row.d_kinetic_energy_mJ),
                'elastic_change_mJ':float(row.d_elastic_energy_mJ),
                'reversible_cohesive_mJ':float(row.reversible_cohesive_energy_mJ),
                'fracture_mJ':float(row.fracture_energy_mJ),
                'contact_mJ':float(row.contact_energy_mJ),
                'work_change_mJ':float(row.d_external_work_mJ),
                'solver_residual_mJ':float(row.solver_residual_mJ),
            })
    chk = pd.DataFrame(checkpoints)
    chk.to_csv(out/'energy_checkpoints.csv',index=False)
    report += '\nENERGY AND FRAGMENTATION CHECKPOINTS\n' + chk.to_string(index=False,float_format=lambda x:f'{x: .6g}') + '\n'
    (out/'comparison_report.txt').write_text(report)
    print('\n' + report)

    # Energy changes, one chart per simulation, from first saved state.
    for label,(e,_,_,_) in records.items():
        fig, ax = plt.subplots(figsize=(11, 5.8))
        for key, friendly in ENERGIES.items():
            ax.plot(e.time_us, e['d_'+key+'_mJ'], label='Δ '+friendly)
        ax.plot(e.time_us, e.d_external_work_mJ, ls='--', label='Δ External work')
        ax.plot(e.time_us, e.d_total_energy_mJ, lw=2, label='Δ Total energy')
        ax.set(xlabel='Time (µs)', ylabel='Change since first saved state (mJ)', title=f'CZM energy components — {label}')
        ax.grid(alpha=.25)
        ax.legend(ncol=2)
        fig_finish(fig, out/f'energy_changes_{CASES[label][0]}.png')

    # Direct energy comparison (cumulative fracture, reversible, contact).
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for label,(e,_,_,_) in records.items():
        for ax,col,title in zip(axes, ['fracture_energy_mJ','reversible_cohesive_energy_mJ','contact_energy_mJ'],
                                ['Dissipated fracture energy','Reversible cohesive energy','Stored contact energy']):
            ax.plot(e.time_us,e[col],label=label)
            ax.set_ylabel('Energy (mJ)')
            ax.set_title(title)
            ax.grid(alpha=.25)
    axes[-1].set_xlabel('Time (µs)')
    axes[0].legend()
    fig_finish(fig,out/'fracture_cohesive_contact_energy.png')

    # Energy balance: solver-referenced residual and work compared to total energy changes.
    fig,axes = plt.subplots(2,1,figsize=(10,8),sharex=True)
    for label,(e,_,_,_) in records.items():
        axes[0].plot(e.time_us,e.solver_residual_mJ,label=label)
        axes[1].plot(e.time_us,e.d_total_energy_mJ,label=f'{label}: ΔEtotal')
        axes[1].plot(e.time_us,e.d_external_work_mJ,ls='--',label=f'{label}: ΔW')
    axes[0].axhline(0,lw=.8,color='black')
    axes[0].set(ylabel='Residual (mJ)',title='Energy balance: ΔE − W (solver-reference)')
    axes[1].set(xlabel='Time (µs)',ylabel='Energy change (mJ)',title='Total energy change versus external work (first-saved baseline)')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig_finish(fig,out/'energy_balance.png')

    # Fragment number evolution (individual changes and stabilisation).
    fig,ax=plt.subplots(figsize=(11,5))
    for label,(e,_,_,_) in records.items():
        ax.step(e.time_us,e.num_fragments,where='post',label=label)
    ax.set(xlabel='Time (µs)',ylabel='Number of fragments',title='Fragmentation chronology')
    ax.grid(alpha=.25)
    ax.legend()
    fig_finish(fig,out/'fragment_count.png')

    # Final fragment size histograms and empirical cumulative distributions.
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    sizes_all=np.concatenate([r[2].size_um.to_numpy() for r in records.values()])
    upper=float(np.max(sizes_all))
    if upper <= 0: raise ValueError('Non-positive fragment sizes')
    bins=np.linspace(0,upper*1.005, min(55,max(12,round(np.sqrt(len(sizes_all))*1.5))))
    for label,(_,_,f,_) in records.items():
        sizes=f.size_um.to_numpy()
        axes[0].hist(sizes,bins=bins,alpha=.5,label=f'{label} (N={len(sizes)})')
        sorted_sizes=np.sort(sizes)
        axes[1].step(sorted_sizes,np.arange(1,len(sizes)+1)/len(sizes),where='post',label=label)
    axes[0].set(xlabel='Final fragment length (µm)',ylabel='Number of fragments',title='Final length histogram')
    axes[1].set(xlabel='Final fragment length (µm)',ylabel='Cumulative fraction',title='Final length ECDF')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig_finish(fig,out/'fragment_size_distribution.png')

    # Positions, sizes and velocities by final fragment centre.
    fig, axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for label,(_,_,f,_) in records.items():
        x=f.centre_mm.to_numpy()
        axes[0].scatter(x,f.size_um,s=13,alpha=.65,label=label)
        axes[1].scatter(x,f.mean_velocity,s=13,alpha=.65,label=label)
    axes[0].set(ylabel='Final fragment length (µm)',title='Fragment size by reported centre position')
    axes[1].set(xlabel='Reported fragment centre position (mm)',ylabel='Mean fragment velocity (m/s)',title='Final fragment velocities')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig_finish(fig,out/'fragment_positions_velocities.png')

    # Reactions and average bulk stress.
    fig, axes=plt.subplots(3,1,figsize=(10,10),sharex=True)
    for label,(e,_,_,_) in records.items():
        axes[0].plot(e.time_us,e.reaction_left,label=label)
        axes[1].plot(e.time_us,e.reaction_right,label=label)
        axes[2].plot(e.time_us,e.average_stress*1e-6,label=label)
    axes[0].set(ylabel='Reaction (N)',title='Left boundary reaction')
    axes[1].set(ylabel='Reaction (N)',title='Right boundary reaction')
    axes[2].set(xlabel='Time (µs)',ylabel='Mean axial stress (MPa)',title='Mean axial stress')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig_finish(fig,out/'boundary_reactions_stress.png')

    # Cross-compare through interpolation on the same time grid, for numerical differences.
    no=records['No contact'][0]
    co=records['Contact'][0]
    t=np.linspace(max(no.time_us.min(),co.time_us.min()),min(no.time_us.max(),co.time_us.max()),1001)
    differences=pd.DataFrame({'time_us':t})
    for col in ('num_fragments','fracture_energy_mJ','contact_energy_mJ',
                'reversible_cohesive_energy_mJ','solver_residual_mJ','external_work_mJ',
                'reaction_left','reaction_right'):
        diff=np.interp(t,co.time_us,co[col])-np.interp(t,no.time_us,no[col])
        differences[f'contact_minus_no_contact_{col}']=diff
    differences.to_csv(out/'difference_histories.csv',index=False)
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
    for ax,c,title in zip(axes,('fracture_energy_mJ','num_fragments','solver_residual_mJ'),
                           ('Fracture-energy difference','Fragment-count difference','Energy-balance-residual difference')):
        ax.plot(t,differences['contact_minus_no_contact_'+c])
        ax.axhline(0, color='black',lw=.8)
        ax.set(ylabel=('Count' if c=='num_fragments' else 'mJ'),title=title+' (contact − no contact)')
        ax.grid(alpha=.25)
    axes[-1].set_xlabel('Time (µs)')
    fig_finish(fig,out/'contact_minus_no_contact.png')

    # Important caution: observed fragment count is a mesh/fracture-manager definition.
    print('\nAll plots and CSVs saved to:',out.resolve())
    print('Note: contact under predominantly tensile loading may be inactive; check contact energy and plot differences.')
    print('Note: fragment sizes are the CZM FragmentManager element-count lengths (not a fitted distribution).')

if __name__=='__main__':
    main()
