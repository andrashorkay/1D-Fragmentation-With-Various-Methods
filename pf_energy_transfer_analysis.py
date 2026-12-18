#!/usr/bin/env python3
"""Analyse a three-stage Akantu PF energy-transfer diagnostic on the laptop.

Run from ~/Documents/MA3/project:
    python pf_energy_transfer_analysis.py --jobid JOBID

Requires pandas, numpy, matplotlib. Does not access JED.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MJ = 1000.0 / 50.0  # 50 mm2 PF mesh -> equivalent 1 mm2 section


def load_energies(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as f:
        header = next((line for line in f if line.strip()), '')
    if not header.startswith('#'):
        raise ValueError(f'Expected commented column header: {path}')
    names = header.lstrip('#').split()
    e = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=names)
    needed = {'time', 'step', 'total_energy', 'external_work', 'fracture_energy'}
    if (missing := needed - set(e.columns)):
        raise ValueError(f'Missing energy columns {missing}; file has {names}')
    e = e.sort_values('step').drop_duplicates('step').reset_index(drop=True)
    e['t_us'] = e.time * 1e6
    e['R_mJ'] = ((e.total_energy - e.total_energy.iloc[0]) -
                 (e.external_work - e.external_work.iloc[0])) * MJ
    e['G_mJ'] = e.fracture_energy * MJ
    return e


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobid', required=True)
    ap.add_argument('--project', default='.')
    args = ap.parse_args()
    project = Path(args.project).resolve()
    folder = project / f'data/PF/transfer_probe_{args.jobid}'
    p = pd.read_csv(folder/'energy_transfer_probe.csv').sort_values('step').reset_index(drop=True)
    expected = {'step','time_s','K_pre_J','U_pre_J','G_pre_J',
                'K_mech_J','U_mech_J','G_mech_J',
                'K_damage_J','U_damage_J','G_damage_J',
                'left_pre_N','left_mech_N','left_damage_N',
                'right_pre_N','right_mech_N','right_damage_N',
                'R_mech_J','R_damage_J','R_work_shift_J','R_step_post_J',
                'work_mech_J','work_post_J','dE_damage_J'}
    if missing := expected - set(p.columns):
        raise ValueError(f'Missing diagnostic columns: {missing}')
    if not np.array_equal(p.step.to_numpy(dtype=int), np.arange(1, len(p)+1)):
        raise ValueError('Probe has missing/duplicate step records; do not sum as a full history')
    p['t_us'] = p.time_s*1e6

    pieces = {'Mechanical update': 'R_mech_J',
              'Damage update (zero boundary motion)': 'R_damage_J',
              'Reaction-work timing difference': 'R_work_shift_J'}
    for name, col in pieces.items():
        p[col+'_mJ'] = p[col]*MJ
        p['cum_'+col+'_mJ'] = p[col].cumsum()*MJ
    p['R_step_mJ'] = p.R_step_post_J*MJ
    p['R_cum_mJ'] = p.R_step_mJ.cumsum()
    p['dU_damage_mJ'] = (p.U_damage_J - p.U_mech_J)*MJ
    p['dG_damage_mJ'] = (p.G_damage_J - p.G_mech_J)*MJ
    p['dK_damage_mJ'] = (p.K_damage_J - p.K_mech_J)*MJ
    p['dReaction_left_N'] = p.left_damage_N-p.left_mech_N
    p['dReaction_right_N'] = p.right_damage_N-p.right_mech_N

    identity_err = ((p.R_mech_J+p.R_damage_J+p.R_work_shift_J)-p.R_step_post_J).abs().max()*MJ
    e = load_energies(folder/'energies.out')
    old_path = project/'data/PF/localised_lowrate_42632103/energies.out'
    old = load_energies(old_path) if old_path.is_file() else None

    # Compare total per-step probe residual against the saved output, using
    # first saved row as the same zero reference.
    common = e[['step','t_us','R_mJ']].merge(
        p[['step','R_cum_mJ']],on='step',how='inner')
    if common.empty:
        raise ValueError('Cannot align energy history with probe step records')
    common['R_probe_reference_mJ'] = common.R_cum_mJ-common.R_cum_mJ.iloc[0]
    max_self_err = (common.R_probe_reference_mJ-common.R_mJ).abs().max()

    # Baseline comparison is meaningful only if energies match. Baseline is
    # sampled at a different frequency; compare identical solver step IDs.
    old_maxdiff = None
    if old is not None:
        j = old[['step','R_mJ','G_mJ']].merge(e[['step','R_mJ','G_mJ']],on='step',suffixes=('_old','_probe'))
        if len(j)>2:
            old_maxdiff = float((j.R_mJ_old-j.R_mJ_probe).abs().max())
            old_phase_maxdiff = float((j.G_mJ_old-j.G_mJ_probe).abs().max())
        else:
            old_maxdiff = float('nan'); old_phase_maxdiff = float('nan')

    def peak(column):
        ix = p[column].abs().idxmax()
        return float(p.loc[ix,column]),float(p.loc[ix,'t_us'])

    selected = p[(p.t_us>=4.7)&(p.t_us<=7.5)]
    lines = [
        'PF THREE-STAGE ENERGY TRANSFER PROBE — 100 s^-1, 3 localised cracks',
        f'Job: {args.jobid}; reference job: 42632103; {len(p)} recorded solver steps',
        'All energies below are mJ equivalent to a 1 mm2 cross-section (PF /50).',
        'R = (E_after - E_before) - W; +R means recorded energy exceeds work.',
        'Three components: R_total = R_mechanical + R_damage + (W_mechanical - W_postdamage).',
        'The last component is an INTERNAL-FORCE reaction-work estimate difference,',
        'not yet a validated dynamic constraint-reaction correction.',
        '',
        'ACCUMULATED ENERGY-BALANCE CONTRIBUTIONS (through 8 us)',
    ]
    for label,key in pieces.items():
        value = p['cum_'+key+'_mJ'].iloc[-1]
        vmax, tmax = peak(key+'_mJ')
        lines.append(f'{label}: cumulative {value:+.9f} mJ; largest step {vmax:+.9f} mJ at {tmax:.6f} us')
    lines += [
        f'TOTAL: cumulative {p.R_cum_mJ.iloc[-1]:+.9f} mJ',
        f'Max discrepancy in algebraic decomposition: {identity_err:.3e} mJ',
        f'Probe cumulative vs recorded energies.out, first-saved reference: max abs diff {max_self_err:.3e} mJ',
        '',
        'DAMAGE-UPDATE SPECIFIC CHECKS',
        f'Accumulated elastic-energy change during damage updates: {p.dU_damage_mJ.sum():+.9f} mJ',
        f'Accumulated phase-energy change during damage updates: {p.dG_damage_mJ.sum():+.9f} mJ',
        f'Accumulated kinetic-energy change during damage updates: {p.dK_damage_mJ.sum():+.9f} mJ',
        f'Peak |boundary reaction change across damage update|, left: {p.dReaction_left_N.abs().max():.7g} N',
        f'Peak |boundary reaction change across damage update|, right: {p.dReaction_right_N.abs().max():.7g} N',
        f'Damage event rows (4.7–7.5 us): {len(selected)}',
        f'Final energy residual from saved energies.out (first-saved reference): {e.R_mJ.iloc[-1]:+.9f} mJ',
    ]
    if old_maxdiff is not None:
        lines += ['', 'CONTROL: COMPARE WITH UNSPLIT COUPLER BASELINE',
                  f'Max |energy residual difference| at identical saved steps: {old_maxdiff:.6e} mJ',
                  f'Max |phase energy difference| at identical saved steps: {old_phase_maxdiff:.6e} mJ',
                  'A non-negligible difference means instrumentation or splitting changed the trajectory; interpret cautiously.']
    else:
        lines += ['', 'Baseline 42632103 not downloaded; direct trajectory verification unavailable.']
    lines += ['', 'PHYSICAL INTERPRETATION',
              'The damage substep has no prescribed displacement increment, so its energy change',
              'directly measures the discrete elastic + fracture-energy transfer at fixed kinematic state.',
              'It is not sufficient by itself to identify a bug; check the full residual decomposition.']
    report='\n'.join(lines)+'\n'
    output=project/'figures'/f'pf_energy_transfer_{args.jobid}'
    output.mkdir(parents=True,exist_ok=True)
    (output/'transfer_report.txt').write_text(report)
    p.to_csv(output/'transfer_step_details.csv',index=False)
    print(report)

    fig, axs=plt.subplots(2,1,figsize=(11,9),sharex=True)
    for label,key in pieces.items():
        axs[0].plot(p.t_us,p[key+'_mJ'],label=label,lw=1)
        axs[1].plot(p.t_us,p['cum_'+key+'_mJ'],label=label,lw=1)
    axs[0].plot(p.t_us,p.R_step_mJ,label='Total per step',lw=1.5,ls='--')
    axs[1].plot(p.t_us,p.R_cum_mJ,label='Total cumulative',lw=1.5,ls='--')
    axs[0].set(ylabel='Energy-balance contribution per step (mJ)',title='Which substep generates the residual?')
    axs[1].set(xlabel='Time (µs)',ylabel='Accumulated contribution (mJ)')
    for ax in axs:
        ax.axhline(0,color='black',lw=.7)
        ax.axvspan(5.3,7.0,alpha=.06,color='grey')
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'transfer_decomposition.png',dpi=180);plt.close(fig)

    fig, axs=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for col,label in [('dU_damage_mJ','Elastic energy'),('dG_damage_mJ','AT1 phase-field energy'),('dK_damage_mJ','Kinetic energy')]:
        axs[0].plot(p.t_us,p[col],label=label)
    axs[1].plot(p.t_us,p.dReaction_left_N,label='Left reaction: after − before damage')
    axs[1].plot(p.t_us,p.dReaction_right_N,label='Right reaction: after − before damage')
    axs[0].set(ylabel='Damage-substep energy change (mJ)',title='Damage update at fixed mechanical state')
    axs[1].set(xlabel='Time (µs)',ylabel='Reaction change (N)')
    for ax in axs:
        ax.axhline(0,color='black',lw=.7)
        ax.set_xlim(4.5,7.5)
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'damage_update_zoom.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(11,4.5))
    ax.plot(e.t_us,e.R_mJ,label='Instrumented run (saved output)')
    ax.plot(common.t_us,common.R_probe_reference_mJ,'--',label='Summed substeps')
    if old is not None:
        ax.plot(old.t_us,old.R_mJ,':',label='Baseline coupled solve')
    ax.set(xlabel='Time (µs)',ylabel='Residual (mJ)',title='Reconstructed versus recorded energy balance')
    ax.axhline(0,color='black',lw=.7);ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(output/'residual_validation.png',dpi=180);plt.close(fig)
    print(f'Figures and CSV saved in: {output}')

if __name__=='__main__':
    main()
