#!/usr/bin/env python3
"""Readable diagnostics for late-stage peridynamic fragmentation.

Run from the project root, after installing PD_visualisation_complete_package.zip:

    python PD_focused_diagnostics.py --project . --since-us 1.0

Uses existing saved simulation outputs; no PD simulations are rerun.
The PP event maps show only FULLY BROKEN bonds and explicitly hide zero-count bins.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from pd_visualisation.io import (
    DEFAULT_RELATIVE_PATHS, LABELS, read_metadata, read_table,
    snapshot_files, select_files, point_frame
)

EVENT_COLS = [
    'step','time','bond_id','i','j','x_i','x_j','x_mid','length',
    'event','stretch','max_stretch','health','s_elastic','s_break','dissipated_increment'
]


def events_for_case(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read P-P fully broken events only, using streaming chunks."""
    meta = read_metadata(folder)
    num_points = int(meta['num_points'])
    times, xs = [], []
    source = folder / 'bond_events.out'
    for chunk in pd.read_csv(
        source, sep=r'\s+', comment='#', header=None, names=EVENT_COLS,
        usecols=['time', 'i', 'j', 'x_mid', 'event'], chunksize=180_000
    ):
        good = (
            chunk['event'].eq('fully_broken') &
            chunk['i'].ge(0) & chunk['i'].lt(num_points) &
            chunk['j'].ge(0) & chunk['j'].lt(num_points)
        )
        if good.any():
            subset = chunk.loc[good]
            times.append(subset['time'].to_numpy(float)*1e6)
            xs.append(subset['x_mid'].to_numpy(float)*1e3)
    if not times:
        return np.array([], dtype=float), np.array([], dtype=float)
    return np.concatenate(times), np.concatenate(xs)


def save(fig, output: Path):
    fig.savefig(output, dpi=185, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {output}')


def plot_event_rates(data, out: Path, since: float, final: float):
    # Coarse time bins after the initial fracture burst.
    for lo, hi, filename, width in [
        (0., min(1.,final), 'pp_failure_rate_initial.png', .01),
        (since, final, 'pp_failure_rate_late.png', .05),
    ]:
        if hi <= lo: continue
        edges = np.linspace(lo, hi, max(2, int(np.ceil((hi-lo)/width)))+1)
        fig, ax = plt.subplots(figsize=(10,4.6), constrained_layout=True)
        for name, entry in data.items():
            values = entry['time']
            hist, _ = np.histogram(values, bins=edges)
            ax.step(edges[:-1], hist, where='post', lw=1.45,
                    label=LABELS.get(name,name))
        ax.set(xlabel='Time (µs)', ylabel='New fully broken P–P bonds per time bin',
               title=f'New P–P bond failures, {lo:g}–{hi:g} µs')
        ax.grid(alpha=.2); ax.legend(loc='upper right', fontsize=9)
        save(fig, out/filename)


def plot_spatial_late(data, out: Path, since: float, final: float, Lmm: float):
    edges = np.linspace(-Lmm/2, Lmm/2, 121)
    fig, ax = plt.subplots(figsize=(10,4.8), constrained_layout=True)
    for name, entry in data.items():
        mask = (entry['time']>=since) & (entry['time']<=final)
        counts,_ = np.histogram(entry['x'][mask], bins=edges)
        ax.stairs(counts,edges, lw=1.5,label=f"{LABELS.get(name,name)} (n={mask.sum():,})")
    ax.set(xlabel='Reference bond midpoint (mm)',
           ylabel='Fully broken P–P bonds per spatial bin',
           title=f'Locations of new bond failures after {since:g} µs')
    for x in (-Lmm/2+.25, Lmm/2-.25):
        ax.axvline(x, ls=':', color='0.55', lw=1)
    ax.text(.01,.98,'Dotted lines: last 0.25 mm of each end',
            transform=ax.transAxes, va='top',fontsize=9)
    ax.grid(alpha=.2); ax.legend(loc='upper right',fontsize=9)
    save(fig, out/'pp_failure_positions_late.png')


def plot_spacetime_late(data, out: Path, since: float, final: float, Lmm: float):
    if final <= since: return
    xedges=np.linspace(-Lmm/2,Lmm/2,125)
    tedges=np.linspace(since,final,85)
    histograms={}
    for name, entry in data.items():
        h,_,_=np.histogram2d(entry['time'],entry['x'],bins=(tedges,xedges))
        histograms[name]=h
    positive=np.concatenate([h[h>0] for h in histograms.values()])
    vmax=max(2.,float(np.percentile(positive,99)) if positive.size else 2.)
    cmap=plt.get_cmap('magma').copy()
    cmap.set_bad('white')
    fig=plt.figure(figsize=(13,5.3), constrained_layout=True)
    gs=fig.add_gridspec(1,len(data)+1,width_ratios=[1]*len(data)+[.035])
    panels=[fig.add_subplot(gs[0,i]) for i in range(len(data))]
    cax=fig.add_subplot(gs[0,-1])
    image=None
    for ax,(name,h) in zip(panels,histograms.items()):
        image=ax.pcolormesh(xedges,tedges,np.ma.masked_where(h==0,h),
                            cmap=cmap,norm=LogNorm(vmin=1,vmax=vmax),shading='auto')
        ax.set(title=f"{LABELS.get(name,name)}\n{int(h.sum()):,} late failures",
               xlabel='Reference bond midpoint (mm)',ylabel='Time (µs)')
        ax.set_xlim(-Lmm/2,Lmm/2)
    if image is not None:
        fig.colorbar(image,cax=cax,label='Fully broken P–P bonds per space–time bin')
    fig.suptitle(f'New fully broken P–P bonds after {since:g} µs\nWhite = no bond failure',fontsize=12)
    save(fig,out/'pp_failure_spacetime_late.png')



def plot_final_fragment_sizes(cases, out: Path):
    """Compare the actual final raw-fragment sizes; flag near-resolution fragments."""
    fig, ax = plt.subplots(figsize=(10,4.8), constrained_layout=True)
    output=[]
    for name,folder in cases.items():
        path=folder/'raw_fragments.out'
        if not path.exists():
            continue
        raw=read_table(path)
        if raw.empty or 'size' not in raw:
            continue
        final_step=raw['step'].max()
        lengths=np.sort(raw.loc[raw['step'].eq(final_step),'size'].to_numpy(float))
        lengths=lengths[lengths>0]
        if len(lengths)==0:
            continue
        mm=lengths*1e3
        dx=float(read_metadata(folder).get('dx',0.))
        output.append({'case':name,'raw_fragments':len(mm),
                       'min_length_mm':float(mm.min()),
                       'median_length_mm':float(np.median(mm)),
                       'under_5dx_count':int((lengths<5*dx).sum()) if dx>0 else -1,
                       'under_10dx_count':int((lengths<10*dx).sum()) if dx>0 else -1})
        ax.step(mm,np.arange(1,len(mm)+1)/len(mm),where='post',
                label=f'{LABELS.get(name,name)} (n={len(mm)})',lw=1.7)
    if output:
        ax.set(xscale='log',xlabel='Final raw-fragment length (mm; log scale)',
               ylabel='Cumulative fraction of fragments',
               title='Are additional MATLAB-style fragments very small?')
        ax.grid(alpha=.2,which='both');ax.legend(fontsize=9)
        save(fig,out/'final_fragment_size_cdf.png')
        pd.DataFrame(output).to_csv(out/'final_fragment_size_summary.csv',index=False)
    else:
        plt.close(fig)


def plot_fragments_reactions(cases, out: Path, since: float, final: float):
    fig,ax=plt.subplots(2,1,figsize=(11,7.2),sharex=True,constrained_layout=True)
    for name,folder in cases.items():
        d=read_table(folder/'pd_diagnostics.out')
        r=read_table(folder/'results.out')
        label=LABELS.get(name,name)
        ax[0].step(d['time']*1e6,d['raw_num_fragments'],where='post',
                   label=label,lw=1.6)
        force=.5*(r['reaction_left'].abs()+r['reaction_right'].abs())
        ax[1].plot(r['time']*1e6,force,label=label,lw=1.1)
    ax[0].set(ylabel='Raw number of fragments',title='Fragmentation after initial failure')
    ax[1].set(xlabel='Time (µs)',ylabel='Mean absolute ghost reaction (N)',
              title='Boundary reaction forces')
    ax[1].set_xlim(since,final)
    for a in ax:
        a.grid(alpha=.2);a.legend(fontsize=9)
    save(fig,out/'fragments_reactions_late.png')


def plot_stress_late(cases, out: Path, since: float, final: float,
                     max_snapshots: int, nx: int):
    frames=[]
    for name,folder in cases.items():
        files=snapshot_files(folder)
        times=[]
        for f in files:
            # Faster than parsing whole file to obtain the time.
            with f.open() as handle:
                handle.readline()
                row=handle.readline().split()
            if len(row)>1:
                t=float(row[1])*1e6
                if since<=t<=final:
                    times.append((f,t))
        if not times: continue
        chosen=select_files([a for a,b in times],max_snapshots)
        xx=[]; tt=[]; arr=[]
        for file in chosen:
            frame=point_frame(file)
            x=np.linspace(float(np.min(frame.x)),float(np.max(frame.x)),nx)
            stress=np.interp(x,frame.x,frame.stress)*1e-6
            xx=x*1e3
            tt.append(frame.time*1e6)
            arr.append(stress)
        frames.append((name,xx,np.asarray(tt),np.stack(arr)))
    if not frames: return
    values=np.concatenate([np.abs(z[np.isfinite(z)]) for _,_,_,z in frames])
    lim=max(1.,float(np.percentile(values,98)))
    fig=plt.figure(figsize=(13,5.0),constrained_layout=True)
    gs=fig.add_gridspec(1,len(frames)+1,width_ratios=[1]*len(frames)+[.035])
    panels=[fig.add_subplot(gs[0,i]) for i in range(len(frames))]
    cax=fig.add_subplot(gs[0,-1]); image=None
    for ax,(name,x,t,z) in zip(panels,frames):
        image=ax.pcolormesh(x,t,z,cmap='coolwarm',vmin=-lim,vmax=lim,shading='auto')
        ax.set(title=LABELS.get(name,name),xlabel='Reference position (mm)',ylabel='Time (µs)')
    fig.colorbar(image,cax=cax,label='Nonlocal PD stress estimate (MPa)')
    fig.suptitle(f'Stress field after {since:g} µs · common 98th-percentile scale',fontsize=12)
    save(fig,out/'stress_spacetime_late.png')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project',type=Path,default=Path('.'))
    p.add_argument('--cases',nargs='+',default=['baseline','matlab'],
                   choices=list(DEFAULT_RELATIVE_PATHS))
    p.add_argument('--since-us',type=float,default=1.)
    p.add_argument('--snapshots',type=int,default=90)
    p.add_argument('--nx',type=int,default=350)
    args=p.parse_args()
    root=args.project.expanduser().resolve()
    out=root/'figures/pd_visualisation/focused'
    out.mkdir(parents=True,exist_ok=True)
    cases={name:root/DEFAULT_RELATIVE_PATHS[name] for name in args.cases}
    for name,folder in cases.items():
        for file in ('results.out','pd_diagnostics.out','bond_events.out'):
            if not (folder/file).is_file():
                p.error(f'Missing {folder/file}')
    end=min(read_table(folder/'results.out')['time'].max()*1e6 for folder in cases.values())
    length_mm=float(read_metadata(next(iter(cases.values())))['length'])*1e3
    if not 0<=args.since_us<end:
        p.error(f'--since-us should be between 0 and {end:g}')
    data={}
    rows=[]
    for name,folder in cases.items():
        times,xs=events_for_case(folder)
        data[name]={'time':times,'x':xs}
        late=(times>=args.since_us)&(times<=end)
        edge=np.abs(xs)>=length_mm/2-.25
        rows.append({'case':name,'fully_broken_pp_all':len(times),
                     'fully_broken_pp_after_cutoff':int(late.sum()),
                     'late_failure_pct':float(100*late.sum()/len(times)) if len(times) else 0.,
                     'late_pp_failures_near_ends':int((late&edge).sum()),
                     'near_end_fraction_of_late_pct':float(100*(late&edge).sum()/late.sum()) if late.any() else 0.})
    stats=pd.DataFrame(rows)
    stats.to_csv(out/'late_failure_summary.csv',index=False)
    print(stats.to_string(index=False,float_format=lambda v:f'{v:.2f}'))
    plot_event_rates(data,out,args.since_us,end)
    plot_spatial_late(data,out,args.since_us,end,length_mm)
    plot_spacetime_late(data,out,args.since_us,end,length_mm)
    plot_fragments_reactions(cases,out,args.since_us,end)
    plot_final_fragment_sizes(cases,out)
    plot_stress_late(cases,out,args.since_us,end,args.snapshots,args.nx)
    print(f'All focused plots saved in {out}')

if __name__=='__main__':
    main()
