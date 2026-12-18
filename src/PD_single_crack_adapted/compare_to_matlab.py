#!/usr/bin/env python3
"""Compare adapted PD against already validated MATLAB reference."""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
if len(sys.argv)!=3:
    raise SystemExit('Usage: python compare_to_matlab.py <adapted_results.out> <fixedleft_free_matlab.csv>')
p = Path(sys.argv[1]); columns = p.open().readline().lstrip('#').split()
a = pd.read_csv(p, sep=r'\s+', comment='#', names=columns)
d = Path(sys.argv[1]).parent/'pd_diagnostics.out'
with d.open() as f: diag_columns = f.readline().lstrip('#').split()
diag = pd.read_csv(d, sep=r'\s+', comment='#', names=diag_columns)
a = a.merge(diag[['step','raw_num_fragments']],on='step',validate='one_to_one')
m = pd.read_csv(sys.argv[2])
# Production PD results.out labels physical-domain elastic energy, whereas MATLAB
# reports the complete bond energy. Reconstruct the latter from total energy.
a['elastic_energy_full'] = a['total_energy'] - a['kinetic_energy'] - a['fracture_energy']
keys=['kinetic_energy','elastic_energy','fracture_energy','external_work']
fig, axes=plt.subplots(2,2,figsize=(11,8),sharex=True)
for ax,key in zip(axes.flat,keys):
    x=a.time.to_numpy(); y=a['elastic_energy_full' if key=='elastic_energy' else key].to_numpy();
    ax.plot(x*1e6,y,label='Adapted PD');ax.plot(m.time*1e6,m[key],'--',label='MATLAB');
    target=np.interp(x,m.time,m[key]); err=np.max(np.abs(y-target));scale=max(np.max(np.abs(target)),1e-30)
    print(f'{key}: max absolute difference = {err:.5g} J; relative to MATLAB peak = {err/scale:.4g}')
    ax.set(xlabel='Time (µs)',ylabel='Energy (J)',title=key);ax.legend();ax.grid(alpha=.3)
print('Final raw fragments: adapted=',int(a.raw_num_fragments.iloc[-1]),'MATLAB=',int(m.raw_num_fragments.iloc[-1]))
plt.tight_layout();plt.show()
