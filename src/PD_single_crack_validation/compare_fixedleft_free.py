#!/usr/bin/env python3
"""Compare C++/MATLAB controlled single-crack results; run on laptop."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if len(sys.argv)!=3:
    raise SystemExit('usage: python compare_fixedleft_free.py <cxx/results.out> <matlab/fixedleft_free_matlab.csv>')
cxx = pd.read_csv(sys.argv[1],sep=r"\s+",comment="#",names=open(sys.argv[1]).readline().lstrip("#").split())
mat = pd.read_csv(sys.argv[2])
fields = ['kinetic_energy','elastic_energy','fracture_energy','external_work']
print('Final raw fragments: C++',int(cxx.raw_num_fragments.iloc[-1]),'MATLAB',int(mat.raw_num_fragments.iloc[-1]))
fig, axes = plt.subplots(2,2,figsize=(12,8),sharex=True)
for ax,key in zip(axes.flat,fields):
    ax.plot(cxx.time*1e6,cxx[key],label='C++')
    ax.plot(mat.time*1e6,mat[key],'--',label='MATLAB')
    ax.set_title(key);ax.set_xlabel('Time (µs)');ax.set_ylabel('Energy (J)');ax.legend();ax.grid(alpha=.2)
    ref=np.interp(cxx.time.to_numpy(),mat.time.to_numpy(),mat[key].to_numpy())
    maxdiff=np.max(np.abs(cxx[key].to_numpy()-ref))
    scale=max(np.max(np.abs(ref)),1e-30)
    print(f'{key}: max abs difference {maxdiff:.5e} J; peak relative {maxdiff/scale:.3e}')
plt.tight_layout();plt.show()
