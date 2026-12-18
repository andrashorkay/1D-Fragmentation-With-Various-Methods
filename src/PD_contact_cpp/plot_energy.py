"""Compare output files from both C++ contact variants. Usage:
python src/PD_contact_cpp/plot_energy.py ref/results.out field/results.out
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True)
for name in sys.argv[1:]:
    path=Path(name)
    with path.open() as file:cols=file.readline().split()[1:]
    data=np.loadtxt(path,comments='#');d={k:data[:,i] for i,k in enumerate(cols)}
    t=d['time']*1e6;title=path.parent.name
    axs[0,0].plot(t,(d['total_energy']-d['total_energy'][0])*1e3,label=title)
    axs[0,1].plot(t,d['fracture_energy']*1e3,label=title)
    axs[1,0].plot(t,d['energy_balance_residual']*1e3,label=title)
    axs[1,1].plot(t,d['raw_num_fragments'],label=title)
for ax,title,y in zip(axs.flat,['Total-energy change','Fracture energy','Energy-balance residual','Raw fragment count'],['mJ','mJ','mJ','fragments']):
    ax.set_title(title);ax.set_ylabel(y);ax.set_xlabel('Time (µs)');ax.grid(alpha=.2);ax.legend()
plt.tight_layout();plt.show()
