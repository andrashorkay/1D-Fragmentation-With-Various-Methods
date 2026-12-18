"""Validate a full 60-us bilinear single-crack run against MATLAB's saved .mat.
Requires scipy and numpy; run as:
python src/PD_contact_cpp/tests/validate_matlab_single_crack.py /path/to/results.out
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat

RESULT=Path(sys.argv[1]); ROOT=Path(__file__).resolve().parents[1]
with RESULT.open() as f:keys=f.readline().split()[1:]
r=np.loadtxt(RESULT,comments='#');data={key:r[:,i] for i,key in enumerate(keys)}
a=loadmat(ROOT/'reference_matlab'/'single_crack_results.mat',squeeze_me=True,struct_as_record=False)['sc'][1]
A=float(a.dx)**2
print('MATLAB and C++: bilinear single-crack example')
for name, key, matlab in [('kinetic','kinetic_energy',a.K),('recoverable','elastic_energy',a.U),
                          ('fracture','fracture_energy',a.D),('boundary work','external_work',a.W)]:
    value=data[key][-1]/A;ref=float(matlab[-1]);err=abs(value-ref)/max(1.,abs(ref))
    print(f'{name:<20} MATLAB={ref:16.9g} C++={value:16.9g} relative={err:.3e}')
    assert err<1e-5,(name,err)
print('PASS: all four final energy components reproduce MATLAB.')
