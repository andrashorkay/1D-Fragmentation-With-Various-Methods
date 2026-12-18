"""Fast constant-field cross-variant test. Run from any directory:
python src/PD_contact_cpp/tests/smoke_test.py build/pd_contact
"""
from __future__ import annotations
import pathlib
import subprocess
import sys
import tempfile

ROOT=pathlib.Path(__file__).resolve().parents[1]
BUILDDIR=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else pathlib.Path('build/pd_contact').resolve()
with tempfile.TemporaryDirectory(prefix='pd_contact_smoke_') as td:
    td=pathlib.Path(td)
    field=td/'field.dat'
    field.write_text('# x[m] sigma_c[Pa] G_c[J/m^2]\n-0.0025 262e6 50\n0 262e6 50\n0.0025 262e6 50\n')
    for case,exe in [('ref','fragmentation_pd_contact_matlab'),('field','fragmentation_pd_contact_field')]:
        s=(ROOT/'configs'/'smoke_reference.ini').read_text()
        s=s.replace('out.dir = smoke_contact_reference',f'out.dir = {td/case}')
        if case=='field':s+=f'\nmaterial.field_file = {field}\n'
        ini=td/(case+'.ini');ini.write_text(s)
        subprocess.run([str(BUILDDIR/exe),str(ini)],check=True,capture_output=True,text=True)
    def table(path):
        rows=[]
        for line in path.read_text().splitlines():
            if line.startswith('#') or not line.strip():continue
            rows.append([float(v) for v in line.split()])
        return rows
    ref=table(td/'ref'/'results.out');shared=table(td/'field'/'results.out')
    assert len(ref)==len(shared)>2,(len(ref),len(shared))
    err=max(abs(a-b)/max(1.0,abs(a),abs(b)) for x,y in zip(ref,shared) for a,b in zip(x,y))
    print('Homogeneous field-reference maximum scaled difference:',err)
    assert err<1e-9
    print('PASS: both executables give the same mechanics for the same constant field.')
