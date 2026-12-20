"""shim_lib.py LATTICE_L [identity]: builds a throw-away module directory that makes the class-A dictionary (ws8bf_lib.py) and propagator (ws8pb_lib.py) kernels of ansatz/code/wsloop8
run at any L (they import ppsum8lib / ws8lib, which are 8x8 only).  The two kernel files are copied unchanged except for the ws8lib import comment; ppsum8lib is replaced by a module with the same names
for L x L from anat_lib.Lat, with the image set = identity (unprojected state) or the full projection.  Returns the directory; put it first on sys.path BEFORE importing ws8bf_lib / ws8pb_lib."""
import os, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); W8 = os.path.join(HERE, '..', 'wsloop8'); AN = os.path.join(HERE, '..', 'anatomy')
def make(L, identity, d):
    os.makedirs(d, exist_ok=True)
    for fn in ('ws8bf_lib.py', 'ws8pb_lib.py'): shutil.copy(os.path.join(W8, fn), os.path.join(d, fn))
    open(os.path.join(d, 'ws8lib.py'), 'w').write("def log(*a): print(*a, flush=True)\n")
    open(os.path.join(d, 'ppsum8lib.py'), 'w').write(f"""import sys
sys.path.insert(0, {AN!r})
import numpy as np
from anat_lib import Lat, _decode, _gj_inv, unpack as _unp
L = {L}; N = {L * L}; n = N // 2
_lat = Lat(L)
if {identity!r}:
    IMG = np.arange(N, dtype=np.int64)[None, :]; FL = np.ones(1, np.int64)
else:
    IMG = _lat.IMG; FL = _lat.FL
NG = len(IMG); BI = _lat.BI; BJ = _lat.BJ; JB = _lat.JB; IU = _lat.IU; JU = _lat.JU
def unpack(w): return _unp(w, N)
""")
    return d
