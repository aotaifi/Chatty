#!/usr/bin/env python3
"""k5_chain.py <s3_grade.py arguments> : FN-GFMC chain (same walker code / records as s3_grade, k4_chain) with the K5 table guide chi(f, b1, b2).
env K5_B1, K5_B2, K5_E1, K5_E2 (strengths and the split of E_4), K5_F = npz with key 'f' (default: the base --params f = psi_3), K5_GC, K5_WCHUNK."""
import os, sys
SNAP = os.environ.get('WS_SNAP', '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap'); sys.path.insert(0, os.path.join(SNAP, 'ansatz')); os.environ.setdefault('GFMC_M1_CODE', os.path.join(SNAP, 'm1')); sys.path.insert(1, os.environ['GFMC_M1_CODE'])
sys.path.insert(2, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import s3_grade as G, s3_lib as L, k5lib as K
def make_guide(kind, base, wchunk=64, **kw):
    p = os.environ.get('K5_F') or base.params_path; f = np.array(np.load(p)['f'], float)
    g = K.K5Guide(f, 8, 'full', b1=float(os.environ['K5_B1']), b2=float(os.environ['K5_B2']), E1=float(os.environ['K5_E1']), E2=float(os.environ['K5_E2']), mode='t', wchunk=int(os.environ.get('K5_WCHUNK', wchunk)), gc=int(os.environ.get('K5_GC', 8)))
    info = dict(kind='K5_t', **base.info(), k5_b1=g.b1, k5_b2=g.b2, k5_E1=g.E1, k5_E2=g.E2, k5_f=p, k5_arm=os.environ.get('K5_ARM', '')); return g, info
L.make_guide = make_guide
if __name__ == '__main__': G.main()
