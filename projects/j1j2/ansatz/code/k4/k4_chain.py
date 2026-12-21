#!/usr/bin/env python3
"""k4_chain.py <s3_grade.py arguments> : FN-GFMC chain (same walker code / records as s3_grade) with the K4 table guide.  env K4_MODE = p0 | t (default t), K4_ALPHA, K4_E (from consts json), K4_GC, K4_WCHUNK."""
import os, sys, types
SNAP = os.environ.get('WS_SNAP', '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap'); sys.path.insert(0, os.path.join(SNAP, 'ansatz')); os.environ.setdefault('GFMC_M1_CODE', os.path.join(SNAP, 'm1')); sys.path.insert(1, os.environ['GFMC_M1_CODE'])
sys.path.insert(2, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import s3_grade as G, s3_lib as L, k4lib as K
def make_guide(kind, base, wchunk=64, **kw):
    mode = os.environ.get('K4_MODE', 't'); f = np.array(np.load(base.params_path)['f'], float); f = 0.5 * (f + f.T)
    al = float(os.environ['K4_ALPHA']) if 'K4_ALPHA' in os.environ else base.alpha
    g = K.K4Guide(f, 8, 'full', alpha=al, E=base.E, mode=mode, wchunk=int(os.environ.get('K4_WCHUNK', wchunk)), gc=int(os.environ.get('K4_GC', 8)))
    info = dict(kind='K4_' + mode, **base.info(), k4_wchunk=g.wchunk, k4_gc=g.gc, k4_alpha_used=al, k4_arm=os.environ.get('K4_ARM', '')); return g, info
L.make_guide = make_guide
if __name__ == '__main__': G.main()
