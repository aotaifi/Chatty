#!/usr/bin/env python3
"""k5_chain_fast.py <s3_grade.py arguments>: k5/k5_chain.py with the audit's drop-in guide K5Fast(sym=True, bucket=True) (det4 once per unordered pair, tail calls padded to 8/16/32/64).
Same env (K5_B1, K5_B2, K5_E1, K5_E2, K5_F, K5_GC, K5_WCHUNK) and outputs as k5_chain.py.  Fixed-seed check (effaudit 2026-12-23, prof_k5.py chain, 4 blocks, seed 3101, A40 and H100):
walker configurations identical every block, E_mix within 2.1e-13 relative of k5_chain.py.  K5_FAST_SYM=0 / K5_FAST_BUCKET=0 switch either part off."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'k5'))
import numpy as np
import k5_chain as KC          # sets up sys.path exactly as production
import k5fast as KF


def make_guide(kind, base, wchunk=64, **kw):
    p = os.environ.get('K5_F') or base.params_path; f = np.array(np.load(p)['f'], float)
    g = KF.K5Fast(f, 8, 'full', b1=float(os.environ['K5_B1']), b2=float(os.environ['K5_B2']), E1=float(os.environ['K5_E1']), E2=float(os.environ['K5_E2']), mode='t',
                  wchunk=int(os.environ.get('K5_WCHUNK', wchunk)), gc=int(os.environ.get('K5_GC', 8)), sym=os.environ.get('K5_FAST_SYM', '1') == '1', bucket=os.environ.get('K5_FAST_BUCKET', '1') == '1')
    info = dict(kind='K5_t_fast', **base.info(), k5_b1=g.b1, k5_b2=g.b2, k5_E1=g.E1, k5_E2=g.E2, k5_f=p, k5_arm=os.environ.get('K5_ARM', ''), k5_sym=g.sym, k5_bucket=g.bucket); return g, info


KC.L.make_guide = make_guide
if __name__ == '__main__': KC.G.main()
