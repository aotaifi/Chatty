#!/usr/bin/env python3
"""tol2_start.py LAMBDA OUTFILE : c6_tol2 fallback start ln A = LAMBDA * chi_0 (chi_0 = ref2hop/NNx/x1/x1fit/tables/t_R.npy, md5 4db4075d)."""
import sys, os, hashlib
sys.dont_write_bytecode = True
import numpy as np
lam = float(sys.argv[1]); out = sys.argv[2]; os.makedirs(os.path.dirname(out), exist_ok=True)
P = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
assert hashlib.md5(open(P, 'rb').read()).hexdigest() == '4db4075d9b02720ca464b4fc3628c15e'
np.save(out + '.tmp.npy', lam * np.load(P).astype(np.float64)); os.replace(out + '.tmp.npy', out); print('wrote', out, 'lambda', lam)
