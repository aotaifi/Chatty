"""s1_check_orig.py: reference values from the ORIGINAL (arm-B) code: run with cwd/PYTHONPATH = headline_p1/code (grade_hl.py sha 93e53a05, gfmc_b2.py sha f768e05b), writes NPZ of configs -> (lnB, E_L complex, rate, d_FN, last_lb, per-walker GFMC E_L = d_FN - rate.sum).
usage: s1_check_orig.py CONFIGS.npy OUT.npz"""
import sys, os, numpy as np
HERE = os.path.abspath(sys.argv[0]); orig = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/headline_p1/code'
sys.path.insert(0, orig)
import grade_hl as GH
assert GH.__file__.startswith(orig), GH.__file__
g, info = GH.build_guide('B0', 32)
X = np.load(sys.argv[1]).astype(np.int8)
l, E = g.amp(X.astype(np.float64))
rate, d = g.rows(X)
np.savez(sys.argv[2], lnB=l, EL_c=E, rate=rate, dFN=d, last_lb=g.last_lb, EL_walker=d - rate.sum(1), grade_hl_file=GH.__file__)
print('orig done', X.shape, GH.__file__)
