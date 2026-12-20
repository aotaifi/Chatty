"""bench6.py: timing probe at 6x6 (workstation th-ws-7010m51, 8 threads, 1024 random orbit reps of the T x flip sector): class-A dictionary (ws8bf_lib), plain propagator curvature columns (ws8pb_lib), anat_lib.valjac_full.
Run once from a scratch dir whose shim/ held ppsum8lib.py (L=6, full projection) and ws8lib.py; shim_lib.make(6, False, dir) builds the same.  Output: runs/j1j2/exact_tables/bench6/bench6.stdout"""
import sys, time, numpy as np
sys.path.insert(0, '/scratch/a/A.Otaifi/tmp/claude-29196/-project-theorie-a-A-Otaifi/1e0f5e87-e526-423d-8d2a-3bae72134ed9/scratchpad/bench/shim')
import numba as nb
import ppsum8lib as S, ws8bf_lib as B, ws8pb_lib as P
import anat_lib as A
f = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/f_base.npy')
R = np.load('/scratch/a/A.Otaifi/symK_6x6_data/R.npy', mmap_mode='r')
rng = np.random.default_rng(1); idx = np.sort(rng.choice(len(R), 1024, replace=False)); codes = np.ascontiguousarray(R[idx]).astype(np.uint64)
print('threads', nb.get_num_threads())
tab = B.build_tables(); print('nT', tab['nT'], 'nD4', tab['nD4'], 'items', int(tab['nit'].sum()), 'max nit', int(tab['nit'].max()))
B.dict_cols(f, codes[:16], tab)   # compile
t = time.time(); v, C, ns = B.dict_cols(f, codes, tab); td = time.time() - t; print('dict', td, 's for', len(codes), 'rows ->', td * nb.get_num_threads() / len(codes), 'core-s/row')
sp = P.specs(us_plain=(0.5, 1.0, 2.0, 4.0), us_env=())
P.prop_cols(f, codes[:16], sp)
t = time.time(); v2, C2, C1, ns = P.prop_cols(f, codes[:256], sp); tp = time.time() - t; print('prop4', tp, 's for 256 rows ->', tp * nb.get_num_threads() / 256, 'core-s/row')
lat = A.Lat(6); A.valjac_full(f, codes[:16], lat.IMG, lat.FL)
t = time.time(); vv, jj = A.valjac_full(f, codes, lat.IMG, lat.FL); tj = time.time() - t; print('valjac_full', tj, 's ->', tj * nb.get_num_threads() / len(codes), 'core-s/row')
print('val agree', np.abs(vv - v).max() / np.abs(v).max())
