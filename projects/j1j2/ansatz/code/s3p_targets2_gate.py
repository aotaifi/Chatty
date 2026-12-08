#!/usr/bin/env python3
"""s3p_targets2_gate.py OUTDIR [--selftest]: gate of the round-2 target pass (s3_targets.py, X1 on the 450k subsample; launcher s3p_targets2_pdb.sbatch).
(1) all rows finite (EL, lnpsi_rel, lnBre, f1, T) and rows = progress.json done = meta.json n; (2) guard fallback share (summary.json repaired_share) < 1%; (3) 'S3_TARGETS DONE' in targets.log;
(4) recheck.json: 1024 rows vs the one-swap path, max_rel <= 1e-9.  Prints S3P_TARGETS2_GATE PASS|FAIL.
--selftest: broken cases that must FAIL: one stored EL shifted by 1e-6 relative, a NaN in EL, repaired_share 0.02, DONE line missing."""
import sys, json, numpy as np
D = sys.argv[1]
def check(EL=None, rc=None, summ=None, logtxt=None):
    r = {}; EL = np.load(f'{D}/EL.npy', mmap_mode='r') if EL is None else EL; n = len(EL)
    cols = {c: np.load(f'{D}/{c}.npy', mmap_mode='r') for c in ('lnpsi_rel', 'lnBre', 'f1', 'T')}
    r['rows'] = n; r['done_rows'] = json.load(open(f'{D}/progress.json'))['done']; r['meta_n'] = json.load(open(f'{D}/meta.json'))['n']
    r['n_nonfinite'] = int((~np.isfinite(np.asarray(EL))).sum()) + sum(int((~np.isfinite(np.asarray(v))).sum()) for v in cols.values())
    summ = json.load(open(f'{D}/summary.json')) if summ is None else summ; r['repaired_share'] = summ['repaired_share']
    t = open(f'{D}/targets.log').read() if logtxt is None else logtxt; r['done_line'] = 'S3_TARGETS DONE' in t
    rc = json.load(open(f'{D}/recheck.json')) if rc is None else rc; r['recheck_n'] = rc['n']; r['recheck_max_rel'] = rc['max_rel']
    ok = dict(finite=r['n_nonfinite'] == 0 and r['rows'] == r['done_rows'] == r['meta_n'], fallback=r['repaired_share'] < 0.01, done=r['done_line'], recheck=rc['n'] >= 1024 and rc['max_rel'] <= 1e-9 and rc['finite'])
    return r, ok
r, ok = check()
if '--selftest' in sys.argv:
    print('SELFTEST true data:', ok); Z = np.load(f'{D}/recheck_rows.npz'); st = Z['EL_stored'].copy(); st[0] += 1e-6 * max(1.0, abs(st[0]))
    rcb = json.load(open(f'{D}/recheck.json')); rcb['max_rel'] = float(np.max(np.abs(st - Z['EL_oneswap']) / np.maximum(1, np.abs(Z['EL_oneswap']))))
    ELn = np.array(np.load(f'{D}/EL.npy', mmap_mode='r')); ELn[3] = np.nan
    sm = json.load(open(f'{D}/summary.json')); sm['repaired_share'] = 0.02
    cases = [('recheck shifted 1e-6', check(rc=rcb)[1]), ('NaN in EL', check(EL=ELn)[1]), ('repaired_share 0.02', check(summ=sm)[1]), ('DONE missing', check(logtxt='x')[1])]
    for nm, o in cases: print(f'SELFTEST broken [{nm}]: {"NOT DETECTED" if all(o.values()) else "FAILS as required, failing: " + ",".join(k for k, v in o.items() if not v)}')
    sys.exit(0 if all(ok.values()) and not any(all(o.values()) for _, o in cases) else 1)
print(json.dumps(r)); print('checks', ok); print('S3P_TARGETS2_GATE ' + ('PASS' if all(ok.values()) else 'FAIL')); sys.exit(0 if all(ok.values()) else 1)
