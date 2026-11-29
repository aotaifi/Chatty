#!/usr/bin/env python3
"""tol2_diag.py START MAPDIR : why does T_0 = START + c1 + c2 differ from round_map's lA_next (c6_tol2 known case)? Prints where and by how much; writes nothing."""
import os, sys, json, hashlib
sys.dont_write_bytecode = True
import numpy as np
START, MAPD = sys.argv[1:3]
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import bond_split as BS
SR1 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle5_r1/S_R1.npy'; RMAP = f'{WT}/round_map.py'
RJM = json.load(open(f'{MAPD}/round_map.json')); BS.S2 = SR1
sys.argv = [RMAP, START, '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_tol2/diag_rm']
src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]; G = dict(__name__='rm_head', __file__=RMAP); exec(compile(head, RMAP, 'exec'), G)
lA0 = G['lA0']; E, d0 = G['moments'](lA0); al = round(float(RJM['alpha_start']), 6); Ep = RJM['Eprime_used']
print('E', repr(E), 'E_abs_moments json', RJM['start']['E_abs_moments'], 'alpha json', RJM['alpha_start'], 'alpha used', al, 'Ep', Ep, 'E at alpha', RJM['start'].get('E_at_alpha'), flush=True)
a = np.exp(lA0 - lA0.max()); EL = G['Hmag'](a) / a; d1 = EL - E; print('max |d0 - (EL-E)|', float(np.abs(d0 - d1).max()), flush=True)
ln = np.load(f'{MAPD}/lA_next.npy').astype(np.float64)
for lab, dd in (('moments d', d0), ('EL-E', d1)):
    lG = G['lanc'](lA0, dd, al); fj, _, nb = G['fJ_and_VsK'](lG, Ep); t = lG + G['CJ'] * fj; df = np.abs(t - ln); bad = np.where(df > 1e-9)[0]
    print(lab, 'max diff', float(df.max()), 'n rows > 1e-9', len(bad), 'median shift of those', float(np.median((t - ln)[bad])) if len(bad) else 0, flush=True)
    for i in bad[np.argsort(-df[bad])][:8]: print('  row', int(i), 'diff', float(t[i] - ln[i]), '1+al d', float(1 + al * dd[i]), 'lG', float(lG[i]))
    if len(bad) == 0: break
