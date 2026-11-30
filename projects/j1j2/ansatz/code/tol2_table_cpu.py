#!/usr/bin/env python3
"""tol2_table_cpu.py START MAPDIR S SEED OUT.npy : writes the graded table T_S = START + c1 + c2 of tol2_task_seed.py (same code path: round_map head under S_R1, columns(sig)),
without grading it. CPU, ~5 min. Used to re-grade a recorded c6_tol2 table on the GPU (grade_gpu.py)."""
import os, sys, json, hashlib
sys.dont_write_bytecode = True
import numpy as np
START, MAPD, SS, SEEDS, OUTP = sys.argv[1:6]; S = float(SS); SEED = int(SEEDS)
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import bond_split as BS
RMAP = f'{WT}/round_map.py'; SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; SR1 = f'{SC}/cycle5_r1/S_R1.npy'
assert hashlib.sha256(open(RMAP, 'rb').read()).hexdigest() == '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1'
RJM = json.load(open(f'{MAPD}/round_map.json')); BS.S2 = SR1; sys.argv = [RMAP, START, '/scratch/a/A.Otaifi/tmp/rm_tol2_prep']
src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]
G = dict(__name__='rm_head', __file__=RMAP); exec(compile(head, RMAP, 'exec'), G)
lA0 = G['lA0']; D = G['D']; E, _ = G['moments'](lA0); al = round(float(RJM['alpha_start']), 6); Ep = RJM['Eprime_used']; CJ = G['CJ']
sig = lA0 + S * np.random.default_rng(SEED).standard_normal(D)
a = np.exp(sig - sig.max()); EL = G['Hmag'](a) / a; lG = G['lanc'](sig, EL - E, al); c1 = lG - sig; fj, _, nb = G['fJ_and_VsK'](lG, Ep)
lA = lA0 + c1 + CJ * fj; assert np.isfinite(lA).all() and nb == 0
np.save(OUTP + '.tmp.npy', lA); os.replace(OUTP + '.tmp.npy', OUTP); print('saved', OUTP, 'nbad', nb, flush=True)
