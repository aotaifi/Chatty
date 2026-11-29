#!/usr/bin/env python3
"""tol2_rm.py START OUTDIR : runs the unmodified round_map.py (sha 30edb2fc, worktree wt_ratnet) on START under the sign structure S_R1 (bond_split.S2 = S_R1.npy, md5 ecb4b8b5),
exactly as cycle6_store/under_sign.py ran it for map0. (The first version of this wrapper left the default s2 sign: its c6_tol2 stage-1 numbers are under s2, not S_R1, and are void.)"""
import sys, hashlib, runpy
sys.dont_write_bytecode = True
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; RM = f'{WT}/round_map.py'; SR1 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle5_r1/S_R1.npy'
assert hashlib.sha256(open(RM, 'rb').read()).hexdigest() == '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1', 'round_map changed'
assert hashlib.md5(open(SR1, 'rb').read()).hexdigest() == 'ecb4b8b5c2f6f08a56ac0c602685387a', 'S_R1 changed'
sys.path.insert(0, WT); import bond_split as BS
BS.S2 = SR1; print(f'tol2_rm: BS.S2 = {SR1}', flush=True)
sys.argv = [RM] + sys.argv[1:]; runpy.run_path(RM, run_name='__main__')
