#!/usr/bin/env python3
"""tol2_rm.py START OUTDIR : runs the unmodified round_map.py (sha 30edb2fc, worktree wt_ratnet) on START exactly as cycle6_store/map0 (no flags)."""
import sys, hashlib, runpy
sys.dont_write_bytecode = True
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; RM = f'{WT}/round_map.py'
assert hashlib.sha256(open(RM, 'rb').read()).hexdigest() == '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1', 'round_map changed'
sys.path.insert(0, WT); sys.argv = [RM] + sys.argv[1:]; runpy.run_path(RM, run_name='__main__')
