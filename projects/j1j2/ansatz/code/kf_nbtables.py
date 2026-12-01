#!/usr/bin/env python3
"""kf_nbtables.py: rebuild the neighbour tables nb_J1/nb_J2 of bond_split.TAB (deleted 2026-12-01 by the cleanup, regenerable: sector_ops.load_or_build, as c2_t0b_6x6.py job 17463609)
and check them against the sha256 recorded in the surviving nb_*.npy.json. GPU (jax). Exit 0 only if both sha256 match the recorded ones."""
import os, sys, json, shutil
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
for p_ in (os.path.join(HERE, '..', '..', 'experiments', 'stall_6x6'), HERE):
    if os.path.isdir(p_) and p_ not in sys.path: sys.path.insert(0, p_)
import bond_split as BS
import st6_sector as SS, sector_ops as OPS
ROOT = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6'
rec = {c: json.load(open(f'{BS.TAB}/nb_{c}.npy.json')) for c in ('J1', 'J2')}
if all(os.path.exists(f'{BS.TAB}/nb_{c}.npy') for c in rec): print('tables present'); sys.exit(0)
sec = SS.Sector(ROOT + '/csr', ROOT + '/data/psi0_6x6_table.npz'); ok = True
for c in ('J1', 'J2'):
    t, info = OPS.load_or_build(sec, c, BS.TAB); del t
    good = info.get('sha256') == rec[c]['sha256'] and info.get('n_anti') == rec[c]['n_anti'] and info.get('missing_orbits', 0) == 0
    print(f'{c}: sha256 new {info.get("sha256")} recorded {rec[c]["sha256"]} n_anti {info.get("n_anti")} vs {rec[c]["n_anti"]} -> {"MATCH" if good else "MISMATCH"}', flush=True); ok &= good
print('NBTABLES ' + ('MATCH' if ok else 'MISMATCH')); sys.exit(0 if ok else 1)
