"""ws8sdparams.py LOOP_NPZ TEMPLATE_PARAMS OUT_DIR: writes the term parameter files of a seeded state for the FN grade (ws8_chain_sd.py): OUT/t00.npz (= TEMPLATE with f), OUT/t01..t16.npz (f'_j, same other keys) and OUT/a.npy.
LOOP_NPZ: loop_<tag>.npz of ws8sdrnd (f, a, kind, bonds | u1, u2).  Psi = B_f + sum_j a_j B_{f'_j} (the pair products of the stored projection; the guide of the grade is Re[w Psi])."""
import sys, os
import numpy as np
import ws8sdlib as SD
z = np.load(sys.argv[1], allow_pickle=True); tpl = dict(np.load(sys.argv[2])); out = sys.argv[3]; os.makedirs(out, exist_ok=True); f = np.array(z['f'], float); a = np.array(z['a'], float); kind = str(z['kind'])
sd = SD.Seeds('bond', bonds=z['bonds']) if kind == 'bond' else SD.Seeds('rand', u1=z['u1'], u2=z['u2'])
for j, fp in enumerate([f] + sd.fprimes(f)): d = dict(tpl); d['f'] = fp; np.savez(f'{out}/t{j:02d}.npz', **d)
np.save(f'{out}/a.npy', a); print('written', len(a) + 1, 'terms to', out, 'max|a|', np.abs(a).max())
