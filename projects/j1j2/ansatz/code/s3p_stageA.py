#!/usr/bin/env python3
"""s3p_stageA.py OUT --snaps 00000,00100,00200: the phase w of each rb8_prod snapshot, by stage A of experiments/gfmc_fn_lattice/vmc_moments.py (sha 937f0ed8..., the code that made
consts/B0 and consts/M1known) alone: 512 chains, 20 sweeps, therm 100, seed 0 (the CLI defaults of the consts jobs).  w = lowest eigenvector of the 2x2 problem in span{Re psi, Im psi}.
Writes OUT/stageA_<snap>.json (b1, BH, Ec, w, lam, im_weight).  00100 reproduces consts/B0/out/stage_A.json (w = -0.1633 - 0.9866 i) as the check."""
import sys, os, json, time, argparse
import numpy as np
CODE = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/gfmc_fn_lattice'
sys.path.insert(0, CODE); os.chdir(CODE)
import vmc_moments as V
from rbmpp_lib import Lattice
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--snaps', default='00000,00100,00200'); ap.add_argument('--stageA_chains', type=int, default=512)
ap.add_argument('--stageA_sweeps', type=int, default=20); ap.add_argument('--therm', type=int, default=100); ap.add_argument('--chunk', type=int, default=256); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
def log(m): print(time.strftime('%H:%M:%S'), m, flush=True)
lat = Lattice(8, 0.5, 'translations')
for s in a.snaps.split(','):
    P = f'/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_{s}.npz'; z = np.load(P)
    sm = V.Sampler({k: z[k] for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}, lat, bool(z['rbm']), a.chunk)
    t0 = time.time(); w, Ec, info = V.stage_phase(sm, a.stageA_chains, a.stageA_sweeps, 0, a.therm, log)
    info.update(params=P, wall_s=time.time() - t0); json.dump(info, open(f'{a.out}/stageA_{s}.json', 'w'), indent=1); log(f'{s} done {time.time() - t0:.0f}s')
print('S3P_STAGEA DONE')
