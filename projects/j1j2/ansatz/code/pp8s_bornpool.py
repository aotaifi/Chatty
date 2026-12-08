#!/usr/bin/env python3
"""pp8s_bornpool.py OUT --params PP.npz [--chains 1024 --therm 300 --nsamp 128 --thin 4 --seed 1]
Born rows of the pure pair product (|PP|^2), 8x8, on GPU: the sampler of vmc_moments.py (rbmpp_lib.make_sampler: exchange moves on anti-aligned bonds,
Hastings factor, float32 acceptance), proj 'none', no RBM.  C independent chains (random starts), therm sweeps, then nsamp rows per chain every thin sweeps.
Writes OUT/pool.npz: words (uint64, bit i = 1 <-> spin +1, as s1_8x8_lib.unpack_words), chain (int32), sweep (int32), beta (1.0), lnB32 (float32 log|PP|, sampler precision).
PROGRESS lines; last line 'PP8S_BORNPOOL DONE'."""
import os, sys, time, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--params', required=True); ap.add_argument('--chains', type=int, default=1024)
ap.add_argument('--therm', type=int, default=300); ap.add_argument('--nsamp', type=int, default=128); ap.add_argument('--thin', type=int, default=4); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--vmc_dir', default=os.environ.get('VMC_DIR', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/gfmc_fn_lattice'))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
sys.path.insert(0, a.vmc_dir); sys.path.insert(0, os.path.join(a.vmc_dir, '..', 'rbmpp_6x6'))
import jax
import vmc_moments as VM
P = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {m}', flush=True)
z = np.load(a.params); assert not bool(z['rbm']), 'pure pair product expected (rbm False)'
lat = VM.Lattice(8, 0.5, 'none'); sm = VM.Sampler({k: z[k] for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}, lat, False, 256)
P(f'start device {jax.devices()[0]} chains {a.chains} therm {a.therm} nsamp {a.nsamp} thin {a.thin} seed {a.seed}')
sm.start(a.chains, a.seed, a.therm); P(f'therm done acc {sm.acc:.3f} {time.time() - T0:.0f}s')
bits = (np.uint64(1) << np.arange(64, dtype=np.uint64))
W = np.zeros((a.nsamp, a.chains), np.uint64); SW = np.zeros(a.nsamp, np.int32)
for s in range(a.nsamp):
    for _ in range(a.thin): X = sm.step()
    W[s] = ((X > 0).astype(np.uint64) * bits[None, :]).sum(1, dtype=np.uint64); SW[s] = (s + 1) * a.thin
    if (s + 1) % max(1, a.nsamp // 16) == 0: P(f'sample {s + 1}/{a.nsamp} acc {sm.acc:.3f} {time.time() - T0:.0f}s')
assert np.all((((W[..., None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).sum(-1)) == 32), 'not S_z = 0'
words = W.reshape(-1); chain = np.tile(np.arange(a.chains, dtype=np.int32), a.nsamp); sweep = np.repeat(SW, a.chains)
np.savez(f'{a.out}/pool.npz', words=words, chain=chain, sweep=sweep, beta=np.ones(len(words)))
json.dump(dict(params=os.path.abspath(a.params), chains=a.chains, therm=a.therm, nsamp=a.nsamp, thin=a.thin, seed=a.seed, rows=int(len(words)), acc_last=sm.acc,
               distinct_rows=int(len(np.unique(words))), wall_s=time.time() - T0, device=str(jax.devices()[0])), open(f'{a.out}/pool_meta.json', 'w'), indent=1)
P(f'PP8S_BORNPOOL DONE rows {len(words)} distinct {len(np.unique(words))} wall {time.time() - T0:.0f}s')
