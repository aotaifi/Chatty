"""pp_lam0_check.py: known-case check of the S1_PP guide (grade_pp.py).  lam = 0 theta (P_1 = rb8_prod, P_2 = P_1 + noise, lam = 0) must reproduce grade_hl --mode P0
(gfmc_b2.P1Guide mode 'P0': ratios g(y)/g(x) = s(x) s(y)|r_b|) on n configurations: guide.rows(X) -> (rate (n, NB), d_FN (n,)) compared bit for bit; BROKEN controls must deviate:
lam = 0.0372 (a live second product), and BareM1Sign broken='nosign'.  usage: [G8_ALLOW_CPU=1 JAX_PLATFORMS=cpu] python pp_lam0_check.py OUT.json [--n 300] [--words words.npy]"""
import sys, os, json, argparse, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_aug8 as G8
import gfmc_b2 as G2
import grade_pp as GP
import pool_fit as PF
import pp2_lemma as PL

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--n', type=int, default=300)
ap.add_argument('--words', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets/words.npy'); ap.add_argument('--chunk', type=int, default=64)
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
w = np.load(a.words, mmap_mode='r'); sel = np.sort(np.random.default_rng(5).choice(len(w), a.n, replace=False)); X = PF.unpack64(np.asarray(w[sel], np.uint64)).astype(np.int8)
al, E, wc = G8.m1_consts()
z = np.load(G8.PROD8); f = np.asarray(z['f'], np.float64); rng = np.random.default_rng(1); rms = float(np.sqrt(np.mean(f * f)))
f2 = f + 0.03 * rms * (rng.standard_normal(f.shape) + 1j * rng.standard_normal(f.shape)) / np.sqrt(2.0)
b = np.asarray(z['bre']) + 1j * np.asarray(z['bim']); W = np.asarray(z['Wre']) + 1j * np.asarray(z['Wim'])
tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'theta_lam'); os.makedirs(tmp, exist_ok=True)
paths = {}
for name, lam in (('lam0', 0.0), ('lam0p0372', 0.0372)):
    p = f'{tmp}/theta_{name}.npy'; np.save(p, PF.pack8(f.astype(complex), b, W, f2, complex(lam))); paths[name] = p
p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); assert sha(G8.PROD8) == G8.PROD8_SHA
ref = G2.P1Guide(p0, al, E, wc, chunk=a.chunk, dtype='f64', mode='P0')


def run(g):
    R, D = [], []
    for i in range(0, len(X), a.chunk):
        out = g.rows(X[i:i + a.chunk]); R.append(np.asarray(out[0])); D.append(np.asarray(out[1]))
    return np.concatenate(R), np.concatenate(D)


Rr, Dr = run(ref); res = dict(n=int(len(X)), words=a.words, rows_idx_seed=5, ref='gfmc_b2.P1Guide mode P0 on rb8_prod', theta_sha={k: sha(v) for k, v in paths.items()})
for name, br in (('lam0', None), ('lam0p0372', None), ('lam0_nosign', 'nosign')):
    g, info = GP.build_guide(paths['lam0p0372' if name == 'lam0p0372' else 'lam0'], '', a.chunk, broken=br)
    R, D = run(g); d = np.abs(R - Rr); dd = np.abs(D - Dr)
    res[name] = dict(lam=info['lam'], rate_maxabs=float(d.max()), dFN_maxabs=float(dd.max()), rate_rel_max=float((d / np.maximum(np.abs(Rr), 1e-300)).max()), rate_bit_identical=bool(np.array_equal(R, Rr)), dFN_bit_identical=bool(np.array_equal(D, Dr)),
                     el_maxabs=float(np.abs((D - R.sum(1)) - (Dr - Rr.sum(1))).max()))
    print(name, json.dumps(res[name]), flush=True)
ok = res['lam0']['rate_maxabs'] < 1e-12 and res['lam0']['dFN_maxabs'] < 1e-10 and res['lam0p0372']['rate_maxabs'] > 1e-6 and res['lam0_nosign']['rate_maxabs'] > 1e-3
res['verdict'] = 'S1PP_LAM0_CHECK ' + ('PASS' if ok else 'FAIL'); json.dump(res, open(a.out, 'w'), indent=1); print(res['verdict'])
