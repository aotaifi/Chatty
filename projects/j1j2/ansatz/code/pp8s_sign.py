#!/usr/bin/env python3
"""pp8s_sign.py OUT --pool NAME:SRC [--pool ...] [--nboot 200] [--limit N] [--eval_only]
Sign disagreement with K by Born weight for the pure pair product (PP, round 0) and its exact signed round 1 (X1 = Re[w PP u_1], u_1 = 1 + alpha_1 (E_L[PP] - E_1)),
PI task 2026-12-08 18:06 (stageA part B).  PP = runs/j1j2/pp8_pure/sym/train_gpu/bc_aa/params_final.npz, consts rates/consts/consts.json (alpha_1, E_1, w);
K = rb8_prod params_final (w_K from r8x8_poor/consts/M1known), the guide of r8x8_poor.
Weights 'born1' only for pools of PP Born rows (u_1^2 reweighting); K rows use born0 (K's own Born weight).
SRC: an npz with words (uint64) and chain (int), or a glob of pool-task npz files (s3p_pool_task.py output: words, chain, beta; beta == 1 rows used).
Per row: lnB_PP (complex) and the one-swap ratios R_b from pp2_lemma.one_swap_ratios -> E_L[PP] = H_xx + sum_b (J_b/2) R_b (s3_lib.TGuide.amp convention), u_1;
lnB_K from --lnK cache (npz lnB_K, words; words must match) or pp2_lemma.logB.  Sign rule = production: s = sgn Re[w e^{i Im lnB}] (>= 0 -> +1).
s_X1 = sgn Re[w e^{i Im lnB_PP} u_1].  Flip set F = {s_X1 != s_PP} (= {Re u_1 < 0} for a real PP).
Weights per pool: 'born0' = uniform (Born rows of the pool's own state), 'born1' = |u_1|^2 (self-normalised; the round-1 Born weight when the rows are PP Born rows).
Quantities (global sign of each state vs K fixed by weight majority, redone per bootstrap resample):
  D0 = W(s_PP != s_K), D1 = W(s_X1 != s_K), cure = W(F and s_PP != s_K), spoil = W(F and s_PP == s_K), flip = W(F); identity D1 = D0 - cure + spoil (checked).
Known cases on every pool: K vs K = 0; PP vs Marshall (-1)^{N_up on (x+y) even}; broken: PP vs PP with 1% random rows flipped (must give 1.0e-2 within its error).
Errors: bootstrap over the pool's chains (--nboot resamples).  PROGRESS lines on stdout."""
import os, sys, json, time, glob, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--pool', action='append', required=True, help='NAME:SRC[:LNK_CACHE[:WEIGHTS]]; WEIGHTS = born0 (default) or born0,born1 (own PP Born rows only)')
ap.add_argument('--nboot', type=int, default=200); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--chunk', type=int, default=256); ap.add_argument('--block', type=int, default=8192)
ap.add_argument('--pp', default='/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sym/train_gpu/bc_aa/params_final.npz')
ap.add_argument('--pp_consts', default='/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sym/rates/consts/consts.json')
ap.add_argument('--K', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz'); ap.add_argument('--K_consts', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/consts/M1known/out/consts.json')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
P = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {m}', flush=True)
import jax; jax.config.update('jax_enable_x64', True)
import pp2_lemma as PL
import hashlib
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
pPP = PL.PP2.from_rbmpp_npz(a.pp); pK = PL.PP2.from_rbmpp_npz(a.K)
c = json.load(open(a.pp_consts)); alpha, E1, wP = float(c['alpha']), float(c['E']), complex(*c['w']); wK = complex(*json.load(open(a.K_consts))['w'])
lat = pPP.lat; BI, BJ, JB = np.asarray(lat.BI), np.asarray(lat.BJ), np.asarray(lat.JB, float); HW = JB / 2
MA = np.array([(x + y) % 2 == 0 for y in range(8) for x in range(8)])
P(f'start device {jax.devices()[0]} PP {sha(a.pp)[:12]} K {sha(a.K)[:12]} alpha {alpha:.8f} E1 {E1:.8f} wP {wP} wK {wK}')


def unpack(w):
    """as s1_8x8_lib.unpack_words: bit i = 1 -> +1"""
    w = np.asarray(w, np.uint64); return (((w[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)


def load_pool(src):
    if src.endswith('.npz') and os.path.exists(src):
        z = np.load(src); w = z['words']; ch = z['chain']
        if 'beta' in z.files: m = z['beta'] == 1.0; w, ch = w[m], ch[m]
        return w, ch, [src]
    fs = sorted(glob.glob(src)); W, C = [], []
    for f in fs:
        z = np.load(f); m = z['beta'] == 1.0; W.append(z['words'][m]); C.append(z['chain'][m])
    return np.concatenate(W), np.concatenate(C), fs


def evaluate(words, lnK_cache):
    n = len(words); lP = np.zeros(n, complex); EL = np.zeros(n, complex); lK = np.zeros(n, complex)
    if lnK_cache:
        z = np.load(lnK_cache); assert np.array_equal(z['words'][:n], words), 'lnK cache words differ'; lK[:] = z['lnB_K'][:n]
    for i in range(0, n, a.block):
        j = min(n, i + a.block); X = unpack(words[i:j])
        lb, R = PL.one_swap_ratios(pPP, X, return_logB=True, walker_chunk=a.chunk); lP[i:j] = np.asarray(lb)
        EL[i:j] = 0.25 * np.sum(JB[None, :] * X[:, BI] * X[:, BJ], 1) + np.asarray(R) @ HW
        if not lnK_cache: lK[i:j] = np.asarray(PL.logB(pK, X, 'f64', a.chunk))
        P(f'eval {j}/{n} elapsed {time.time() - T0:.0f}s')
    return lP, EL, lK


def sgn(l, w, f=1.0): return np.where(np.real(w * np.exp(1j * np.imag(l)) * f) >= 0, 1, -1)


def marshall(words):
    X = ((words[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(bool); return 1 - 2 * ((X & MA[None, :]).sum(1) % 2)


def Dw(s1, s2, w):
    """weight of disagreement after fixing the global sign of s2 by weight majority"""
    if np.sum(w * s1 * s2) < 0: s2 = -s2
    return float(np.sum(w * (s1 != s2)) / np.sum(w))


def quantities(sK, s0, s1, w, extra):
    """D0, D1, cure, spoil, flip with ONE global sign for K (fixed on round 0 by majority; round 1 uses the same K sign, since X1 = PP u and u > 0 on most weight)"""
    sKf = -sK if np.sum(w * s0 * sK) < 0 else sK; W = np.sum(w); F = s1 != s0; dis0 = s0 != sKf
    r = dict(D0=float(np.sum(w * dis0) / W), D1=float(np.sum(w * (s1 != sKf)) / W), cure=float(np.sum(w * (F & dis0)) / W), spoil=float(np.sum(w * (F & ~dis0)) / W), flip=float(np.sum(w * F) / W),
             D1_ownmajority=Dw(s1, sK, w))
    for k, (a1, a2) in extra.items(): r[k] = Dw(a1, a2, w)
    return r


res = dict(files=dict(pp=a.pp, pp_sha=sha(a.pp), pp_consts=a.pp_consts, K=a.K, K_sha=sha(a.K), K_consts=a.K_consts), alpha=alpha, E1=E1, wP=[wP.real, wP.imag], wK=[wK.real, wK.imag], pools={})
for spec in a.pool:
    parts = spec.split(':'); name, src = parts[0], parts[1]; cache = parts[2] if len(parts) > 2 else ''; wsel = (parts[3] if len(parts) > 3 else 'born0').split(',')
    words, chain, fs = load_pool(src)
    if a.limit: words, chain = words[:a.limit], chain[:a.limit]
    n = len(words); P(f'pool {name} rows {n} chains {len(np.unique(chain))} files {len(fs)}')
    lP, EL, lK = evaluate(words, cache)
    np.savez(f'{a.out}/eval_{name}.npz', words=words, chain=chain, lnB_PP=lP, EL_PP=EL, lnB_K=lK)
    u = 1.0 + alpha * (EL - E1)
    sP = sgn(lP, wP); sX = sgn(lP, wP, u); sK = sgn(lK, wK); sM = marshall(words)
    rng = np.random.default_rng(20261208); br = np.where(rng.random(n) < 0.01, -1, 1); sPb = sP * br
    info = dict(n_rows=int(n), n_chains=int(len(np.unique(chain))), src=src, n_files=len(fs), lnK_cache=cache,
                max_abs_Im_EL=float(np.max(np.abs(EL.imag))), max_phase_dev_PP=float(np.max(np.abs(np.angle(wP * np.exp(1j * lP.imag)) - np.round(np.angle(wP * np.exp(1j * lP.imag)) / np.pi) * np.pi))),
                max_phase_dev_K=float(np.max(np.abs(np.angle(wK * np.exp(1j * lK.imag)) - np.round(np.angle(wK * np.exp(1j * lK.imag)) / np.pi) * np.pi))),
                mean_EL_PP_per_site=float(np.mean(EL.real) / 64), frac_rows_u_neg=float(np.mean(u.real < 0)), broken_rows_flipped=float(np.mean(br < 0)))
    extra = {'K_vs_K': (sK, sK), 'PP_vs_Marshall': (sP, sM), 'K_vs_Marshall': (sK, sM), 'X1_vs_Marshall': (sX, sM), 'PP_vs_PPbroken1pct': (sP, sPb), 'K_vs_PPbroken1pct_D0': (sK, sPb)}
    uc, inv = np.unique(chain, return_inverse=True); nc = len(uc); o = np.argsort(inv); st = np.searchsorted(inv[o], np.arange(nc + 1)); gr = [o[st[k]:st[k + 1]] for k in range(nc)]
    for wname, w in [(k, v) for k, v in (('born0', np.ones(n)), ('born1', np.abs(u) ** 2)) if k in wsel]:
        val = quantities(sK, sP, sX, w, extra)
        assert abs(val['D1'] - (val['D0'] - val['cure'] + val['spoil'])) < 1e-12, 'identity D1 = D0 - cure + spoil failed'
        rs = np.random.default_rng(7); bs = []
        for _ in range(a.nboot):
            idx = np.concatenate([gr[k] for k in rs.integers(0, nc, nc)])
            bs.append(quantities(sK[idx], sP[idx], sX[idx], w[idx], {k: (v[0][idx], v[1][idx]) for k, v in extra.items()}))
        err = {k: float(np.std([b[k] for b in bs], ddof=1)) for k in val}
        cnt = dict(rows_D0=int(np.sum(sP != (-sK if np.sum(w * sP * sK) < 0 else sK))), rows_flip=int(np.sum(sX != sP)))
        ess = float(w.sum() ** 2 / np.sum(w ** 2))
        info[wname] = dict(value=val, boot_err=err, counts=cnt, ess=ess)
        P(f'pool {name} weight {wname} ' + ' '.join(f'{k} {val[k]:.4e}+-{err[k]:.1e}' for k in val) + f' ess {ess:.0f}')
    res['pools'][name] = info
res['wall_s'] = time.time() - T0; json.dump(res, open(f'{a.out}/pp8s_sign.json', 'w'), indent=1)
P(f'PP8S_SIGN DONE wall {res["wall_s"]:.0f}s -> {a.out}/pp8s_sign.json')
