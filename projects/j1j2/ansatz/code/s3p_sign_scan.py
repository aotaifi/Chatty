#!/usr/bin/env python3
"""s3p_sign_scan.py RUNDIR [--nboot 200]: D = Born weight where sgn(psi_s) != sgn(K), psi_s = rb8_prod snapshot s in (0, 100, 200), on the snapshot's OWN Born rows (sign_scan/raw out_T.npz,
tasks 1-16 / 17-32 / 33-48 = snapshots 00000 / 00100 / 00200; 32 chains each = 16 tasks x E 2; 2500 rows per task, 40000 per snapshot, uniform Born weight 1/n).
K = rb8_prod params_final, w_K = consts/M1known (-1).  Sign rule = production (s1_8x8_lib.M1SignLocal.sx): s = sgn Re[w e^{i Im lnB}] (pp2_lemma.logB, f64).
Phase w of a snapshot, two ways, both reported: (a) STAGE-A w = vmc_moments stage A on the snapshot (sign_scan/stageA/stageA_<snap>.json, 00100 checked against consts/B0 w); (b) MAJ: w = conj(m)/|m|, m = Born-row mean of e^{i Im lnB}
(the weight-majority phase: no consts needed; for a real network it is +-1 = the majority sign).  The global sign of the snapshot vs K is refixed by weight majority (as in s3p_sign_BK.D_of) and redone per bootstrap resample.
Error: bootstrap over the 32 chains (chain = task*2 + row%2), --nboot resamples.  Controls on the same rows: K vs K (0 exactly), K vs Marshall (-1)^{N_up on x+y even} (broken; ~1.5e-2 on B_0's pool).
Registered rule (lead, before numbers): latest snapshot with D >= 5e-3 (primary w = STAGE-A); if none, the largest D.  Extra: B_0 pool (pool/rows.npz beta=1, cached lnB_BK.npz) with the MAJ phase, to see what the w choice does at 00100."""
import os, sys, json, time, argparse, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--nboot', type=int, default=200); ap.add_argument('--chunk', type=int, default=512); a = ap.parse_args(); T0 = time.time()
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor'; RAW = '/scratch/a/A.Otaifi/j1j2_runs/r8x8_poor/sign_scan_raw'; SC = a.run
PK = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz'; wK = complex(*json.load(open(f'{R}/consts/M1known/out/consts.json'))['w'])
import s1_8x8_lib as S, pp2_lemma as PL
pK = PL.PP2.from_rbmpp_npz(PK)
def logB(p, words):
    X = S.unpack_words(words).astype(np.float64); n = len(X); l = np.zeros(n, complex)
    for i in range(0, n, 20000): j = min(n, i + 20000); l[i:j] = np.asarray(PL.logB(p, X[i:j], 'f64', a.chunk))
    return l
def sgn(l, w): return np.where(np.real(w * np.exp(1j * l.imag)) >= 0, 1, -1)
def maj_w(l):
    m = np.mean(np.exp(1j * l.imag)); return np.conj(m) / abs(m), float(abs(m))
MA = np.array([(x + y) % 2 == 0 for y in range(8) for x in range(8)])
def marshall(words):
    X = ((words[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(bool); return 1 - 2 * ((X & MA[None, :]).sum(1) % 2)
def D(s1, s2, idx=None):
    if idx is not None: s1, s2 = s1[idx], s2[idx]
    s2 = -s2 if np.sum(s1 * s2) < 0 else s2; return float(np.mean(s1 != s2))
def boot(s1, s2, chain, nb, seed=20261208):
    uc, inv = np.unique(chain, return_inverse=True); nc = len(uc); o = np.argsort(inv); st = np.searchsorted(inv[o], np.arange(nc + 1)); gr = [o[st[k]:st[k + 1]] for k in range(nc)]
    rng = np.random.default_rng(seed); v = [D(s1, s2, np.concatenate([gr[k] for k in rng.integers(0, nc, nc)])) for _ in range(nb)]
    return float(np.std(v, ddof=1)), nc
def sdev(l, w):
    d = np.angle(w * np.exp(1j * l.imag)); d = d - np.round(d / np.pi) * np.pi; return float(np.max(np.abs(np.tan(d))))
res = dict(snapshots=[], files=dict(PK=PK, raw=RAW, stageA=f'{SC}/stageA'), wK=[wK.real, wK.imag]); lnK_cache = {}
for si, snap in enumerate(('00000', '00100', '00200')):
    fs = [f'{RAW}/out_{si * 16 + k}.npz' for k in range(1, 17)]; Z = [np.load(f) for f in fs]
    words = np.concatenate([z['words'] for z in Z]); chain = np.concatenate([z['chain'] for z in Z]); n = len(words)
    info = dict(snap=snap, n_rows=int(n), n_chains=int(len(np.unique(chain))), thin=[int(z['thin']) for z in Z][:1], sweeps_done_mean=float(np.mean([int(z['sweeps_done']) for z in Z])), sec_total_mean=float(np.mean([float(z['sec_total']) for z in Z])), sec_total_max=float(np.max([float(z['sec_total']) for z in Z])),
                params_sha=str(Z[0]['params_sha']), sha_all_equal=bool(len({str(z['params_sha']) for z in Z}) == 1), betas=[float(b) for b in Z[0]['betas']])
    P = f'/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_{snap}.npz'; p = PL.PP2.from_rbmpp_npz(P)
    lS = logB(p, words); lK = logB(pK, words)
    assert np.allclose(lS.real, np.concatenate([z['lnB'] for z in Z]), atol=1e-8), 'stored lnB differs'
    sA = json.load(open(f'{SC}/stageA/stageA_{snap}.json')); wA = complex(*sA['w']); wM, mabs = maj_w(lS)
    sK = sgn(lK, wK); sM = marshall(words)
    info.update(w_stageA=[wA.real, wA.imag], w_maj=[wM.real, wM.imag], abs_mean_phase=mabs, maxIm_over_Re_after_wA=sdev(lS, wA), maxIm_over_Re_K=sdev(lK, wK), phase_margin_range_stageA=float(np.ptp(np.abs(np.real(wA * np.exp(1j * lS.imag))))),
                frac_rows_sign_rules_differ_A_vs_maj=float(np.mean(sgn(lS, wA) != sgn(lS, wM))))
    for tag, w in (('stageA', wA), ('maj', wM)):
        s = sgn(lS, w); d = D(s, sK); e, nc = boot(s, sK, chain, a.nboot); info[f'D_{tag}'] = d; info[f'err_{tag}'] = e; info[f'rows_disagree_{tag}'] = int(round(d * n))
    for tag, s1, s2 in (('K_vs_K', sK, sK), ('K_vs_Marshall', sK, sM), ('snap_vs_Marshall_stageA', sgn(lS, wA), sM)):
        d = D(s1, s2); e, _ = boot(s1, s2, chain, a.nboot); info[f'D_{tag}'] = d; info[f'err_{tag}'] = e
    res['snapshots'].append(info); print('[sign_scan]', json.dumps({k: v for k, v in info.items() if k.startswith(('D_', 'err_', 'snap', 'w_', 'max'))}), flush=True)
# registered rule, primary = stage-A w
Ds = {s['snap']: s['D_stageA'] for s in res['snapshots']}; ok = [k for k in sorted(Ds) if Ds[k] >= 5e-3]
res['registered_rule'] = dict(rule='latest snapshot with D >= 5e-3, else largest D (primary w = stage A)', D=Ds, chosen=(ok[-1] if ok else max(Ds, key=Ds.get)), any_above=bool(ok), D_maj={s['snap']: s['D_maj'] for s in res['snapshots']})
# extra: B_0 pool with the MAJ phase (cached lnB of sign_BK)
rows = np.load(f'{R}/pool/rows.npz'); m = rows['beta'] == 1.0; z = np.load(f'{R}/sign_BK/lnB_BK.npz'); ch = rows['chain'][m]
wB = complex(*json.load(open(f'{R}/inputs/consts.json'))['w']); wM, mabs = maj_w(z['lnB_B']); sK = sgn(z['lnB_K'], wK)
ex = {}
for tag, w in (('stored_w', wB), ('maj_w', wM)):
    s = sgn(z['lnB_B'], w); e, nc = boot(s, sK, ch, a.nboot); ex[tag] = dict(w=[w.real, w.imag], D=D(s, sK), err=e, n_chains=nc)
res['B0_pool_check'] = ex
res['wall_s'] = time.time() - T0; json.dump(res, open(f'{SC}/sign_scan.json', 'w'), indent=1, default=float); print(json.dumps(res['registered_rule'], default=float)); print(json.dumps(ex)); print('S3P_SIGN_SCAN DONE wall', round(res['wall_s']), 's')
