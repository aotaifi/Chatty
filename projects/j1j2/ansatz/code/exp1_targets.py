"""exp1_targets.py (experiment 1 round-1 gate, 12-03): pool targets for the snapshot S = rb8_prod params_01000, ON THE EXISTING S1 POOL ROWS (reweighted, not resampled: exp1_ess_reweight.py, ESS >= 98% in the bulk).
Per pool row (words, ho, chain, src, lnB of B_0 = M1 are read from the S1 targets dir, unchanged) ONE one_swap_ratios call of S (f64) gives
    lBreS = Re ln S(x)                        (so rho = |S|^2/|B_0|^2 = exp(2 (lBreS - lnB)) is available on every row)
    EL    = E_L[g_S](x) = D0 + sum_b HW_b s(x) s(y_b) |S(y_b)/S(x)|,  g_S = sgn(S)|S|, s = sgn Re[w_S e^{i Im ln S}]    (the real local energy of the frozen-sign state)
    sx    = s(x) (int8), and the complex-E_L phase moments of Born rows (for w_S).
It stores NO lr/sg (2.7 GB for the S1 run): the reach-0 fit needs spins only.  u_S = 1 + alpha_S (EL - E_S) and ln|u_S| are formed AFTERWARDS by exp1_form_c1.py once alpha_S, E_S exist (the VMC moments job), so this job does not wait for the constants.
usage: python exp1_targets.py OUT --w "-1,0" [--idx idx.npy --pw pw.npy] [--chunk 500] [--limit N]
  --w  Re,Im of w_S (a global sign of w does not change E_L[g]: only s(x) s(y) enters); default: from the consts file G8_CONSTS (M1's w = -1, PROVISIONAL for S until exp1_phase_S / vmc_moments gives w_S: the targets job checks the moment-derived w_S at its end and prints the angle).
Env: S1_PROD8 = params_01000.npz, S1_PROD8_SHA = its sha256 (s1_8x8_lib override), S1_CONSTS (consts file; only w is read here).
Output (np.lib.format memmaps, resumable; progress.json): pool_row words ho chain src fileid lnB (copied), lBreS EL D0 sx nclip, meta.json, phase.json; last line 'EXP1_TARGETS DONE n=... sec=...'."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
import pp2_lemma as PL
import jax

SRC = os.environ.get('EXP1_POOL_TARGETS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets')
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--w', default=None); ap.add_argument('--idx', default=None); ap.add_argument('--pw', default=None)
ap.add_argument('--chunk', type=int, default=500); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--log_every', type=int, default=20)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t0 = time.time(); log = lambda m: print(m, flush=True)
alpha_, E_, w0 = S.load_consts()
if a.w is not None: re_, im_ = [float(x) for x in a.w.split(',')]; w0 = complex(re_, im_)
load = lambda n: np.load(f'{SRC}/{n}.npy', mmap_mode='r')
idx = np.load(a.idx) if a.idx else np.arange(len(load('words')))
if a.limit: idx = idx[:a.limit]
pw = (np.load(a.pw) if a.pw else np.ones(len(idx)))[:len(idx)]; assert len(pw) == len(idx)
n = len(idx); words = np.asarray(load('words'))[idx]; lnB = np.asarray(load('lnB'))[idx]; chain = np.asarray(load('chain'))[idx]; src = np.asarray(load('src'))[idx]
born = (src == 1) | (chain == 0)
p = S.load_B0(); m1 = S.M1SignLocal(p, w0)
log(f'[exp1_targets] start {time.ctime()} host {os.uname().nodename} devices {jax.devices()} rows {n} params {S.PROD8} sha {S.PROD8_SHA[:12]} w {w0} (consts alpha/E unused)')
mm = lambda name, dt, shp: np.lib.format.open_memmap(f'{a.out}/{name}.npy', mode=('r+' if os.path.exists(f'{a.out}/{name}.npy') else 'w+'), dtype=dt, shape=shp)
pr = f'{a.out}/progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) else 0
A = dict(lBreS=mm('lBreS', np.float64, (n,)), EL=mm('EL', np.float64, (n,)), D0=mm('D0', np.float64, (n,)), sx=mm('sx', np.int8, (n,)), nclip=mm('nclip', np.int32, (n,)))
for nm, v in (('pool_row', idx.astype(np.int64)), ('words', words), ('lnB', lnB), ('chain', chain), ('src', src), ('ho', np.asarray(load('ho'))[idx]), ('fileid', np.asarray(load('fileid'))[idx]), ('pw', pw)): np.save(f'{a.out}/{nm}.npy', v)
json.dump(dict(params=S.PROD8, params_sha256=S.PROD8_SHA, w=[w0.real, w0.imag], source_rows=SRC, n=n, idx=a.idx, pw=a.pw, code_sha256=S.sha256(os.path.abspath(__file__)), lib_sha256=S.sha256(S.__file__), devices=str(jax.devices())), open(f'{a.out}/meta.json', 'w'), indent=1)
# phase moments (vmc_moments.stage_phase): b1 = <e^{2i phi}>, BH = <e^{2i phi} E_L>, Ec = <Re E_L> over Born rows, weights pw * rho
acc = np.zeros(4, complex)                                          # sum w, sum w e^{2i phi}, sum w e^{2i phi} E_L, sum w Re E_L
if done and os.path.exists(f'{a.out}/phase_acc.npy'): acc = np.load(f'{a.out}/phase_acc.npy')
tl = time.time(); ndone0 = done; k = 0
for i in range(done, n, a.chunk):
    j = min(n, i + a.chunk); X = S.unpack_words(words[i:j]).astype(np.float64)
    lB, r = PL.one_swap_ratios(p, X, 'f64', walker_chunk=a.chunk, return_logB=True); lB = np.asarray(lB); r = np.asarray(r)
    lr, sg, nclip = S.inputs_from_lemma(X, lB, r, m1); D0 = S.D0_of(X); _, EL, _ = S.c1_from_inputs(lr, sg, D0, alpha_, E_)
    sx = m1.sx(lB)
    A['lBreS'][i:j] = lB.real; A['EL'][i:j] = EL; A['D0'][i:j] = D0; A['sx'][i:j] = sx; A['nclip'][i:j] = nclip
    rho = np.exp(2 * (lB.real - lnB[i:j])); wb = np.where(born[i:j], pw[i:j] * rho, 0.0)
    ELc = D0 + (S.HW[None, :] * r * (X[:, S.BI] != X[:, S.BJ])).sum(1); e2 = np.exp(2j * lB.imag)
    acc += np.array([wb.sum(), (wb * e2).sum(), (wb * e2 * ELc).sum(), (wb * ELc.real).sum()]); np.save(f'{a.out}/phase_acc.npy', acc)
    k += 1
    if k % a.log_every == 0 or j == n:
        for v in A.values(): v.flush()
        json.dump(dict(done=j, sec=time.time() - t0), open(pr, 'w'))
        log(f'[exp1_targets] PROGRESS {j}/{n} rows elapsed {time.time() - t0:.0f}s calls_per_s {(j - ndone0) / (time.time() - tl):.1f} guard {m1.n_fallback}/{m1.n_checked}')
for v in A.values(): v.flush()
json.dump(dict(done=n, sec=time.time() - t0, final=1), open(pr, 'w'))
b1, BH, Ec = acc[1] / acc[0], acc[2] / acc[0], (acc[3] / acc[0]).real
B = np.array([[0.5 * (1 + b1.real), 0.5 * b1.imag], [0.5 * b1.imag, 0.5 * (1 - b1.real)]]); Am = np.array([[0.5 * (Ec + BH.real), 0.5 * BH.imag], [0.5 * BH.imag, 0.5 * (Ec - BH.real)]])
ev, U = np.linalg.eigh(B); keep = ev > 1e-10 * ev.max(); T = U[:, keep] / np.sqrt(ev[keep]); wv, V = np.linalg.eigh(T.T @ Am @ T); c = T @ V[:, 0]; wS = complex(c[0], -c[1]); wS /= abs(wS)      # as vmc_moments.phase_from_moments
ang = float(np.angle(wS / w0) % np.pi)                              # angle between the moment-derived w_S and the w used for the sign, mod the global sign
json.dump(dict(b1=[b1.real, b1.imag], BH=[BH.real, BH.imag], Ec=float(Ec), w_moments=[wS.real, wS.imag], w_used=[w0.real, w0.imag], angle_mod_pi=min(ang, np.pi - ang), im_weight=float(B[1, 1] / (B[0, 0] + B[1, 1])), E_S_born_mean_site=float(Ec / 64)), open(f'{a.out}/phase.json', 'w'), indent=1)
bad = int((~np.isfinite(A['EL'][:])).sum())
log(f'EXP1_TARGETS DONE n={n} sec={time.time() - t0:.0f} calls_per_s={(n - ndone0) / (time.time() - tl):.1f} nonfinite_EL={bad} clipped_rows={int((A["nclip"][:] > 0).sum())} guard={m1.n_fallback}/{m1.n_checked} w_moments={wS:.6f} angle_mod_pi={min(ang, np.pi - ang):.2e}')
