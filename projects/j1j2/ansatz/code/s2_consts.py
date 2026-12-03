"""s2_consts.py OUTDIR [--ns 6000] [--kbonds 0] [--theta1 PATH]: alpha_2, E_2 of psi_1 (the S1 guide): its own p = 0 / p = 1 Lanczos moments, the SAME moment definitions and formula as consts.json (experiments/gfmc_fn_lattice/vmc_moments.py):
  a(x) = E_L[psi_1](x) - E_ref = (H' psi_1)/psi_1,  g(x) = (H'^2 psi_1)/psi_1 = (diag(x) - E_ref) a(x) + sum_b H_b [psi_1(y_b)/psi_1(x)] a(y_b)         (H' = H - E_ref, real guide: w = +-1, v/|v| = s)
  m1 = <a>, m2 = <a^2> (= <g>, check), m3 = <a g>, m4 = <g^2>, averages over x ~ |psi_1|^2;  alpha = (mu3 - sqrt(mu3^2 + 4 mu2^3)) / (2 mu2^2), E_2 = E = E_ref + m1  (vmc_moments.lanczos_from_moments).
SAMPLING (the one difference from vmc_moments.py, which runs fresh Metropolis chains of the guide): exact |B_0|^2 draws (pool_x/prod beta = 1 rows, all decades, 40 independent files) reweighted by |psi_1|^2/|B_0|^2 = exp(2 r_1(x)) (self-normalised;
  r_1 rms ~5% so the ESS is ~99%, exp1_ess_reweight.py did the same for the snapshot).  This removes the thermalisation and the proposal cost (every Metropolis proposal of psi_1 would need B_0 one hop out of y).
COST CONTROL: g needs E_L[psi_1] at every anti-aligned neighbour y_b (3 hops of B_0 from x): --kbonds 0 = all bonds (exact, ~144 builder rows per sample); --kbonds k > 0 = k bonds per sample drawn with probability ~ |H_b psi_1(y_b)/psi_1(x)|, Horvitz-Thompson (unbiased for m3,
  m4 is biased up by the sampling variance; alpha needs mu2, mu3 only).  Errors: delete-one-file jackknife of the whole nonlinear function.
Output OUTDIR/consts.json (alpha, E, w [-1 or +1 sign convention of the guide: the S1 guide has the sign of M1, w not used], mu2, mu3, mu4, errors, ESS, builder rows, seconds), sums.npz.  Last line: 'S2_CONSTS DONE ...'."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
S1 = os.environ.get('S2_STAGE1', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1')
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--theta1', default=f'{S1}/fit_lin_s1/theta_last.npy'); ap.add_argument('--ns', type=int, default=6000); ap.add_argument('--kbonds', type=int, default=0)
ap.add_argument('--seed', type=int, default=11); ap.add_argument('--pooldir', default='/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod'); ap.add_argument('--xs', type=int, default=32, help='samples per builder pass')
ap.add_argument('--rchunk', type=int, default=256); ap.add_argument('--audit_tol', type=float, default=1e-11); ap.add_argument('--audit', type=int, default=2); ap.add_argument('--ref', default=os.path.join(HERE, '..', '..', '..', '..', 'inputs', 'm1_vmc_pooled.json'), help='M1 vmc_pooled.json (B_0 moments, control variate)'); ap.add_argument('--ckpt_every', type=int, default=20)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); log = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True)
import jax
if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('no CUDA device; set G8_ALLOW_CPU=1 for a CPU test')
import s1_8x8_lib as S1L, s2_lib as L
# ---- draws: beta = 1 rows of every file, a random subset of ns (seeded), file id kept for the jackknife
rng = np.random.default_rng(a.seed); W_, F_ = [], []
for t in range(1, 41):
    q = np.load(f'{a.pooldir}/out_{t}.npz'); m = q['beta'] == 1.0; W_.append(q['words'][m]); F_.append(np.full(int(m.sum()), t, np.int16))
W_ = np.concatenate(W_); F_ = np.concatenate(F_); sel = np.sort(rng.choice(len(W_), a.ns, replace=False)); words = W_[sel]; fid = F_[sel]
log(f'[s2_consts] {a.ns} of {len(W_)} beta=1 draws, files {len(np.unique(fid))}, kbonds {a.kbonds}, theta1 {S1L.sha256(a.theta1)[:12]}')
B8 = L.Builder8(a.theta1, wchunk=256, tswc=32, audit=2, audit_tol=a.audit_tol); HW = B8.HW; hwb = HW
def build(Xr):
    """E_L[psi_1] of rows Xr (any count) in builder passes of rchunk rows (padded)."""
    out = []; n = len(Xr)
    for i in range(0, n, a.rchunk):
        X = Xr[i:i + a.rchunk]; m = len(X)
        if m < a.rchunk: X = np.concatenate([X, np.repeat(X[:1], a.rchunk - m, 0)])
        o = B8.eval_rows(X, el0=True); out.append((o['EL'][:m], o['EL0'][:m]))
    return (np.concatenate([q[0] for q in out]), np.concatenate([q[1] for q in out])) if out else (np.zeros(0), np.zeros(0))
ns = a.ns; r1 = np.zeros(ns); EL = np.zeros(ns); diag = np.zeros(ns); S3 = np.zeros(ns); EL0 = np.zeros(ns); S30 = np.zeros(ns); nb_rows = 0   # S3 = sum_b H_b rr_b EL1(y_b) (HT-estimated), EL(y) minus E_ref applied later: sum_b H_b rr_b (EL(y)-Eref) = S3 - Eref * sum_b H_b rr_b = S3 - Eref (EL - diag)
t0 = time.time(); rg = np.random.default_rng(a.seed + 1); ck = f'{a.out}/ckpt.npz'; start = 0
if os.path.exists(ck): c = np.load(ck); r1, EL, diag, S3, EL0, S30 = c['r1'], c['EL'], c['diag'], c['S3'], c['EL0'], c['S30']; start = int(c['done']); log(f'resume at {start}')
for i in range(start, ns, a.xs):
    j = min(ns, i + a.xs); X = S1L.unpack_words(words[i:j]).astype(np.int8); m = j - i
    o = B8.eval_rows(X, keep=True, el0=True); r1[i:j] = o['r_x']; EL[i:j] = o['EL']; diag[i:j] = o['diag']; EL0[i:j] = o['EL0']
    wi, bi, Y = o['wi'], o['bi'], o['Y']
    rr = o['sgn'] * np.exp(o['lnrho'] + o['r_y'] - o['r_x'][wi])                       # psi_1(y_b)/psi_1(x)
    if a.kbonds <= 0: pick = np.arange(len(wi)); ht = np.ones(len(wi))
    else:
        mag = np.abs(HW[bi] * rr) + 1e-300; pick = []; ht = []
        for k_ in range(m):
            ids = np.nonzero(wi == k_)[0]; p = mag[ids] / mag[ids].sum(); ch = rg.choice(len(ids), a.kbonds, p=p); pick.append(ids[ch]); ht.append(1.0 / (a.kbonds * p[ch]))
        pick = np.concatenate(pick); ht = np.concatenate(ht)
    ELy, EL0y = build(Y[pick]); nb_rows += len(pick); rr0 = o['sgn'] * np.exp(o['lnrho'])
    S30[i:j] = np.bincount(wi[pick], weights=ht * HW[bi[pick]] * rr0[pick] * EL0y, minlength=m)
    S3[i:j] = np.bincount(wi[pick], weights=ht * HW[bi[pick]] * rr[pick] * ELy, minlength=m)
    if ((i // a.xs) % a.ckpt_every == 0) or j == ns:
        np.savez(ck + '.tmp.npz', r1=r1, EL=EL, diag=diag, S3=S3, EL0=EL0, S30=S30, done=j); os.replace(ck + '.tmp.npz', ck)
        log(f'[s2_consts] PROGRESS {j}/{ns} samples elapsed {time.time() - t0:.0f}s builder rows {B8.n_rows} fallback {B8.stats()["n_fallback_walkers"]}/{B8.stats()["n_guarded"]}')
sec = time.time() - t0
# ---- moments (self-normalised weights exp(2 r_1)), jackknife over files
w = np.exp(2.0 * (r1 - r1.max())); ESS = float(w.sum() ** 2 / np.sum(w ** 2)); REF = json.load(open(a.ref)); ref = dict(E=REF['E']['value'], mu2=REF['var']['value'], mu3=REF['mu3']['value'])
def mom_of(ELv, S3v, ww, idx):
    ww = ww[idx] / ww[idx].sum(); Er = float(np.sum(ww * ELv[idx])); ae = ELv[idx] - Er; g = (diag[idx] - Er) * ae + (S3v[idx] - Er * (ELv[idx] - diag[idx]))
    m1 = float(np.sum(ww * ae)); m2 = float(np.sum(ww * ae ** 2)); m3 = float(np.sum(ww * ae * g)); gm = float(np.sum(ww * g)); mu2 = m2 - m1 ** 2; mu3 = m3 - 3 * m1 * m2 + 2 * m1 ** 3
    return dict(E=Er + m1, mu2=mu2, mu3=mu3, m2=m2, g_mean=gm)
def al(mu2, mu3): return (mu3 - np.sqrt(mu3 ** 2 + 4 * mu2 ** 3)) / (2 * mu2 ** 2)
def moments(idx):
    p1 = mom_of(EL, S3, w, idx); p0 = mom_of(EL0, S30, np.ones(ns), idx)               # psi_1 (weights e^{2 r_1}) and B_0 (weights 1) on the SAME draws
    out = dict(plain=dict(p1, alpha=float(al(p1['mu2'], p1['mu3']))), b0_plain=dict(p0, alpha=float(al(p0['mu2'], p0['mu3']))))
    cv = dict(E=ref['E'] + p1['E'] - p0['E'], mu2=ref['mu2'] + p1['mu2'] - p0['mu2'], mu3=ref['mu3'] + p1['mu3'] - p0['mu3']); cv['alpha'] = float(al(cv['mu2'], cv['mu3'])); out['cv'] = cv
    return out
full = moments(np.arange(ns)); files = np.unique(fid); jk = [moments(np.nonzero(fid != f)[0]) for f in files]; nf = len(files)
def jerr(key, k): v = np.array([x[key][k] for x in jk]); return float(np.sqrt((nf - 1) / nf * np.sum((v - v.mean()) ** 2)))
err = {key: {k: jerr(key, k) for k in ('E', 'mu2', 'mu3', 'alpha')} for key in ('plain', 'cv', 'b0_plain')}
# GATE ESTIMATE = the control-variate one (M1's B_0 moments + the psi_1 - B_0 difference on the same draws); its error: jackknife of the difference, M1's own error added in quadrature below
res = dict(alpha=full['cv']['alpha'], E=full['cv']['E'], w=[1.0, 0.0], mu2=full['cv']['mu2'], mu3=full['cv']['mu3'], err=err['cv'], err_m1_reference=dict(E=REF['E']['err'], mu2=REF['var']['err'], mu3=REF['mu3']['err'], alpha=REF['alpha']['err']),
           plain=full['plain'], plain_err=err['plain'], b0_on_same_draws=full['b0_plain'], b0_err=err['b0_plain'], m1_reference=ref, check_m2_vs_gmean=[full['plain']['m2'], full['plain']['g_mean']], ESS=ESS, ns=ns, kbonds=a.kbonds, builder_rows=B8.n_rows, sec=sec, theta1=a.theta1, seed=a.seed,
           note='psi_1 = S1 guide (real, sign s = sgn(M1)). alpha, E = control-variate estimate: M1 vmc_pooled B_0 moments + (psi_1 - B_0) moment difference on the same beta=1 draws (r_1 ~ 5% so the heavy-tailed noise cancels); plain = no control variate.')
json.dump(res, open(f'{a.out}/consts.json', 'w'), indent=1); np.savez(f'{a.out}/sums.npz', r1=r1, EL=EL, diag=diag, S3=S3, EL0=EL0, S30=S30, fid=fid, words=words)
log('S2_CONSTS DONE ' + json.dumps({k: res[k] for k in ('alpha', 'E', 'err', 'plain_err', 'b0_err', 'ESS', 'builder_rows', 'sec')}))
