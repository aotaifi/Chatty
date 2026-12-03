#!/usr/bin/env python3
"""reach0_known6.py: 6x6 known case for a REACH-0 amplitude copy (STORAGE_PROBLEM.md 'EXPERIMENT 1 ROUND-1 GATE: REGISTERED', line "Known case before the fit").

Target (exact 6x6 tables, eb_tables.py constants): c1(x) = ln max(|u(x)|, e^-60),  u = 1 + ASTAR (E_L[chi_0] - E) = 1 + ASTAR d,
  chi_0 = eb_tables.CHI0 (ln|chi_0| per orbit rep), sign S_R1 (eb_tables.SR1), d = c6_eb/d.npy (eb_tables.prep), ASTAR = -0.121589.
Rows: orbit reps of the 6x6 Sz=0 symmetric sector (D = 15,804,956; group = 288 space-group elements x spin flip; reps from psi0_6x6_table.npz).
Weights (the 8x8 S1 fit's: FN density |B_0|^2 |u|, here  W_i ~ n_i chi_i^2 |u_i|): rows are DRAWN i.i.d. from W (train: 2.0M draws from the orbits with
  hash-split HO = False; held-out: 0.4M draws from the HO orbits; 20% of the orbits held out by cx_lib's hash ((i 2654435761 mod 2^32) >> 7) % 5 == 0).
  Loss = plain mean of (r - c1)^2 over the draws, so the weighted loss is a plain mean.  Held-out score: rms = sqrt(mean over the HO draws of (r - c1)^2),
  baseline = the same at r = 0, ratio = rms / baseline  (lin_s1 8x8: 0.125).
Arms (same rows, loss, optimiser, steps: s1_fit.py recipe = Adam 1e-3, warmup 200, cosine to 2%, clip 1, mb 1024, 55000 steps, float32 net, output layer 0 at init):
  r1       reach 1: ratnet 'lse_lin' (ratnet_lib 4bd298f, FIX D, the lin_s1 class; 14741 parameters) on the one-hop inputs of chi_0 under S_R1:
           per bond [ln rho/10, valid, sgn, isJ1, isJ2, s_i, s_j, h sgn min(rho,20), ln rho (raw, lse/linear channels)], rho_b = chi_0(y_b)/chi_0(x), sgn = S_R1(x) S_R1(y_b).
  r0       reach 0: translation-invariant circular CNN on the 6x6 spin configuration alone (no ratios): 3 x [3x3 circular conv, 26 ch, GELU], global mean, Dense 64 GELU, Dense 1 (0 init).
           Trained with a random one of the 576 group images of the rep (space group x flip; c1 is orbit-invariant) per row; scored with the mean over 16 fixed group images (PRIMARY, fixed before the run;
           the target is exactly orbit-invariant) and also on the bare rep.
  r0_shuf  BROKEN: r0 with the training targets permuted among the training draws (the weights' marginal is kept, the row-target link destroyed).
usage: reach0_known6.py prep OUT | fit OUT ARM [steps] | gate OUT
"""
import os, sys, json, time
sys.dont_write_bytecode = True
import numpy as np

AR = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
CHI0 = f'{AR}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
SR1 = f'{AR}/cycle5_r1/S_R1.npy'
DNPY = f'{AR}/c6_eb/d.npy'
ASTAR = -0.121589
NORB = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/csr/norb.npy'
REPS = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
TAB = '/scratch/a/A.Otaifi/ansatz_runs/c2_t0b_6x6/tables'
M_TR, M_HO = 2_000_000, 400_000
N = 36; NB = 144; NJ1 = 72
HW = np.concatenate([np.full(72, 0.5), np.full(72, 0.25)]); JW = np.concatenate([np.ones(72), np.full(72, 0.5)])


def site(x, y): return (x % 6) + 6 * (y % 6)


def bond_sites():
    nn_, nnn = [], []
    for y in range(6):
        for x in range(6):
            i = site(x, y); nn_ += [(i, site(x + 1, y)), (i, site(x, y + 1))]; nnn += [(i, site(x + 1, y + 1)), (i, site(x + 1, y - 1))]
    b = nn_ + nnn
    return np.array([q[0] for q in b], np.int32), np.array([q[1] for q in b], np.int32)


BI, BJ = bond_sites()


def space_group():
    """288 permutations, st6_sector.space_group (translations x 8 point-group elements)."""
    def pm(f):
        p = np.empty(N, np.int64)
        for y in range(6):
            for x in range(6):
                xx, yy = f(x, y); p[site(x, y)] = site(xx, yy)
        return p
    c4 = pm(lambda x, y: (-y, x)); sx = pm(lambda x, y: (-x, y)); r = np.arange(N); pts = []
    for k in range(4):
        for refl in (False, True):
            q = r.copy()
            for _ in range(k): q = c4[q]
            if refl: q = sx[q]
            pts.append(q)
    out = []
    for ty in range(6):
        for tx in range(6):
            t = pm(lambda x, y: (x + tx, y + ty))
            for q in pts: out.append(t[q])
    return np.array(out)


def log(m): print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {m}', flush=True)


# ------------------------------------------------------------------------------------------------ prep (CPU)
def prep(OUT):
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    chi = np.load(CHI0).astype(np.float64); S = np.load(SR1); d = np.load(DNPY); n = np.load(NORB).astype(np.float64); D = len(chi)
    assert D == len(S) == len(d) == len(n) == 15804956
    u = np.abs(1 + ASTAR * d); c1 = np.log(np.maximum(u, np.exp(-60.0)))
    w = n * np.exp(2 * (chi - chi.max())) * u
    ho = (((np.arange(D, dtype=np.uint32) * np.uint32(2654435761)) >> np.uint32(7)) % np.uint32(5)) == 0
    rng = np.random.default_rng(20261203)
    def draw(mask, M):
        W = np.where(mask, w, 0.0); cdf = np.cumsum(W); cdf /= cdf[-1]
        return np.minimum(np.searchsorted(cdf, rng.random(M)), D - 1), W / W.sum()
    dtr, Wtr = draw(~ho, M_TR); dho, Who = draw(ho, M_HO)
    assert not ho[dtr].any() and ho[dho].all()
    ess = lambda W: float(1 / np.sum(W ** 2))
    rows = np.unique(np.concatenate([dtr, dho])); R = len(rows)
    pos_tr = np.searchsorted(rows, dtr); pos_ho = np.searchsorted(rows, dho)
    log(f'draws train {M_TR} ho {M_HO}; unique rows {R} (train {len(np.unique(dtr))}, ho {len(np.unique(dho))}); Kish ESS train {ess(Wtr):.0f} ho {ess(Who):.0f}; HO orbit fraction {ho.mean():.4f}')
    t1 = np.load(f'{TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{TAB}/nb_J2.npy', mmap_mode='r')
    nb = np.empty((R, NB), np.int32); CH = 1 << 16
    for i in range(0, R, CH):
        q = rows[i:i + CH]; nb[i:i + CH, :NJ1] = t1[q]; nb[i:i + CH, NJ1:] = t2[q]
    v = nb >= 0; iy = np.where(v, nb, rows[:, None])
    lr = np.where(v, chi[iy] - chi[rows][:, None], 0.0); sg = np.where(v, S[rows].astype(np.int8)[:, None] * S[iy].astype(np.int8), 0).astype(np.int8)
    reps = np.load(REPS)['reps'][rows]; X = (((reps[:, None] >> np.arange(N, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1).astype(np.int8)
    log(f'features built {time.time() - t0:.0f}s')
    # known cases on these rows ------------------------------------------------------------
    chk = {}
    vb = X[:, BI] != X[:, BJ]; chk['valid_from_bits_mismatch_rows'] = int((vb != v).any(1).sum())          # bond geometry / bit order of the nb tables
    D0 = 27.0 - 0.5 * (v * JW[None, :]).sum(1); rho = np.exp(lr)
    for sgn in (+1, -1):
        EL = D0 + sgn * (v * HW[None, :] * sg * rho).sum(1); diff = EL - d[rows]
        chk[f'EL_minus_d_sign{sgn:+d}'] = dict(std=float(diff.std()), maxdev_from_median=float(np.abs(diff - np.median(diff)).max()), median=float(np.median(diff)))
    Emom = float(np.median((D0 + (v * HW[None, :] * sg * rho).sum(1)) - d[rows]))
    uh = 1 + ASTAR * (D0 + (v * HW[None, :] * sg * rho).sum(1) - Emom); c1h = np.log(np.maximum(np.abs(uh), np.exp(-60.0)))
    chk['c1_from_inputs_maxdiff'] = float(np.abs(c1h - c1[rows]).max()); chk['E_moments'] = Emom
    chk['PASS'] = bool(chk['valid_from_bits_mismatch_rows'] == 0 and chk['EL_minus_d_sign+1']['maxdev_from_median'] < 1e-9 and chk['c1_from_inputs_maxdiff'] < 1e-8 and chk['EL_minus_d_sign-1']['std'] > 1.0)
    log('KNOWN CASE inputs -> c1: ' + json.dumps(chk)); assert chk['PASS'], 'inputs do not reproduce c1'
    lp = (2 * (chi - chi.max()) + np.log(n) * 0)[rows]    # per-config log amplitude^2 (decade bookkeeping only)
    dec = np.floor((2 * (chi[rows] - chi.max()) - np.log(np.sum(n * np.exp(2 * (chi - chi.max()))))) / np.log(10)).astype(np.int16)
    np.savez(f'{OUT}/data.npz', rows=rows, lr=lr.astype(np.float32), sg=sg, X=X, c1=c1[rows], u=u[rows], dec=dec, pos_tr=pos_tr.astype(np.int32), pos_ho=pos_ho.astype(np.int32))
    json.dump(dict(known_case=chk, M_TR=M_TR, M_HO=M_HO, rows=int(R), ess_train=ess(Wtr), ess_ho=ess(Who), ho_orbit_frac=float(ho.mean()),
                   rms_c1_train_draws=float(np.sqrt(np.mean(c1[dtr] ** 2))), rms_c1_ho_draws=float(np.sqrt(np.mean(c1[dho] ** 2))),
                   rms_c1_unweighted_all=float(np.sqrt(np.mean(c1 ** 2)))), open(f'{OUT}/prep.json', 'w'), indent=1)
    log(f'PREP DONE {time.time() - t0:.0f}s')


# ------------------------------------------------------------------------------------------------ nets
def build_nets():
    import jax, jax.numpy as jnp, flax.linen as nn
    LRS, SUM_SCALE, K_LSE, K_LIN, LIN_S, LN_RHO_MAX, NEG, P_EMPTY = 10.0, 1.0 / 16.0, 8, 4, 10.0, 80.0, -1e30, -30.0
    JWj = jnp.asarray(JW, jnp.float32)

    def lse_pool(lr, g, valid):
        vb = (valid > 0)[..., None]; z = jnp.where(vb, lr[..., None] + g, jnp.asarray(NEG, g.dtype))
        m = jax.lax.stop_gradient(jnp.max(z, axis=1, keepdims=True)); P = m[:, 0, :] + jnp.log(jnp.sum(jnp.exp(z - m), axis=1))
        return jnp.where(jnp.any(vb, axis=1), P, jnp.asarray(P_EMPTY, P.dtype))

    class Psi(nn.Module):
        @nn.compact
        def __call__(self, f):
            h = nn.gelu(nn.Dense(64)(f)); return nn.gelu(nn.Dense(64)(h))

    class RatNet(nn.Module):          # ratnet_lib.RatNet(pool='lse_lin', spin_mode='sym'), float32
        @nn.compact
        def __call__(self, F):
            lr_raw = F[..., -1]; F = F[..., :-1]; psi = Psi(); z = psi(F)
            perm = list(range(F.shape[-1])); perm[5], perm[6] = 6, 5
            z = 0.5 * (z + psi(F[..., perm])); s = jnp.sum(z * F[..., 1:2], axis=1) * SUM_SCALE
            g = nn.Dense(K_LSE, name='lse_head')(z); P = lse_pool(lr_raw, g, F[..., 1])
            D0 = 27.0 - 0.5 * jnp.sum(F[..., 1] * JWj[None, :], axis=1)
            s = jnp.concatenate([s, P / 10.0, (D0 / 10.0)[:, None]], axis=1)
            c = nn.Dense(K_LIN, name='lin_head')(z)
            bk = self.param('lin_b', nn.initializers.zeros, (K_LIN,)); dk = self.param('lin_d', nn.initializers.zeros, (K_LIN,))
            rho = jnp.exp(jnp.minimum(lr_raw, LN_RHO_MAX)); tot = jnp.sum(c * (F[..., 1] * rho)[..., None], axis=1)
            arg = tot + bk[None, :] + dk[None, :] * D0[:, None]; s = jnp.concatenate([s, jnp.arcsinh(arg / LIN_S)], axis=1)
            h = nn.gelu(nn.Dense(64)(s)); h = nn.gelu(nn.Dense(64)(h))
            return nn.Dense(1, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)(h)[:, 0]

    class CNN(nn.Module):             # reach 0: spins only, translation invariant (circular conv + global mean)
        ch: int = 26
        @nn.compact
        def __call__(self, X):        # X (R, 36) +-1 float32, site = x + 6 y
            h = X.reshape(-1, 6, 6, 1)
            for _ in range(3):
                h = jnp.pad(h, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='wrap'); h = nn.gelu(nn.Conv(self.ch, (3, 3), padding='VALID')(h))
            h = jnp.mean(h, axis=(1, 2)); h = nn.gelu(nn.Dense(64)(h))
            return nn.Dense(1, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)(h)[:, 0]

    BIj, BJj, HWj = jnp.asarray(BI), jnp.asarray(BJ), jnp.asarray(HW, jnp.float32)
    isj1 = jnp.asarray((np.arange(NB) < NJ1).astype(np.float32))

    def r1_features(lr, sg, X):       # lr (R,144) f32 raw ln rho, sg (R,144) int8 (0 invalid), X (R,36) int8
        v = (sg != 0).astype(jnp.float32); sgf = sg.astype(jnp.float32); lrc = jnp.clip(lr, -30.0, 30.0) * v; Xf = X.astype(jnp.float32)
        cols = [lrc / LRS, v, sgf, isj1[None, :] * v, v - isj1[None, :] * v, Xf[:, BIj] * v, Xf[:, BJj] * v,
                HWj[None, :] * sgf * jnp.minimum(jnp.exp(lrc), 20.0) * v, lr * v]
        return jnp.stack(cols, -1)
    return jax, jnp, RatNet(), CNN(), r1_features


# ------------------------------------------------------------------------------------------------ fit
def fit(OUT, ARM, steps=55000):
    assert ARM in ('r1', 'r0', 'r0_shuf')
    D_ = os.path.join(OUT, ARM); os.makedirs(D_, exist_ok=True); t0 = time.time(); pf = open(f'{D_}/progress.txt', 'a')
    global log
    def log_(m): s = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {m}'; pf.write(s + '\n'); pf.flush(); print(s, flush=True)
    log = log_
    import jax
    jax.config.update('jax_enable_x64', True)
    jax, jnp, RN, CNN, r1_features = build_nets()
    from jax.flatten_util import ravel_pytree
    z = np.load(f'{OUT}/data.npz'); c1 = z['c1']; pos_tr, pos_ho = z['pos_tr'], z['pos_ho']; dec = z['dec']; uu = z['u']
    log(f'[{ARM}] start host {os.uname().nodename} devices {jax.devices()} steps {steps} rows {len(c1)} draws tr {len(pos_tr)} ho {len(pos_ho)}')
    lr_d = jnp.asarray(z['lr']); sg_d = jnp.asarray(z['sg']); X_d = jnp.asarray(z['X']); c1_d = jnp.asarray(c1, jnp.float32)
    ptr_d = jnp.asarray(pos_tr); tgt_tr = c1[pos_tr].copy()
    if ARM == 'r0_shuf': tgt_tr = tgt_tr[np.random.default_rng(99).permutation(len(tgt_tr))]
    tgt_d = jnp.asarray(tgt_tr, jnp.float32)
    G = np.concatenate([space_group()] * 2); Gsgn = np.concatenate([np.ones(288), -np.ones(288)]); G_d = jnp.asarray(G, jnp.int32); Gs_d = jnp.asarray(Gsgn, jnp.float32)
    # note: X'[:, p[i]] = X[:, i]; a gather with p itself is the inverse image, a group element too
    r1 = ARM == 'r1'; model = RN if r1 else CNN
    key0 = jax.random.PRNGKey(8000 if r1 else 8001)
    init_in = jnp.zeros((2, NB, 9), jnp.float32) if r1 else jnp.zeros((2, 36), jnp.float32)
    theta, unravel = ravel_pytree(model.init(key0, init_in)['params']); npar = int(theta.size); log(f'[{ARM}] params {npar}')
    mb, lr0, wu, endf, clipn = 1024, 1e-3, 200, 0.02, 1.0

    def net(th, rows, gidx):          # rows (B,) indices into the row table; gidx (B,) group element or None
        p = unravel(th)
        if r1: return model.apply({'params': p}, r1_features(lr_d[rows], sg_d[rows], X_d[rows]))
        X = X_d[rows].astype(jnp.float32)
        if gidx is not None: X = X[jnp.arange(X.shape[0])[:, None], G_d[gidx]] * Gs_d[gidx][:, None]
        return model.apply({'params': p}, X)

    @jax.jit
    def step_fn(th, m, v, t, key, ptr, tgt):
        key, k1, k2 = jax.random.split(key, 3); j = jax.random.randint(k1, (mb,), 0, ptr.shape[0]); rows = ptr[j]
        gidx = None if r1 else jax.random.randint(k2, (mb,), 0, 576)
        loss, g = jax.value_and_grad(lambda q: jnp.mean((net(q, rows, gidx) - tgt[j]) ** 2))(th)
        gn = jnp.sqrt(jnp.sum(g ** 2)); g = g * jnp.minimum(1.0, clipn / (gn + 1e-12))
        lr_t = lr0 * jnp.where(t < wu, (t + 1) / wu, endf + (1 - endf) * 0.5 * (1 + jnp.cos(jnp.pi * (t - wu) / max(1, steps - wu))))
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2; mh = m / (1 - 0.9 ** (t + 1)); vh = v / (1 - 0.999 ** (t + 1))
        return th - lr_t * mh / (jnp.sqrt(vh) + 1e-8), m, v, key, loss

    TTA = jnp.asarray(np.random.default_rng(5).integers(0, 576, 16), jnp.int32)
    def pred_chunk(th, rows, mode):   # mode 0: bare rep; 1: mean over the 16 fixed group images
        if r1 or mode == 0: return net(th, rows, None)
        return jnp.mean(jnp.stack([net(th, rows, jnp.full(rows.shape, g, jnp.int32)) for g in TTA]), axis=0)
    pred_chunk = jax.jit(pred_chunk, static_argnums=2)

    def predict(th, rows, mode, ch=8192):
        out = []
        for i in range(0, len(rows), ch):
            q = rows[i:i + ch]; k = len(q); q = np.concatenate([q, np.repeat(q[:1], ch - k)]) if k < ch else q
            out.append(np.asarray(pred_chunk(th, jnp.asarray(q, jnp.int32), mode))[:k])
        return np.concatenate(out).astype(np.float64)
    ho_sub = pos_ho[:50000]; tr_sub = pos_tr[:50000]; c1_ho_sub = c1[ho_sub]; base_sub = float(np.sqrt(np.mean(c1_ho_sub ** 2)))
    def ho_quick(th, mode=1): e = predict(th, ho_sub, mode) - c1_ho_sub; return float(np.sqrt(np.mean(e ** 2)))
    m = jnp.zeros_like(theta); v = jnp.zeros_like(theta); key = jax.random.PRNGKey(1); curve = [(0, ho_quick(theta))]; tl = time.time(); acc = []; lossc = []; secs = []
    log(f'[{ARM}] HO(50k subset) step 0 rms {curve[0][1]:.6f} (r = 0 baseline {base_sub:.6f})')
    for t in range(steps):
        theta, m, v, key, loss = step_fn(theta, m, v, jnp.asarray(t, jnp.int32), key, ptr_d, tgt_d); acc.append(loss)
        if (t + 1) % 100 == 0:
            la = float(np.mean([float(a) for a in acc])); acc = []; lossc.append((t + 1, la)); secs.append((time.time() - tl) / 100); tl = time.time()
            if (t + 1) % 1000 == 0: log(f'[{ARM}] step {t + 1}/{steps} train_loss {la:.4e} s/step {secs[-1]:.4f}')
            if not np.isfinite(la): log('FAILED non-finite loss'); sys.exit(6)
        if (t + 1) % 500 == 0 or t + 1 == steps:
            curve.append((t + 1, ho_quick(theta)));
            if (t + 1) % 5000 == 0: log(f'[{ARM}] HO(50k) step {t + 1} rms {curve[-1][1]:.6f} ratio {curve[-1][1] / base_sub:.4f}')
    np.save(f'{D_}/theta_last.npy', np.asarray(theta, np.float32))
    # final scores on all held-out draws ------------------------------------------------------
    c1_ho = c1[pos_ho]; u_ho = uu[pos_ho]; res = dict(arm=ARM, steps=steps, npar=npar, wall_s=time.time() - t0, median_s_per_step=float(np.median(secs)))
    base = float(np.sqrt(np.mean(c1_ho ** 2))); res['baseline_r0'] = base
    for mode, nm in ((1, 'tta16'), (0, 'bare')):
        if r1 and mode == 0: continue
        r = predict(theta, pos_ho, mode); e = r - c1_ho; rms = float(np.sqrt(np.mean(e ** 2)))
        # secondary weights n chi^2 (without |u|): reweight the |u|-weighted draws by 1/|u|
        w2 = 1.0 / np.maximum(u_ho, 1e-300); rms2 = float(np.sqrt(np.sum(w2 * e ** 2) / np.sum(w2))); b2 = float(np.sqrt(np.sum(w2 * c1_ho ** 2) / np.sum(w2)))
        # jackknife-ish error: split the HO draws into 10 contiguous blocks (draws are iid)
        blk = [float(np.sqrt(np.mean(e[i::10] ** 2)) / np.sqrt(np.mean(c1_ho[i::10] ** 2))) for i in range(10)]
        res[nm] = dict(rms=rms, ratio=rms / base, ratio_blocks_sd=float(np.std(blk) / np.sqrt(10)), ratio_nchi2=rms2 / b2,
                       by_decade={int(k): dict(n_draws=int((dec[pos_ho] == k).sum()), ratio=float(np.sqrt(np.mean(e[dec[pos_ho] == k] ** 2)) / np.sqrt(np.mean(c1_ho[dec[pos_ho] == k] ** 2))),
                                               rms=float(np.sqrt(np.mean(e[dec[pos_ho] == k] ** 2)))) for k in np.unique(dec[pos_ho]) if (dec[pos_ho] == k).sum() >= 200})
    rt = predict(theta, pos_tr[:200000], 1 if not r1 else 0); et = rt - c1[pos_tr[:200000]]
    res['train_rms_200k_draws'] = float(np.sqrt(np.mean(et ** 2))) if ARM != 'r0_shuf' else None
    res['train_rms_vs_true_c1_200k'] = float(np.sqrt(np.mean(et ** 2)))
    cu = np.array([c for _, c in curve]); st = np.array([s for s, _ in curve]); hi = lambda f: float(cu[np.searchsorted(st, int(f * steps))])
    lc = np.array([l for _, l in lossc]); ls = np.array([s for s, _ in lossc]); n10 = max(1, len(lc) // 10)
    res['convergence'] = dict(ho50k_at_90pct=hi(0.9), ho50k_at_100pct=hi(1.0), ho50k_rel_change_last10pct=hi(0.9) / hi(1.0) - 1,
                              train_loss_mean_last10pct=float(lc[-n10:].mean()), train_loss_mean_prev10pct=float(lc[-2 * n10:-n10].mean()),
                              train_loss_rel_change_last10pct=float(lc[-n10:].mean() / lc[-2 * n10:-n10].mean() - 1))
    res['ho_curve'] = curve; res['loss_curve_every_1000'] = [(int(s), float(l)) for s, l in lossc if s % 1000 == 0]
    json.dump(res, open(f'{D_}/fit_result.json', 'w'), indent=1)
    key_ = 'tta16' if not r1 else 'tta16' if 'tta16' in res else 'bare'
    log(f'[{ARM}] FIT_DONE npar {npar} rms_ho {res[key_]["rms"]:.6f} baseline {base:.6f} ratio {res[key_]["ratio"]:.4f} (bare {res.get("bare", {}).get("ratio")}) wall {res["wall_s"]:.0f}s')


# ------------------------------------------------------------------------------------------------ gate + report
def gate(OUT):
    P = json.load(open(f'{OUT}/prep.json')); R = {a: json.load(open(f'{OUT}/{a}/fit_result.json')) for a in ('r1', 'r0', 'r0_shuf') if os.path.exists(f'{OUT}/{a}/fit_result.json')}
    if len(R) < 3: print('VERDICT_REACH0_KNOWN6 FAIL missing arms ' + str(sorted(set(('r1', 'r0', 'r0_shuf')) - set(R)))); sys.exit(1)
    key = lambda r: r['tta16'] if 'tta16' in r else r['bare']
    r1 = key(R['r1'])['ratio']; r0 = key(R['r0'])['ratio']; r0b = R['r0']['bare']['ratio']; sh = key(R['r0_shuf'])['ratio']
    close = r0 <= 2 * r1; sep = sh >= 3 * r0
    conv = {a: R[a]['convergence'] for a in R}
    cv_ok = all(abs(c['ho50k_rel_change_last10pct']) < 0.05 and abs(c['train_loss_rel_change_last10pct']) < 0.05 for c in conv.values())
    v = ('PASS' if (close and sep and cv_ok) else 'FAIL')
    L = ['# REPORT: 6x6 known case for a reach-0 amplitude copy (reach0_known6.py)', '',
         'Target c1 = ln|u|, u = 1 + ASTAR (E_L[chi_0] - E), chi_0 = eb_tables.CHI0 under S_R1, ASTAR = -0.121589, d from c6_eb/d.npy (eb_tables.prep). Exact 6x6 tables, 15,804,956 orbit reps.',
         'Weights: n chi^2 |u| (the 8x8 S1 weights), rows drawn i.i.d. from the weight (2.0M train draws, 0.4M held-out draws), 20% of orbits held out by hash.',
         f'Rows: {P["rows"]} unique orbits; Kish ESS train {P["ess_train"]:.0f}, held-out {P["ess_ho"]:.0f}. rms c1 at r = 0 on held-out draws: {R["r1"]["baseline_r0"]:.5f}.', '',
         '| arm | params | held-out ratio (primary) | +-1 sd (10 blocks) | bare-rep ratio | ratio under n chi^2 weights | train rms vs true c1 |', '|---|---|---|---|---|---|---|']
    for a, nm in (('r1', 'R1 reach-1 ratnet lse_lin (lin_s1 class)'), ('r0', 'R0 reach-0 circular CNN (spins only)'), ('r0_shuf', 'R0 on shuffled targets (BROKEN)')):
        k = key(R[a]); L.append(f'| {nm} | {R[a]["npar"]} | {k["ratio"]:.4f} | {k["ratio_blocks_sd"]:.4f} | {R[a].get("bare", {}).get("ratio", float("nan")):.4f} | {k["ratio_nchi2"]:.4f} | {R[a]["train_rms_vs_true_c1_200k"]:.5f} |')
    L += ['', f'R0/R1 = {r0 / r1:.2f} (PASS line <= 2): {"met" if close else "NOT met"}.  Broken/true R0 = {sh / r0:.2f} (line >= 3): {"met" if sep else "NOT met"}.',
          'Convergence, relative change over the last 10% of the steps (HO rms on a fixed 50k held-out subset; mean train loss vs the preceding 10%): ' +
          '; '.join(f'{a}: HO {c["ho50k_rel_change_last10pct"]:+.4f}, train loss {c["train_loss_rel_change_last10pct"]:+.4f}' for a, c in conv.items()) + f'. Both fits converged (< 5% each): {cv_ok}.', '',
          'By decade of the per-configuration probability (held-out, ratio rms/rms at r = 0), arms R1 / R0:']
    d1 = key(R['r1'])['by_decade']; d0 = key(R['r0'])['by_decade']
    for k in sorted(d1, key=int): L.append(f'  decade {k}: n_draws {d1[k]["n_draws"]}: R1 {d1[k]["ratio"]:.3f}  R0 {d0.get(k, {}).get("ratio", float("nan")):.3f}')
    L += ['', f'VERDICT_REACH0_KNOWN6 {v}: R1 {r1:.4f}, R0 {r0:.4f} (R0/R1 {r0 / r1:.2f}), broken {sh:.4f} (broken/true {sh / r0:.2f}), converged {cv_ok}']
    open(f'{OUT}/REPORT.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[-2:]))
    json.dump(dict(r1=r1, r0=r0, r0_bare=r0b, broken=sh, verdict=v, conv=conv), open(f'{OUT}/result.json', 'w'), indent=1)
    sys.exit(0 if v == 'PASS' else 2)


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'prep': prep(a[2])
    elif a[1] == 'fit': fit(a[2], a[3], int(a[4]) if len(a) > 4 else 55000)
    elif a[1] == 'gate': gate(a[2])
