"""ppsum46_start.py OUT: the symmetric pair-product start psi_0 on the 4x6 torus (exact energy on the full S^z = 0 space, L-BFGS on a
translation-invariant singlet pairing g; port of ppsum_start.py).
For each mean-field BC (bx, by) in {PBC, APBC}^2 (all four allowed on 4x6): (i) free g, 4 restarts; (ii) only if the free optimum's
psi_f is NOT in the ground state's sector: g restricted to each one-dimensional C2v channel of the induced point-group action on g
(gauge found by search, as in the 4x4 code), 3 restarts.  Reported per arm: exact E/N, relative error to E0, overlap, characters of psi_f
(translations, Rx, Ry, I, spin flip), sign error by Born weight, restarts' energies (agreement).
The start = lowest-energy arm whose psi_f has exactly the ground state's characters (all 192), so that one exact round on it is exactly
1 + (number of bond classes) projected pair products.  Output OUT/start.npz, OUT/start.json, PROGRESS lines on stdout."""
import sys, os, json, time
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum46_lib as P
OUT = sys.argv[1]
LX, LY, N = P.LX, P.LY, P.N
T0 = time.time()


def log(s):
    s = f'[{time.time()-T0:7.0f}s] {s}'; print(s, flush=True); open(os.path.join(OUT, 'start.log'), 'a').write(s + '\n')


D, SEC = P.load_or_make_sector(OUT, log=log)
E0 = D['E0_full']; CHI = np.array(D['chi'])
e_s, GS = SEC.ground_state()
xs = np.arange(N) % LX; ys = np.arange(N) // LX


def build(bc):
    E = {}
    for i in range(N):
        for j in range(N):
            dx, dy, s = xs[i] - xs[j], ys[i] - ys[j], 1
            if dx < 0: dx += LX; s *= bc[0]
            if dy < 0: dy += LY; s *= bc[1]
            E.setdefault((dx, dy), np.zeros(N * N))[i * N + j] = s
    cols = {}; A = []; disp = []
    for dy in range(LY):
        for dx in range(LX):
            if dx == 0 and dy == 0: continue
            B = E[(dx, dy)] + E[(dx, dy)].reshape(N, N).T.ravel()
            nz = np.nonzero(B)[0]
            if not len(nz): continue
            key = tuple(nz)
            if key in cols: continue
            cols[key] = len(A); A.append(B / np.abs(B[nz]).max()); disp.append((dx, dy))
    return np.stack(A, 1), np.array(disp)


PG_IDX = [P.GLAB.index((0, 0, ip, 0)) for ip in range(4)]          # E, Rx, Ry, I (no translation, no flip)


def pg_action(A, bc):
    Ap = np.linalg.pinv(A); mats = []
    for gi in PG_IDX:
        pin = np.argsort(P.GP[gi]); best = None
        for gx in range(LX):
            for gy in range(LY):
                Dg = np.where(xs >= gx, bc[0], 1) * np.where(ys >= gy, bc[1], 1)
                tr = np.stack([(Dg[:, None] * A[:, c].reshape(N, N)[np.ix_(pin, pin)] * Dg[None, :]).ravel() for c in range(A.shape[1])], 1)
                M = Ap @ tr
                if np.abs(A @ M - tr).max() < 1e-12:
                    best = M; break
            if best is not None: break
        mats.append(best)
    return mats


def channels(mats):
    out = {}
    for name, ch in (('A1', (1, 1, 1, 1)), ('A2', (1, -1, -1, 1)), ('B1', (1, 1, -1, -1)), ('B2', (1, -1, 1, -1))):
        Pm = sum(c * m for c, m in zip(ch, mats)) / 4
        idem = float(np.abs(Pm @ Pm - Pm).max())
        U, s, _ = np.linalg.svd(Pm); out[name] = (U[:, s > 0.5], idem)
    return out


def energy_and_grad(theta, M):
    f = (M @ theta).reshape(N, N)
    psi = P.psi_f_full(f)
    n = psi @ psi; Hp = P.H_full(psi); E = psi @ Hp / n
    w = 2 * (Hp - E * psi) / n
    gf, _ = P.grad_full(f, w)
    return E, M.T @ gf.ravel()


def optimise(M, rng, restarts, tag):
    best = None; hist = []
    for r in range(restarts):
        th = rng.normal(size=M.shape[1]); tr = []
        def fun(t):
            E, g = energy_and_grad(t, M); tr.append(E)
            if len(tr) % 20 == 0: log(f"PROGRESS start {tag} restart {r} eval {len(tr)} E/N {E/N:.8f}")
            return E, g
        res = minimize(fun, th, jac=True, method='L-BFGS-B', options=dict(maxiter=1000, gtol=1e-10, ftol=1e-15))
        hist.append(dict(E=float(res.fun), nit=int(res.nit), nfev=len(tr)))
        if best is None or res.fun < best[0]: best = (res.fun, res.x)
    return best, hist


def labelled_chars(ch):
    L = P.GLAB
    return dict(Tx=float(ch[L.index((1, 0, 0, 0))]), Ty=float(ch[L.index((0, 1, 0, 0))]), Rx=float(ch[L.index((0, 0, 1, 0))]),
                Ry=float(ch[L.index((0, 0, 2, 0))]), I=float(ch[L.index((0, 0, 3, 0))]), flip=float(ch[L.index((0, 0, 0, 1))]))


rows = []; cand = []
ARM_ID = dict(free=0, A1=1, A2=2, B1=3, B2=4)
APATH = os.path.join(OUT, 'start_arms.npz'); DONE = {}      # per-arm optimum (resume after a kill), rng seeded per arm
if os.path.exists(APATH):
    zz = np.load(APATH)
    for kq in zz.files:
        k_, q_ = kq.split('__'); DONE.setdefault(k_, {})[q_] = zz[kq]
log(f"E0/N {E0/N:.10f} (sector {e_s/N:.10f}); ground-state characters {labelled_chars(CHI)}; sector dimension {SEC.M}")
for bc in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
    A, disp = build(bc)
    arms = [('free', np.eye(A.shape[1]), 4)]
    k = 0
    while k < len(arms):
        name, B, nre = arms[k]; k += 1
        M = A @ B
        key = f"bc{bc[0]:+d}{bc[1]:+d}_{name}"
        if key in DONE:                                      # resume: this arm finished in an earlier job
            E, th, hist = float(DONE[key]['E']), DONE[key]['th'], json.loads(str(DONE[key]['hist'])); log(f"{key}: done before, reused")
        else:
            (E, th), hist = optimise(M, np.random.default_rng([2026, bc[0] + 1, bc[1] + 1, ARM_ID[name]]), nre, f"bc{bc}/{name}")
            DONE[key] = dict(E=np.array(E), th=th, hist=np.array(json.dumps(hist)))
            np.savez(APATH + '.tmp.npz', **{f'{k}__{q}': v for k, d in DONE.items() for q, v in d.items()}); os.replace(APATH + '.tmp.npz', APATH)
        f = (M @ th).reshape(N, N); psi = P.psi_f_full(f)
        if np.linalg.norm(psi) < 1e-10 * np.abs(f).max() ** P.NUP:
            log(f"bc {bc} {name}: psi_f vanishes identically, skipped"); rows.append(dict(bc=bc, arm=name, zero_state=True)); continue
        psi /= np.linalg.norm(psi)
        ch = P.characters_full(psi)
        insec = bool(np.abs(ch - CHI).max() < 1e-8)
        c = SEC.from_full(psi)
        row = dict(bc=bc, arm=name, nparam=int(M.shape[1]), E=float(E), E_per_site=float(E / N), relerr=float((E - E0) / abs(E0)),
                   overlap=float(abs(c @ GS)), sector_weight=float(c @ c), in_sector=insec, chars=labelled_chars(ch),
                   chi_maxdev_from_gs=float(np.abs(ch - CHI).max()), restarts_E_per_site=[h['E'] / N for h in hist],
                   restarts_spread_per_site=float((max(h['E'] for h in hist) - min(h['E'] for h in hist)) / N))
        if insec:
            row['sign_err'] = SEC.sign_error(c, GS); row['EFN'] = SEC.fixed_node(c); row['EFN_rel'] = (row['EFN'] - E0) / abs(E0)
        rows.append(row)
        log(f"bc {bc} {name:4s} P {M.shape[1]:2d} E/N {E/N:.8f} rel {row['relerr']:.3e} in-sector {insec} chars {row['chars']} "
            f"sector weight {row['sector_weight']:.4f} restarts E/N {np.round(row['restarts_E_per_site'], 8)}")
        if insec:
            cand.append((E, bc, name, f / np.abs(f).max(), th, M))
        elif name == 'free':
            mats = pg_action(A, bc)
            if any(m is None for m in mats):
                log(f"bc {bc}: point-group action not closed on the class; no channel arms")
            else:
                for cn, (Bc, idem) in channels(mats).items():
                    log(f"bc {bc} channel {cn}: dim {Bc.shape[1]}, |P^2 - P| {idem:.1e}")
                    if Bc.shape[1] and idem < 1e-10: arms.append((cn, Bc, 3))
        json.dump(dict(rows=rows), open(os.path.join(OUT, 'start.json'), 'w'), indent=1)
cand.sort(key=lambda c: c[0])
assert cand, 'no start in the ground-state sector'
E, bc, name, f, th, M = cand[0]
v0 = SEC.from_full(P.psi_f_full(f)); v0 /= np.linalg.norm(v0)
best_row = [r for r in rows if tuple(r['bc']) == tuple(bc) and r['arm'] == name][0]
log(f"START: bc {bc} arm {name}: E/N {E/N:.8f} (E0/N {E0/N:.8f}, rel {best_row['relerr']:.3e}); FN rel {best_row['EFN_rel']:.3e}; "
    f"sign err {best_row['sign_err']:.3e}; restarts spread/N {best_row['restarts_spread_per_site']:.1e}")
np.savez(os.path.join(OUT, 'start.npz'), f=f, bc=np.array(bc), theta=th, M=M, E=E, E0=E0)
json.dump(dict(rows=rows, start=dict(bc=bc, arm=name, E=float(E), E0=float(E0), row=best_row), wall_s=time.time() - T0),
          open(os.path.join(OUT, 'start.json'), 'w'), indent=1)
log("START DONE")
