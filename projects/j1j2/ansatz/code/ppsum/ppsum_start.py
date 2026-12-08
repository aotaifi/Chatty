"""ppsum_start.py: the symmetric pair-product start psi_0 at 4x4 (exact energy, full space, L-BFGS on the free translation-invariant g).
For each mean-field BC (pp8_tinv: (1,1), (-1,-1), (1,-1)): (i) free g, (ii) g restricted to each one-dimensional C4v channel of the
induced action on g (point group acts on the class up to a diagonal +-1 gauge, found by search; (1,-1) has no 90-degree rotation).
Reported per arm: exact E/N, overlap with the ground state, characters of psi_f (min over the 128 group elements), sign error by Born weight.
The start = lowest-energy arm whose psi_f has all 128 characters +1 (the ground state's sector), so that one exact round is exactly three
symmetry-summed pair products (part 1 b). Output <out>/start.npz, <out>/start.json."""
import sys, os, json, time
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'pp8_pure'))
import ppsum_lib as P, pp8_tinv as TV
OUT = sys.argv[1] if len(sys.argv) > 1 else '/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_4x4'
E0, GS = P.ground_state()
xs = np.arange(16) % 4; ys = np.arange(16) // 4


def pg_action(A, bc):
    """P x P matrices Rhat with theta -> theta' such that A theta' = vec(D (f o R) D) for the 8 point-group ops (None if not in the class)."""
    Ap = np.linalg.pinv(A); mats = []
    for p in P.GPERM[:8]:
        pin = np.argsort(p); best = None
        for gx in range(4):
            for gy in range(4):
                D = np.where(xs >= gx, bc[0], 1) * np.where(ys >= gy, bc[1], 1)
                M = np.zeros((A.shape[1], A.shape[1]))
                for c in range(A.shape[1]):
                    f = A[:, c].reshape(16, 16)[np.ix_(pin, pin)]
                    g = (D[:, None] * f * D[None, :]).ravel(); M[:, c] = Ap @ g
                if np.abs(A @ M - np.stack([(D[:, None] * A[:, c].reshape(16, 16)[np.ix_(pin, pin)] * D[None, :]).ravel() for c in range(A.shape[1])], 1)).max() < 1e-12:
                    best = M; break
            if best is not None: break
        mats.append(best)
    return mats


def channels(mats):
    """basis of each 1-d C4v channel: projector sum_R chi(R) Rhat / 8 for the four 1-d irreps (characters from the ops' class)."""
    # classify the 8 ops by (rotation k, reflection) as built in ppsum_lib.site_perms: index = 2k + refl
    out = {}
    for name, chi in (('A1', lambda k, r: 1), ('A2', lambda k, r: -1 if r else 1),
                      ('B1', lambda k, r: (-1) ** k), ('B2', lambda k, r: (-1) ** k * (-1 if r else 1))):
        Pm = sum(chi(i // 2, i % 2) * mats[i] for i in range(8)) / 8
        U, s, _ = np.linalg.svd(Pm); out[name] = U[:, s > 0.5]
    return out


def energy_and_grad(theta, M):
    f = (M @ theta).reshape(16, 16)
    psi, G = P.psi_and_adj(f)
    n = psi @ psi; Hp = P.H @ psi; E = psi @ Hp / n
    w = 2 * (Hp - E * psi) / n
    gf = P.grad_f_from_w(w, G).ravel()
    return E, M.T @ gf


def optimise(M, rng, restarts=6):
    best = None; hist = []
    for r in range(restarts):
        th = rng.normal(size=M.shape[1])
        tr = []
        def fun(t):
            nt = np.linalg.norm(t); E, g = energy_and_grad(t, M)
            tr.append(E); return E, g
        res = minimize(fun, th, jac=True, method='L-BFGS-B', options=dict(maxiter=3000, gtol=1e-10, ftol=1e-15))
        hist.append(dict(E=float(res.fun), nit=int(res.nit), trace=[float(x) for x in tr[::max(1, len(tr) // 40)]]))
        if best is None or res.fun < best[0]: best = (res.fun, res.x)
    return best, hist


t0 = time.time(); rng = np.random.default_rng(2026)
rows = []; cand = []
for bc in ((1, 1), (-1, -1), (1, -1)):
    A, disp = TV.build(4, bc)
    arms = {'free': np.eye(A.shape[1])}
    mats = pg_action(A, bc)
    if all(m is not None for m in mats):
        for k, B in channels(mats).items():
            if B.shape[1]: arms[k] = B
    for name, B in arms.items():
        M = A @ B
        (E, th), hist = optimise(M, rng)
        f = (M @ th).reshape(16, 16); psi = P.psi_f(f); psi /= np.linalg.norm(psi)
        ch = P.characters(psi); ov = abs(psi @ GS)
        row = dict(bc=bc, arm=name, nparam=int(M.shape[1]), E=float(E), E_per_site=float(E / 16), relerr=float((E - E0) / abs(E0)),
                   overlap=float(ov), chi_min=float(ch.min()), sign_err=float(P.sign_error(psi, GS)),
                   restarts=[h['E'] / 16 for h in hist])
        tch = ch[[k for k in range(P.NG) if k % 8 == 0]]; pch = ch[:8]
        row['chi_translations_min'] = float(tch.min()); row['chi_pointgroup'] = [round(float(c), 4) for c in pch]
        # lowest energy inside psi_f's own sector (projected Lanczos), to tell 'wrong sector' from 'bad state'
        if ch.min() < 1 - 1e-8 and np.allclose(np.abs(ch), 1, atol=1e-8):
            v = psi.copy(); Q = [v]
            for _ in range(150):
                w = P.H @ Q[-1]
                for q in Q: w -= (q @ w) * q
                for q in Q: w -= (q @ w) * q
                nw = np.linalg.norm(w)
                if nw < 1e-10: break
                Q.append(w / nw)
            Qa = np.array(Q); row['E_sector_min'] = float(np.linalg.eigvalsh(Qa @ (P.H @ Qa.T))[0])
        rows.append(row)
        print('   chi translations min', row['chi_translations_min'], 'point group', row['chi_pointgroup'], 'sector E_min/N', row.get('E_sector_min', np.nan) / 16)
        print(f"bc {bc} {name:4s} P {M.shape[1]:2d}  E/N {E/16:.6f} rel {row['relerr']:.3e} |<gs|psi>| {ov:.4f} chi_min {ch.min():+.3f} signerr {row['sign_err']:.3e}"
              f"  restarts E/N {np.round(row['restarts'], 6)}", flush=True)
        if ch.min() > 1 - 1e-8: cand.append((E, bc, name, f, th, M))
cand.sort(key=lambda c: c[0])
E, bc, name, f, th, M = cand[0]
f = f / np.abs(f).max()
psi = P.psi_f(f)
print(f"START: bc {bc} channel {name}: E/N {E/16:.6f} (E0/N {E0/16:.6f}); FN {P.fixed_node(psi)/16:.6f}; wall {time.time()-t0:.0f} s")
np.savez(os.path.join(OUT, 'start.npz'), f=f, bc=np.array(bc), theta=th, M=M, E=E, E0=E0)
json.dump(dict(rows=rows, start=dict(bc=bc, arm=name, E=float(E), E0=float(E0)), wall_s=time.time() - t0), open(os.path.join(OUT, 'start.json'), 'w'), indent=1)
