"""inv6.py: INVARIANT arm of the 6x6 copy test (FN-lead item 53c, amp-lead request 2026-12-09 ~21:00).
Stored state psi = sum_t c_t psi_{g_t}: T translation-INVARIANT real singlet pair products, NO symmetry sum, each with its own boundary twist
bc_t in {pp, pa, ap, aa} (pp8_tinv parametrisation f = A_bc theta, 19/17/17/17 parameters at 6x6), one determinant per configuration and term.
psi_g(T x) = psi_g(x) for every translation (pp6lib: gauge b^L = +1 at L = 6), so on 6x6 a configuration is fixed by (orbit rep r, point-op/flip
image h of 16): psi(h r). The exact symmetric target t (A1, all characters +1) has t(h r) = t(r).

Known case (4x4, full S^z = 0 space, exact H of ppsum46_lib with PPSUM_GEOM=4x4): start psi_f = ap-twisted nearest-neighbour d-wave
(unprojected), round-1 target t = (1 + a(H - E)) psi_f with optimal a. Linear least squares of t on 250 random invariant pair products per
twist: all four twists -> residual 0 (c7_invariant.py: span rank 81, residual 4e-15); one twist only -> residual left outside (~8%).
6x6 fit: the SAME exact round-1 target and the SAME sample set as fixed5 round 1 (copy6.draw, Ns 200000, seed 105), each sampled rep taken with
all 16 images (orbit-exact within the sample); loss sum_s w_s / 16 sum_h (psi(h r_s) - t_s)^2 / sum_s w_s t_s^2; Levenberg-Marquardt over all
theta_t and c_t, c by least squares after every accepted step. Twist assignments: all multisets for T = 1, 2, 4; for T = 8 a set of 12
(balanced, each twist dominant, best T = 4 doubled, top-two twists 4 + 4, ...). Inits: theta_bc = least-squares image of the start pairing f0 in
the twist's basis + 10% noise (seeded per assignment and term).
Grade (exact, all 15.8M reps x 16 images): full-space norm |psi - t|^2 (orbit sum n_r / 16 sum_h), kept share by norm 1 - |psi - t|^2 / |t - u|^2;
A1 weight w = |P psi|^2 / |psi|^2 with P psi(r) = (1/16) sum_h psi(h r); exact E, kept share by energy, FN energy and sign disagreement of
the A1 projection P psi (the energy of psi itself needs the other point-group sectors, not on the tables; lower bound w E(P psi) + (1-w) E0).
usage: python inv6.py known4 OUTDIR | python inv6.py fit6 OUT DAT
"""
import os, sys, json, time, itertools
import numpy as np
import numba as nb
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CODE = os.path.dirname(HERE); sys.path.insert(0, CODE + '/pp8_pure')
import pp8_tinv as TI          # noqa: E402

BCS = {'pp': (1, 1), 'pa': (1, -1), 'ap': (-1, 1), 'aa': (-1, -1)}
TW = ['pp', 'pa', 'ap', 'aa']
T0 = time.time()


def log(m):
    print(f'[{time.strftime("%m-%d %H:%M:%S")} {time.time() - T0:7.0f}s] {m}', flush=True)


@nb.njit(cache=True)
def _decode(code, img_g, fl, U, D, N):
    nu = 0; nd = 0; par = 0
    for s in range(N):
        up = (code >> np.uint64(img_g[s])) & np.uint64(1)
        if fl < 0: up = np.uint64(1) - up
        if up:
            U[nu] = s; nu += 1; par += nd
        else:
            D[nd] = s; nd += 1
    return 1.0 - 2.0 * (par & 1)


@nb.njit(cache=True)
def _gj(A, Ainv):
    m = A.shape[0]; det = 1.0
    for i in range(m):
        for j in range(m):
            Ainv[i, j] = 1.0 if i == j else 0.0
    for k in range(m):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, m):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            return 0.0
        if p != k:
            for j in range(m):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
                t = Ainv[k, j]; Ainv[k, j] = Ainv[p, j]; Ainv[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        for j in range(m):
            A[k, j] *= inv; Ainv[k, j] *= inv
        for i in range(m):
            if i != k:
                l = A[i, k]
                if l != 0.0:
                    for j in range(m):
                        A[i, j] -= l * A[k, j]; Ainv[i, j] -= l * Ainv[k, j]
    return det


@nb.njit(parallel=True, cache=True)
def img_vals(f, codes, img, fl, N):
    """val[k, h] = par det f[U(h x_k), D(h x_k)] for every image h (no sum)."""
    K = codes.size; G = img.shape[0]; n = N // 2; out = np.empty((K, G))
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n))
        for g in range(G):
            e = _decode(codes[k], img[g], fl[g], U, D, N)
            for a in range(n):
                for b in range(n):
                    F[a, b] = f[U[a], D[b]]
            out[k, g] = e * _gj(F, Fi)
    return out


@nb.njit(parallel=True, cache=True)
def img_valjac(f, codes, img, fl, N, cls, sg, P):
    """val (K, G) and d val / d theta (K, G, P) with f_ij = sg_ij theta_{cls_ij} (cls -1: zero). Exactly singular F: jac set 0 (counted)."""
    K = codes.size; G = img.shape[0]; n = N // 2
    val = np.empty((K, G)); jac = np.zeros((K, G, P)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n))
        for g in range(G):
            e = _decode(codes[k], img[g], fl[g], U, D, N)
            for a in range(n):
                for b in range(n):
                    F[a, b] = f[U[a], D[b]]
            det = _gj(F, Fi)
            val[k, g] = e * det
            if det == 0.0:
                nsing[k] += 1; continue
            for a in range(n):
                for b in range(n):
                    c = cls[U[a], D[b]]
                    if c >= 0:
                        jac[k, g, c] += e * det * Fi[b, a] * sg[U[a], D[b]]
    return val, jac, nsing.sum()


class Basis:
    def __init__(self, L, bc):
        A, disp = TI.build(L, BCS[bc]); N = L * L
        nz = np.abs(A) > 0; assert (nz.sum(1) <= 1).all()
        cls = np.full(N * N, -1, np.int64); sg = np.zeros(N * N); r, c = np.nonzero(nz); cls[r] = c; sg[r] = A[r, c]
        self.A, self.disp, self.cls, self.sg, self.P, self.N, self.bc = A, disp, cls.reshape(N, N), sg.reshape(N, N), A.shape[1], N, bc

    def f(self, th):
        return (self.A @ th).reshape(self.N, self.N)

    def theta_of(self, f):
        return np.linalg.lstsq(self.A, f.ravel(), rcond=None)[0]


# ------------------------------------------------------------------ 4x4 known case
def known4(OUT):
    os.environ['PPSUM_GEOM'] = '4x4'
    sys.path.insert(0, '/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_4x6/code')
    import ppsum46_lib as P4
    N = 16; codes = P4.MASK.astype(np.uint64); I1 = np.arange(N, dtype=np.int64)[None]; F1 = np.array([1], np.int64)
    B = {bc: Basis(4, bc) for bc in TW}
    b0 = B['ap']; th0 = np.zeros(b0.P)
    for c, (dx, dy) in enumerate(b0.disp):
        if (dx, dy) in ((1, 0), (3, 0)): th0[c] = 1.0
        if (dx, dy) in ((0, 1), (0, 3)): th0[c] = -1.0
    psi = img_vals(b0.f(th0), codes, I1, F1, N)[:, 0]; psi /= np.linalg.norm(psi)
    Hp = P4.H_full(psi); E = psi @ Hp; w = Hp - E * psi; Hw = P4.H_full(w)
    h2 = np.array([[psi @ Hp, psi @ Hw], [w @ Hp, w @ Hw]]); s2 = np.array([[1, psi @ w], [w @ psi, w @ w]])
    ev, V = sla.eigh(0.5 * (h2 + h2.T), s2); a = V[1, 0] / V[0, 0]; t = psi + a * w; d = t - psi
    Et = t @ P4.H_full(t) / (t @ t)
    rng = np.random.default_rng(5); cols = {}
    for bc in TW:
        cols[bc] = np.stack([img_vals(B[bc].f(rng.normal(size=B[bc].P)), codes, I1, F1, N)[:, 0] for _ in range(250)], 1)
    res = dict(E0=float(P4.ground_state_full()[0][0]), E_start=float(E), E_target=float(Et), a=float(a))

    def span(bcs):
        Vm = np.concatenate([cols[b] for b in bcs], 1); Vm = Vm / np.linalg.norm(Vm, axis=0)
        U, s, _ = np.linalg.svd(Vm, full_matrices=False); r = int(np.sum(s > 1e-10 * s[0])); Ur = U[:, :r]
        fit = Ur @ (Ur.T @ t); r_t = np.linalg.norm(t - fit) / np.linalg.norm(t)
        keepn = 1 - np.linalg.norm(t - fit) ** 2 / np.linalg.norm(d) ** 2
        Ef = fit @ P4.H_full(fit) / (fit @ fit)
        return dict(twists=bcs, rank=r, resid_over_target=float(r_t), keep_norm=float(keepn), keep_E=float((E - Ef) / (E - Et)))
    res['all_four'] = span(TW)
    for bc in TW: res[f'only_{bc}'] = span([bc])
    for k, v in res.items():
        if isinstance(v, dict): log(f'4x4 {k}: {v}')
    ok = res['all_four']['resid_over_target'] < 1e-10 and res['all_four']['rank'] == 81
    ok &= all(res[f'only_{bc}']['resid_over_target'] > 1e-3 for bc in TW)
    res['PASS'] = bool(ok)
    json.dump(res, open(f'{OUT}/inv_known4.json', 'w'), indent=1, default=float)
    log('INV KNOWN4 ' + ('PASS' if ok else 'FAIL'))


# ------------------------------------------------------------------ 6x6 fit
def _imgs16():
    import ppsum6lib as S
    IMG = np.concatenate([S.L6.V.PG, S.L6.V.PG]).astype(np.int64); FL = np.array([1] * 8 + [-1] * 8, np.int64)
    return IMG, FL


def fit6(OUT, DAT):
    import ppsum6lib as S, copy6 as C
    ctx = C.Ctx(OUT, DAT); IMG, FL = _imgs16(); N = 36
    u, s0, _ = ctx.start(); t, a, E, Et = ctx.step(u); d = t - u
    idx, w = C.draw(ctx, t, d, 200000, 105)          # = fixed5 round 1 (seed 100 k + T)
    log(f'samples: {len(idx)} unique reps (fixed5 r1 had 125781)')
    cs = ctx.codes[idx]; tt = t[idx]; tw = float(np.sum(w * tt ** 2)); wi = w / 16.0
    B = {bc: Basis(6, bc) for bc in TW}
    f0 = C.f_start()
    JP = f'{OUT}/invariant.json'
    res = json.load(open(JP)) if os.path.exists(JP) else dict(fits={}, graded={}, E_prev=E, E_target=Et, a=a, n_unique=int(len(idx)))

    def dump():
        json.dump(res, open(JP + '.tmp', 'w'), indent=1, default=float); os.replace(JP + '.tmp', JP)

    def lossc(Vs):           # Vs (K, 16, T)
        M = Vs.reshape(-1, Vs.shape[2]); y = np.repeat(tt, 16); sw = np.sqrt(np.repeat(wi, 16))
        c, *_ = np.linalg.lstsq(M * sw[:, None], y * sw, rcond=1e-13)
        r = M @ c - y
        return float(np.sum(np.repeat(wi, 16) * r ** 2) / tw), c

    def fit(assign, seed, maxit=30):
        rng = np.random.default_rng(seed); T = len(assign)
        ths = []
        for bc in assign:
            th = B[bc].theta_of(f0); th = th + 0.1 * np.abs(th).max() * rng.standard_normal(th.shape); ths.append(th / np.abs(th).max())
        def vals(ths_):
            return np.stack([img_vals(B[bc].f(th), cs, IMG, FL, N) for bc, th in zip(assign, ths_)], 2)
        def gauge(ths_, Vs):
            nr = np.sqrt(np.einsum('k,kgt->t', wi, Vs ** 2)); s = nr ** (-1.0 / 18)
            return [th * s[i] for i, th in enumerate(ths_)], Vs / nr
        Vs = vals(ths); ths, Vs = gauge(ths, Vs); loss, c = lossc(Vs); lam = 1e-3; hist = [loss]; small = 0
        sw = np.sqrt(np.repeat(wi, 16)); y = np.repeat(tt, 16)
        for it in range(maxit):
            Js = []; V2 = np.empty_like(Vs)
            for i, (bc, th) in enumerate(zip(assign, ths)):
                v, J, _ = img_valjac(B[bc].f(th), cs, IMG, FL, N, B[bc].cls, B[bc].sg, B[bc].P); V2[:, :, i] = v; Js.append(J.reshape(-1, B[bc].P))
            M = V2.reshape(-1, T); r = sw * (M @ c - y)
            Jm = np.concatenate([sw[:, None] * c[i] * Js[i] for i in range(T)] + [sw[:, None] * M], 1)
            JTJ = Jm.T @ Jm; g = Jm.T @ r; del Jm
            dg = np.diag(JTJ).copy(); dg[dg <= 0] = dg.max() * 1e-12
            ok = False
            for rej in range(8):
                stp = -np.linalg.lstsq(JTJ + lam * np.diag(dg), g, rcond=None)[0]
                o = 0; tn = []
                for i, bc in enumerate(assign):
                    tn.append(ths[i] + stp[o:o + B[bc].P]); o += B[bc].P
                Vn = vals(tn); ln, cn = lossc(Vn)
                if ln < loss: ok = True; break
                lam *= 5
            if not ok: break
            rel = (loss - ln) / loss; ths, Vs = gauge(tn, Vn); loss, c = lossc(Vs); lam = max(lam / 3, 1e-8); hist.append(loss)
            small = small + 1 if rel < 1e-3 else 0
            if small >= 3: break
        keepn_s = 1 - loss * tw / float(np.sum(w * d[idx] ** 2))
        return dict(assign=list(assign), loss=loss, keep_norm_sampled=keepn_s, iters=len(hist) - 1, hist=hist[::3] + [hist[-1]],
                    thetas=[th.tolist() for th in ths], c=c.tolist())

    def assignments(T):
        if T <= 4: return [list(x) for x in itertools.combinations_with_replacement(TW, T)]
        best4 = min((v for v in res['fits'].values() if len(v['assign']) == 4), key=lambda v: v['loss'])['assign']
        top = [x[0] for x in sorted(((bc, min(v['loss'] for v in res['fits'].values() if v['assign'] == [bc])) for bc in TW), key=lambda q: q[1])]
        A = [TW * 2, best4 * 2, [top[0]] * 4 + [top[1]] * 4, [top[0]] * 8, [top[0]] * 6 + [top[1]] * 2, [top[0]] * 4 + [top[1]] * 2 + [top[2]] * 2]
        A += [[bc] * 5 + [b for b in TW if b != bc] for bc in TW]
        out = []
        for x in A:
            x = sorted(x)
            if x not in out: out.append(x)
        return out

    for T in (1, 2, 4, 8):
        for j, asg in enumerate(assignments(T)):
            key = f'T{T}_' + '-'.join(asg)
            if key in res['fits']: continue
            tf = time.time(); r = fit(asg, 1000 * T + j); r['wall'] = time.time() - tf; res['fits'][key] = r; dump()
            log(f'PROGRESS inv fit {key}: loss {r["loss"]:.4e} sampled keep norm {r["keep_norm_sampled"]:.4f} ({r["iters"]} it, {r["wall"]:.0f}s)')
        if f'T{T}' in res['graded']: continue
        best = min((v for v in res['fits'].values() if len(v['assign']) == T), key=lambda v: v['loss'])
        # exact grade on all reps x 16 images
        tg = time.time(); D = ctx.D; blk = 400000
        ssum = np.zeros(D); r2 = 0.0; n2 = 0.0
        for i0 in range(0, D, blk):
            cc = ctx.codes[i0:i0 + blk]; v = np.zeros((len(cc), 16))
            for bc, th, c in zip(best['assign'], best['thetas'], best['c']):
                v += c * img_vals(B[bc].f(np.array(th)), cc, IMG, FL, N)
            nn = ctx.nrb[i0:i0 + blk] / 16.0
            r2 += float(np.sum(nn * ((v - t[i0:i0 + blk, None]) ** 2).sum(1))); n2 += float(np.sum(nn * (v ** 2).sum(1)))
            ssum[i0:i0 + blk] = v.mean(1)
            if (i0 // blk) % 10 == 0: log(f'PROGRESS inv grade T{T} {i0 + blk}/{D} {time.time() - tg:.0f}s')
        Pp = ssum; wA1 = ctx.ip(Pp, Pp) / n2; EP = ctx.E(Pp); dd = ctx.ip(d, d)
        Pn = Pp / ctx.nrm(Pp)
        if ctx.ip(ctx.amp, Pn) < 0: Pn = -Pn
        m = ctx.sign_metrics(Pn, u); fnr = ctx.fn(f'inv_T{T}', Pn)
        g = dict(T=T, assign=best['assign'], fit_loss=best['loss'], keep_norm_full=1 - r2 / dd, keep_norm_sampled=best['keep_norm_sampled'], A1_weight=wA1,
                 E_P=EP, E_P_rel=(EP - S.E0) / abs(S.E0), keep_E_P=(E - EP) / (E - Et), E_psi_lower_bound=wA1 * EP + (1 - wA1) * S.E0,
                 EFN_P=fnr['E'], EFN_P_rel=fnr['rel'], fn_res=fnr.get('res'), cost_dets_per_config=T, grade_wall=time.time() - tg, **m)
        res['graded'][f'T{T}'] = g; dump()
        log(f'PROGRESS inv graded T{T}: {g}')
        C.delta_line(f'invariant T={T}: best of {len(assignments(T))} twist assignments {"/".join(best["assign"])} (T translation-invariant pair products, no symmetry sum, '
                     f'fitted on the fixed5-round-1 samples x 16 images): kept share of the exact round-1 gain by norm {g["keep_norm_full"]:.3f} (full space, exact); '
                     f'its A1 projection keeps {g["keep_E_P"]:.3f} by energy, E_var rel {g["E_P_rel"]:.3e}, FN rel {g["EFN_P_rel"]:.3e} (benchmark exact round 1 FN 4.94e-04), '
                     f'sign disagreement (GS Born weight) {m["dis_gs_weight"]:.3e}; A1 weight of psi {wA1:.4f} (energy of psi itself not on the tables; lower bound '
                     f'{(g["E_psi_lower_bound"] - S.E0) / abs(S.E0):.3e} rel). Cost per step {T} determinants = {T}x one unprojected pair product = {T}/16 of the projected '
                     f'start (16 images). Fit loss {best["loss"]:.3e}. Files: runs/j1j2/ppsum_6x6/invariant.json, fn_inv_T{T}.json')
    log('INV DONE')


if __name__ == '__main__':
    if sys.argv[1] == 'known4': known4(sys.argv[2])
    else: fit6(sys.argv[2], sys.argv[3])
