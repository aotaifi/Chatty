#!/usr/bin/env python3
"""T-flat (STORAGE_PROBLEM.md): flattened-walker E_FN gradient estimator at exact 4x4.
Reuses build_H / fixed_node_solve / HF force of experiments/efn_hf_sr_exact4x4.py (exact, no sampling).
Guides: half-refresh sequence a_{k+1}=sqrt(a_k phi_k) from the J2=0 amplitude, Marshall sign (as extrapolated_efn_gradient_exact4x4.py).
Estimator: x ~ g*phi/Z (g=|a|^beta), w=phi/g self-normalised, grad_est = sum w F(x) / sum w, F(x)=sum_viol K_xy a_y/a_x (e_y-e_x).
"""
import sys, json, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp
KDIR = "/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/krylov_sign_structure/experiments"
sys.path.insert(0, KDIR)
import closed_fn_krylov_exact4x4 as C
from closed_fn_krylov_exact4x4 import build_H, ground, marshall_signs, canonical, build_fixed_node

OUT = "/scratch/a/A.Otaifi/ansatz_runs/t_flat"
GUIDE_ITERS = [int(x) for x in os.environ.get("TFLAT_ITERS", "0,2,5,20,60").split(",")]
BETAS = [1.0, 0.75, 0.5, 0.25]
MGRID = [int(round(10 ** e)) for e in np.arange(2, 7.01, 0.5)]
REPS = 20

H, diag = build_H(0.5); H0, _ = build_H(0.0); D = H.shape[0]
s = canonical(marshall_signs())
_, psi_init = ground(H0)
if np.dot(psi_init, s) < 0: psi_init = -psi_init
a = np.abs(psi_init); a /= np.linalg.norm(a)

def phi_of(a):
    F = build_fixed_node(H, diag, a, s)
    e, v = ground(F, v0=np.asarray(a, float), tol=2e-11)
    sign_ok = bool(v.min() >= -1e-9 * np.abs(v).max() or v.max() <= 1e-9 * np.abs(v).max())  # uniform sign in guide frame
    v = np.abs(v); v /= np.linalg.norm(v)
    return float(e), v, sign_ok

def force_matrix(a):
    """Fm[x,:] = F(x) so that grad = sum_x m_x Fm[x,:]."""
    rr, cc, vv = [], [], []
    for i in range(D):
        for q in range(H.indptr[i], H.indptr[i + 1]):
            j = int(H.indices[q]); hij = float(H.data[q])
            if j == i: continue
            k = float(s[i]) * hij * float(s[j])
            if k > 0:
                c = k * a[j] / a[i]
                rr += [i, i]; cc += [j, i]; vv += [c, -c]
    return sp.csr_matrix((vv, (rr, cc)), shape=(D, D))

def cosv(u, v): return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-300))

def fit_M07(Ms, cs):
    """interpolate log-log; if never reached, extrapolate with cos^2=M/(M+N)."""
    Ms = np.array(Ms, float); cs = np.array(cs)
    for k in range(len(Ms)):
        if cs[k] >= 0.7:
            if k == 0: return float(Ms[0]), "at-first-point"
            f = (0.7 - cs[k - 1]) / (cs[k] - cs[k - 1])
            return float(np.exp(np.log(Ms[k - 1]) + f * (np.log(Ms[k]) - np.log(Ms[k - 1])))), "interp"
    ok = cs < 0.5; ok &= cs > 0.02
    if ok.sum() == 0: return float("nan"), "nofit"
    N = np.median(Ms[ok] * (1 / cs[ok] ** 2 - 1))
    return float(N / (1 / 0.49 - 1)), "extrap(>1e7)"

rng = np.random.default_rng(20261027)
guides_out = []
t0 = time.time()
cur = a.copy()
need = max(GUIDE_ITERS)
store = {}
for k in range(need + 1):
    e, phi, sign_ok = phi_of(cur)
    if k in GUIDE_ITERS: store[k] = (cur.copy(), phi.copy(), e, sign_ok)
    cur = np.sqrt(np.maximum(cur * phi, 1e-300)); cur /= np.linalg.norm(cur)
print("guides built", time.time() - t0, flush=True)

for k in GUIDE_ITERS:
    a_k, phi, e, sign_ok = store[k]
    assert a_k.min() > 0
    Fm = force_matrix(a_k)
    gex = (phi ** 2) @ Fm
    gex = np.asarray(gex).ravel()
    # reference: independent re-implementation from the experiment script (loop form)
    g2 = np.zeros(D)
    for i in range(D):
        for q in range(H.indptr[i], H.indptr[i + 1]):
            j = int(H.indices[q]); hij = float(H.data[q])
            if j != i and float(s[i]) * hij * float(s[j]) > 0:
                c = phi[i] ** 2 * float(s[i]) * hij * float(s[j]) * a_k[j] / a_k[i]
                g2[j] += c; g2[i] -= c
    force_ref_err = float(np.abs(g2 - gex).max())
    G = dict(iter=k, E_FN=e, overlap=float(a_k @ phi), phi_uniform_sign_in_guide_frame=sign_ok,
             grad_norm=float(np.linalg.norm(gex)), force_ref_err=force_ref_err, betas={})
    for beta in BETAS:
        g = a_k ** beta
        p = g * phi; p /= p.sum()
        w = phi / g
        # check 1: full enumeration, expected counts = p
        mm = p * w; est = mm @ Fm; est = np.asarray(est).ravel() / mm.sum()
        chk_full = cosv(est, gex); chk_full_rel = float(np.linalg.norm(est - gex) / np.linalg.norm(gex))
        # check 2: wrong weight w=1 at full enumeration (expected counts, infinite M)
        est1 = np.asarray(p @ Fm).ravel(); chk_w1 = cosv(est1, gex)
        ess_exact = float((p * w).sum() ** 2 / (p * w * w).sum())
        rows = []
        rows_w1 = []
        for M in MGRID:
            cs = []; cs1 = []; ess = []
            for r in range(REPS):
                cnt = rng.multinomial(M, p).astype(float)
                m = cnt * w
                cs.append(cosv(np.asarray(m @ Fm).ravel(), gex))
                if beta == 1.0 or beta == 0.5:
                    cs1.append(cosv(np.asarray(cnt @ Fm).ravel(), gex))
                ess.append(float(m.sum() ** 2 / ((cnt * w * w).sum()) / M))
            rows.append(dict(M=M, cos_mean=float(np.mean(cs)), cos_sd=float(np.std(cs)), ess_over_M=float(np.mean(ess))))
            if cs1: rows_w1.append(dict(M=M, cos_mean=float(np.mean(cs1))))
        M07, how = fit_M07([r_["M"] for r_ in rows], [r_["cos_mean"] for r_ in rows])
        G["betas"][str(beta)] = dict(M07=M07, M07_method=how, ess_over_M_exact=ess_exact,
                                    check_full_enum_cos=chk_full, check_full_enum_relerr=chk_full_rel,
                                    check_w1_infiniteM_cos=chk_w1, rows=rows, rows_w1=rows_w1)
        print(f"iter {k} beta {beta}: M07={M07:.3g} ({how}) ESS/M={ess_exact:.3f} fullenum_relerr={chk_full_rel:.1e} w1_inf_cos={chk_w1:.4f}", flush=True)
    guides_out.append(G)
    json.dump(guides_out, open(f"{OUT}/t_flat_results.json", "w"), indent=1)
print("done", time.time() - t0)
