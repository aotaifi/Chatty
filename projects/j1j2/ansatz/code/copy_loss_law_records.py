"""Read-only: held-out weighted rms of the copy error vs rms of the round step, from stored 6x6 tables.
For round k: chi_k (start table), T = map_k/lA_next (exact round target, log|A|), p = map_k/p_out, chi_{k+1} (copy table).
Weights w = n * p^2 (as in nn_fit_jax_*.py: wv = n*pt*pt); holdout = first D//10 of default_rng(2).permutation(D) (as in the fit scripts).
e = chi_{k+1} - T ; s = T - chi_k.  Prints V_e (compare with the fit's final_val_loss), V_s, eps2 = V_e/V_s, uncentred and weighted-mean-centred, holdout and all rows."""
import sys, json, numpy as np
R = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
CSRD = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/csr'
n = np.load(f'{CSRD}/norb.npy').astype(np.float64); D = len(n)
perm = np.random.default_rng(2).permutation(D); va = np.zeros(D, bool); va[perm[:D // 10]] = True; del perm
def stats(v, w, m):
    ws = w[m].sum(); mu = (w[m] * v[m]).sum() / ws
    return (w[m] * v[m] ** 2).sum() / ws, (w[m] * (v[m] - mu) ** 2).sum() / ws
def run(name, chi_k, T, p, chi_k1):
    L = lambda q: np.load(q if q.startswith('/') else f'{R}/{q}', mmap_mode='r').astype(np.float64)
    w = n * L(p) ** 2; Tn = L(T); e = L(chi_k1) - Tn; s = Tn - L(chi_k)
    out = dict(name=name, wsum=float(w.sum()))
    for lab, m in (('hold', va), ('all', np.ones(D, bool))):
        Ve, Vec = stats(e, w, m); Vs, Vsc = stats(s, w, m)
        out[lab] = dict(Ve=Ve, Vs=Vs, eps2=Ve / Vs, Ve_c=Vec, Vs_c=Vsc, eps2_c=Vec / Vsc)
    print(json.dumps(out), flush=True)
if __name__ == '__main__':
    run(*sys.argv[1:6])
