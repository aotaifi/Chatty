"""rounds.py: loop arm vs conventional Lanczos arm from the optimised symmetric pair product, EXACT on the 6x6 sector (pp6_exact).
psi_0 = the best opt_*.json state (lowest exact E). Krylov basis q_0..q_4 (orbit-weighted inner product, full re-orthogonalisation,
5 table-H applies) and T = Q^T n H Q (5 x 5). Every state of both arms is a polynomial of degree <= 4 in H on psi_0, so all variational
numbers are exact in this basis (H on a degree-4 vector leaves the span only along q_5, orthogonal to the vector).
  loop arm:    c_k = c_{k-1} + a_k (T - E_{k-1}) c_{k-1}, E_{k-1} = <H> of c_{k-1}, a_k = argmin E (2 x 2 Ritz in span{c, (T-E)c}), k = 1..4
  Lanczos arm: c^(p) = lowest Ritz vector of T[:p+1, :p+1], p = 1..4 (all coefficients jointly)
Per state (per-configuration vector v = Q c): E_var, overlap with the exact ground state (amp), sign disagreement with amp by amp's Born
weight and by v's own Born weight (global sign fixed by the overlap), cure / spoil against the previous round of the same arm (both
weights), and E_FN = FN ground energy with guide |v| and sign(v) (bond_split.build + delta0.efn_vec, tol 1e-8, maxit 150), run as
parallel processes, each writing fn_<name>.json when it finishes.
Known cases: (K1) FN with the exact ground state as guide = E0, broken: the sign-violating terms not moved to the diagonal (Vm -> 0);
(K3) Lanczos p = 1 = loop round 1 (vectors), broken: loop step a_1 / 2; (K4) Ritz energy at p = <H> of the returned vector by an
independent table-H apply, broken: Ritz in the raw Krylov basis without the orbit multiplicities n.
usage: python rounds.py OPTDIR OUTDIR DATADIR NFN
"""
import os, sys, json, time, glob, gc
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp6lib as L
import bond_split as BS
import delta0 as D0M

TOL, MAXIT = 1e-8, 150
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)


def fn_task(args):
    name, vfile, OUT, broken = args
    if os.path.exists(f'{OUT}/fn_{name}.json'): return name, json.load(open(f'{OUT}/fn_{name}.json'))
    import resource
    t = time.time(); nrb = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); v = np.load(vfile)
    s = np.where(v >= 0, 1.0, -1.0); la = np.log(np.maximum(np.abs(v), 1e-300))
    K, Vm, D0 = BS.build(nrb, s); tb = time.time() - t
    nviol = int(Vm.nnz)
    if broken: Vm = sp.csr_matrix(Vm.shape)
    r, _ = D0M.efn_vec(K, Vm, D0, nrb, la, tol=TOL, maxit=MAXIT)
    r.update(name=name, broken_no_diag_shift=broken, n_violating_entries=nviol, rel=(r['E'] - L.E0) / abs(L.E0), build_sec=tb, sec=time.time() - t,
             maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(r, open(f'{OUT}/fn_{name}.json', 'w'), indent=1, default=float)
    print(f'PROGRESS fn {name} E_FN {r["E"]:.10f} rel {r["rel"]:.4e} res {r["res"]:.1e} it {r["iters"]} {r["sec"]:.0f}s rss {r["maxrss_gb"]:.1f} GB', flush=True)
    return name, r


def main():
    OPT, OUT, DAT, NFN = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(OUT, exist_ok=True); os.makedirs(DAT, exist_ok=True)
    RJ = f'{OUT}/rounds.json'; res = json.load(open(RJ)) if os.path.exists(RJ) else {}
    def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ + '.tmp', 'w'), indent=1, default=float); os.replace(RJ + '.tmp', RJ)
    reps, amp, nrb = L.load_sector(); D = len(reps)
    # ---- start: best optimised state
    cands = []
    for f in sorted(glob.glob(f'{OPT}/opt_*.json')):
        o = json.load(open(f))
        if o.get('done'): cands.append((o['final']['E'], o['bc'], o['start'], f))
    cands.sort(); res['start_candidates'] = [dict(E=c[0], rel=(c[0] - L.E0) / abs(L.E0), bc=c[1], start=c[2]) for c in cands]
    Eb, bc, st, fb = cands[0]; th = np.load(f'{OPT}/theta_{bc}_{st}.npy')
    res['start'] = dict(bc=bc, start=st, file=fb, E_opt=Eb); dump(); log(f'start {bc} {st} E {Eb}')
    ip = lambda a, b: L.ip(a, b, nrb)
    # ---- psi_0 table and Krylov basis
    QF = f'{DAT}/Q.npy'
    if os.path.exists(QF):
        Q = np.load(QF); T = np.array(res['krylov']['T']); log('Q loaded')
        H = None
    else:
        A, disp, cls, sg = L.basis(L.BCS[bc])
        ev = L.Evaluator(reps, int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))); u = ev.psi(L.f_of(th, A)); ev.close()
        H = L.TableH(log=log)
        rows = np.random.default_rng(5).choice(D, 4000, replace=False)
        x = np.random.default_rng(6).standard_normal(D); hx = H.apply(x)
        res['kernel_check_rel'] = float(np.abs(hx[rows] - H.apply_ref(x, rows)).max() / np.abs(hx[rows]).max()); del x, hx
        if ip(amp, u) < 0: u = -u
        u = u / np.sqrt(ip(u, u))
        Q = np.empty((D, 5)); Q[:, 0] = u; T = np.zeros((5, 5)); HQ = np.empty((D, 5)); beta = []
        for j in range(5):
            w = H.apply(Q[:, j]); HQ[:, j] = w
            for _ in range(2):
                for i in range(j + 1): w = w - ip(Q[:, i], w) * Q[:, i]
            b = np.sqrt(ip(w, w)); beta.append(b)
            if j < 4: Q[:, j + 1] = w / b
            print(f'PROGRESS krylov {j} beta {b:.6e}', flush=True)
        T = (nrb[:, None] * Q).T @ HQ; asym = float(np.abs(T - T.T).max()); T = 0.5 * (T + T.T)
        np.save(QF, Q)
        res['krylov'] = dict(T=T.tolist(), beta=beta, T_asym=asym, orth_err=float(np.abs((nrb[:, None] * Q).T @ Q - np.eye(5)).max())); dump()
        # K4 broken: Ritz (p = 4) in the raw Krylov basis {H^j u} with UNWEIGHTED Gram/H matrices; its returned vector R y is then
        # evaluated with the correct weighted <H> (R^T n H R): the two must disagree
        R = np.empty((D, 5)); R[:, 0] = u
        for j in range(1, 5): R[:, j] = H.apply(R[:, j - 1])
        HR = np.concatenate([R[:, 1:], H.apply(R[:, 4])[:, None]], 1)
        g = np.sqrt(np.einsum('ij,ij->j', R, R)); Gu = (R.T @ R) / np.outer(g, g); Hu_ = (R.T @ HR) / np.outer(g, g)
        wv, Vp = sl.eigh(0.5 * (Hu_ + Hu_.T), Gu); y = Vp[:, 0] / g
        NR = nrb[:, None] * R; Et = float(y @ (NR.T @ HR) @ y / (y @ (NR.T @ R) @ y))
        res['K4_broken'] = dict(E_ritz_unweighted=float(wv[0]), E_true_of_vector=Et, rel=abs(float(wv[0]) - Et) / abs(L.E0))
        del R, HR, NR; gc.collect()
        del HQ; gc.collect()
    E0 = L.E0; namp = np.sqrt(ip(amp, amp)); sa = np.where(amp >= 0, 1.0, -1.0); wa = nrb * amp ** 2 / namp ** 2
    def Ec(c): return float(c @ T @ c / (c @ c))
    # ---- arms (coefficients in the Q basis)
    states = {'r0': np.eye(5)[0]}
    c = np.eye(5)[0]; loop = []
    for k in range(1, 5):
        E = Ec(c); w = T @ c - E * c
        B = np.stack([c, w], 1); h2 = B.T @ T @ B; s2 = B.T @ B
        ev2, V2 = sl.eigh(0.5 * (h2 + h2.T), s2); y = V2[:, 0]; a = y[1] / y[0]
        if k == 1: a1 = a
        c = c + a * w; c = c / np.linalg.norm(c); states[f'loop{k}'] = c.copy(); loop.append(dict(k=k, a=a, E_prev=E, E=Ec(c)))
    lan = []
    for p in range(1, 5):
        wv, Vp = sl.eigh(T[:p + 1, :p + 1]); y = np.zeros(5); y[:p + 1] = Vp[:, 0]
        if y[0] < 0: y = -y
        states[f'lan{p}'] = y; lan.append(dict(p=p, E_ritz=float(wv[0])))
    res['loop'] = loop; res['lanczos'] = lan
    cb = np.eye(5)[0]; wb = T @ cb - Ec(cb) * cb; cb = cb + 0.5 * a1 * wb
    res['K3'] = dict(lan1_vs_loop1=float(np.abs(states['lan1'] / np.linalg.norm(states['lan1']) - states['loop1']).max()),
                     broken_half_step=float(np.abs(states['lan1'] / np.linalg.norm(states['lan1']) - cb / np.linalg.norm(cb)).max()))
    dump()
    # ---- per-state vectors and table metrics
    def vec(c): return Q @ c
    prev = {'loop': 'r0', 'lan': 'r0'}
    met = res.get('metrics', {})
    for name in ['r0', 'loop1', 'loop2', 'loop3', 'loop4', 'lan1', 'lan2', 'lan3', 'lan4']:
        v = vec(states[name]); v = v / np.sqrt(ip(v, v)); vf = f'{DAT}/v_{name}.npy'
        if not os.path.exists(vf): np.save(vf, v)
        ov = ip(amp, v) / namp
        sv = np.where(v >= 0, 1.0, -1.0) * np.sign(ov); dis = sv != sa
        m = dict(E_var=Ec(states[name]), rel_var=(Ec(states[name]) - E0) / abs(E0), overlap=abs(ov), coef=states[name].tolist(),
                 dis_gs_weight=float(wa[dis].sum()), dis_own_weight=float((nrb * v ** 2)[dis].sum()), n_dis_reps=int(dis.sum()),
                 n_zero=int((v == 0).sum()))
        arm = 'loop' if name.startswith('loop') else ('lan' if name.startswith('lan') else None)
        if arm:
            pv = np.load(f'{DAT}/v_{prev[arm]}.npy'); pov = ip(amp, pv) / namp
            pdis = (np.where(pv >= 0, 1.0, -1.0) * np.sign(pov)) != sa
            m['cure_gs_weight'] = float(wa[pdis & ~dis].sum()); m['spoil_gs_weight'] = float(wa[~pdis & dis].sum())
            m['cure_own_weight'] = float((nrb * v ** 2)[pdis & ~dis].sum()); m['spoil_own_weight'] = float((nrb * v ** 2)[~pdis & dis].sum())
            m['prev'] = prev[arm]; prev[arm] = name
        if name.startswith('lan') and H is not None:
            Hv = H.apply(v); m['K4_H_of_vector'] = ip(v, Hv); m['K4_rel'] = abs(m['K4_H_of_vector'] - m['E_var']) / abs(E0)
        if 'K4_rel' not in m and 'K4_rel' in met.get(name, {}): m['K4_H_of_vector'] = met[name]['K4_H_of_vector']; m['K4_rel'] = met[name]['K4_rel']
        met[name] = m; res['metrics'] = met; dump()
        print(f'PROGRESS state {name} rel_var {m["rel_var"]:.4e} ovl {m["overlap"]:.6f} dis_gs {m["dis_gs_weight"]:.4e} dis_own {m["dis_own_weight"]:.4e}', flush=True)
    np.save(f'{DAT}/amp_sign.npy', sa)
    np.save(f'{DAT}/v_exact.npy', amp / namp)
    del Q; gc.collect()
    if H is not None: del H; gc.collect()
    # ---- FN solves (parallel processes; each writes its json)
    tasks = [('exact', f'{DAT}/v_exact.npy', OUT, False), ('exact_broken', f'{DAT}/v_exact.npy', OUT, True)]
    tasks += [(nm, f'{DAT}/v_{nm}.npy', OUT, False) for nm in ['r0', 'loop1', 'loop2', 'lan2', 'loop3', 'lan3', 'loop4', 'lan4']]
    with mp.get_context('fork').Pool(NFN, maxtasksperchild=1) as pool:
        for name, r in pool.imap_unordered(fn_task, tasks):
            res.setdefault('fn', {})[name] = r; dump()
    res['fn']['lan1'] = dict(res['fn']['loop1'], note='= loop1 (K3)')
    res['done'] = True; dump(); print('ROUNDS DONE', flush=True)


if __name__ == '__main__':
    main()
