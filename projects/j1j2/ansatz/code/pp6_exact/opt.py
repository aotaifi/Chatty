"""opt.py: optimise the translation-invariant singlet pairing theta (pp6lib, pp8_tinv parametrisation) by the EXACT energy on the 6x6
sector, one boundary choice and start per call; linear method in the exact tangent space.
Iteration: psi, J = dpsi/dtheta on all 15.8M representatives; HJ = H J (table H); lowest Ritz pair of (J^T n H J, J^T n J) (psi = J theta/18
lies in the span, so the Ritz value is <= E(theta)); y -> direction delta = s y - theta/18 orthogonal to theta (the energy is scale
invariant); exact line search on t in theta + t delta (forward psi + H only): t in {1, 0.5, 0.25}, then {2} if 1 was best, {0.1, 0.03} if
none lowers E. Stop when the relative gain of an iteration < TOL_REL or after MAXIT iterations. theta saved after every iteration.
If no LM step lowers E: projected exact gradient, t in {0.1, ..., 0.0003} x |theta| (first that lowers E).
Starts: 'dwave' = nearest-neighbour d-wave G(+-x) = 1, G(+-y) = -1 plus 0.05 x normal noise (seed 11); 'rand' = normal (seed 12).
Env GUARD_S: no new iteration once elapsed + 1.2 x last iteration would pass it (then the final state is written).
usage: python opt.py OUTDIR BC START [MAXIT]    -> OUTDIR/opt_<bc>_<start>.json, theta_<bc>_<start>.npy; PROGRESS lines on stdout.
"""
import os, sys, json, time
import numpy as np
import scipy.linalg as sl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp6lib as L

TOL_REL = 2e-6


def main():
    OUT, bc, start = sys.argv[1], sys.argv[2], sys.argv[3]; MAXIT = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    os.makedirs(OUT, exist_ok=True); T0 = time.time(); tag = f'{bc}_{start}'
    def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
    NP = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
    reps, amp, nrb = L.load_sector(); D = len(reps)
    ev = L.Evaluator(reps, NP)                       # forked before the 9 GB tables are read
    H = L.TableH(log=log)
    A, disp, cls, sg = L.basis(L.BCS[bc]); P = A.shape[1]
    RJ = f'{OUT}/opt_{tag}.json'; TH = f'{OUT}/theta_{tag}.npy'
    res = json.load(open(RJ)) if os.path.exists(RJ) else dict(bc=bc, start=start, P=P, disp=disp.tolist(), iters=[])
    def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ + '.tmp', 'w'), indent=1, default=float); os.replace(RJ + '.tmp', RJ)
    if os.path.exists(TH): th = np.load(TH); log(f'resume from {TH}')
    elif start == 'dwave':
        rng = np.random.default_rng(11); th = 0.05 * rng.standard_normal(P)
        for c, (dx, dy) in enumerate(disp):
            if (dx, dy) in ((1, 0), (5, 0)): th[c] += 1.0
            if (dx, dy) in ((0, 1), (0, 5)): th[c] -= 1.0
    elif start == 'rand':
        th = np.random.default_rng(12).standard_normal(P)
    else:
        raise ValueError(start)
    th = th / np.linalg.norm(th)
    namp = np.sqrt(L.ip(amp, amp, nrb))

    def energy_of(t):
        u = ev.psi(L.f_of(t, A)); Hu = H.apply(u); return L.energy(u, Hu, nrb), u
    def ovl(u): return abs(L.ip(amp, u, nrb)) / (namp * np.sqrt(L.ip(u, u, nrb)))

    if res.get('done'): log('already done'); return
    GUARD = float(os.environ.get('GUARD_S', '1e9')); tlast = 0.0
    for it in range(len(res['iters']), MAXIT):
        if time.time() - T0 + 1.2 * tlast > GUARD: res['stopped_by_time_guard'] = it; log(f'time guard: stop before iteration {it}'); break
        t = time.time()
        psi, J = ev.psi_jac(L.f_of(th, A), cls, sg, P, A); tj = time.time() - t
        Hpsi = H.apply(psi); E = L.energy(psi, Hpsi, nrb)
        euler = float(np.abs(J @ th - 18 * psi).max() / np.abs(psi).max())
        HJ = np.empty_like(J)
        for c in range(P): HJ[:, c] = H.apply(J[:, c])
        NJ = nrb[:, None] * J
        S = NJ.T @ J; Hm = NJ.T @ HJ; Hm = 0.5 * (Hm + Hm.T); del NJ, HJ
        dsc = 1.0 / np.sqrt(np.diag(S)); Ss = S * np.outer(dsc, dsc); Hs = Hm * np.outer(dsc, dsc)
        w, Vv = sl.eigh(Hs, Ss + 1e-12 * np.eye(P)); y = dsc * Vv[:, 0]
        if np.dot(y, th) < 0: y = -y
        s = np.dot(th, th) / (18.0 * np.dot(th, y)); delta = s * y - th / 18.0
        delta -= np.dot(delta, th) * th / np.dot(th, th)
        cand = {}
        def trial(tt):
            if tt not in cand: cand[tt] = energy_of(th + tt * delta)[0]
            return cand[tt]
        for tt in (1.0, 0.5, 0.25): trial(tt)
        if min(cand, key=cand.get) == 1.0: trial(2.0)
        if min(cand.values()) >= E:
            for tt in (0.1, 0.03): trial(tt)
        tb = min(cand, key=cand.get); Eb = cand[tb]; kind = 'LM'
        if Eb >= E:                                   # fallback: projected exact gradient, normalised to |theta|
            gr = 2.0 * (nrb * (Hpsi - E * psi)) @ J / L.ip(psi, psi, nrb)
            gr -= np.dot(gr, th) * th / np.dot(th, th); gd = -gr / np.linalg.norm(gr) * np.linalg.norm(th)
            gc_ = {}
            for tt in (0.1, 0.03, 0.01, 0.003, 0.001, 0.0003):
                gc_[tt] = energy_of(th + tt * gd)[0]
                if gc_[tt] < E: break
            tg = min(gc_, key=gc_.get)
            cand.update({f'grad{k}': v for k, v in gc_.items()})
            if gc_[tg] < E: delta = gd; tb = tg; Eb = gc_[tg]; kind = 'grad'
        rec = dict(it=it, E=E, rel=(E - L.E0) / abs(L.E0), ovl=ovl(psi), E_ritz_LM=float(w[0]), euler=euler, cand={str(k): v for k, v in cand.items()},
                   t_best=tb, step=kind, E_new=min(Eb, E), jac_sec=tj, sec=time.time() - t)
        if Eb < E: th = (th + tb * delta); th = th / np.linalg.norm(th)
        np.save(TH, th); res['iters'].append(rec); res['theta'] = th.tolist(); dump()
        print(f'PROGRESS opt {tag} it {it} E {E:.10f} rel {rec["rel"]:.4e} -> {min(Eb, E):.10f} (LM Ritz {w[0]:.8f}, {kind} t {tb}) ovl {rec["ovl"]:.6f} '
              f'euler {euler:.1e} jac {tj:.0f}s it {rec["sec"]:.0f}s', flush=True)
        tlast = time.time() - t
        if Eb >= E or (E - Eb) / abs(E) < TOL_REL: break
    Ef, u = energy_of(th)
    res['final'] = dict(E=Ef, rel=(Ef - L.E0) / abs(L.E0), ovl=ovl(u)); res['done'] = True; dump()
    print(f'PROGRESS opt {tag} FINAL E {Ef:.10f} rel {res["final"]["rel"]:.4e} ovl {res["final"]["ovl"]:.6f}', flush=True)
    ev.close()


if __name__ == '__main__':
    main()
