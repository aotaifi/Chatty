"""ppsum_loop.py ARM [--rounds 6] [--maxiter 1500] [--out DIR]: repeated copy into a sum of symmetry-summed pair products, 4x4 exact.
ARM:
  fixed    T = 3 after every round (round-k target = exact signed step on the STORED psi_{k-1} with its own variational a_k; refit warm)
  growA    T = k + 1 after round k (brief: one fresh term per round from T = 1)
  growB    T = k + 2 after round k (PLAN line 209: T = 3 + (k - 1))
  bench    exact loop (unstored, rounds 1-6) and Lanczos with jointly optimised coefficients p = 1..6, from the same start
  control  T pair products fitted directly to the ground state, T = 1..8 (inits: warm from T-1 + fresh-term variants, and the arms'
           stored terms of the same T when their npz exist)
Per round / state: exact variational E, FN E (exact ten Haaf), sign error by Born weight, overlap with gs, kept share by norm and energy,
number of parameters (T x 256 pairing entries, 16 diagonal ones never enter, + T coefficients), wall time.
Output: <out>/<ARM>.json, <out>/<ARM>.npz (stored terms per round), <out>/<ARM>.log."""
import sys, os, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum_lib as P, ppsum_fit as F

ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('--rounds', type=int, default=6)
ap.add_argument('--maxiter', type=int, default=1500); ap.add_argument('--out', default='/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_4x4')
ap.add_argument('--Tmax', type=int, default=8)
args = ap.parse_args()
OUT = args.out; chi = np.ones(P.NG)
logf = open(os.path.join(OUT, f'{args.arm}.log'), 'w')


def log(s):
    print(s, flush=True); logf.write(s + '\n'); logf.flush()


E0, GS = P.ground_state()
z = np.load(os.path.join(OUT, 'start.npz')); f0 = z['f']
v0 = P.psi_f(f0); v0 /= np.linalg.norm(v0)
rng = np.random.default_rng({'fixed': 1, 'growA': 2, 'growB': 3, 'bench': 4, 'control': 5}[args.arm])
T0 = time.time()


def describe(v):
    v = v / np.linalg.norm(v)
    E = P.energy(v); efn = P.fixed_node(v)
    return dict(E=float(E), E_rel=float((E - E0) / abs(E0)), EFN=float(efn), EFN_rel=float((efn - E0) / abs(E0)),
                sign_err=float(P.sign_error(v, GS)), overlap=float(abs(v @ GS)))


def fmt(d):
    return (f"E/N {d['E']/16:.6f} (rel {d['E_rel']:.3e}) FN/N {d['EFN']/16:.6f} (rel {d['EFN_rel']:.3e}) "
            f"signerr {d['sign_err']:.3e} ov {d['overlap']:.6f}")


def noisy(fs, s):
    return [f + s * np.abs(f).max() * rng.normal(size=f.shape) for f in fs]


def fresh_inits(fs, tagbase):
    """fresh-term variants appended to warm terms fs (fs[0] = largest-weight term first)."""
    a = fs[0]
    return [(tagbase + '+swapJ1', list(fs) + [P.swap_f(a, *P.B1[0]) + 0.05 * rng.normal(size=a.shape)]),
            (tagbase + '+swapJ2', list(fs) + [P.swap_f(a, *P.B2[0]) + 0.05 * rng.normal(size=a.shape)]),
            (tagbase + '+random', list(fs) + [rng.normal(size=a.shape)])]


nparam = lambda T: T * 256 + T
res = dict(arm=args.arm, E0=float(E0), start=describe(v0), rounds=[])
log(f"[{args.arm}] E0/N {E0/16:.8f}; start: {fmt(res['start'])}")

if args.arm in ('fixed', 'growA', 'growB'):
    fs = [f0]; cs = np.array([1.0]); psi = v0.copy(); Eprev = P.energy(psi); store = {}
    for k in range(1, args.rounds + 1):
        tr0 = time.time()
        tgt, a, Et = P.opt_step(psi)                       # psi normalised; tgt = psi - a (H - E) psi
        step2 = np.linalg.norm(tgt - psi) ** 2
        T = 3 if args.arm == 'fixed' else (k + 1 if args.arm == 'growA' else k + 2)
        # warm start: previous terms ordered by weight |c_t|
        order = np.argsort(-np.abs(cs)); warm = [fs[i] for i in order]
        inits = []
        if k == 1:   # the exact three-term representation, truncated / padded
            ex = [f0, P.swap_f(f0, *P.B1[0]), P.swap_f(f0, *P.B2[0])]
            if T >= 3:
                inits.append(('exact3', ex + [rng.normal(size=f0.shape) for _ in range(T - 3)]))
            else:
                inits += [('f0+swapJ1', ex[:2]), ('f0+swapJ2', [ex[0], ex[2]])]
        else:
            if len(warm) >= T:
                inits += [('warm', warm[:T]), ('warm+noise5%', noisy(warm[:T], 0.05)), ('warm+noise20%', noisy(warm[:T], 0.2))]
            else:
                inits += fresh_inits(warm, 'warm')
        best, summ = F.fit_restarts(inits, tgt, chi, maxiter=args.maxiter, log=log)
        fit, c, _ = F.evaluate(best['fs'], tgt, chi)
        res2 = np.linalg.norm(fit - tgt) ** 2
        dt = describe(tgt); ds = describe(fit)
        keep_norm = 1 - res2 / step2
        keep_E = (Eprev - ds['E']) / (Eprev - dt['E'])
        row = dict(round=k, T=T, nparam=nparam(T), a=float(a), step_norm2=float(step2), fit_loss=float(best['loss']),
                   keep_norm=float(keep_norm), keep_E=float(keep_E), target=dt, stored=ds, restarts=summ, wall=time.time() - tr0)
        res['rounds'].append(row)
        log(f"[{args.arm}] round {k} T {T} a {a:+.4f} | target {fmt(dt)}")
        log(f"[{args.arm}] round {k} T {T}          | stored {fmt(ds)} | keep norm {keep_norm:.4f} keep E {keep_E:.4f} | loss {best['loss']:.3e} | {row['wall']:.0f}s")
        fs = list(best['fs']); cs = c; psi = fit / np.linalg.norm(fit); Eprev = ds['E']
        store[f'r{k}_fs'] = np.array(fs); store[f'r{k}_c'] = cs
        json.dump(res, open(os.path.join(OUT, f'{args.arm}.json'), 'w'), indent=1)
        np.savez(os.path.join(OUT, f'{args.arm}.npz'), **store)

elif args.arm == 'bench':
    psi = v0.copy(); res['exact_loop'] = []; res['lanczos'] = []
    for k in range(1, args.rounds + 1):
        tgt, a, Et = P.opt_step(psi); psi = tgt / np.linalg.norm(tgt)
        d = describe(psi); d.update(round=k, a=float(a)); res['exact_loop'].append(d)
        log(f"[bench] exact loop round {k}: a {a:+.4f} {fmt(d)}")
    for p in range(1, args.rounds + 1):
        e, v = P.lanczos_energy(v0, p); d = describe(v); d.update(p=p); res['lanczos'].append(d)
        log(f"[bench] Lanczos p {p}: {fmt(d)}")

elif args.arm == 'control':
    res['control'] = []; prev = None; cstore = {}
    for T in range(1, args.Tmax + 1):
        tr0 = time.time()
        if T == 1:
            inits = [('f0', [f0]), ('f0+noise20%', noisy([f0], 0.2))]
        else:
            inits = fresh_inits(prev, 'ctrlT-1')
        for arm in ('fixed', 'growA', 'growB'):        # the arms' stored terms of the same T, if present
            pth = os.path.join(OUT, f'{arm}.npz')
            if os.path.exists(pth):
                zz = np.load(pth)
                for key in zz.files:
                    if key.endswith('_fs') and zz[key].shape[0] == T:
                        inits.append((f'{arm}:{key[:-3]}', list(zz[key]))); break
        best, summ = F.fit_restarts(inits, GS, chi, maxiter=args.maxiter, log=log)
        fit, c, _ = F.evaluate(best['fs'], GS, chi)
        d = describe(fit); d.update(T=T, nparam=nparam(T), loss=float(best['loss']), restarts=summ, wall=time.time() - tr0)
        res['control'].append(d); prev = [best['fs'][i] for i in np.argsort(-np.abs(c))]
        log(f"[control] T {T}: {fmt(d)} | loss 1-ov^2 {best['loss']:.3e} | {d['wall']:.0f}s")
        json.dump(res, open(os.path.join(OUT, f'{args.arm}.json'), 'w'), indent=1)
        cstore[f'T{T}_fs'] = np.array(prev); np.savez(os.path.join(OUT, 'control.npz'), **cstore)

res['wall_total_s'] = time.time() - T0
json.dump(res, open(os.path.join(OUT, f'{args.arm}.json'), 'w'), indent=1)
log(f"[{args.arm}] DONE wall {res['wall_total_s']:.0f} s")
