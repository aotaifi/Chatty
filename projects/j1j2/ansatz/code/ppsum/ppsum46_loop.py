"""ppsum46_loop.py ARM --out DIR [--rounds 6] [--maxiter 1500] [--Tmax T0+2]: repeated copy into a sum of projected pair products, 4x6 exact
on the full ground-state sector (port of ppsum_loop.py).  T0 = 1 + number of bond classes (from ppsum46_lib.bond_class_reps; 4 at 4x6).
ARM:
  fixed    T = T0 after every round (round-k target = exact signed step on the STORED psi_{k-1} with its own optimal a_k; refit warm)
  grow     T = T0 + (k - 1) after round k (one fresh term per round from round 2 on)
  bench    exact loop (unstored, rounds 1-6) and Lanczos with jointly optimised coefficients p = 1..6, from the same start
  control  T projected pair products fitted directly to the exact ground state, T = 1..Tmax (class floor); inits: T = 1 from f0 and
           f0 + 20% noise, T > 1 warm from T - 1 plus one fresh term (swap of the leading term across a J1x / J1y / J2 bond, or random)
Round 1 starts from the exact T0-term representation {f0, f0^b per class}; later rounds: warm (terms ordered by |c|), warm + 5% noise,
warm + 20% noise (fixed); warm + fresh term variants (grow).
Per round / state: exact E, FN E (ten Haaf), both as relative error to E0, sign error by Born weight, overlap, kept share by norm and by
energy, fit loss, parameter count (T x 552 off-diagonal pairing entries + T coefficients), wall.
Resume: <arm>.json / <arm>.npz after every round, <arm>_partial.npz after every finished restart, <arm>_ckpt.npz inside a restart.
PROGRESS lines on stdout and in <arm>.log."""
import sys, os, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum46_lib as P, ppsum46_fit as F

ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('--rounds', type=int, default=6)
ap.add_argument('--maxiter', type=int, default=1500); ap.add_argument('--out', required=True)
ap.add_argument('--Tmax', type=int, default=None)
args = ap.parse_args()
OUT = args.out; ARM = args.arm
logf = open(os.path.join(OUT, f'{ARM}.log'), 'a'); TSTART = time.time()


def log(s):
    s = f'[{time.strftime("%m-%d %H:%M:%S")}] {s}'; print(s, flush=True); logf.write(s + '\n'); logf.flush()


D, sec = P.load_or_make_sector(OUT, log=log)
E0 = D['E0_full']; _, GS = sec.ground_state()
reps, _ = P.bond_class_reps(); T0 = 1 + len(reps)
z = np.load(os.path.join(OUT, 'start.npz')); f0 = z['f']
v0 = sec.from_full(P.psi_f_full(f0)); v0 /= np.linalg.norm(v0)
rng = np.random.default_rng({'fixed': 1, 'grow': 3, 'bench': 4, 'control': 5}[ARM])
NPAR = P.N * P.N - P.N
nparam = lambda T: T * NPAR + T
JPATH = os.path.join(OUT, f'{ARM}.json'); NPATH = os.path.join(OUT, f'{ARM}.npz'); PPATH = os.path.join(OUT, f'{ARM}_partial.npz')
CKPT = os.path.join(OUT, f'{ARM}_ckpt.npz')


def describe(v):
    v = v / np.linalg.norm(v)
    E = sec.energy(v); efn = sec.fixed_node(v)
    return dict(E=float(E), E_rel=float((E - E0) / abs(E0)), EFN=float(efn), EFN_rel=float((efn - E0) / abs(E0)),
                sign_err=float(sec.sign_error(v, GS)), overlap=float(abs(v @ GS)))


def fmt(d):
    return f"E rel {d['E_rel']:.4e} FN rel {d['EFN_rel']:.4e} signerr {d['sign_err']:.3e} ov {d['overlap']:.6f}"


def noisy(fs, s):
    return [f + s * np.abs(f).max() * rng.normal(size=f.shape) for f in fs]


def fresh_inits(fs, tagbase):
    a = fs[0]
    return [(tagbase + '+swapJ1x', list(fs) + [P.swap_f(a, reps[0][0], reps[0][1]) + 0.05 * rng.normal(size=a.shape)]),
            (tagbase + '+swapJ2', list(fs) + [P.swap_f(a, reps[-1][0], reps[-1][1]) + 0.05 * rng.normal(size=a.shape)]),
            (tagbase + '+random', list(fs) + [rng.normal(size=a.shape)])]


def load_partial(key):
    if not os.path.exists(PPATH): return {}
    zz = np.load(PPATH, allow_pickle=False)
    if str(zz['key']) != key: return {}
    st = json.loads(str(zz['summ']))
    for tag in st: st[tag]['fs'] = zz['fs_' + tag]
    return st


def saver(key):
    def save(st):
        summ = {t: {k: v for k, v in s.items() if k != 'fs'} for t, s in st.items()}
        np.savez(PPATH + '.tmp.npz', key=key, summ=json.dumps(summ), **{'fs_' + t: s['fs'] for t, s in st.items()})
        os.replace(PPATH + '.tmp.npz', PPATH)
    return save


def decidable_guard():
    cp = os.path.join(OUT, 'control.json')
    if os.path.exists(cp):
        c = json.load(open(cp)).get('control', [])
        if c and c[0]['T'] == 1 and c[0]['E_rel'] <= 1e-4:
            log(f"DECIDABLE FAIL: control T = 1 fits the ground state (E rel {c[0]['E_rel']:.2e}); the size is too small, not running {ARM}")
            sys.exit(0)


res = json.load(open(JPATH)) if os.path.exists(JPATH) else dict(arm=ARM, E0=float(E0), T0=T0, sector_dim=sec.M, start=describe(v0), rounds=[])
log(f"[{ARM}] E0/N {E0/P.N:.10f}; sector dim {sec.M}; T0 {T0}; start: {fmt(res['start'])}")

if ARM in ('fixed', 'grow'):
    decidable_guard()
    store = dict(np.load(NPATH)) if os.path.exists(NPATH) else {}
    fs = [f0]; cs = np.array([1.0]); psi = v0.copy(); Eprev = sec.energy(psi)
    if res['rounds']:
        k = res['rounds'][-1]['round']; fs = list(store[f'r{k}_fs']); cs = store[f'r{k}_c']
        Phi = np.array([t[0] for t in F.terms(fs, sec)]).T; psi = Phi @ cs   # rebuild the stored state from its terms; psi /= np.linalg.norm(psi)
        Eprev = sec.energy(psi)
        log(f"[{ARM}] resumed after round {k}: stored E rel {(Eprev - E0)/abs(E0):.4e} (json {res['rounds'][-1]['stored']['E_rel']:.4e})")
    for k in range(len(res['rounds']) + 1, args.rounds + 1):
        tr0 = time.time()
        tgt, a, Et = sec.opt_step(psi)
        step2 = np.linalg.norm(tgt - psi) ** 2
        T = T0 if ARM == 'fixed' else T0 + (k - 1)
        order = np.argsort(-np.abs(cs)); warm = [fs[i] for i in order]
        if k == 1:
            ex = [f0] + [P.swap_f(f0, b[0], b[1]) for b in reps]
            inits = [('exact', ex)]
        elif len(warm) >= T:
            inits = [('warm', warm[:T]), ('warm+noise5%', noisy(warm[:T], 0.05)), ('warm+noise20%', noisy(warm[:T], 0.2))]
        else:
            inits = fresh_inits(warm, 'warm')
        log(f"PROGRESS [{ARM}] round {k} start: T {T}, a {a:+.4f}, step^2 {step2:.3e}, {len(inits)} restarts")
        key = f'{ARM}_r{k}'
        best, summ = F.fit_restarts(inits, tgt, sec, maxiter=args.maxiter, log=log, state=load_partial(key), save_state=saver(key), ckpt=CKPT)
        fit, c, _ = F.evaluate(best['fs'], tgt, sec)
        res2 = np.linalg.norm(fit - tgt) ** 2
        dt = describe(tgt); ds = describe(fit)
        keep_norm = 1 - res2 / step2; keep_E = (Eprev - ds['E']) / (Eprev - dt['E'])
        row = dict(round=k, T=T, nparam=nparam(T), a=float(a), step_norm2=float(step2), fit_loss=float(best['loss']),
                   keep_norm=float(keep_norm), keep_E=float(keep_E), target=dt, stored=ds, restarts=summ, wall=time.time() - tr0)
        prevFN = res['rounds'][-1]['stored']['EFN'] if res['rounds'] else res['start']['EFN']
        if abs(prevFN - dt['EFN']) > 0: row['keep_FN'] = float((prevFN - ds['EFN']) / (prevFN - dt['EFN']))
        res['rounds'].append(row)
        log(f"[{ARM}] round {k} T {T} a {a:+.4f} | target {fmt(dt)}")
        log(f"[{ARM}] round {k} T {T}          | stored {fmt(ds)} | keep norm {keep_norm:.4f} keep E {keep_E:.4f} keep FN {row.get('keep_FN', np.nan):.4f} | loss {best['loss']:.3e} | {row['wall']:.0f}s")
        fs = list(best['fs']); cs = c; psi = fit / np.linalg.norm(fit); Eprev = ds['E']
        store[f'r{k}_fs'] = np.array(fs); store[f'r{k}_c'] = cs
        np.savez(NPATH + '.tmp.npz', **store); os.replace(NPATH + '.tmp.npz', NPATH)
        json.dump(res, open(JPATH + '.tmp', 'w'), indent=1); os.replace(JPATH + '.tmp', JPATH)
        if os.path.exists(PPATH): os.remove(PPATH)
        log(f"PROGRESS [{ARM}] round {k} done")

elif ARM == 'bench':
    psi = v0.copy(); res['exact_loop'] = []; res['lanczos'] = []
    for k in range(1, 7):
        tgt, a, Et = sec.opt_step(psi); psi = tgt / np.linalg.norm(tgt)
        d = describe(psi); d.update(round=k, a=float(a)); res['exact_loop'].append(d)
        log(f"[bench] exact loop round {k}: a {a:+.4f} {fmt(d)}")
    for p in range(1, 7):
        e, v = sec.lanczos_energy(v0, p); d = describe(v); d.update(p=p); res['lanczos'].append(d)
        log(f"[bench] Lanczos p {p}: {fmt(d)}")
    json.dump(res, open(JPATH, 'w'), indent=1)

elif ARM == 'control':
    Tmax = args.Tmax or T0 + 2
    res.setdefault('control', []); cstore = dict(np.load(NPATH)) if os.path.exists(NPATH) else {}
    prev = list(cstore[f"T{res['control'][-1]['T']}_fs"]) if res['control'] else None
    for T in range(len(res['control']) + 1, Tmax + 1):
        tr0 = time.time()
        inits = [('f0', [f0]), ('f0+noise20%', noisy([f0], 0.2))] if T == 1 else fresh_inits(prev, 'ctrlT-1')
        log(f"PROGRESS [control] T {T} start: {len(inits)} restarts")
        key = f'control_T{T}'
        best, summ = F.fit_restarts(inits, GS, sec, maxiter=args.maxiter, log=log, state=load_partial(key), save_state=saver(key), ckpt=CKPT)
        fit, c, _ = F.evaluate(best['fs'], GS, sec)
        d = describe(fit); d.update(T=T, nparam=nparam(T), loss=float(best['loss']), restarts=summ, wall=time.time() - tr0)
        res['control'].append(d); prev = [best['fs'][i] for i in np.argsort(-np.abs(c))]
        log(f"[control] T {T}: {fmt(d)} | loss 1-ov^2 {best['loss']:.3e} | {d['wall']:.0f}s")
        cstore[f'T{T}_fs'] = np.array(prev)
        np.savez(NPATH + '.tmp.npz', **cstore); os.replace(NPATH + '.tmp.npz', NPATH)
        json.dump(res, open(JPATH + '.tmp', 'w'), indent=1); os.replace(JPATH + '.tmp', JPATH)
        if os.path.exists(PPATH): os.remove(PPATH)
        log(f"PROGRESS [control] T {T} done")

res['wall_last_session_s'] = time.time() - TSTART
json.dump(res, open(JPATH + '.tmp', 'w'), indent=1); os.replace(JPATH + '.tmp', JPATH)
log(f"[{ARM}] DONE wall {res['wall_last_session_s']:.0f} s")
