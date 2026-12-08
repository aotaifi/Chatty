"""ppsum46_loop.py ARM --out DIR [--rounds 6] [--maxiter 1500] [--Tmax T0+2] [--task i --ntasks n]: repeated copy into a sum of projected
pair products, 4x6 exact on the full ground-state sector (port of ppsum_loop.py).  T0 = 1 + number of bond classes (4 at 4x6).
ARM:
  fixed    T = T0 after every round (round-k target = exact signed step on the STORED psi_{k-1} with its own optimal a_k; refit warm)
  grow     T = T0 + (k - 1) after round k (one fresh term per round from round 2 on)
  bench    exact loop (unstored, rounds 1-6) and Lanczos with jointly optimised coefficients p = 1..6, from the same start
  control  T projected pair products fitted directly to the exact ground state, T = 1..Tmax (class floor); inits: T = 1 from f0 and
           f0 + 20% noise, T > 1 warm from T - 1 plus one fresh term (swap of the leading term across a J1x / J2 bond, or random)
Round 1 starts from the exact T0-term representation {f0, f0^b per class}; later rounds: warm (terms ordered by |c|), warm + 5% noise,
warm + 20% noise (fixed); warm + fresh term variants (grow).  Inits are drawn from an rng seeded by (arm, round), so every task and
every resubmission builds the same list.
Parallel restarts: the restarts of one round are independent; with --ntasks n (a Slurm array), task i runs restarts i, i+n, ...,
writes <key>_res<j>.npz per restart, waits until all restarts of the round exist (barrier on files), task 0 picks the best, writes
<arm>.json / <arm>.npz, and the other tasks wait for that round in the json before the next round.
Per round / state: exact E, FN E (ten Haaf), both as relative error to E0, sign error by Born weight, overlap, kept share by norm, by
energy and by FN gain, fit loss, parameter count (T x 552 off-diagonal pairing entries + T coefficients), wall.
Resume after a kill: finished rounds from <arm>.json/.npz, finished restarts from <key>_res<j>.npz, a running restart from <key>_ckpt<j>.npz.
PROGRESS lines on stdout and in <arm>[_t<i>].log."""
import sys, os, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum46_lib as P, ppsum46_fit as F

ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('--rounds', type=int, default=6)
ap.add_argument('--maxiter', type=int, default=1500); ap.add_argument('--out', required=True)
ap.add_argument('--Tmax', type=int, default=None); ap.add_argument('--task', type=int, default=0); ap.add_argument('--ntasks', type=int, default=1)
args = ap.parse_args()
OUT = args.out; ARM = args.arm; TASK = args.task; NT = args.ntasks
logf = open(os.path.join(OUT, f'{ARM}.log' if TASK == 0 else f'{ARM}_t{TASK}.log'), 'a'); TSTART = time.time()


def log(s):
    s = f'[{time.strftime("%m-%d %H:%M:%S")}] [t{TASK}] {s}'; print(s, flush=True); logf.write(s + '\n'); logf.flush()


D, sec = P.load_or_make_sector(OUT, log=log)
E0 = D['E0_full']; _, GS = sec.ground_state()
reps, _ = P.bond_class_reps(); T0 = 1 + len(reps)
z = np.load(os.path.join(OUT, 'start.npz')); f0 = z['f']
v0 = sec.from_full(P.psi_f_full(f0)); v0 /= np.linalg.norm(v0)
SEED = {'fixed': 1, 'grow': 3, 'bench': 4, 'control': 5}[ARM]
rng = np.random.default_rng(SEED)
NPAR = P.N * P.N - P.N
nparam = lambda T: T * NPAR + T
JPATH = os.path.join(OUT, f'{ARM}.json'); NPATH = os.path.join(OUT, f'{ARM}.npz')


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


def run_restarts(key, inits, target):
    """this task's share of the round's restarts, then a file barrier; returns the best restart (fs, loss) and all summaries."""
    for j, (tag, fs0) in enumerate(inits):
        if j % NT != TASK: continue
        rf = os.path.join(OUT, f'{key}_res{j}.npz')
        if os.path.exists(rf):
            log(f"      restart {tag}: done before, skipped"); continue
        best, summ = F.fit_restarts([(tag, fs0)], target, sec, maxiter=args.maxiter, log=log, ckpt=os.path.join(OUT, f'{key}_ckpt{j}.npz'))
        np.savez(rf + '.tmp.npz', fs=best['fs'], summ=json.dumps(summ[0])); os.replace(rf + '.tmp.npz', rf)
    files = [os.path.join(OUT, f'{key}_res{j}.npz') for j in range(len(inits))]
    tw = time.time()
    while not all(os.path.exists(x) for x in files):
        if time.time() - tw > 600:
            log(f"WAIT {key}: {sum(os.path.exists(x) for x in files)}/{len(files)} restarts done"); tw = time.time()
        time.sleep(30)
    out = [np.load(x) for x in files]
    summ = [json.loads(str(z_['summ'])) for z_ in out]
    jb = int(np.argmin([q['loss'] for q in summ]))
    return dict(fs=out[jb]['fs'], loss=summ[jb]['loss']), summ


def wait_json(pred, what):
    tw = time.time()
    while True:
        r = json.load(open(JPATH)) if os.path.exists(JPATH) else None
        if r is not None and pred(r): return r
        if time.time() - tw > 600: log(f"WAIT for task 0: {what}"); tw = time.time()
        time.sleep(20)


def dump(res):
    json.dump(res, open(JPATH + '.tmp', 'w'), indent=1); os.replace(JPATH + '.tmp', JPATH)


def decidable_guard():
    cp = os.path.join(OUT, 'control.json')
    if os.path.exists(cp):
        c = json.load(open(cp)).get('control', [])
        if c and c[0]['T'] == 1 and c[0]['E_rel'] <= 1e-4:
            log(f"DECIDABLE FAIL: control T = 1 fits the ground state (E rel {c[0]['E_rel']:.2e}); the size is too small, not running {ARM}")
            sys.exit(3)


if TASK == 0 and not os.path.exists(JPATH):
    dump(dict(arm=ARM, E0=float(E0), T0=T0, sector_dim=sec.M, start=describe(v0), rounds=[], control=[]))
res = wait_json(lambda r: True, 'initial json')
log(f"[{ARM}] task {TASK}/{NT}; E0/N {E0/P.N:.10f}; sector dim {sec.M}; T0 {T0}; start: {fmt(res['start'])}")


def stored_state(res):
    """(fs, cs, psi normalised, E) after the last finished round (or the start)."""
    if not res['rounds']:
        return [f0], np.array([1.0]), v0.copy(), sec.energy(v0)
    k = res['rounds'][-1]['round']; st = np.load(NPATH); fs = list(st[f'r{k}_fs']); cs = st[f'r{k}_c']
    Phi = np.array([t[0] for t in F.terms(fs, sec)]).T; psi = Phi @ cs; psi /= np.linalg.norm(psi)
    return fs, cs, psi, sec.energy(psi)


if ARM in ('fixed', 'grow'):
    decidable_guard()
    while len(res['rounds']) < args.rounds:
        k = len(res['rounds']) + 1; tr0 = time.time()
        fs, cs, psi, Eprev = stored_state(res)
        if k > 1: log(f"[{ARM}] state after round {k-1}: E rel {(Eprev - E0)/abs(E0):.4e} (json {res['rounds'][-1]['stored']['E_rel']:.4e})")
        tgt, a, Et = sec.opt_step(psi)
        step2 = np.linalg.norm(tgt - psi) ** 2
        T = T0 if ARM == 'fixed' else T0 + (k - 1)
        rng = np.random.default_rng([SEED, k])
        order = np.argsort(-np.abs(cs)); warm = [fs[i] for i in order]
        if k == 1:
            inits = [('exact', [f0] + [P.swap_f(f0, b[0], b[1]) for b in reps])]
        elif len(warm) >= T:
            inits = [('warm', warm[:T]), ('warm+noise5%', noisy(warm[:T], 0.05)), ('warm+noise20%', noisy(warm[:T], 0.2))]
        else:
            inits = fresh_inits(warm, 'warm')
        log(f"PROGRESS [{ARM}] round {k} start: T {T}, a {a:+.4f}, step^2 {step2:.3e}, {len(inits)} restarts over {NT} tasks")
        best, summ = run_restarts(f'{ARM}_r{k}', inits, tgt)
        if TASK != 0:
            res = wait_json(lambda r: len(r['rounds']) >= k, f'round {k}'); continue
        fit, c, _ = F.evaluate(best['fs'], tgt, sec)
        res2 = np.linalg.norm(fit - tgt) ** 2
        dt = describe(tgt); ds = describe(fit)
        keep_norm = 1 - res2 / step2; keep_E = (Eprev - ds['E']) / (Eprev - dt['E'])
        row = dict(round=k, T=T, nparam=nparam(T), a=float(a), step_norm2=float(step2), fit_loss=float(best['loss']),
                   keep_norm=float(keep_norm), keep_E=float(keep_E), target=dt, stored=ds, restarts=summ, wall=time.time() - tr0)
        prevFN = res['rounds'][-1]['stored']['EFN'] if res['rounds'] else res['start']['EFN']
        if abs(prevFN - dt['EFN']) > 0: row['keep_FN'] = float((prevFN - ds['EFN']) / (prevFN - dt['EFN']))
        log(f"[{ARM}] round {k} T {T} a {a:+.4f} | target {fmt(dt)}")
        log(f"[{ARM}] round {k} T {T}          | stored {fmt(ds)} | keep norm {keep_norm:.4f} keep E {keep_E:.4f} keep FN {row.get('keep_FN', np.nan):.4f} | loss {best['loss']:.3e} | {row['wall']:.0f}s")
        store = dict(np.load(NPATH)) if os.path.exists(NPATH) else {}
        store[f'r{k}_fs'] = np.array(best['fs']); store[f'r{k}_c'] = c
        np.savez(NPATH + '.tmp.npz', **store); os.replace(NPATH + '.tmp.npz', NPATH)
        res['rounds'].append(row); dump(res)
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
    dump(res)

elif ARM == 'control':
    Tmax = args.Tmax or T0 + 2
    while len(res['control']) < Tmax:
        T = len(res['control']) + 1; tr0 = time.time()
        rng = np.random.default_rng([SEED, T])
        if T == 1:
            inits = [('f0', [f0]), ('f0+noise20%', noisy([f0], 0.2))]
        else:
            prev = list(np.load(NPATH)[f'T{T-1}_fs']); inits = fresh_inits(prev, 'ctrlT-1')
        log(f"PROGRESS [control] T {T} start: {len(inits)} restarts over {NT} tasks")
        best, summ = run_restarts(f'control_T{T}', inits, GS)
        if TASK != 0:
            res = wait_json(lambda r: len(r['control']) >= T, f'control T {T}'); continue
        fit, c, _ = F.evaluate(best['fs'], GS, sec)
        d = describe(fit); d.update(T=T, nparam=nparam(T), loss=float(best['loss']), restarts=summ, wall=time.time() - tr0)
        log(f"[control] T {T}: {fmt(d)} | loss 1-ov^2 {best['loss']:.3e} | {d['wall']:.0f}s")
        cstore = dict(np.load(NPATH)) if os.path.exists(NPATH) else {}
        cstore[f'T{T}_fs'] = np.array([best['fs'][i] for i in np.argsort(-np.abs(c))])
        np.savez(NPATH + '.tmp.npz', **cstore); os.replace(NPATH + '.tmp.npz', NPATH)
        res['control'].append(d); dump(res)
        log(f"PROGRESS [control] T {T} done")

if TASK == 0:
    res['wall_last_session_s'] = time.time() - TSTART; dump(res)
log(f"[{ARM}] DONE task {TASK} wall {time.time() - TSTART:.0f} s")
