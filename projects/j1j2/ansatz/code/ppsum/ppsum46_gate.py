"""ppsum46_gate.py RUN [--selftest]: gate and result table of the 4x6 pair-product-sum copy test (reads RUN/{known,start,bench,control,
fixed,grow}.json; missing parts are reported as PENDING).  First line: 'VERDICT ...' (KNOWN and DECIDABLE gates), then the tables.
KNOWN: round 1 kept to 1 - 1e-10 with T0 terms, every broken version (one class left out, rows-only) kept < 1 - 1e-3, gradient vs finite
differences < 1e-6, FN with the exact ground state as guide = E0 to 1e-10 (relative), start characters = ground-state characters.
DECIDABLE: control T = 1 does NOT fit the ground state (relative energy error > 1e-4).
RESULT (no pass/fail): per round FIXED and GROWING kept share (norm, energy, FN gain) and FN relative error; FIXED ratio of round-3 to
round-2 FN gain; GROWING kept share per added term = (keep_grow(k) - keep_fixed(k)) / (k - 1) by norm, and keep_grow(k) itself.
--selftest: feeds a fabricated broken known.json / control.json in a temporary directory and checks that both gates FAIL."""
import sys, os, json, tempfile, shutil


def J(run, n):
    p = os.path.join(run, n + '.json')
    return json.load(open(p)) if os.path.exists(p) else None


def known_verdict(k):
    if k is None: return 'PENDING', 'known.json missing'
    fails = []
    if not k['round1']['keep'] >= 1 - 1e-10: fails.append(f"round-1 keep 1-{1-k['round1']['keep']:.1e}")
    bad = {n: v for n, v in k['broken'].items() if not v < 1 - 1e-3}
    if bad: fails.append(f'broken versions not failing {bad}')
    if not k['grad_fd_maxrel'] < 1e-6: fails.append(f"grad FD {k['grad_fd_maxrel']:.1e}")
    if not k['FN_gs_rel'] < 1e-10: fails.append(f"FN(gs) rel {k['FN_gs_rel']:.1e}")
    if not k['start_chars_maxdev'] < 1e-8: fails.append('start not in the ground-state sector')
    if not k['sector']['rel'] < 1e-10: fails.append('sector E0 != full E0')
    return ('FAIL', '; '.join(fails)) if fails else ('PASS', f"T0 {k['T0']}, round-1 keep 1-{k['round1']['resid_over_step']:.1e}, broken max keep {max(k['broken'].values()):.4f}, grad FD {k['grad_fd_maxrel']:.1e}, FN(gs) {k['FN_gs_rel']:.1e}")


def decidable_verdict(c):
    if c is None or not c.get('control'): return 'PENDING', 'control T=1 not run'
    e = c['control'][0]['E_rel']
    return ('PASS' if e > 1e-4 else 'FAIL'), f'control T=1 E rel {e:.3e} (line > 1e-4)'


def main(run):
    k, s, b, c, fx, gr = (J(run, n) for n in ('known', 'start', 'bench', 'control', 'fixed', 'grow'))
    kv, kd = known_verdict(k); dv, dd = decidable_verdict(c)
    nf = len(fx['rounds']) if fx else 0; ng = len(gr['rounds']) if gr else 0; nc = len(c['control']) if c and c.get('control') else 0
    print(f"VERDICT KNOWN {kv}, DECIDABLE {dv}; fixed rounds {nf}/6, grow rounds {ng}/6, control T {nc}/{(k['T0'] + 2) if k else '?'}")
    print(f'KNOWN_GATE {kv}: {kd}')
    print(f'DECIDABLE_GATE {dv}: {dd}')
    if k: print(f"sector dimension {k['sector']['M']}; E0/N {k['sector']['E0_full']/24:.10f}; bond classes {[(x['kind'], x['orbit_size']) for x in k['bond_classes']]}; T0 {k['T0']}")
    if s and 'start' in s:
        r = s['start']['row']; print(f"start: bc {s['start']['bc']} arm {s['start']['arm']} E rel {r['relerr']:.4e} FN rel {r['EFN_rel']:.4e} sign err {r['sign_err']:.3e} restarts spread/N {r['restarts_spread_per_site']:.1e}")
    hdr = 'arm    k  T  nparam  keep_norm  keep_E   keep_FN   E_rel       FN_rel      signerr    fit_loss'
    print('RESULT per round (stored state after round k; E_rel, FN_rel relative to E0)'); print(hdr)
    for nm, d in (('FIXED', fx), ('GROW', gr)):
        if not d: print(f'{nm:6s} PENDING'); continue
        st = d['start']; print(f"{nm:6s} 0  1  {553:6d}  {'':9s}  {'':7s}  {'':8s}  {st['E_rel']:.4e}  {st['EFN_rel']:.4e}  {st['sign_err']:.3e}")
        for r in d['rounds']:
            print(f"{nm:6s} {r['round']}  {r['T']}  {r['nparam']:6d}  {r['keep_norm']:.6f}  {r['keep_E']:.4f}  {r.get('keep_FN', float('nan')):.4f}   "
                  f"{r['stored']['E_rel']:.4e}  {r['stored']['EFN_rel']:.4e}  {r['stored']['sign_err']:.3e}  {r['fit_loss']:.3e}")
    if fx and len(fx['rounds']) >= 3:
        fn = [fx['start']['EFN']] + [r['stored']['EFN'] for r in fx['rounds']]
        g2, g3 = fn[1] - fn[2], fn[2] - fn[3]
        print(f'FIXED ratio of round-3 to round-2 FN gain: {g3/g2:.4f} (gains {g2:.3e}, {g3:.3e} in units of J1)')
    if fx and gr:
        for rg in gr['rounds']:
            k_ = rg['round']; rf = [r for r in fx['rounds'] if r['round'] == k_]
            if k_ >= 2 and rf:
                print(f"GROW round {k_}: keep_norm {rg['keep_norm']:.4f} with {k_-1} added terms; per added term vs FIXED {(rg['keep_norm'] - rf[0]['keep_norm'])/(k_-1):+.4f}")
    if c and c.get('control'):
        print('CONTROL (T terms fitted to the exact ground state)')
        for r in c['control']:
            print(f"  T {r['T']} nparam {r['nparam']} E rel {r['E_rel']:.4e} FN rel {r['EFN_rel']:.4e} signerr {r['sign_err']:.3e} 1-ov^2 {r['loss']:.3e}")
    if b:
        print('BENCH exact loop (unstored) / Lanczos p')
        for r in b['exact_loop']: print(f"  exact round {r['round']}: E rel {r['E_rel']:.4e} FN rel {r['EFN_rel']:.4e} signerr {r['sign_err']:.3e}")
        for r in b['lanczos']: print(f"  Lanczos p {r['p']}: E rel {r['E_rel']:.4e} FN rel {r['EFN_rel']:.4e} signerr {r['sign_err']:.3e}")
    return kv, dv


if __name__ == '__main__':
    run = sys.argv[1]
    if '--selftest' in sys.argv:
        td = tempfile.mkdtemp(dir='/dev/shm')
        try:
            kk = dict(round1=dict(keep=1 - 1e-6, resid_over_step=1e-6), broken={'without_J1x': 0.99999}, grad_fd_maxrel=1e-8, FN_gs_rel=1e-14,
                      start_chars_maxdev=0, sector=dict(rel=0, M=1, E0_full=-1), T0=4, bond_classes=[])
            json.dump(kk, open(os.path.join(td, 'known.json'), 'w'))
            json.dump(dict(control=[dict(T=1, E_rel=5e-5, EFN_rel=0, sign_err=0, loss=0, nparam=553)]), open(os.path.join(td, 'control.json'), 'w'))
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                kv, dv = main(td)
            ok = kv == 'FAIL' and dv == 'FAIL'
            print(f"SELFTEST {'PASS' if ok else 'FAIL'}: fabricated broken inputs give KNOWN {kv}, DECIDABLE {dv}")
            sys.exit(0 if ok else 1)
        finally:
            shutil.rmtree(td)
    main(run)
