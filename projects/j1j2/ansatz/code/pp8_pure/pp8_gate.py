"""pp8_gate.py RUN [--arm bc_pa|bc_aa] [--selftest]: --arm = subdirectory of the winner's train dir (symmetric run: both BC arms; prints the PASSLINE vs arXiv:1304.2630).
: gate of the pure pair-product 8x8 training (runs/j1j2/pp8_pure). Reads RUN/WINNER.txt (the copy's train dir,
written by pp8_watch.sh), its train.json and params_final.npz. PASS iff: stop_reason recorded, history finite, params_final has proj 'none',
rbm False, f (64, 64) finite. Prints the learning-curve summary (E/N per 250-step block), the last-10% mean E/N and Var(E_loc)/N with a
20-block error, the relative gap to K's FN energy -0.4989409(41) (STORAGE 'K BASELINE'), train_sec and the device line.
Writes RUN/pp8_summary.json. Last line 'GATE PASS ...' or 'GATE FAIL ...'.  --selftest: runs the checks on a broken copy (NaN in hist) and must FAIL."""
import json, os, sys
import numpy as np
EK = -0.4989409


def check(td):
    tj = json.load(open(os.path.join(td, 'train.json'))); h = tj['hist']; bad = []
    if 'stop_reason' not in tj: bad.append('no stop_reason (run did not finish)')
    E = np.array([r['E'] for r in h]); V = np.array([r['var'] for r in h])
    if not len(E) or not np.all(np.isfinite(E)): bad.append('non-finite or empty history')
    pf = os.path.join(td, 'params_final.npz')
    if not os.path.exists(pf): bad.append('no params_final.npz')
    else:
        z = np.load(pf)
        if str(z['proj']) != 'none' or bool(z['rbm']) or z['f'].shape != (64, 64) or not np.all(np.isfinite(z['f'])): bad.append('params_final spec wrong')
    n = len(E); k = min(n, max(20, n // 10)); t = E[n - k:]; nb = min(20, k)
    if nb < 2: bad.append(f"too few steps ({n})"); nb = max(nb, 1)
    bm = t[:nb * (k // nb)].reshape(nb, -1).mean(1)
    Em, Ee = t.mean(), (bm.std(ddof=1) / np.sqrt(nb) if nb > 1 else float("nan"))
    out = dict(train_dir=td, steps_done=n, stop_reason=tj.get('stop_reason'), plateau_trigger=tj.get('plateau_trigger'), train_sec=tj.get('train_sec'),
               last10=dict(steps=[n - k + 1, n], E_per_site=Em, E_err_blocks=Ee, var_per_site=float(V[n - k:].mean()), rel_to_K_FN=(Em - EK) / abs(EK)),
               curve=[[int(h[i]['it']), float(np.mean(E[i:i + 250]))] for i in range(0, n, 250)], nparams=tj.get('nparams'))
    return bad, out


def main():
    run = sys.argv[1]
    if '--selftest' in sys.argv:
        import tempfile, shutil
        td = open(os.path.join(run, 'WINNER.txt')).read().split()[0]
        if '--arm' in sys.argv: td = os.path.join(td, sys.argv[sys.argv.index('--arm') + 1])
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            tj = json.load(open(os.path.join(td, 'train.json'))); tj['hist'][-1]['E'] = float('nan'); json.dump(tj, open(os.path.join(d, 'train.json'), 'w'))
            shutil.copy(os.path.join(td, 'params_final.npz'), d)
            bad, _ = check(d)
        print('SELFTEST', 'OK (broken copy fails: ' + '; '.join(bad) + ')' if bad else 'BROKEN (broken copy passed)'); return
    td = open(os.path.join(run, 'WINNER.txt')).read().split()[0]; arm = sys.argv[sys.argv.index('--arm') + 1] if '--arm' in sys.argv else ''
    meta = os.path.join(td, 'run_metadata.txt'); td = os.path.join(td, arm) if arm else td
    bad, out = check(td); dl = [l for l in open(meta) if l.startswith('job=') or 'Model name' in l or 'NVIDIA' in l]
    out['device'] = [l.strip() for l in dl]; json.dump(out, open(os.path.join(run, f'pp8_summary{"_" + arm if arm else ""}.json'), 'w'), indent=1, default=float)
    for c in out['curve']: print(f'curve it {c[0]:5d} E/N {c[1]:.6f}')
    l = out['last10']
    print(f"last10% steps {l['steps']} E/N {l['E_per_site']:.6f} +- {l['E_err_blocks']:.1e} var/N {l['var_per_site']:.4e} rel_to_K_FN {l['rel_to_K_FN']:.3e} stop {out['stop_reason']} train_sec {out['train_sec']}")
    print('device', out['device'])
    if arm:
        rp = (l['E_per_site'] + 0.49656) / 0.49656
        print(f"PASSLINE {arm} rel_to_1304.2630_p0 {rp:+.2e} ({'MET' if rp <= 2e-4 else 'MISSED'}: FN-lead line <= +2e-4 relative of -0.49656)")
    print('GATE PASS' if not bad else 'GATE FAIL ' + '; '.join(bad))


main()
