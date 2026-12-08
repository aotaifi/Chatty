"""gate.py: verdict of the pp6_exact steps.  usage: python gate.py opt RUNDIR | python gate.py rounds RUNDIR
opt:    known_pp.json PASS and every opt_*.json done -> 'PP6 OPT GATE PASS' (+ table of E per boundary choice).
rounds: known cases K1 (FN exact guide = E0 to 1e-8 rel., broken Vm -> 0 off by > 1e-6), K3 (lan1 = loop1 to 1e-10, broken > 1e-3),
        K4 (Ritz = <H> of the vector to 1e-10 rel. for p = 1..4, broken unweighted > 1e-6), table-H kernel = reference formula (1e-12),
        all FN solves converged (res < 1e-6) -> 'PP6 ROUNDS GATE PASS' and the per-round table; else FAIL with the failing items."""
import sys, json, glob, os


def opt(R):
    bad = []
    k = json.load(open(f'{R}/known_pp.json')) if os.path.exists(f'{R}/known_pp.json') else {}
    if not k.get('PASS'): bad.append('known_pp not PASS')
    rows = []
    for f in sorted(glob.glob(f'{R}/opt_*.json')):
        o = json.load(open(f))
        if not o.get('done'): bad.append(f'{os.path.basename(f)} not done'); continue
        rows.append((o['final']['rel'], o['bc'], o['start'], o['final']['ovl'], len(o['iters'])))
    if not rows: bad.append('no opt results')
    for r in sorted(rows): print(f'bc {r[1]} start {r[2]}: E_var rel {r[0]:.4e}, overlap {r[3]:.6f}, iterations {r[4]}')
    print('PP6 OPT GATE ' + ('PASS' if not bad else 'FAIL: ' + '; '.join(bad)))
    return 0 if not bad else 1


def rounds(R):
    bad = []
    r = json.load(open(f'{R}/rounds.json'))
    if not r.get('done'): bad.append('rounds not done')
    fn = r.get('fn', {})
    e = fn.get('exact', {}); eb = fn.get('exact_broken', {})
    if not (abs(e.get('rel', 1)) < 1e-8): bad.append(f"K1 exact-guide FN rel {e.get('rel')}")
    if not (abs(eb.get('rel', 0)) > 1e-6): bad.append(f"K1 broken did not fail ({eb.get('rel')})")
    k3 = r.get('K3', {})
    if not (k3.get('lan1_vs_loop1', 1) < 1e-10 and k3.get('broken_half_step', 0) > 1e-3): bad.append(f'K3 {k3}')
    m = r.get('metrics', {})
    k4 = [m.get(f'lan{p}', {}).get('K4_rel', 1) for p in range(1, 5)]
    if not max(k4) < 1e-10: bad.append(f'K4 {k4}')
    if not r.get('K4_broken', {}).get('rel', 0) > 1e-6: bad.append(f"K4 broken {r.get('K4_broken')}")
    if not r.get('kernel_check_rel', 1) < 1e-12: bad.append(f"kernel {r.get('kernel_check_rel')}")
    for nm, x in fn.items():
        if x.get('res', 1) > 1e-6: bad.append(f'FN {nm} res {x.get("res")}')
    print(f"start: {r.get('start')}; K1 {e.get('rel')} (broken {eb.get('rel')}); K3 {k3}; K4 max {max(k4):.1e} (broken {r.get('K4_broken', {}).get('rel')})")
    print('state | var rel | FN rel | dis(GS w) | dis(own w) | cure | spoil (GS w) | overlap')
    for nm in ['r0', 'loop1', 'loop2', 'loop3', 'loop4', 'lan1', 'lan2', 'lan3', 'lan4']:
        x = m.get(nm, {}); f = fn.get(nm, {})
        print(f"{nm:6s} | {x.get('rel_var', float('nan')):.4e} | {f.get('rel', float('nan')):.4e} | {x.get('dis_gs_weight', float('nan')):.4e} | "
              f"{x.get('dis_own_weight', float('nan')):.4e} | {x.get('cure_gs_weight', float('nan')):.3e} | {x.get('spoil_gs_weight', float('nan')):.3e} | {x.get('overlap', float('nan')):.6f}")
    print('PP6 ROUNDS GATE ' + ('PASS' if not bad else 'FAIL: ' + '; '.join(bad)))
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit({'opt': opt, 'rounds': rounds}[sys.argv[1]](sys.argv[2]))
