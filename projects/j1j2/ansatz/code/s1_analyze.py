#!/usr/bin/env python3
"""s1_analyze.py: gate/readout of the 8x8 stage-1 arms (K, P0, E1, E1n, S1; EJ4, EJ13, B1 added 2026-11-30: G_EJ4, G_EJ13, q_B1).  usage: s1_analyze.py ARM RUNDIR [--root /project/.../r8x8_stage1]
ARM RUNDIR/out/<ARM>_k/{blocks.jsonl,E_mix.npy,run_info.json}, k = 0..3, 4 chains x (50 burn + 65 post-burn) blocks, M 256.
Per arm: chain means of E_mix/site (post-burn), error = chain scatter std(ddof=1)/sqrt(n) of the chain means (3 dof; t_3 = 3.18 for 95%), per-chain blocked error (tools/quotable.py series_chain) next to it,
 quotable.py 'series' verdict line quoted verbatim (65 blocks may be NOT QUOTABLE: the quoted error is then the chain scatter, labelled), heavy-tail line (max E_L/site over all blocks, top weight share), V = violated-bond diagonal mixed mean per site.
K: GATE lines  |K - (-0.4989390)| <= 2 sigma_combined (prodBx, 4.5e-6)  and  |K - (-0.498946)| <= 2 sigma_combined (M1 p=1, 5e-6); sigma_combined = hypot(sigma_K, sigma_ref).
Other arms: values + (if sibling arms are present under --root) P0 - E1 gain G and E1n - E1 loss with hypot errors.  Exit 0 always (the gate text is the output)."""
import sys, os, json, glob, subprocess, argparse
import numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import quotable as Q
ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('rundir'); ap.add_argument('--root', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1'); a = ap.parse_args()
REF = dict(prodBx=(-0.4989390, 4.5e-6), M1=(-0.498946, 5e-6)); N = 64


# 2026-12-01 (amp lead): P0 is the 4 x 400-block rerun (job 18339621, QUOTABLE -0.498753(14)), not the old 65-block r8x8_stage1/P0/out.
OUTDIR = {'P0': '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/P0_theorie/out_r2'}
# per-arm output subdir override for a second placement, e.g. S1A_OUT='E1=out_a40,S1=out_a40' (A40 fallback 12-01; Paderborn chains stay in out/)
for _kv in filter(None, os.environ.get('S1A_OUT', '').split(',')):
    _k, _v = _kv.split('='); OUTDIR[_k] = f'/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/{_k}/{_v}'


def load(arm, rundir):
    ch = []
    for d in sorted(glob.glob(f"{OUTDIR.get(arm, rundir + '/out')}/{arm}_*/")):
        d = d.rstrip('/')
        if not os.path.exists(d + '/E_mix.npy'): continue
        e = np.load(d + '/E_mix.npy'); b = [json.loads(l) for l in open(d + '/blocks.jsonl')]
        info = json.load(open(d + '/run_info.json')); nb = int(info.get('burn', 50)); post = b[nb:]
        ch.append(dict(dir=d, e=e, vmix=np.array([x['V_mixed'] for x in post]) / N if 'V_mixed' in post[0] else None, elmax=np.array([x['el_max'] for x in post]) if 'el_max' in post[0] else None,
                       wmax=np.array([x['wmax_share'] for x in post]), elvar=np.array([x['elvar'] for x in post]), sec=float(sum(x['sec'] for x in b)), nblk=len(b)))
    return ch


def arm_value(arm, rundir, verbose=True):
    ch = load(arm, rundir)
    if not ch: return None
    m = np.array([c['e'].mean() for c in ch]); n = len(m); err = float(np.std(m, ddof=1) / np.sqrt(n)) if n > 1 else float('nan')
    out = dict(arm=arm, n_chains=n, post_burn=[len(c['e']) for c in ch], mean=float(m.mean()), err_scatter=err, chain_means=m.tolist(),
               err_blocked=[float(Q.series_chain(c['e'])['err']) if len(c['e']) >= 32 else float('nan') for c in ch])
    w = np.array([max(e, 1e-12) for e in out['err_blocked']]); out['err_blocked_combined'] = float(1 / np.sqrt(np.sum(1 / w ** 2) )) if np.all(np.isfinite(w)) else float('nan')
    files = []
    for i, c in enumerate(ch): f = f'{rundir}/_series_{arm}_{i}.npy'; np.save(f, c['e']); files.append(f)
    if n >= 2:
        q = subprocess.run(['python3', '/project/theorie/a/A.Otaifi/tools/quotable.py', 'series'] + files + ['--name', f'E_mix/site {arm} (8x8 stage 1)'], capture_output=True, text=True)
        out['quotable_line'] = (q.stdout.strip().splitlines() or ['(no output) ' + q.stderr[-200:]])[0]
    out['V_per_site'] = float(np.mean([c['vmix'].mean() for c in ch])) if ch[0]['vmix'] is not None else None
    if ch[0]['elmax'] is not None:
        em = np.concatenate([c['elmax'] for c in ch]); out['heavy_tail'] = dict(el_max_per_site_all_blocks=float(em.max()), median_block_max=float(np.median(em)), q99_block_max=float(np.quantile(em, 0.99)),
                                                                                   wmax_share_max=float(max(c['wmax'].max() for c in ch)), elvar_median=float(np.median(np.concatenate([c['elvar'] for c in ch]))))
    out['sec_per_chain_total'] = [c['sec'] for c in ch]; return out


r = arm_value(a.arm, a.rundir)
if r is None: print(f'NO DATA for arm {a.arm} in {a.rundir}'); sys.exit(0)
print(f'ARM {a.arm}: E/site = {r["mean"]:.7f} +- {r["err_scatter"]:.1e} (chain scatter, {r["n_chains"]} chains, post-burn blocks {r["post_burn"]}); per-chain means ' + ' '.join(f'{x:.7f}' for x in r['chain_means']))
print('  per-chain blocked errors ' + ' '.join(f'{x:.1e}' for x in r['err_blocked']) + f' (combined {r["err_blocked_combined"]:.1e})')
print('  quotable.py: ' + r.get('quotable_line', '(n/a)')); print('  V_mixed (violated-bond diagonal sum, MIXED estimate, walker law guide x phi not phi^2) per site: ' + str(r['V_per_site']))
print('  heavy tail: ' + json.dumps(r.get('heavy_tail')))
if a.arm == 'K':
    ok = True
    for k, (ref, er) in REF.items():
        sc = float(np.hypot(r['err_scatter'], er)); d = r['mean'] - ref; p = abs(d) <= 2 * sc; ok &= p
        print(f'GATE_{k}: K - ({ref}) = {d:+.2e}, sigma_combined {sc:.1e} ({d / sc:+.2f} sigma): {"PASS" if p else "FAIL"}')
    print('K GATE ' + ('PASS: E1/P0 may run' if ok else 'FAIL: E1/P0 do not run; diagnose the code first'))
else:
    by = {x: arm_value(x, f'{a.root}/{x}') for x in ('P0', 'E1', 'E1n', 'S1')}
    for x, v in by.items():
        if v: print(f'  [{x}] {v["mean"]:.7f} +- {v["err_scatter"]:.1e}')
    if by['P0'] and by['E1']:
        g = by['P0']['mean'] - by['E1']['mean']; e = float(np.hypot(by['P0']['err_scatter'], by['E1']['err_scatter'])); print(f'  GAIN G = E(P0) - E(E1) = {g:.3e} +- {e:.1e} per site ({g / e:.1f} sigma); prediction 1.3e-4 (0.9-1.8e-4)')
    if by['E1n'] and by['E1']:
        l = by['E1n']['mean'] - by['E1']['mean']; e = float(np.hypot(by['E1n']['err_scatter'], by['E1']['err_scatter'])); print(f'  LOSS E(E1n) - E(E1) = {l:.3e} +- {e:.1e} per site ({l / e:.1f} sigma); prediction c s^2 ~ 7e-5 (6e-5..1.4e-4)')
    if by['S1'] and by['P0'] and by['E1']:
        g = by['P0']['mean'] - by['E1']['mean']; ge = float(np.hypot(by['P0']['err_scatter'], by['E1']['err_scatter'])); gs = by['P0']['mean'] - by['S1']['mean']; gse = float(np.hypot(by['P0']['err_scatter'], by['S1']['err_scatter']))
        q = gs / g; qe = float(abs(q) * np.hypot(gse / gs, ge / g)) if gs != 0 else float('nan'); l = by['S1']['mean'] - by['E1']['mean']; le = float(np.hypot(by['S1']['err_scatter'], by['E1']['err_scatter']))
        print(f'  S1 kept share q = (E(P0) - E(S1))/G = {q:.3f} +- {qe:.3f} (gain of S1 {gs:.3e} +- {gse:.1e}; G {g:.3e} +- {ge:.1e}); S1 loss E(S1) - E(E1) = {l:.3e} +- {le:.1e} per site ({l / le:.1f} sigma); prediction q 0.93 (0.88-0.98); branches q >= 0.9 ask for stage 2, 0.75-0.9 diagnose fit quality, < 0.75 pipeline bug or kink')
if a.arm in ('EJ4', 'EJ13', 'B1', 'Eb13', 'Eb4'):
    ej = {x: arm_value(x, f'{a.root}/{x}') for x in ('P0', 'E1', 'EJ4', 'EJ13', 'B1', 'Eb13', 'Eb4')}
    for x in ('EJ4', 'EJ13', 'B1', 'Eb13', 'Eb4'):
        if ej[x]: print(f'  [{x}] {ej[x]["mean"]:.7f} +- {ej[x]["err_scatter"]:.1e}')
    h = lambda u, v: float(np.hypot(ej[u]['err_scatter'], ej[v]['err_scatter']))
    for x, pr in (('EJ4', 'prediction 0.6-1.2e-4 (FN-lead), 0.6-1.0e-4 (amp lead); <= 6e-5 -> B_1 kept >= 0.8; >= 2e-4 -> kept <= 0.25'), ('EJ13', 'no prediction registered')):
        if ej['P0'] and ej[x]: g = ej['P0']['mean'] - ej[x]['mean']; print(f'  GAIN G_{x} = E(P0) - E({x}) = {g:.3e} +- {h("P0", x):.1e} per site ({g / h("P0", x):.1f} sigma); {pr}')
    for x, cj in (('Eb13', 'EJ13'), ('Eb4', 'EJ4')):
        if ej['E1'] and ej[x]:
            d = ej[x]['mean'] - ej['E1']['mean']; print(f'  Eb: E({x}) - E(E1) = {d:.3e} +- {h(x, "E1"):.1e} per site ({d / h(x, "E1"):.1f} sigma); prediction -(2-4)e-5 (FN-lead 50%), -(1-3)e-5 (amp lead 50%); KILL: within 1e-5 of E1' + (f'; E({x}) - E({cj}) = {ej[x]["mean"] - ej[cj]["mean"]:.3e} +- {h(x, cj):.1e}' if ej[cj] else ''))
    if ej['P0'] and ej['EJ4'] and ej['B1']:
        g = ej['P0']['mean'] - ej['EJ4']['mean']; ge = h('P0', 'EJ4'); gb = ej['P0']['mean'] - ej['B1']['mean']; gbe = h('P0', 'B1'); q = gb / g; qe = float(abs(q) * np.hypot(gbe / gb, ge / g)) if gb != 0 else float('nan')
        print(f'  q_B1 = (E(P0) - E(B1))/(E(P0) - E(EJ4)) = {q:.3f} +- {qe:.3f} (B1 gain {gb:.3e} +- {gbe:.1e}; EJ4 gain {g:.3e} +- {ge:.1e}); B1 loss E(B1) - E(EJ4) = {ej["B1"]["mean"] - ej["EJ4"]["mean"]:.3e} +- {h("B1", "EJ4"):.1e}; EJ branches: G_EJ4 <= 6e-5 -> kept >= 0.8, no storage problem for the PP route at round 1; G_EJ4 >= 2e-4 -> kept <= 0.25, S1_PP decides')
        print('  (E_B1 here is grade_pp.py M 256 in the stage-1 code family; P29 -0.498803(32) is grade_bare.py M 1024 and is NOT mixed in)')
if a.arm != 'K':
    print(f'VERDICT arm {a.arm}: E/site = {r["mean"]:.7f} +- {r["err_scatter"]:.1e} (chain scatter, {r["n_chains"]} chains); readout only, the lead reads the gain/loss lines above')
json.dump(r, open(f'{a.rundir}/analysis_{a.arm}.json', 'w'), indent=1)
