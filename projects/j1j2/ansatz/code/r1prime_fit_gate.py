#!/usr/bin/env python3
"""r1prime_fit_gate.py RUN : gate of one R1' fit copy (numpy/json only).  Prints the checks and one 'VERDICT: ...' line; exit 0 on pass.
Pass = cx_r1.json done true, steps == 1500, no 'stop'; held-out loss L_ho (curve) falls from step 0 to the end; its last 300 steps flat within spec flat_tol;
theta_tail.npy exists and its sha matches pool_fit.json.  Also prints the sibling copy's watcher verdict (race rule: the first finished done=true copy is R1''s fit)."""
import json, sys, os, hashlib
R = sys.argv[1].rstrip('/'); ok = True; msg = []
def chk(name, cond, info=''):
    global ok; ok = ok and bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (' ' + str(info) if info != '' else ''))
try:
    cx = json.load(open(f'{R}/cx_r1.json')); pf = json.load(open(f'{R}/round_1/pool_fit.json'))
except Exception as e:
    print(f'FAIL files: {e}'); print('VERDICT: R1p FIT GATE FAIL (cx_r1.json / pool_fit.json unreadable)'); sys.exit(1)
sp = pf['spec']; f = pf['fit']; cur = f['curve']
chk('done', cx.get('done') is True and 'stop' not in cx, {k: cx.get(k) for k in ('done', 'stop')})
chk('steps == max_steps', f['steps'] == sp['max_steps'] == 1500, f"{f['steps']}/{sp['max_steps']}")
L0, L1 = cur[0]['L_ho'], cur[-1]['L_ho']; chk('L_ho falls from step 0', L1 < L0, f'{L0:.5g} -> {L1:.5g} (step {cur[-1]["step"]})')
last = [q for q in cur if q['step'] >= f['steps'] - 300]; first = [q for q in cur if q['step'] <= f['steps'] - 300]
dev = abs(last[-1]['L_ho'] - first[-1]['L_ho']) / last[-1]['L_ho'] if last and first else float('nan'); rng_ = (max(q['L_ho'] for q in last) / min(q['L_ho'] for q in last) - 1) if last else float('nan')
chk('last 300 steps flat (|L(end)-L(end-300)|/L(end) < flat_tol)', dev < sp['flat_tol'], f'{dev:.4f} (tol {sp["flat_tol"]}); range in window {rng_:.4f}')
tp = f'{R}/round_1/theta_tail.npy'; chk('theta_tail.npy', os.path.exists(tp) and hashlib.sha256(open(tp, 'rb').read()).hexdigest() == (pf.get('theta_tail') or {}).get('sha256'))
chk('pool sha is the gate-written one', len(sp['pool_sha256']) == 64 and sp['pool_sha256'] != 'PENDING_POOL_GATE', sp['pool_sha256'][:12])
print(f"info: median s/step {f.get('median_sec_per_step')}, acceptance {f.get('acceptance_all')}, fit wall {f.get('fit_sec')} s, saved {f.get('saved_steps')}")
sib = os.path.join(os.path.dirname(R), 'pdb' if os.path.basename(R) == 'slice' else 'slice', 'watcher_verdict.txt')
print('sibling copy verdict:', open(sib).read().strip() if os.path.exists(sib) else 'none yet (rule: first finished done=true copy is R1\'s fit)')
print(f"VERDICT: R1p FIT GATE {'PASS' if ok else 'FAIL'} ({os.path.basename(R)}): steps {f['steps']}, L_ho {L0:.4g} -> {L1:.4g}, end-flat {dev:.3f}, {f.get('median_sec_per_step')} s/step")
sys.exit(0 if ok else 1)
