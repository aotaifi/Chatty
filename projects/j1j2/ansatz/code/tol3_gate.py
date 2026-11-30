#!/usr/bin/env python3
"""tol3_gate.py BASE MODE : gate of c6_tol2/stage3_draws (stage2b repeated at s = 0.01, 0.03 with noise seeds 1,2,3, start lam0.92, S_R1).
Reads BASE/result_s<s>_seed<k>.json (s0: result_s0.json), written by tol2_task_seed.py. Prints per task: seed, eps_rms, N(T_s), c = (N-N(T_0))/eps^2, kept = (N_start-N)/(N_start-N(T_0)),
then per s the mean and the sample std (ddof 1) of c over the seeds. MODE known: exit 0 iff s=0 DONE with max abs T_0 vs lA_next == 0 and N(T_0) within 1e-6 of N_out_roundmap
and within 1e-3 of 15.68e-6. MODE all: all 7 tasks DONE, seed recorded, and the known case holds."""
import sys, json, math
BASE, MODE = sys.argv[1:3]; ok = True; cs = {}
def known():
    global ok
    try:
        r = json.load(open(f'{BASE}/result_s0.json')); rel = abs(r['N'] / r['N_out_roundmap'] - 1); k = r['status'] == 'DONE' and r['known_max_abs_vs_lA_next'] == 0.0 and rel <= 1e-6 and abs(r['N'] / 15.68e-6 - 1) <= 1e-3
        print(f'known s=0: status {r["status"]} max abs {r["known_max_abs_vs_lA_next"]:.1e} (== 0) N(T_0) {r["N"]:.6e} rel vs round_map {rel:.1e} (<= 1e-6), vs 15.68e-6 (<= 1e-3): {"PASS" if k else "FAIL"}'); ok &= k; return r
    except Exception as ex: print('known s=0 missing/bad', repr(ex)); ok = False
r0 = known()
if MODE == 'all' and r0:
    N0, Ns = r0['N_out_roundmap'], r0['N_start']
    for s in ['0.01', '0.03']:
        for k in [1, 2, 3]:
            try:
                r = json.load(open(f'{BASE}/result_s{s}_seed{k}.json')); ok &= r['status'] == 'DONE' and r['seed'] == k and r['nbad'] == 0
                e, N = r['eps_rms'], r['N']; c = (N - N0) / e ** 2; cs.setdefault(s, []).append(c)
                print(f's={s} seed {r["seed"]}: eps_rms {e:.5g} N(T_s) {N:.6e} c {c:.5g} kept {(Ns - N) / (Ns - N0):.4f} nbad {r["nbad"]} status {r["status"]}')
            except Exception as ex: print(f's={s} seed {k} missing/bad', repr(ex)); ok = False
    for s, v in cs.items():
        m = sum(v) / len(v); sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float('nan'); print(f's={s}: c mean {m:.5g} std {sd:.3g} over {len(v)} seeds')
    print(f'N(start) {Ns:.6e} N(T_0) {N0:.6e}')
print('GATE', 'OK' if ok else 'NOT OK'); sys.exit(0 if ok else 1)
