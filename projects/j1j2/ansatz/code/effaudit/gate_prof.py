#!/usr/bin/env python3
"""gate_prof.py DATA_DIR: verdict of one profile job: micro rows present; chains orig/bucket/sym/symbucket complete; fixed-seed E_mix: bucket == orig bitwise, sym within 1e-9 relative (printed 8 digits identical)."""
import sys, json, os, numpy as np
D = sys.argv[1]; ok = True; E = {}
try:
    m = json.load(open(os.path.join(D, 'micro.json'))); print('micro', {k: {c: round(v['ms_per_row'], 3) for c, v in d.items()} for k, d in m['chunks'].items()})
except Exception as e: print('micro missing', e); ok = False
for v in ('orig', 'bucket', 'sym', 'symbucket'):
    p = os.path.join(D, 'chain_' + v)
    try:
        bl = [json.loads(l) for l in open(os.path.join(p, 'blocks.jsonl'))]; c = json.load(open(os.path.join(p, 'calls.json'))); ca = np.array(c['calls'])
        E[v] = [b['emix'] for b in bl]; X = [b['xhash'] for b in bl]; E[v + '_x'] = X
        print(v, 'blocks', len(bl), 'sec/block', [round(b['sec'], 2) for b in bl], 'rows', int(ca[:, 0].sum()), 'padded', int(ca[:, 1].sum()), 'core_s', round(float(ca[:, 3].sum()), 2))
    except Exception as e: print(v, 'missing', e); ok = False
if ok:
    bw = E['bucket'] == E['orig'] and E['bucket_x'] == E['orig_x']; print('bucket_vs_orig_bitwise', bw)
    rel = max(abs(a / b - 1) for a, b in zip(E['sym'], E['orig'])); same8 = all(f'{a / 64:.8f}' == f'{b / 64:.8f}' for a, b in zip(E['sym'], E['orig']))
    print('sym_vs_orig_max_rel', rel, 'xhash_equal', E['sym_x'] == E['orig_x'], 'printed8_equal', same8, 'symbucket_eq_sym_bitwise', E['symbucket'] == E['sym'])
    ok = bw and rel < 1e-9
print('PROFILE_GATE', 'PASS' if ok else 'FAIL')
