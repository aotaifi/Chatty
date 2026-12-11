"""symk_compare.py OUTDIR (symK_8x8 unit T): bit identity of the three K code paths on one seed, and s/block K vs PK on this card.
  T_hlK   = K-baseline code snapshot (r8x8_Kbase/code) grade_hl.py --net B0 --mode K   (the code that produced E_K = -0.4989409(41))
  T_s3X1  = s3_grade --kind X1 (projection read from the npz: translations)
  T_s3X1t = s3_grade --kind X1 --proj translations
  T_s3full[_w64] = s3_grade --kind X1 --proj full (PK)
Prints 'BITID PASS|FAIL' (E_mix.npy byte-equal and per-block emix / xhash equal for all three K paths) and 'RATE' lines (sec per block from blocks.jsonl,
first block (compile) and the later ones separately)."""
import json, os, sys
import numpy as np

D = sys.argv[1]


def blocks(n):
    f = os.path.join(D, n, 'blocks.jsonl')
    return [json.loads(x) for x in open(f)] if os.path.exists(f) else None


ref = ['T_hlK', 'T_s3X1', 'T_s3X1t']; B = {n: blocks(n) for n in ref}
ok = all(B[n] for n in ref)
if ok:
    E = {n: np.load(os.path.join(D, n, 'E_mix.npy')) for n in ref}
    for n in ref[1:]:
        same_E = E[n].shape == E[ref[0]].shape and E[n].tobytes() == E[ref[0]].tobytes()
        same_b = len(B[n]) == len(B[ref[0]]) and all(a['emix'] == b['emix'] and a.get('xhash') == b.get('xhash') for a, b in zip(B[n], B[ref[0]]))
        print(f'{n} vs {ref[0]}: E_mix byte-equal {same_E}, per-block emix+xhash equal {same_b}, emix {[b["emix"] for b in B[n]]}')
        ok = ok and same_E and same_b
    print(f'{ref[0]} emix {[b["emix"] for b in B[ref[0]]]}')
print('BITID PASS' if ok else 'BITID FAIL (or a path missing)')
for n in ref + ['T_s3full', 'T_s3full_w64']:
    b = blocks(n)
    if not b: continue
    s = [x['sec'] for x in b]
    print(f'RATE {n}: blocks {len(s)} sec first {s[0]:.2f} later mean {np.mean(s[1:]) if len(s) > 1 else float("nan"):.2f} all {[round(v, 2) for v in s]} peak_GiB {max(x.get("peak_GiB", 0) or 0 for x in b)}')
