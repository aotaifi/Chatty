#!/usr/bin/env python3
"""s3m_grade_known_cmp.py DIR STORED_P0_CHAIN0_DIR: known case of the bad-sign grades (docs/designs/2026-12-08_bad_sign_start_8x8.md step 2; s3_grade kind M0).
DIR holds three 40-block (burn 30 + 10 post-burn) chain-0 runs on ONE device (seed 3101, X0_pair_0): P0 (kind P0), M0B (kind M0 --msign B, m = sgn Re[w e^{i Im lnB_0}], must be the P0 walk),
M0M (kind M0, Marshall m: the broken version, must differ from P0 from the first blocks).  STORED = the existing B_0 P0 grade chain 0 (r8x8_poor/grade/P0/P0_0, theorie A40).
Compares E_mix_all[:40] and walkers.npy[:40] bit for bit.  Prints KNOWN_GRADE PASS|FAIL (PASS: M0B == P0 bit-identical on the same device AND M0M != P0); the stored comparison is reported, not gated
(a different device can change the rounding and, through the branching, the walk)."""
import sys, json, os, numpy as np
D, S = sys.argv[1], sys.argv[2]; N = 40; res = {}
def ld(d):
    return np.load(f'{d}/E_mix_all.npy')[:N], np.load(f'{d}/walkers.npy', mmap_mode='r')[:N]
def cmp(a, b, name):
    (ea, wa), (eb, wb) = ld(a), ld(b); n = min(len(ea), len(eb)); d = np.abs(ea[:n] - eb[:n])
    nd = int(np.sum(ea[:n] != eb[:n])); nw = int(np.sum(np.asarray(wa[:n]) != np.asarray(wb[:n])))
    res[name] = dict(blocks=int(n), n_E_differ=nd, max_abs_E=float(d.max()), first_diff_block=(int(np.nonzero(ea[:n] != eb[:n])[0][0]) if nd else None), n_walker_entries_differ=nw, bit_identical=bool(nd == 0 and nw == 0 and n == N))
    print(name, res[name], flush=True)
cmp(f'{D}/M0B', f'{D}/P0', 'M0B_vs_P0_same_device'); cmp(f'{D}/M0M', f'{D}/P0', 'M0Marshall_vs_P0_same_device_broken_version'); cmp(f'{D}/P0', S, 'P0_rerun_vs_stored_P0_0'); cmp(f'{D}/M0B', S, 'M0B_vs_stored_P0_0')
ok = res['M0B_vs_P0_same_device']['bit_identical'] and not res['M0Marshall_vs_P0_same_device_broken_version']['bit_identical']
res['verdict'] = 'PASS' if ok else 'FAIL'; json.dump(res, open(f'{D}/known_grade.json', 'w'), indent=1)
print('KNOWN_GRADE', res['verdict'], 'M0B==P0:', res['M0B_vs_P0_same_device']['bit_identical'], 'broken differs:', not res['M0Marshall_vs_P0_same_device_broken_version']['bit_identical'], 'rerun==stored:', res['P0_rerun_vs_stored_P0_0']['bit_identical'])
sys.exit(0 if ok else 1)
