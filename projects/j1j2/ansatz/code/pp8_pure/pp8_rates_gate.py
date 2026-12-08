"""pp8_rates_gate.py RATES_DIR: gate of the pp8 rates job. PASS iff rates.txt has RATES_DONE and COST lines for consts, grade P0, grade X1, targets.
Prints those lines, s/block of P0 and X1 and s per 1000 rows, and the state's VMC p=0 / p=1 energies from consts/vmc_pooled.json. Last line GATE PASS / GATE FAIL."""
import json, os, re, sys
d = sys.argv[1]; t = open(os.path.join(d, 'rates.txt')).read() if os.path.exists(os.path.join(d, 'rates.txt')) else ''
bad = []
for k, pat in (('done', 'RATES_DONE'), ('consts', 'COST stage consts'), ('P0', 'COST stage grade kind P0'), ('X1', 'COST stage grade kind X1'), ('targets', 'COST stage targets')):
    if pat not in t: bad.append('missing ' + k)
for l in t.splitlines():
    if 'COST' in l: print(l[:300])
vp = os.path.join(d, 'consts', 'vmc_pooled.json')
if os.path.exists(vp): print('vmc_pooled', json.dumps(json.load(open(vp)))[:600])
print('GATE PASS' if not bad else 'GATE FAIL ' + '; '.join(bad))
