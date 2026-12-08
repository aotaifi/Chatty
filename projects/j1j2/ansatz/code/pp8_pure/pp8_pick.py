"""pp8_pick.py RUN : choose the symmetric arm for the rates job and apply the FN-lead pass line (12-08).
Reads RUN/WINNER.txt (train dir of the winning copy), the arms bc_pa, bc_aa (train.json with stop_reason), last-10% mean E/N of each.
Best arm = lowest mean. Pass line: E_best <= -0.49656 + 2e-4 * 0.49656 (arXiv:1304.2630 Table 1, p = 0, L = 8, J2 = 0.5; their state is one point of our family).
Prints the best arm's params_final.npz path on stdout and one PICK line on stderr; exit 0 if the pass line is met, 3 if not (rates must not run), 2 if an arm is missing."""
import json, os, sys
E_PUB = -0.49656; TOL = 2e-4
run = sys.argv[1]; td = open(os.path.join(run, 'WINNER.txt')).read().split()[0]; res = {}
for a in ('bc_pa', 'bc_aa'):
    f = os.path.join(td, a, 'train.json')
    try: tj = json.load(open(f))
    except Exception: continue
    if 'stop_reason' not in tj: continue
    E = [h['E'] for h in tj['hist']]; k = max(20, len(E) // 10); res[a] = sum(E[-k:]) / len(E[-k:])
if not res: print('PICK no finished arm', file=sys.stderr); sys.exit(2)
best = min(res, key=res.get); rel = (res[best] - E_PUB) / abs(E_PUB)
print(os.path.join(td, best, 'params_final.npz'))
print(f'PICK arms {res} best {best} E/N {res[best]:.6f} rel_to_1304.2630 {rel:+.2e} passline {"MET" if rel <= TOL else "MISSED"} (<= +{TOL:.0e})', file=sys.stderr)
sys.exit(0 if rel <= TOL else 3)
