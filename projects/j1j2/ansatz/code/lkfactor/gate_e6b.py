import json, sys
d = json.load(open(sys.argv[1] + '/e6b_two_strength.json')); k = d['known']
ok = k['diag_split_maxabs'] < 1e-10 and k['H1psi+H2psi_vs_stored'] < 1e-9
c = d['correct_H']['two_strength_opt']['removed']; b = d['broken_H_wrong_exchange_sign']['two_strength_opt']['removed']
print('LKFE6B', 'PASS' if ok and abs(c - b) > 1e-3 else 'FAIL', 'known', k, 'two-strength removed', c, 'one-strength opt', d['correct_H']['one_strength_opt']['removed'], 'broken', b)
