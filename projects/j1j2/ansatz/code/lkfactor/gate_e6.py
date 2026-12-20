import json, sys
d = json.load(open(sys.argv[1] + '/e6_first_round.json'))
ok = d['known']['Hpsi_vs_stored_maxrel'] < 1e-9 and 'correct_H' in d and 'broken_H_wrong_exchange_sign' in d
c, b = d['correct_H']['optimal']['removed'], d['broken_H_wrong_exchange_sign']['optimal']['removed']
ok = ok and abs(c - b) > 1e-3
print('LKFE6', 'PASS' if ok else 'FAIL', 'Hpsi check', d['known']['Hpsi_vs_stored_maxrel'], 'removed tau.08', d['correct_H']['tau0.08']['removed'], 'optimal', c, 'broken', b)
