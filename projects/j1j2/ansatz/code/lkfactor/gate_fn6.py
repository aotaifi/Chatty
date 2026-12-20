import json, sys
d = json.load(open(sys.argv[1] + '/fn6_results.json')); g = d['guides']; kn = d['known']
ok = kn['H1psi+H2psi_vs_stored_hv'] < 1e-9 and kn['diag_split_maxabs'] == 0.0 and all(v for k, v in kn.items() if k.startswith('orbit')) and 'floors' in d
ok = ok and abs(g['pp']['dE_FN_own_site'] - 4.7738282682649765e-5) < 1e-10 and abs(g['pp']['dE_var_site'] - 6.302157047343037e-5) < 1e-10
ok = ok and all(g[k]['ok_order'] for k in g) and g['opt']['E_FN_own'] < g['pp']['E_FN_own'] and g['broken_plusbeta']['E_FN_own'] > g['opt']['E_FN_own']
fl = d['floors']; fo = all('last' in fl.get(k, {}) for k in ('pp', 'opt', 'two', 'tau08'))
ok = ok and fo and all(fl[k]['last'] <= g[k]['dE_FN_own_site'] + 1e-9 and fl[k]['last'] > 0 for k in ('pp', 'opt', 'two', 'tau08'))
print('FN6', 'PASS' if ok else 'FAIL', 'pp FN_own', g['pp']['dE_FN_own_site'], 'opt share FN', g['opt']['fn_own_removed_share'], 'broken FN', g['broken_plusbeta']['dE_FN_own_site'],
      'floors', {k: fl.get(k, {}).get('last') for k in fl})
