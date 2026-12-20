import json, sys
d = json.load(open(sys.argv[1] + '/fn6b_results.json')); g = d['guides']; fl = d['floors']; kn = d['known']
ok = kn['H1psi+H2psi_vs_stored_hv'] < 1e-9 and kn.get('resume_sign_same_pp') and abs(g['pp']['dE_FN_own_site'] - 4.7738282682649765e-5) < 1e-10 and all(g[k]['ok_order'] for k in g)
out = {}
for k in ('pp', 'two_exact'):
    f = fl.get(k, {}); ok = ok and 'last' in f
    if 'last' not in f: continue
    h = f['hist_site']; mono = all(h[i + 1] <= h[i] * (1 + 1e-9) for i in range(len(h) - 1)); rel = (h[-2] - h[-1]) / h[-1]
    ok = ok and mono and f['last'] <= g[k]['dE_FN_own_site'] + 1e-9 and f['last'] > 0 and len(h) >= 41
    out[k] = dict(last=f['last'], aitken=f['aitken'], ratio=f['last_ratio'], rel_change_last=rel, mono=mono, own=g[k]['dE_FN_own_site'])
print('FN6B', 'PASS' if ok else 'FAIL', json.dumps(out))
