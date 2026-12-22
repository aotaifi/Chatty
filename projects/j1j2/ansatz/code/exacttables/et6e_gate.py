import json, sys, os, subprocess
RUN = os.getcwd()
for f in ('E_gram.npz', 'et6e_moments.json'):
    if not os.path.exists(f): print('ET6E GATE FAIL missing', f); sys.exit(1)
out = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'et6e_post.py'), RUN], capture_output=True, text=True); print(out.stdout[-3000:], out.stderr[-1500:])
r = json.load(open('et6e_results.json')); m = json.load(open('et6e_moments.json'))
ok = abs(r['tangent_share_second_step'] - 0.5836856523994874) < 1e-6 and r['containment_error'] < 1e-10 and r['recon_rel2'] < 1e-20 and abs(r['broken_swapsign_share_of_lost'] - 1) > 0.05 and abs(r['broken_flipall_share_of_lost'] - 1) > 0.05 and abs(m['E_chi'] + 18.136720203448522) < 1e-9 and abs(m['mean_dev_check']) < 1e-10
print('ET6E GATE', 'PASS' if ok else 'FAIL', 'tangent', r['tangent_share_second_step'], 'containment_err', r['containment_error'], 'recon', r['recon_rel2'], 'broken', r['broken_swapsign_share_of_lost'], r['broken_flipall_share_of_lost']); sys.exit(0 if ok else 1)
