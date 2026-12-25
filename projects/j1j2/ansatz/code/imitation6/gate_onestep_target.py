"""gate_onestep_target.py basis | run RUNDIR: gates of the onestep_target step (lead's S6 one-step target ask).
basis: rebuilt /scratch/a/A.Otaifi/symK_6x6_data/meta.json equals meta_before_rebuild.json (D, nnz, E0), is newer, all build files present.
run: onestep_target.json present and its checks (known case 0.7406, <1,h> ~ 0, <g_E,h> >= 0, broken differs, tangent covariances vs Gram/fs) pass."""
import sys, os, json
if sys.argv[1] == 'basis':
    D = '/scratch/a/A.Otaifi/symK_6x6_data'; m = json.load(open(f'{D}/meta.json')); o = json.load(open(f'{D}/meta_before_rebuild.json'))
    files = {k: os.path.exists(f'{D}/{k}.npy') for k in ('R', 'n', 'idx', 'indptr', 'd0', 'pidx', 'gs')}
    ok = all(files.values()) and m['D'] == o['D'] and m['nnz'] == o['nnz'] and abs(m['E0'] - o['E0']) < 1e-9 and os.path.getmtime(f'{D}/meta.json') > os.path.getmtime(f'{D}/meta_before_rebuild.json')
    print('BASIS', 'MATCH' if ok else 'MISMATCH', json.dumps(m), 'files', json.dumps(files)); sys.exit(0)
R = sys.argv[2]; fp = os.path.join(R, 'onestep_target.json')
if not os.path.exists(fp): print('ONESTEP NOT QUOTABLE: onestep_target.json missing'); sys.exit(0)
c = json.load(open(fp))['checks']; bad = [k for k, v in c.items() if isinstance(v, dict) and v.get('pass') is False]
print('ONESTEP', 'QUOTABLE' if not bad else 'NOT QUOTABLE', 'failed:', bad, json.dumps({k: v.get('value') for k, v in c.items() if isinstance(v, dict)}, default=float))
