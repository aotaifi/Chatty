import sys, numpy as np
z = np.load(sys.argv[1]); n = int(z['n']); ok = np.isfinite(z['vt']).all() and np.isfinite(z['h1']).all() and np.isfinite(z['h2']).all() and float(z['lndev']) < 1e-5 and float(z['fastupdate_dev']) < 1e-6
print('rows', n, 'sec', float(z['sec']), 'sec/row', float(z['sec']) / n, 'lndev', float(z['lndev']), 'fast-update dev', float(z['fastupdate_dev']))
print('S3P_MOMPROBE_GATE', 'PASS' if ok else 'FAIL')
