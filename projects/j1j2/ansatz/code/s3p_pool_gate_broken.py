#!/usr/bin/env python3
"""BROKEN version of the thermalisation check of s3p_pool_gate.py: a synthetic series with the same shape as the pool's (T blocks x C chains, stationary AR(1)) with a relaxation tail of amplitude 3 sigma_chain decaying over 30 blocks added to every chain; the check must FAIL on it and PASS on the same series without the tail."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], '/nonexistent']; import importlib.util
spec = importlib.util.spec_from_file_location('g', os.path.join(os.path.dirname(os.path.abspath(__file__)), 's3p_pool_gate.py')); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
rng = np.random.default_rng(5); T, C = 703, 640; x = np.zeros((T, C)); x[0] = rng.normal(size=C)
for t in range(1, T): x[t] = 0.3 * x[t - 1] + np.sqrt(1 - 0.09) * rng.normal(size=C)
good = g.flat_test(x); bad = g.flat_test(x + 3.0 * np.exp(-np.arange(T) / 30.0)[:, None] * 0.15)
print('stationary:', good); print('with relaxation tail (0.45 sigma, 30 blocks):', bad)
pa = abs(good['z']) < 3.5 and abs(good['slope_z']) < 3.5; pb = abs(bad['z']) < 3.5 and abs(bad['slope_z']) < 3.5
print('S3P_THERM_CHECK_KNOWN ' + ('PASS' if (pa and not pb) else 'FAIL') + f' (stationary passes: {pa}; broken passes: {pb}, must be False)')
