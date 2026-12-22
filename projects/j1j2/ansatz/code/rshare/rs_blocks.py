#!/usr/bin/env python3
"""rs_blocks.py STATE OUT.json : natural blocks.  p1*: f (2016 upper-triangle entries), b1, b2.  p2 (ravel_pytree order Wim 0:1024, Wre 1024:2048, bim 2048:2064, bre 2064:2080, f 2080:6176):
pair product f; RBM weights W (Re+Im); RBM hidden biases b (Re+Im); and each of the 16 hidden units (its W column Re+Im and its bias Re+Im, 130 parameters)."""
import sys, json
st, out = sys.argv[1:3]
if st.startswith('p1'): B = {'f': list(range(2016)), 'b1': [2016], 'b2': [2017]}
else:
    B = {'f (pair product, 4096)': list(range(2080, 6176)), 'W (RBM weights Re+Im)': list(range(0, 2048)), 'b (RBM biases Re+Im)': list(range(2048, 2080))}
    for h in range(16): B[f'hidden unit {h:02d}'] = [i * 16 + h for i in range(64)] + [1024 + i * 16 + h for i in range(64)] + [2048 + h, 2064 + h]
json.dump(B, open(out, 'w'))
