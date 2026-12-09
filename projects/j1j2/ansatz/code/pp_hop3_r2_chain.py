#!/usr/bin/env python3
"""pp_hop3_r2_chain.py OUT <pp_hop3_grade.py arguments>: one chain of the 8x8 round-2 fixed-node grade (pp_hop3_grade.py, guide Re[w psi (p0 + c1 (H-E) + c2 (H-E)^2) psi]) with a file-driven stop.
If the file $R2_STOPFILE exists after a block, the chain finishes that block and writes its normal outputs (E_mix.npy, blocks.npz, result.json): the run loop's wall-budget check
(`time - t0 > a.maxsec`) is given an object that also answers True when the stop file exists.  The real wall budget --maxsec is kept.  Nothing else of pp_hop3_grade / gfmc_aug8 is changed."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if not os.environ.get('GFMC_M1_CODE'): os.environ['GFMC_M1_CODE'] = os.path.join(HERE, 'm1')
sys.path.insert(1, os.environ['GFMC_M1_CODE'])
import pp_hop3_grade as G
import gfmc_aug8 as G8


class StopOrWall:
    def __init__(self, wall): self.wall = float(wall)
    def __float__(self): return self.wall
    def __lt__(self, x): return bool(x > self.wall or os.path.exists(os.environ.get('R2_STOPFILE', '/nonexistent/none')))   # evaluates  x > self  for a float x
    def __gt__(self, x): return not self.__lt__(x)


_orig = G8.run_chain
def run_chain(g, X0, out, a, info, P):
    a.maxsec = StopOrWall(a.maxsec); return _orig(g, X0, out, a, info, P)
G8.run_chain = run_chain
if __name__ == '__main__':
    G.main()
