#!/usr/bin/env python3
"""stage_ts.py (2026-12-01): re-stage the seven held 8x8 stage-1 arms (E1 S1 EJ4 EJ13 B1 Eb13 Eb4) on the two-swap code.  Writes only local files; submits nothing.
Per arm: RUNS/ARM/chains_ARM.txt (old one kept as chains_ARM_1130.txt), RUNS/ARM/launch/{grade_ts_pdb.sbatch, grade_ts_a40.sbatch} (copies of the generic launchers), ANALYSIS_BRIEF.md written separately (briefs.py)."""
import os, shutil, sys
RUNS = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1'; C = os.path.dirname(os.path.abspath(__file__))
BURN, POST = 20, 220          # ceiling = 240 blocks
MAXSEC_H100, MAXSEC_A40 = 4800, 21600
ARMS = [  # arm, mode, kind, start prefix, seed0
 ('E1', 'E1', 'hl', 'E1', 1121), ('S1', 'S1', 'hl', 'S1', 1141), ('EJ4', 'EJ4', 'hl', 'EJ4', 1161), ('EJ13', 'EJ13', 'hl', 'EJ13', 1171),
 ('B1', 'B1', 'pp', 'B1', 1181), ('Eb13', 'EB13', 'hl', 'Eb13', 1191), ('Eb4', 'EB4', 'hl', 'Eb4', 1201)]
for arm, mode, kind, st, s0 in ARMS:
    d = f'{RUNS}/{arm}'; os.makedirs(f'{d}/launch', exist_ok=True); os.makedirs(f'{d}/out', exist_ok=True)
    t = f'{d}/chains_{arm}.txt'
    if os.path.exists(t) and not os.path.exists(f'{d}/chains_{arm}_1130.txt'): shutil.copy(t, f'{d}/chains_{arm}_1130.txt')
    with open(t, 'w') as f:
        f.write(f'# {arm} (re-staged 2026-12-01 on the two-swap code): mode {mode} noise 0, M 256, dtau 0.1, burn {BURN}, ceiling {POST} post-burn blocks (in-run stop, run_stop.py), seeds {s0}..{s0+3}, maxsec = H100 value (A40 launcher uses 21600); columns: name mode noise net startname seed blocks burn maxsec M\n')
        for k in range(4): f.write(f'{arm}_{k} {mode} 0 B0 {st}_{k} {s0+k} {POST} {BURN} {MAXSEC_H100} 256\n')
    for l in ('grade_ts_pdb.sbatch', 'grade_ts_a40.sbatch'): shutil.copy(f'{C}/{l}', f'{d}/launch/{l}')
print('tables written')
