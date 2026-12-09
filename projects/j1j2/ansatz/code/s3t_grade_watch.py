#!/usr/bin/env python3
"""s3t_grade_watch.py CONFIG.json [--selftest]: durable watcher of the T1 grade (stored copy of round 1, 8 chains), each chain a race pair of copies:
  lmu = theorie full A40 (cip,inter; array job, launcher s3t_grade.sbatch, output G/lmu/T1_<j>),  pdb = Paderborn gpu_a40 (array job, s3t_grade_pdb_a40.sbatch, output PS/pdb/T1_<j>, rsynced back).
Race rule per chain (as s3m_grade_watch.py): the first copy to START cancels its still-pending twin; if both run, the first to FINISH is used and the running twin is cancelled.  Winner -> G/winner_<j>.txt, G/final/T1_<j> symlink.
A copy that FAILED/TIMEOUT/stalled with no live twin is resubmitted once on its side; a second death = chain FAILED.
MID-READ (registered): when every chain has >= MID blocks (130) in blocks.jsonl (leading copy), E_mix of blocks burn..MID of the 8 chains (series gate, in memory) minus grade/P0 (full 260 blocks, unpaired): gain_T = E_P0 - E_T, error hypot;
  kept share = gain_T / gain_X1, error with gain_X1's own 3.8%.  Decided if err(gain_T) <= tol * gain_X1 (tol 0.04): then the watcher waits one more block per chain, cancels the running copies (own jobs only), builds E_mix.npy from blocks.jsonl
  (post-burn rows) and writes STOP_REASON.txt; otherwise STOP_REASON.txt says 'not decided, running to 290 blocks' with the numbers.  Either way the numbers are in mid_read.txt.
When 8 chains are done: BUDGET.txt (A40 seconds of every copy, H100-h-eq at 14x, range 13-16x) and tools/job_finish.sh --state COMPLETED --wake none.  Everything is appended to G/watcher_log.txt.  --selftest drives every branch on a synthetic backend."""
import os, sys, json, time, subprocess, re, glob, shutil, tempfile
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
CFG = None; LOG = None


def log(m):
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} {m}'; print(line, flush=True)
    if LOG: open(LOG, 'a').write(line + '\n')


def sh(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout); return r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return 124, 'timeout'


def expand(spec):
    spec = spec.strip('[]').split('%')[0]; out = []
    for part in spec.split(','):
        if '-' in part: a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        elif part != '': out.append(int(part))
    return out


def parse_sacct(text, name_pat):
    recs = []
    for l in text.splitlines():
        p = l.split('|')
        if len(p) < 5 or '_' not in p[0] or not re.fullmatch(name_pat, p[1]): continue
        jid, rest = p[0].split('_', 1)
        if rest.startswith('['): tasks = expand(rest)
        elif re.fullmatch(r'\d+', rest): tasks = [int(rest)]
        else: continue
        st = p[2].split()[0]
        for t in tasks: recs.append(dict(job=jid, task=t, state=st, elapsed=int(p[3] or 0), node=p[4], name=p[1]))
    return recs


class Real:
    def __init__(s, c): s.c = c; s.E = 'ssh -o BatchMode=yes -o ConnectTimeout=20 -o HostName=login4 paderborn'; s.PATH = 'export PATH=/opt/software/slurm/25.11.8-1/bin:$PATH;'
    def ssh(s, cmd, timeout=120): return sh(f'{s.E} "{s.PATH} {cmd}"', timeout)
    def lmu_records(s):
        rc, o = sh(f'sacct -X -n -P -S {s.c["since"]} -o JobID,JobName%40,State%20,ElapsedRaw,NodeList%40 -u $USER'); return parse_sacct(o, r's3t_T1') if rc == 0 else None
    def pdb_records(s):
        rc, o = s.ssh(f'sacct -X -n -P -S {s.c["since"]} -o JobID,JobName%40,State%20,ElapsedRaw,NodeList%40 -u hpcalot'); return parse_sacct(o, r's3t_T1_pdb') if rc == 0 else None
    def _f(s, side, j, f): return f'{s.c["G"]}/lmu/T1_{j}/{f}' if side == 'lmu' else f'{s.c["PS"]}/pdb/T1_{j}/{f}'
    def mtime(s, side, j):
        f = s._f(side, j, 'walkers.npy')
        if side == 'lmu':
            try: return os.path.getmtime(f)
            except OSError: return None
        rc, o = s.ssh(f'stat -c %Y {f}'); return float(o.split()[0]) if rc == 0 and o.split() and o.split()[0].isdigit() else None
    def blocks_emix(s, side, j, n):
        """first n 'emix' values of the chain's blocks.jsonl on side (list, maybe shorter)."""
        f = s._f(side, j, 'blocks.jsonl')
        if side == 'lmu':
            try: lines = open(f).read().splitlines()[:n]
            except OSError: return []
        else:
            rc, o = s.ssh(f'head -n {n} {f}'); lines = o.splitlines() if rc == 0 else []
        out = []
        for l in lines:
            try: out.append(json.loads(l)['emix'])
            except Exception: break
        return out
    def cancel(s, side, job, task):
        return (sh(f'scancel {job}_{task}')[0] == 0) if side == 'lmu' else (s.ssh(f'scancel {job}_{task}')[0] == 0)
    def release(s): return sh(f'scontrol release {s.c["lmu_job"]}')[0]
    def cancel_all(s): sh(f'scancel {s.c["lmu_job"]}'); s.ssh(f'scancel {s.c["pdb_job"]}')
    def known(s):
        """(verdict file text or None, gate_output text or None) of the known-case job's run dir (written by its own watcher and job_finish.sh)"""
        t = {}
        for f in ('watcher_verdict.txt', 'gate_output.txt'):
            try: t[f] = open(f'{s.c["known_dir"]}/{f}').read()
            except OSError: t[f] = None
        return t['watcher_verdict.txt'], t['gate_output.txt']
    def fetch_chain(s, j):
        d = f'{s.c["G"]}/pdb'; os.makedirs(d, exist_ok=True); e = 'ssh -o BatchMode=yes -o HostName=login4'
        r1 = sh(f'rsync -a -e "{e}" paderborn:{s.c["PS"]}/pdb/T1_{j}/ {d}/T1_{j}/', 600)[0]; r2 = sh(f'rsync -a -e "{e}" paderborn:{s.c["PS"]}/pdb/grade_done.txt {d}/grade_done.txt', 120)[0]
        return r1 == 0 and r2 == 0
    def mark_winner_pdb(s, j, text): s.ssh(f"echo '{text}' > {s.c['PS']}/winner_{j}.txt")
    def resubmit(s, side, j):
        c = s.c
        if side == 'lmu': rc, o = sh(f'sbatch --parsable --chdir={c["G"]} --array={j} --export=ALL,ARM=T1,MAXSEC=24000 --job-name=s3t_T1 --output={c["G"]}/lmu/slurm-%A_%a.out {c["lmu_launcher"]}')
        else: rc, o = s.ssh(f'cd {c["PS"]}; sbatch --parsable --chdir={c["PS"]} --array={j} --export=ALL,ARM=T1,MAXSEC=24000 --job-name=s3t_T1_pdb --output={c["PS"]}/pdb/slurm-%A_%a.out {c["PS"]}/code/s3t_grade_pdb_a40.sbatch')
        return o.strip().splitlines()[-1] if rc == 0 and o.strip() else None


def chain_state(recs, side, j):
    rs = [r for r in (recs or []) if r['task'] == j]
    if not rs: return 'NONE', None
    run = [r for r in rs if r['state'] in ('RUNNING', 'COMPLETING')]; pend = [r for r in rs if r['state'] in ('PENDING', 'REQUEUED', 'CONFIGURING', 'SUSPENDED')]
    ok = [r for r in rs if r['state'] == 'COMPLETED']; cn = [r for r in rs if r['state'].startswith('CANCELLED')]; bad = [r for r in rs if r['state'] in ('FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE')]
    mx = lambda L: max(L, key=lambda r: int(r['job']))
    if run: return 'ACTIVE_RUNNING', mx(run)
    if pend: return 'ACTIVE_PENDING', mx(pend)
    if ok: return 'DONE', mx(ok)
    if bad: return 'FAILED', mx(bad)
    if cn: return 'CANCELLED', mx(cn)
    return 'NONE', None


def valid_output(d, j, nblocks_post=260):
    import numpy as np
    try:
        e = np.load(f'{d}/E_mix.npy')
        if e.shape != (nblocks_post,) or not np.isfinite(e).all(): return False, f'E_mix shape {e.shape}'
        gd = open(os.path.join(os.path.dirname(d), 'grade_done.txt')).read().splitlines()
        l = [x for x in gd if f'name=T1_{j} ' in x and 'rc=0' in x and 'blocks 290' in x]
        return (True, l[-1]) if l else (False, 'no GRADE_DONE rc=0 blocks 290 line')
    except Exception as ex:
        return False, f'{type(ex).__name__}: {ex}'


class State:
    def __init__(s): s.winner = {}; s.failed = set(); s.cancelled = {}; s.retries = {}; s.finished = False; s.mid_done = False; s.stop = False; s.stop_at = {}


def poll(B, A, c, recs, now):
    G = c['G']
    for j in range(8):
        if j in A.winner or j in A.failed: continue
        st = {}; rec = {}
        for side in ('lmu', 'pdb'): st[side], rec[side] = chain_state(recs[side], side, j)
        for side in ('lmu', 'pdb'):
            if st[side] == 'DONE':
                r = rec[side]; d = f'{G}/{side}/T1_{j}'
                if side == 'pdb' and not os.path.isfile(f'{d}/E_mix.npy'):
                    if not B.fetch_chain(j): log(f'chain {j}: pdb copy COMPLETED but rsync back failed, retry next poll'); continue
                ok, info = valid_output(d, j)
                if not ok: log(f'chain {j}: {side} copy job {r["job"]}_{j} COMPLETED but output invalid ({info}); counted as failed'); st[side] = 'FAILED'; continue
                text = f'copy={side} job={r["job"]} task={j} blocks=290 node={r["node"]} elapsed_s={r["elapsed"]} chain=T1_{j}'
                open(f'{G}/winner_{j}.txt', 'w').write(text + '\n'); os.makedirs(f'{G}/final', exist_ok=True); lk = f'{G}/final/T1_{j}'
                if os.path.lexists(lk): os.remove(lk)
                os.symlink(f'../{side}/T1_{j}', lk); A.winner[j] = side
                twin = 'pdb' if side == 'lmu' else 'lmu'
                if st[twin] in ('ACTIVE_RUNNING', 'ACTIVE_PENDING'):
                    ok2 = B.cancel(twin, rec[twin]['job'], j); log(f'chain {j}: twin ({twin} job {rec[twin]["job"]}_{j}, was {st[twin]}) cancel {"sent" if ok2 else "FAILED"}')
                if side == 'pdb' or twin == 'pdb': B.mark_winner_pdb(j, text)
                log(f'chain {j}: WINNER {text}'); break
        if j in A.winner: continue
        for side, twin in (('lmu', 'pdb'), ('pdb', 'lmu')):
            if st[side] == 'ACTIVE_RUNNING' and st[twin] == 'ACTIVE_PENDING':
                ok2 = B.cancel(twin, rec[twin]['job'], j); A.cancelled[(twin, j)] = True
                log(f'chain {j}: {side} copy started (job {rec[side]["job"]}_{j} on {rec[side]["node"]}), pending twin {twin} job {rec[twin]["job"]}_{j} cancel {"sent" if ok2 else "FAILED"}'); st[twin] = 'CANCELLED'
        for side in ('lmu', 'pdb'):
            if st[side] == 'ACTIVE_RUNNING':
                mt = B.mtime(side, j)
                if mt is not None and now - mt > c['stall'] and rec[side]['elapsed'] > c['stall']:
                    log(f'chain {j}: {side} copy job {rec[side]["job"]}_{j} STALLED (no file change for {int(now - mt)} s), cancelled'); B.cancel(side, rec[side]['job'], j); st[side] = 'FAILED'
        alive = [x for x in ('lmu', 'pdb') if st[x] in ('ACTIVE_RUNNING', 'ACTIVE_PENDING', 'DONE')]
        if not alive:
            if any(st[x] == 'NONE' for x in ('lmu', 'pdb')) and not any(st[x] in ('FAILED', 'CANCELLED') for x in ('lmu', 'pdb')): continue
            n = A.retries.get(j, 0); side = 'lmu' if st['lmu'] in ('FAILED', 'NONE') and st['pdb'] != 'FAILED' else 'pdb' if st['pdb'] in ('FAILED', 'NONE') else 'lmu'
            if n < 1: A.retries[j] = n + 1; nid = B.resubmit(side, j); log(f'chain {j}: no live copy (lmu {st["lmu"]}, pdb {st["pdb"]}); resubmitted on {side}: job {nid}')
            else: A.failed.add(j); log(f'chain {j}: FAILED twice (lmu {st["lmu"]}, pdb {st["pdb"]}); T1 cannot complete')


def series_value(name, arrs):
    """DECISION AID for the mid-read only (100 post-burn blocks are too few for quotable.py's gate, which needs a binning plateau): mean over chains, error = larger of the chain-scatter error and the
    combined binned error (bins of 10 blocks).  Not a quoted number; the quoted ones come from the quotable.py GATE lines on the finished chains.  Returns (rc, line, (value, err))."""
    import numpy as np
    m = np.array([np.mean(a) for a in arrs]); n = len(arrs)
    binerr = []
    for a in arrs:
        k = len(a) // 10; bb = np.asarray(a[:k * 10]).reshape(k, 10).mean(1); binerr.append(bb.std(ddof=1) / np.sqrt(k))
    comb = float(np.sqrt(np.sum(np.array(binerr) ** 2)) / n); scat = float(m.std(ddof=1) / np.sqrt(n)); err = max(comb, scat)
    return 0, f'{name} = {m.mean():.6g} +- {err:.2g} ({n} chains, mid-read estimate: combined binned {comb:.2g}, scatter {scat:.2g})', (float(m.mean()), err)


def mid_read(B, A, c, recs):
    """returns (ready, decided, text).  ready False until every chain has >= MID blocks on some copy."""
    import numpy as np
    MID, BURN = c['mid'], 30; E = {}
    for j in range(8):
        best = []
        for side in ('lmu', 'pdb'):
            if chain_state(recs[side], side, j)[0] in ('ACTIVE_RUNNING', 'DONE'):
                e = B.blocks_emix(side, j, MID)
                if len(e) > len(best): best = e
        if len(best) < MID: return False, False, f'chain {j} has {len(best)} blocks'
        E[j] = np.asarray(best[BURN:MID]) / 64.0
    rcT, headT, (eT, errT) = series_value('E_mix/site T1 mid-read', [E[j] for j in range(8)])
    P0 = [np.load(f'{c["P0_dir"]}/P0_{j}/E_mix.npy') for j in range(8)]; rcP, headP, (eP, errP) = series_value('E_mix/site P0', P0)
    if eT is None or eP is None: return True, False, f'mid-read: gate line unreadable: {headT} | {headP}'
    g = eP - eT; eg = (errT ** 2 + errP ** 2) ** 0.5; gx, egx = c['gain_X1'], c['gain_X1_err']; share = g / gx; esh = ((eg / gx) ** 2 + (share * egx / gx) ** 2) ** 0.5
    decided = bool(eg <= c['tol'] * gx)
    txt = (f'MID-READ at {MID} blocks (post-burn {MID - BURN}) on 8 chains: {headT}; P0: {headP}; gain_T = E_P0 - E_T = {g:.3e} +- {eg:.2e} /site; kept share {share:.3f} +- {esh:.3f} (gain_X1 {gx:.3e} +- {egx:.1e}); '
           f'decision threshold err(gain_T) <= {c["tol"]} x gain_X1 = {c["tol"] * gx:.2e}: {"DECIDED" if decided else "NOT decided"}')
    return True, decided, txt


def stop_now(B, A, c, recs):
    """decided at mid-read: per chain wait for one more block (or cancel now if not growing), cancel own running copies, build E_mix.npy from blocks.jsonl (post-burn)."""
    import numpy as np
    G = c['G']
    for j in range(8):
        for side in ('lmu', 'pdb'):
            s_, r = chain_state(recs[side], side, j)
            if s_ in ('ACTIVE_RUNNING', 'ACTIVE_PENDING'): B.cancel(side, r['job'], j)
        best = (0, None)
        for side in ('lmu', 'pdb'):
            e = B.blocks_emix(side, j, 290)
            if len(e) > best[0]: best = (len(e), (side, e))
        side, e = best[1]; os.makedirs(f'{G}/final/T1_{j}', exist_ok=True)
        np.save(f'{G}/final/T1_{j}/E_mix.npy', np.asarray(e[30:]) / 64.0); np.save(f'{G}/final/T1_{j}/E_mix_all.npy', np.asarray(e) / 64.0)
        log(f'chain {j}: stopped at {len(e)} blocks (copy {side}), E_mix.npy from blocks.jsonl -> final/T1_{j}/ (a directory, not a symlink)')
    open(f'{G}/STOP_REASON.txt', 'w').write(f'STOP_REASON: mid-read decided (see mid_read.txt); chains stopped at the blocks listed in watcher_log.txt; E_mix series in final/T1_<j>/E_mix.npy (built from blocks.jsonl)\n')


def budget(c, recs):
    tot = {x: sum(r['elapsed'] for r in (recs[x] or [])) for x in ('lmu', 'pdb')}; allh = (tot['lmu'] + tot['pdb']) / 3600.0
    txt = f'T1: A40-h lmu {tot["lmu"] / 3600:.2f} pdb {tot["pdb"] / 3600:.2f} total {allh:.2f}; H100-h-eq {allh / 14:.2f} (13x {allh / 13:.2f}, 16x {allh / 16:.2f}); includes cancelled twins\n'
    open(f'{c["G"]}/BUDGET.txt', 'w').write(txt); log('BUDGET ' + txt.strip()); return allh


def finish(c, state, note=''):
    rc, o = sh(f'{c["job_finish"]} --run {c["G"]} --job {c["lmu_job"]} --state {state} --delta {c["delta"]} --wake none', 3 * 3600); log(f'job_finish T1 {state} rc={rc} {note} {o.strip()[-300:]}'); return rc


def main(c, B, once=False):
    global LOG
    LOG = c['G'] + '/watcher_log.txt'; log(f'watcher armed pid {os.getpid()} ppid {os.getppid()} lmu {c["lmu_job"]} pdb {c["pdb_job"]} poll {c["poll"]} stall {c["stall"]} mid {c["mid"]}')
    A = State(); phase = 'known'; t_known = time.time()
    while True:
        if phase == 'known':
            v, g = B.known()
            if v is not None and (g is not None or not v.startswith('COMPLETED')):
                g = g or ''
                ok = v.startswith('COMPLETED') and 'KNOWN_T1 PASS' in g
                m = re.search(r's/block \(median blocks 2-10\) T alpha0 ([0-9.]+)', g); spb = float(m.group(1)) if m else None
                proj = 8 * 290 * spb / 3600.0 / 14.0 if spb else None
                log(f'known case verdict: {v.strip()}; KNOWN_T1 {"PASS" if ok else "not PASS"}; s/block {spb}; projected cost {proj if proj is None else round(proj, 2)} H100-h-eq at 14x (limit {c["budget"]})')
                if ok and proj is not None and proj <= c['budget']: log(f'theorie array released rc {B.release()}'); phase = 'prod'
                else:
                    why = 'known case not PASS' if not ok else ('timing unreadable' if proj is None else f'projected {proj:.2f} H100-h-eq over {c["budget"]}')
                    B.cancel_all(); open(f'{c["G"]}/STOP_REASON.txt', 'w').write(f'STOP_REASON: {why}; production cancelled before any block.\n'); log(f'STOP: {why}; production cancelled'); finish(c, 'FAILED', why); return 2
            elif time.time() - t_known > c.get('known_timeout', 48 * 3600): B.cancel_all(); log('known case never finished in 48 h'); finish(c, 'STALLED', 'known'); return 3
            else:
                if once: return 0
                time.sleep(c['poll']); continue
        now = time.time(); recs = dict(lmu=B.lmu_records(), pdb=B.pdb_records())
        if recs['lmu'] is None or recs['pdb'] is None: log(f'records unreadable (lmu {recs["lmu"] is not None}, pdb {recs["pdb"] is not None}); the readable side is still polled')
        if not A.mid_done and not A.stop:
            ready, decided, txt = mid_read(B, A, c, recs)
            if ready:
                A.mid_done = True; open(f'{c["G"]}/mid_read.txt', 'w').write(txt + '\n'); log(txt)
                if decided:
                    stop_now(B, A, c, recs); A.stop = True
                else: open(f'{c["G"]}/STOP_REASON.txt', 'w').write('STOP_REASON: none yet; mid-read not decided (numbers in mid_read.txt); running to 290 blocks.\n')
        if A.stop:
            budget(c, recs); rc = finish(c, 'COMPLETED', 'stopped at mid-read'); return 0
        poll(B, A, c, recs, now)
        if A.failed: budget(c, recs); finish(c, 'FAILED', f'chains failed {sorted(A.failed)}'); return 1
        if len(A.winner) == 8:
            budget(c, recs); open(f'{c["G"]}/STOP_REASON.txt', 'a').write('STOP_REASON: all 8 chains ran to 290 blocks (mid-read not decisive).\n'); finish(c, 'COMPLETED'); log('finished; watcher exits'); return 0
        if once: return 0
        time.sleep(c['poll'])


# ------------------------------------------------------------------------------------------------------------------------------------ selftest
class Fake:
    def __init__(s, c): s.c = c; s.lmu = []; s.pdb = []; s.acts = []; s.mt = {}; s.emix = {}; s.fetchok = True
    def lmu_records(s): return list(s.lmu)
    def pdb_records(s): return list(s.pdb)
    def mtime(s, side, j): return s.mt.get((side, j))
    def blocks_emix(s, side, j, n): return list(s.emix.get((side, j), []))[:n]
    def cancel(s, side, job, task): s.acts.append(('cancel', side, str(job), task)); return True
    def fetch_chain(s, j):
        s.acts.append(('fetch', j))
        if s.fetchok: mk_out(f'{s.c["G"]}/pdb', j)
        return s.fetchok
    def mark_winner_pdb(s, j, text): s.acts.append(('mark', j))
    def resubmit(s, side, j): s.acts.append(('resubmit', side, j)); return '999'
    def release(s): s.acts.append(('release',)); return 0
    def cancel_all(s): s.acts.append(('cancel_all',))
    def known(s): return getattr(s, 'kv', ('COMPLETED\n', 'KNOWN_T1 PASS x\ns/block (median blocks 2-10) T alpha0 50.00; T stock 49\n'))


def mk_out(base, j, rows=260, bad=False):
    import numpy as np
    d = f'{base}/T1_{j}'; os.makedirs(d, exist_ok=True); np.save(f'{d}/E_mix.npy', np.full(rows, np.nan) if bad else np.full(rows, -0.4988))
    open(f'{base}/grade_done.txt', 'a').write(f'2026-12-09T00:00:00 GRADE_DONE name=T1_{j} rc=0 gpu=A40 PROGRESS COST stage grade kind T blocks 290 s_per_block 50.0\n')


def R(job, task, state, elapsed=100, node='n1'): return dict(job=str(job), task=task, state=state, elapsed=elapsed, node=node, name='s3t_T1')


def selftest():
    import numpy as np
    T = tempfile.mkdtemp(prefix='s3twatch_', dir=os.environ.get('SELFTEST_DIR', '/dev/shm')); fails = []
    P0d = T + '/P0'
    for j in range(8): os.makedirs(f'{P0d}/P0_{j}'); np.save(f'{P0d}/P0_{j}/E_mix.npy', -0.498418 + 2.5e-4 * np.random.default_rng(j).standard_normal(260))
    c = dict(G=T, PS=T + '/ps', delta=T + '/delta.md', poll=0, stall=1000, lmu_job='11', pdb_job='21', since='2026-12-09', job_finish=T + '/jf.sh', lmu_launcher='x', mid=130, P0_dir=P0d, gain_X1=3.41e-4, gain_X1_err=1.3e-5, tol=0.04, budget=4.0, known_dir=T + '/known')
    open(c['job_finish'], 'w').write('#!/bin/bash\necho "$@" >> ' + T + '/jf_calls.txt\n'); os.chmod(c['job_finish'], 0o755)
    global LOG; LOG = T + '/watcher_log.txt'
    def check(name, cond): print(('PASS ' if cond else 'FAIL ') + name); (not cond) and fails.append(name)
    chk = check
    # 0 known phase: PASS + timing ok -> release then production; FAIL -> cancel_all, STOP_REASON, FAILED; over budget -> cancel_all; verdict not yet there -> waits
    for name, kv, want in (('known PASS, 50 s/block (2.9 H100-h-eq) -> release', ('COMPLETED\n', 'KNOWN_T1 PASS x\ns/block (median blocks 2-10) T alpha0 50.00; T stock 49\n'), 'release'),
                           ('known FAIL -> cancel_all + FAILED', ('COMPLETED\n', 'KNOWN_T1 FAIL x\ns/block (median blocks 2-10) T alpha0 50.00\n'), 'cancel_all'),
                           ('known PASS but 100 s/block (5.8 H100-h-eq) -> cancel_all', ('COMPLETED\n', 'KNOWN_T1 PASS x\ns/block (median blocks 2-10) T alpha0 100.00\n'), 'cancel_all'),
                           ('known job FAILED -> cancel_all', ('FAILED\n', 'KNOWN_T1 PASS x\n'), 'cancel_all')):
        B = Fake(c); B.kv = kv; open(T + '/jf_calls.txt', 'w').close(); os.makedirs(T + '/lmu', exist_ok=True); r_ = main(c, B, once=True); acts = [a[0] for a in B.acts]
        chk(name, want in acts and (want == 'release' or (r_ == 2 and '--state FAILED' in open(T + '/jf_calls.txt').read())))
    B = Fake(c); B.kv = (None, None); r_ = main(c, B, once=True); chk('known verdict absent -> waits (no action)', r_ == 0 and not B.acts)
    # 1 race
    B = Fake(c); B.lmu = [R(11, 0, 'RUNNING'), R(11, 1, 'PENDING'), R(11, 2, 'PENDING'), R(11, 3, 'RUNNING')]; B.pdb = [R(21, 0, 'PENDING'), R(21, 1, 'RUNNING'), R(21, 2, 'PENDING'), R(21, 3, 'RUNNING')]
    B.mt = {('lmu', 0): time.time(), ('pdb', 1): time.time(), ('lmu', 3): time.time(), ('pdb', 3): time.time()}; A = State(); poll(B, A, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); cc = B.acts
    check('race: lmu runs -> cancel pdb twin of chain 0', ('cancel', 'pdb', '21', 0) in cc); check('race: pdb runs -> cancel lmu twin of chain 1', ('cancel', 'lmu', '11', 1) in cc)
    check('race: both pending (2) / both running (3) -> no cancel', not any(a[3] in (2, 3) for a in cc if a[0] == 'cancel'))
    # 2 finish
    B.lmu = [R(11, 3, 'COMPLETED', 3000)]; mk_out(f'{T}/lmu', 3); B.pdb = [R(21, 3, 'RUNNING'), R(21, 1, 'COMPLETED', 3300)]; B.acts = []; poll(B, A, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time())
    check('finish: lmu chain 3 winner, symlink, pdb twin cancelled', A.winner.get(3) == 'lmu' and os.path.islink(f'{T}/final/T1_3') and ('cancel', 'pdb', '21', 3) in B.acts)
    check('finish: pdb chain 1 winner after rsync + validation', A.winner.get(1) == 'pdb' and ('fetch', 1) in B.acts)
    # 3 invalid output
    B = Fake(c); mk_out(f'{T}/lmu', 5, rows=100); B.lmu = [R(11, 5, 'COMPLETED')]; B.pdb = [R(21, 5, 'PENDING')]; A2 = State(); poll(B, A2, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); check('invalid output not a winner', 5 not in A2.winner)
    # 4 failure -> resubmit once, then FAILED
    B = Fake(c); B.lmu = [R(11, 6, 'TIMEOUT')]; B.pdb = [R(21, 6, 'CANCELLED by 1')]; A3 = State(); poll(B, A3, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time())
    check('TIMEOUT + twin cancelled -> resubmit once', any(a[0] == 'resubmit' for a in B.acts) and A3.retries.get(6) == 1); poll(B, A3, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); check('second death -> chain FAILED', 6 in A3.failed)
    # 5 stall
    B = Fake(c); B.lmu = [R(11, 7, 'RUNNING', elapsed=5000)]; B.mt = {('lmu', 7): time.time() - 3000}; A4 = State(); poll(B, A4, c, dict(lmu=B.lmu_records(), pdb=[]), time.time()); check('stall -> cancel + resubmit', ('cancel', 'lmu', '11', 7) in B.acts and any(a[0] == 'resubmit' for a in B.acts))
    # 6 mid-read: not ready (chain 0 short), ready+not decided (T noisy), ready+decided (T tiny noise)
    rng = np.random.default_rng(1); B = Fake(c); B.lmu = [R(11, j, 'RUNNING') for j in range(8)]; B.pdb = []
    for j in range(8): B.emix[('lmu', j)] = list(64 * (-0.498418 - 3.4e-4 * 0.4 + 4.0e-4 * rng.standard_normal(130)))
    B.emix[('lmu', 0)] = B.emix[('lmu', 0)][:100]; r_ = mid_read(B, State(), c, dict(lmu=B.lmu_records(), pdb=[])); check('mid-read waits for the slowest chain', r_[0] is False)
    B.emix[('lmu', 0)] = list(64 * (-0.498418 - 1.4e-4 + 4.0e-4 * rng.standard_normal(130))); r_ = mid_read(B, State(), c, dict(lmu=B.lmu_records(), pdb=[])); print(r_[2]); check('mid-read ready, noisy T: NOT decided at the +-4% line', r_[0] and not r_[1] and 'NOT decided' in r_[2])
    c2 = dict(c, tol=0.5); r_ = mid_read(B, State(), c2, dict(lmu=B.lmu_records(), pdb=[])); check('mid-read with a loose line (tol 0.5) -> DECIDED', r_[0] and r_[1])
    # 7 stop path: decided -> cancel running copies, stopped/ E_mix from blocks, STOP_REASON, job_finish COMPLETED
    B2 = Fake(c2); B2.lmu = list(B.lmu); B2.emix = B.emix; open(T + '/jf_calls.txt', 'w').close()
    os.makedirs(T + '/lmu', exist_ok=True); rc = main(c2, B2, once=False)
    check('stop path: rc 0, 8 cancels, STOP_REASON, final/ series (100 rows), job_finish COMPLETED', rc == 0 and sum(a[0] == 'cancel' for a in B2.acts) == 8 and os.path.isfile(T + '/STOP_REASON.txt') and np.load(T + '/final/T1_1/E_mix.npy').shape == (100,) and '--state COMPLETED' in open(T + '/jf_calls.txt').read())
    # 8 full path: 8 winners
    shutil.rmtree(T + '/final', ignore_errors=True)
    for f in glob.glob(T + '/winner_*') + [T + '/STOP_REASON.txt', T + '/mid_read.txt']:
        if os.path.lexists(f): os.remove(f)
    B = Fake(c); B.lmu = []
    for j in range(8): mk_out(f'{T}/lmu', j); B.lmu.append(R(11, j, 'COMPLETED', 4000))
    open(T + '/jf_calls.txt', 'w').close(); c3 = dict(c, mid=300); rc = main(c3, B, once=False)
    check('full run: rc 0, job_finish COMPLETED, BUDGET with H100-h-eq', rc == 0 and '--state COMPLETED' in open(T + '/jf_calls.txt').read() and 'H100-h-eq' in open(T + '/BUDGET.txt').read())
    shutil.rmtree(T, ignore_errors=True); print('SELFTEST', 'FAIL ' + ', '.join(fails) if fails else 'PASS'); return 1 if fails else 0


if __name__ == '__main__':
    if '--selftest' in sys.argv: sys.exit(selftest())
    CFG = json.load(open(sys.argv[1])); sys.exit(main(CFG, Real(CFG)))
