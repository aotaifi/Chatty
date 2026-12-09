#!/usr/bin/env python3
"""s3m_grade_watch.py CONFIG.json [--selftest]: durable watcher of the bad-sign grades (P0M, X1M; 8 chains each), each chain run as a race pair of copies:
  lmu = theorie full A40 (cip,inter; array job per arm, launcher s3m_grade.sbatch, output G/ARM/lmu/ARM_j),  pdb = Paderborn gpu_a40 (array job per arm, s3m_grade_pdb_a40.sbatch, output m0g/ARM/pdb/ARM_j, rsynced back).
Phases: (1) the known case job (Paderborn): PASS releases the held theorie arrays (the Paderborn arrays wait on it by afterok); FAIL/dead cancels all production, job_finish FAILED for both arms.
(2) race rule per chain: the first copy to START cancels its still-pending twin (zero compute); if both run, the first to FINISH is used and the running twin is cancelled.  Winner -> G/ARM/winner_<j>.txt, G/ARM/final/ARM_<j> symlink to the winner's dir
    (the pdb winner is rsynced back first and checked: E_mix.npy has 260 rows, GRADE_DONE rc=0 blocks 290).  A copy that FAILED/TIMEOUT/stalled (no file change for STALL s) with no live twin is resubmitted once on its side; a second death = chain FAILED.
(3) an arm with 8 winners gets BUDGET.txt (A40 seconds of every copy of both sides, H100-h-eq at 14x, range 13-16x) and tools/job_finish.sh --state COMPLETED --wake none (X1M only after P0M, its diff gate reads P0M/final).
Everything it does is appended to G/watcher_log.txt.  Reports only what an action returned.  --selftest: drives every branch on a synthetic backend in a temp dir (no Slurm, no ssh)."""
import os, sys, json, time, subprocess, re, glob, shutil, tempfile

CFG = None; LOG = None


def log(m):
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} {m}'
    print(line, flush=True)
    if LOG:
        open(LOG, 'a').write(line + '\n')


def sh(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout); return r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return 124, 'timeout'


def expand(spec):
    """'[2-3,5]' or '[0-7%2]' -> [2,3,5]; '3' -> [3]"""
    spec = spec.strip('[]').split('%')[0]; out = []
    for part in spec.split(','):
        if '-' in part: a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        elif part != '': out.append(int(part))
    return out


def parse_sacct(text, name_pat):
    """lines 'JobID|JobName|State|ElapsedRaw|NodeList' -> list of dict(job, task, state, elapsed, node, name) with array ranges expanded; state first word."""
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
    """Slurm on theorie and on Paderborn (ssh login4)."""
    def __init__(s, c): s.c = c; s.E = 'ssh -o BatchMode=yes -o ConnectTimeout=20 -o HostName=login4 paderborn'; s.PATH = 'export PATH=/opt/software/slurm/25.11.8-1/bin:$PATH;'
    def ssh(s, cmd, timeout=120): return sh(f'{s.E} "{s.PATH} {cmd}"', timeout)
    def lmu_records(s):
        rc, o = sh(f'sacct -X -n -P -S {s.c["since"]} -o JobID,JobName%40,State%20,ElapsedRaw,NodeList%40 -u $USER'); return parse_sacct(o, r's3m_(P0M|X1M)') if rc == 0 else None
    def pdb_records(s):
        rc, o = s.ssh(f'sacct -X -n -P -S {s.c["since"]} -o JobID,JobName%40,State%20,ElapsedRaw,NodeList%40 -u hpcalot'); return parse_sacct(o, r's3m_(P0M|X1M)_pdb') if rc == 0 else None
    def pdb_known(s): rc, o = s.ssh(f'sacct -X -n -P -j {s.c["known_job"]} -o State%20'); return o.split()[0] if rc == 0 and o.split() else None
    def mtime(s, side, arm, j):
        f = f'{s.c["G"]}/{arm}/lmu/{arm}_{j}/walkers.npy' if side == 'lmu' else f'{s.c["PS"]}/{arm}/pdb/{arm}_{j}/walkers.npy'
        if side == 'lmu':
            try: return os.path.getmtime(f)
            except OSError: return None
        rc, o = s.ssh(f'stat -c %Y {f}'); return float(o.split()[0]) if rc == 0 and o.split()[0].isdigit() else None
    def cancel(s, side, arm, job, task):
        if side == 'lmu': return sh(f'scancel {job}_{task}')[0] == 0
        return s.ssh(f'scancel {job}_{task}')[0] == 0
    def release(s): return [sh(f'scontrol release {job}')[0] for job in s.c['lmu_jobs'].values()]
    def cancel_all(s):
        for j in s.c['lmu_jobs'].values(): sh(f'scancel {j}')
        for j in s.c['pdb_jobs'].values(): s.ssh(f'scancel {j}')
    def fetch_known(s): return sh(f'rsync -a -e "ssh -o BatchMode=yes -o HostName=login4" paderborn:{s.c["PS"]}/known/ {s.c["G"]}/known/', 300)[0] == 0
    def fetch_chain(s, arm, j):
        d = f'{s.c["G"]}/{arm}/pdb'; os.makedirs(d, exist_ok=True)
        r1 = sh(f'rsync -a -e "ssh -o BatchMode=yes -o HostName=login4" paderborn:{s.c["PS"]}/{arm}/pdb/{arm}_{j}/ {d}/{arm}_{j}/', 600)[0]
        r2 = sh(f'rsync -a -e "ssh -o BatchMode=yes -o HostName=login4" paderborn:{s.c["PS"]}/{arm}/pdb/grade_done.txt {d}/grade_done.txt', 120)[0]
        return r1 == 0 and r2 == 0
    def mark_winner_pdb(s, arm, j, text): s.ssh(f"echo '{text}' > {s.c['PS']}/{arm}/winner_{j}.txt")
    def resubmit(s, side, arm, j):
        c = s.c
        if side == 'lmu':
            rc, o = sh(f'sbatch --parsable --chdir={c["G"]}/{arm} --array={j} --export=ALL,ARM={arm},MAXSEC=24000 --job-name=s3m_{arm} --output={c["G"]}/{arm}/slurm-%A_%a.out {c["lmu_launcher"]}')
        else:
            rc, o = s.ssh(f'cd {c["PS"]}; sbatch --parsable --chdir={c["PS"]} --array={j} --export=ALL,ARM={arm},MAXSEC=24000 --job-name=s3m_{arm}_pdb --output={c["PS"]}/{arm}/slurm-%A_%a.out {c["PS"]}/s3m_grade_pdb_a40.sbatch')
        return o.strip().splitlines()[-1] if rc == 0 and o.strip() else None


def chain_state(recs, arm, side, j, cancelled):
    """ACTIVE_RUNNING | ACTIVE_PENDING | DONE | FAILED | CANCELLED | NONE for one copy of one chain, from the sacct records (latest job id wins inside a class)."""
    rs = [r for r in (recs or []) if r['task'] == j and r['name'].startswith(f's3m_{arm}')]
    if not rs: return 'NONE', None
    run = [r for r in rs if r['state'] in ('RUNNING', 'COMPLETING')]; pend = [r for r in rs if r['state'] in ('PENDING', 'REQUEUED', 'CONFIGURING', 'SUSPENDED')]
    ok = [r for r in rs if r['state'] == 'COMPLETED']; cn = [r for r in rs if r['state'].startswith('CANCELLED')]; bad = [r for r in rs if r['state'] in ('FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE')]
    if run: return 'ACTIVE_RUNNING', max(run, key=lambda r: int(r['job']))
    if pend: return 'ACTIVE_PENDING', max(pend, key=lambda r: int(r['job']))
    if ok: return 'DONE', max(ok, key=lambda r: int(r['job']))
    if bad: return 'FAILED', max(bad, key=lambda r: int(r['job']))
    if cn: return 'CANCELLED', max(cn, key=lambda r: int(r['job']))
    return 'NONE', None


def valid_output(d, arm, j, nblocks_post=260):
    """local dir d of chain: E_mix.npy has 260 finite rows and a GRADE_DONE rc=0 blocks 290 line in the copy's grade_done.txt."""
    import numpy as np
    try:
        e = np.load(f'{d}/E_mix.npy')
        if e.shape != (nblocks_post,) or not np.isfinite(e).all(): return False, f'E_mix shape {e.shape}'
        gd = open(os.path.join(os.path.dirname(d), 'grade_done.txt')).read().splitlines()
        l = [x for x in gd if f'name={arm}_{j} ' in x and 'rc=0' in x and 'blocks 290' in x]
        return (True, l[-1]) if l else (False, 'no GRADE_DONE rc=0 blocks 290 line')
    except Exception as ex:
        return False, f'{type(ex).__name__}: {ex}'


class Arm:
    def __init__(s, name, cfg): s.name = name; s.c = cfg; s.winner = {}; s.failed = set(); s.cancelled = {}; s.retries = {}; s.finished = False; s.last_seen = {}


def poll_arm(B, A, c, recs, now):
    """One poll of one arm: returns nothing, updates A (winner, failed) and acts through B."""
    G = c['G']; arm = A.name
    for j in range(8):
        if j in A.winner or j in A.failed: continue
        st = {}; rec = {}
        for side in ('lmu', 'pdb'):
            st[side], rec[side] = chain_state(recs[side], arm, side, j, A.cancelled)
        # a DONE copy: validate, decide
        for side in ('lmu', 'pdb'):
            if st[side] == 'DONE':
                r = rec[side]; d = f'{G}/{arm}/{side}/{arm}_{j}'
                if side == 'pdb' and not os.path.isfile(f'{d}/E_mix.npy'):
                    if not B.fetch_chain(arm, j): log(f'{arm} chain {j}: pdb copy COMPLETED but rsync back failed, retry next poll'); continue
                ok, info = valid_output(d, arm, j)
                if not ok: log(f'{arm} chain {j}: {side} copy job {r["job"]}_{j} COMPLETED but output invalid ({info}); counted as failed'); st[side] = 'FAILED'; continue
                text = f'copy={side} job={r["job"]} task={j} blocks=290 node={r["node"]} elapsed_s={r["elapsed"]} chain={arm}_{j}'
                open(f'{G}/{arm}/winner_{j}.txt', 'w').write(text + '\n'); os.makedirs(f'{G}/{arm}/final', exist_ok=True)
                lk = f'{G}/{arm}/final/{arm}_{j}'
                if os.path.lexists(lk): os.remove(lk)
                os.symlink(f'../{side}/{arm}_{j}', lk); A.winner[j] = side
                twin = 'pdb' if side == 'lmu' else 'lmu'
                if st[twin] in ('ACTIVE_RUNNING', 'ACTIVE_PENDING'):
                    ok2 = B.cancel(twin, arm, rec[twin]['job'], j); log(f'{arm} chain {j}: twin ({twin} job {rec[twin]["job"]}_{j}, was {st[twin]}) cancel {"sent" if ok2 else "FAILED"}')
                if twin == 'pdb' or side == 'pdb': B.mark_winner_pdb(arm, j, text)
                log(f'{arm} chain {j}: WINNER {text}'); break
        if j in A.winner: continue
        # race: first to start cancels the still-pending twin
        for side, twin in (('lmu', 'pdb'), ('pdb', 'lmu')):
            if st[side] == 'ACTIVE_RUNNING' and st[twin] == 'ACTIVE_PENDING':
                ok2 = B.cancel(twin, arm, rec[twin]['job'], j); A.cancelled[(twin, j)] = True
                log(f'{arm} chain {j}: {side} copy started (job {rec[side]["job"]}_{j} on {rec[side]["node"]}), pending twin {twin} job {rec[twin]["job"]}_{j} cancel {"sent" if ok2 else "FAILED"}')
                st[twin] = 'CANCELLED'
        # stall of a running copy
        for side in ('lmu', 'pdb'):
            if st[side] == 'ACTIVE_RUNNING':
                mt = B.mtime(side, arm, j)
                if mt is not None:
                    A.last_seen[(side, j)] = mt
                    if now - mt > c['stall'] and rec[side]['elapsed'] > c['stall']:
                        log(f'{arm} chain {j}: {side} copy job {rec[side]["job"]}_{j} STALLED (no file change for {int(now - mt)} s), cancelled'); B.cancel(side, arm, rec[side]['job'], j); st[side] = 'FAILED'
        # nobody alive: retry once, else the chain fails
        alive = [s_ for s_ in ('lmu', 'pdb') if st[s_] in ('ACTIVE_RUNNING', 'ACTIVE_PENDING', 'DONE')]
        if not alive:
            n = A.retries.get(j, 0); side = 'lmu' if st['lmu'] in ('FAILED', 'NONE') and st['pdb'] != 'FAILED' else 'pdb' if st['pdb'] in ('FAILED', 'NONE') else 'lmu'
            if any(st[s_] == 'NONE' for s_ in ('lmu', 'pdb')) and not any(st[s_] == 'FAILED' or st[s_] == 'CANCELLED' for s_ in ('lmu', 'pdb')):
                continue   # records not visible yet (query lag): wait
            if n < 1:
                A.retries[j] = n + 1; nid = B.resubmit(side, arm, j); log(f'{arm} chain {j}: no live copy (lmu {st["lmu"]}, pdb {st["pdb"]}); resubmitted on {side}: job {nid}')
            else:
                A.failed.add(j); log(f'{arm} chain {j}: FAILED twice (lmu {st["lmu"]}, pdb {st["pdb"]}); arm {arm} cannot complete')


def budget(B, c, arm, recs):
    """A40 seconds of every copy of both sides for the arm -> BUDGET.txt"""
    tot = {}
    for side in ('lmu', 'pdb'):
        tot[side] = sum(r['elapsed'] for r in (recs[side] or []) if r['name'].startswith(f's3m_{arm}'))
    allh = (tot['lmu'] + tot['pdb']) / 3600.0
    txt = f'{arm}: A40-h lmu {tot["lmu"] / 3600:.2f} pdb {tot["pdb"] / 3600:.2f} total {allh:.2f}; H100-h-eq {allh / 14:.2f} (13x {allh / 13:.2f}, 16x {allh / 16:.2f}); includes cancelled twins\n'
    open(f'{c["G"]}/{arm}/BUDGET.txt', 'w').write(txt); log('BUDGET ' + txt.strip()); return allh


def finish(c, arm, state, note=''):
    cmd = f'{c["job_finish"]} --run {c["G"]}/{arm} --job {c["lmu_jobs"][arm]} --state {state} --delta {c["delta"]} --wake none'
    rc, o = sh(cmd, 3 * 3600); log(f'job_finish {arm} {state} rc={rc} {note} {o.strip()[-300:]}'); return rc


def main(c, B, once=False):
    global LOG
    LOG = c['G'] + '/watcher_log.txt'; log(f'watcher armed pid {os.getpid()} ppid {os.getppid()} known {c["known_job"]} lmu {c["lmu_jobs"]} pdb {c["pdb_jobs"]} poll {c["poll"]} stall {c["stall"]}')
    arms = {a: Arm(a, c) for a in ('P0M', 'X1M')}; phase = 'known'; t_known = time.time(); misses = 0
    while True:
        now = time.time()
        if phase == 'known':
            ks = B.pdb_known()
            if ks is None: misses += 1; log(f'known job state unreadable (ssh/VPN), miss {misses}')
            elif ks in ('COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL') or ks.startswith('CANCELLED'):
                got = B.fetch_known(); txt = ''
                try: txt = open(f'{c["G"]}/known/known_cmp.log').read()
                except OSError: pass
                if ks == 'COMPLETED' and 'KNOWN_GRADE PASS' in txt:
                    log(f'KNOWN CASE PASS (job {c["known_job"]}): ' + txt.strip().splitlines()[-1]); rel = B.release(); log(f'theorie arrays released rc {rel}'); phase = 'prod'
                else:
                    log(f'KNOWN CASE {ks} / not PASS (fetched {got}): ' + (txt.strip().splitlines()[-1] if txt.strip() else 'no known_cmp.log')); B.cancel_all()
                    open(f'{c["delta"]}', 'a').write(f'{time.strftime("%Y-%m-%d %H:%M")} -> LEAD bad-sign grades: known case (M0 msign B vs P0, chain 0) did NOT pass, production cancelled; see {c["G"]}/known/known_grade.json, known_cmp.log\n')
                    for a in ('P0M', 'X1M'): finish(c, a, 'FAILED', 'known case')
                    return 2
            if phase == 'known':
                if once: return 0
                if time.time() - t_known > c.get('known_timeout', 36 * 3600): log('known case job never finished in 36 h: STALLED'); B.cancel_all(); [finish(c, a, 'STALLED', 'known case') for a in ('P0M', 'X1M')]; return 3
                time.sleep(c['poll']); continue
        recs = dict(lmu=B.lmu_records(), pdb=B.pdb_records())
        if recs['lmu'] is None or recs['pdb'] is None: log(f'records unreadable (lmu {recs["lmu"] is not None}, pdb {recs["pdb"] is not None}); the readable side is still polled')
        for a in ('P0M', 'X1M'):
            A = arms[a]
            if A.finished: continue
            poll_arm(B, A, c, recs, now)
            if A.failed:
                budget(B, c, a, recs); finish(c, a, 'FAILED', f'chains failed {sorted(A.failed)}'); A.finished = True
            elif len(A.winner) == 8 and (a == 'P0M' or arms['P0M'].finished):
                budget(B, c, a, recs); rc = finish(c, a, 'COMPLETED'); A.finished = True
        if all(A.finished for A in arms.values()): log('both arms finished; watcher exits'); return 0
        if once: return 0
        time.sleep(c['poll'])


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
class Fake:
    """synthetic backend: state tables set by the test; actions recorded."""
    def __init__(s, c): s.c = c; s.lmu = []; s.pdb = []; s.known = 'PENDING'; s.acts = []; s.mt = {}; s.fetchok = True
    def lmu_records(s): return list(s.lmu)
    def pdb_records(s): return list(s.pdb)
    def pdb_known(s): return s.known
    def mtime(s, side, arm, j): return s.mt.get((side, arm, j))
    def cancel(s, side, arm, job, task): s.acts.append(('cancel', side, arm, job, task)); return True
    def release(s): s.acts.append(('release',)); return [0]
    def cancel_all(s): s.acts.append(('cancel_all',))
    def fetch_known(s): s.acts.append(('fetch_known',)); return True
    def fetch_chain(s, arm, j):
        s.acts.append(('fetch', arm, j))
        if s.fetchok: mk_out(f'{s.c["G"]}/{arm}/pdb', arm, j)
        return s.fetchok
    def mark_winner_pdb(s, arm, j, text): s.acts.append(('mark', arm, j))
    def resubmit(s, side, arm, j): s.acts.append(('resubmit', side, arm, j)); return '999'


def mk_out(base, arm, j, rows=260, bad=False):
    import numpy as np
    d = f'{base}/{arm}_{j}'; os.makedirs(d, exist_ok=True); np.save(f'{d}/E_mix.npy', np.full(rows, np.nan) if bad else np.full(rows, -0.4988))
    open(f'{base}/grade_done.txt', 'a').write(f'2026-12-09T00:00:00 GRADE_DONE name={arm}_{j} copy=x rc=0 gpu=A40 PROGRESS COST stage grade kind X blocks 290 s_per_block 44.6\n')


def R(job, task, state, name, elapsed=100, node='n1'): return dict(job=str(job), task=task, state=state, elapsed=elapsed, node=node, name=name)


def selftest():
    T = tempfile.mkdtemp(prefix='s3mwatch_', dir=os.environ.get('SELFTEST_DIR', '/dev/shm'))
    c = dict(G=T, PS=T + '/ps', delta=T + '/delta.md', poll=0, stall=1000, known_job='1', lmu_jobs=dict(P0M='11', X1M='12'), pdb_jobs=dict(P0M='21', X1M='22'), since='2026-12-09',
             job_finish=T + '/jf.sh', lmu_launcher='x', known_timeout=3600)
    open(c['job_finish'], 'w').write('#!/bin/bash\necho "$@" >> ' + T + '/jf_calls.txt\n'); os.chmod(c['job_finish'], 0o755)
    for a in ('P0M', 'X1M'): os.makedirs(f'{T}/{a}', exist_ok=True)
    global LOG; LOG = T + '/watcher_log.txt'; fails = []
    def check(name, cond): print(('PASS ' if cond else 'FAIL ') + name); (not cond) and fails.append(name)
    # 1. known case FAIL -> cancel_all + job_finish FAILED both + LEAD line
    B = Fake(c); B.known = 'FAILED'; os.makedirs(f'{T}/known', exist_ok=True); open(f'{T}/known/known_cmp.log', 'w').write('KNOWN_GRADE FAIL x\n')
    rc = main(c, B, once=True); check('known FAIL: rc 2, cancel_all, LEAD line, 2 job_finish FAILED', rc == 2 and ('cancel_all',) in B.acts and 'LEAD' in open(c['delta']).read() and open(T + '/jf_calls.txt').read().count('--state FAILED') == 2)
    os.remove(T + '/jf_calls.txt')
    # 2. known case PASS -> release theorie arrays
    B = Fake(c); B.known = 'COMPLETED'; open(f'{T}/known/known_cmp.log', 'w').write('KNOWN_GRADE PASS ok\n')
    main(c, B, once=True); check('known PASS: release', ('release',) in B.acts)
    # 3. race rule: lmu RUNNING + pdb PENDING -> cancel pdb; pdb RUNNING + lmu PENDING -> cancel lmu; both pending -> nothing; both running -> nothing
    B = Fake(c); B.known = 'COMPLETED'
    B.lmu = [R(11, 0, 'RUNNING', 's3m_P0M'), R(11, 1, 'PENDING', 's3m_P0M'), R(11, 2, 'PENDING', 's3m_P0M'), R(11, 3, 'RUNNING', 's3m_P0M')]
    B.pdb = [R(21, 0, 'PENDING', 's3m_P0M_pdb'), R(21, 1, 'RUNNING', 's3m_P0M_pdb'), R(21, 2, 'PENDING', 's3m_P0M_pdb'), R(21, 3, 'RUNNING', 's3m_P0M_pdb')]
    B.mt = {('lmu', 'P0M', 0): time.time(), ('pdb', 'P0M', 1): time.time(), ('lmu', 'P0M', 3): time.time(), ('pdb', 'P0M', 3): time.time()}
    A = Arm('P0M', c); poll_arm(B, A, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); cc = [a for a in B.acts if a[0] == 'cancel']
    check('race: lmu runs -> cancel pdb twin of chain 0', ('cancel', 'pdb', 'P0M', '21', 0) in cc); check('race: pdb runs -> cancel lmu twin of chain 1', ('cancel', 'lmu', 'P0M', '11', 1) in cc)
    check('race: both pending (2) and both running (3) -> no cancel', not any(a[4] in (2, 3) for a in cc))
    # 4. finish: lmu wins chain 3 while pdb twin runs -> winner file, symlink, twin cancel; pdb wins chain 1 -> fetch + validate + mark
    B.lmu = [R(11, 3, 'COMPLETED', 's3m_P0M', 3000)]; mk_out(f'{T}/P0M/lmu', 'P0M', 3); B.pdb = [R(21, 3, 'RUNNING', 's3m_P0M_pdb'), R(21, 1, 'COMPLETED', 's3m_P0M_pdb', 3300)]; B.acts = []
    poll_arm(B, A, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time())
    check('finish: lmu chain 3 winner, symlink, pdb twin cancelled', A.winner.get(3) == 'lmu' and os.path.islink(f'{T}/P0M/final/P0M_3') and ('cancel', 'pdb', 'P0M', '21', 3) in B.acts and 'copy=lmu' in open(f'{T}/P0M/winner_3.txt').read())
    check('finish: pdb chain 1 winner after rsync + validation', A.winner.get(1) == 'pdb' and ('fetch', 'P0M', 1) in B.acts and os.path.isfile(f'{T}/P0M/final/P0M_1/E_mix.npy'))
    # 5. COMPLETED but invalid output (NaN rows / short) -> counted failed, not a winner
    B = Fake(c); mk_out(f'{T}/P0M/lmu', 'P0M', 5, rows=100); B.lmu = [R(11, 5, 'COMPLETED', 's3m_P0M')]; B.pdb = [R(21, 5, 'PENDING', 's3m_P0M_pdb')]; A2 = Arm('P0M', c)
    poll_arm(B, A2, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); check('invalid output (100 rows) is not a winner', 5 not in A2.winner)
    # 6. failure with a dead twin -> resubmit once; second death -> chain FAILED
    B = Fake(c); B.lmu = [R(11, 6, 'TIMEOUT', 's3m_X1M')]; B.pdb = [R(22, 6, 'CANCELLED by 1', 's3m_X1M_pdb')]; A3 = Arm('X1M', c)
    poll_arm(B, A3, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); check('lmu TIMEOUT + twin cancelled -> resubmit once', any(a[0] == 'resubmit' for a in B.acts) and A3.retries.get(6) == 1)
    poll_arm(B, A3, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); check('second death -> chain FAILED', 6 in A3.failed)
    # 7. stall: running copy whose walkers.npy did not change for > stall
    B = Fake(c); B.lmu = [R(11, 7, 'RUNNING', 's3m_X1M', elapsed=5000)]; B.pdb = []; B.mt = {('lmu', 'X1M', 7): time.time() - 3000}; A4 = Arm('X1M', c)
    poll_arm(B, A4, c, dict(lmu=B.lmu_records(), pdb=B.pdb_records()), time.time()); check('stall -> cancel + resubmit', ('cancel', 'lmu', 'X1M', '11', 7) in B.acts and any(a[0] == 'resubmit' for a in B.acts))
    B = Fake(c); B.lmu = [R(11, 7, 'RUNNING', 's3m_X1M', elapsed=5000)]; B.mt = {('lmu', 'X1M', 7): time.time() - 30}; A5 = Arm('X1M', c); poll_arm(B, A5, c, dict(lmu=B.lmu_records(), pdb=[]), time.time())
    check('fresh file -> no stall action', not B.acts)
    # 8. parse_sacct with a pending array range and expanded tasks
    rs = parse_sacct('11_[2-4]|s3m_P0M|PENDING|0|None assigned\n11_0|s3m_P0M|RUNNING|5|n1\n11_1|s3m_P0M|COMPLETED|7|n2\n77|other|RUNNING|1|x\n', r's3m_(P0M|X1M)'); check('parse_sacct: range + singles, foreign job dropped', sorted(r['task'] for r in rs) == [0, 1, 2, 3, 4])
    # 9. whole run: 8 winners P0M then X1M -> job_finish COMPLETED P0M first, X1M only after P0M finished, BUDGET files
    B = Fake(c); B.known = 'COMPLETED'; os.makedirs(f'{T}/P0M/lmu', exist_ok=True); os.makedirs(f'{T}/X1M/lmu', exist_ok=True)
    for j in range(8):
        for a, jl in (('P0M', 11), ('X1M', 12)): mk_out(f'{T}/{a}/lmu', a, j); B.lmu.append(R(jl, j, 'COMPLETED', f's3m_{a}', 4000))
    for f in glob.glob(f'{T}/P0M/winner_*.txt') + glob.glob(f'{T}/P0M/final/*'): os.remove(f)
    open(T + '/jf_calls.txt', 'w').close(); rc = main(c, B, once=False)
    calls = open(T + '/jf_calls.txt').read().splitlines()
    check('full run: rc 0, job_finish P0M then X1M with COMPLETED', rc == 0 and len(calls) == 2 and f'{T}/P0M' in calls[0] and f'{T}/X1M' in calls[1] and all('--state COMPLETED' in x and '--wake none' in x for x in calls))
    check('BUDGET.txt written with H100-h-eq', 'H100-h-eq' in open(f'{T}/X1M/BUDGET.txt').read())
    shutil.rmtree(T, ignore_errors=True)
    print('SELFTEST', 'FAIL ' + ', '.join(fails) if fails else 'PASS'); return 1 if fails else 0


if __name__ == '__main__':
    if '--selftest' in sys.argv: sys.exit(selftest())
    CFG = json.load(open(sys.argv[1])); sys.exit(main(CFG, Real(CFG)))
