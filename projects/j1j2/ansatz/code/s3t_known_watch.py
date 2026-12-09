#!/usr/bin/env python3
"""s3t_known_watch.py JOBID REMOTE_DIR LOCAL_DIR [--poll 120 --stall 1800 --maxwait 172800 --delta F --job_finish F] [--selftest]: durable watcher of ONE Paderborn job (the T1 known-case job).
Polls sacct over ssh (login4); states: PENDING/RUNNING keep waiting (RUNNING with no file change under REMOTE_DIR for STALL s -> scancel (own job id only) + STALLED); COMPLETED/FAILED/TIMEOUT/CANCELLED/OUT_OF_MEMORY/NODE_FAIL
-> rsync REMOTE_DIR back to LOCAL_DIR, then tools/job_finish.sh --run LOCAL_DIR --job ID --state <state> --wake none; job unknown to sacct 5 polls in a row -> DISAPPEARED; ssh down: keeps polling until MAXWAIT.
Log: LOCAL_DIR/watcher_log.txt; verdict file LOCAL_DIR/watcher_verdict.txt."""
import sys, os, time, subprocess, argparse, tempfile, shutil
E_SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=20 -o HostName=login4'; PATHX = 'export PATH=/opt/software/slurm/25.11.8-1/bin:$PATH;'


def sh(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout); return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, 'timeout'


class Real:
    def __init__(s, a): s.a = a
    def state(s):
        rc, o = sh(f'{E_SSH} paderborn "{PATHX} sacct -X -n -P -j {s.a.jobid} -o State,ElapsedRaw"')
        if rc != 0: return None
        l = [x for x in o.splitlines() if '|' in x]; return l[0].split('|')[0].split()[0] if l else ''
    def newest_age(s):
        rc, o = sh(f'{E_SSH} paderborn "find {s.a.remote} -type f -printf \'%T@\\n\' | sort -n | tail -1"')
        try: return time.time() - float(o.strip().splitlines()[-1])
        except Exception: return None
    def cancel(s): return sh(f'{E_SSH} paderborn "{PATHX} scancel {s.a.jobid}"')[0] == 0
    def fetch(s): return sh(f'rsync -a -e "{E_SSH}" paderborn:{s.a.remote}/ {s.a.local}/', 900)[0] == 0
    def finish(s, state): return sh(f'{s.a.job_finish} --run {s.a.local} --job {s.a.jobid} --state {state} --delta {s.a.delta} --wake none', 3 * 3600)


def main(a, B):
    lg = lambda m: (print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True), open(f'{a.local}/watcher_log.txt', 'a').write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}\n'))
    lg(f'watcher armed pid {os.getpid()} ppid {os.getppid()} job {a.jobid} remote {a.remote} poll {a.poll} stall {a.stall}'); t0 = time.time(); gone = 0
    while True:
        st = B.state()
        if st is None: lg('ssh/VPN unreadable'); 
        elif st == '': gone += 1; lg(f'job unknown to sacct ({gone}/5)')
        else:
            gone = 0
            if st in ('PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING', 'REQUEUED', 'SUSPENDED'):
                if st == 'RUNNING':
                    age = B.newest_age()
                    if age is not None and age > a.stall: lg(f'RUNNING but no file change for {int(age)} s: scancel {a.jobid} ({B.cancel()})'); st = 'STALLED'
            if st not in ('PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING', 'REQUEUED', 'SUSPENDED'):
                final = 'STALLED' if st == 'STALLED' else ('COMPLETED' if st == 'COMPLETED' else 'TIMEOUT' if st == 'TIMEOUT' else 'FAILED')
                lg(f'final sacct state {st}; rsync back {B.fetch()}'); rc, o = B.finish(final); lg(f'job_finish {final} rc={rc} {o.strip()[-300:]}'); open(f'{a.local}/watcher_verdict.txt', 'w').write(f'{final} (sacct {st})\n'); return 0
        if gone >= 5: rc, o = B.finish('DISAPPEARED'); lg(f'job_finish DISAPPEARED rc={rc}'); open(f'{a.local}/watcher_verdict.txt', 'w').write('DISAPPEARED\n'); return 0
        if time.time() - t0 > a.maxwait: lg('MAXWAIT exceeded'); B.finish('STALLED'); open(f'{a.local}/watcher_verdict.txt', 'w').write('STALLED (maxwait)\n'); return 0
        time.sleep(a.poll)


class Fake:
    def __init__(s, a, seq, ages=None): s.a = a; s.seq = list(seq); s.acts = []; s.ages = ages or []
    def state(s): return s.seq.pop(0) if len(s.seq) > 1 else s.seq[0]
    def newest_age(s): return s.ages.pop(0) if s.ages else 0
    def cancel(s): s.acts.append('cancel'); return True
    def fetch(s): s.acts.append('fetch'); return True
    def finish(s, state): s.acts.append(('finish', state)); return 0, 'ok'


def selftest():
    T = tempfile.mkdtemp(prefix='kw_', dir='/dev/shm'); fails = []
    def run(seq, ages=None, **kw):
        a = argparse.Namespace(jobid='1', remote='/r', local=T, poll=0, stall=100, maxwait=kw.get('maxwait', 1e9), delta=T + '/d', job_finish='x'); B = Fake(a, seq, ages); main(a, B); return B.acts
    chk = lambda n, c: (print(('PASS ' if c else 'FAIL ') + n), (not c) and fails.append(n))
    chk('PENDING,RUNNING,COMPLETED -> fetch + finish COMPLETED', run(['PENDING', 'RUNNING', 'COMPLETED']) == ['fetch', ('finish', 'COMPLETED')])
    chk('FAILED -> finish FAILED', run(['RUNNING', 'FAILED'])[-1] == ('finish', 'FAILED'))
    chk('TIMEOUT -> finish TIMEOUT', run(['TIMEOUT'])[-1] == ('finish', 'TIMEOUT'))
    chk('CANCELLED -> finish FAILED', run(['CANCELLED'])[-1] == ('finish', 'FAILED'))
    chk('stall: RUNNING with old files -> cancel + finish STALLED', run(['RUNNING'], ages=[500]) == ['cancel', 'fetch', ('finish', 'STALLED')])
    chk('RUNNING with fresh files keeps waiting then COMPLETED', run(['RUNNING', 'RUNNING', 'COMPLETED'], ages=[5, 5])[-1] == ('finish', 'COMPLETED'))
    chk('disappeared (5 empty polls) -> finish DISAPPEARED', run([''])[-1] == ('finish', 'DISAPPEARED'))
    chk('ssh down forever -> MAXWAIT -> finish STALLED', run([None], maxwait=0)[-1] == ('finish', 'STALLED'))
    shutil.rmtree(T); print('SELFTEST', 'FAIL ' + ', '.join(fails) if fails else 'PASS'); return 1 if fails else 0


if __name__ == '__main__':
    if '--selftest' in sys.argv: sys.exit(selftest())
    ap = argparse.ArgumentParser(); ap.add_argument('jobid'); ap.add_argument('remote'); ap.add_argument('local'); ap.add_argument('--poll', type=float, default=120); ap.add_argument('--stall', type=float, default=1800); ap.add_argument('--maxwait', type=float, default=172800)
    ap.add_argument('--delta', default='/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md'); ap.add_argument('--job_finish', default='/project/theorie/a/A.Otaifi/tools/job_finish.sh'); a = ap.parse_args(); sys.exit(main(a, Real(a)))
