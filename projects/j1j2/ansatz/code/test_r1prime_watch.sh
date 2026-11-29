#!/bin/bash
# Drives every branch of r1prime_slice_watch.sh and lswo_pdb_watch.sh (the Paderborn watcher) on synthetic input: fake sacct, fake job_finish, fake delta.  usage: test_r1prime_watch.sh
HERE=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d /scratch/a/A.Otaifi/tmp/r1pw.XXXX); mkdir -p $T/bin
cat > $T/bin/sacct <<'EOF'
#!/bin/bash
f=${FAKE_STATE_FILE:?}; [ -s "$f" ] && echo "$(cat $f)"; exit 0
EOF
cat > $T/fin.sh <<'EOF'
#!/bin/bash
echo "FIN $*" >> ${FAKE_FIN_LOG:?}
EOF
chmod +x $T/bin/sacct $T/fin.sh; export PATH=$T/bin:$PATH; fails=0
mk() { rm -rf $T/run; mkdir -p $T/run/round_1; touch $T/run/run_metadata.txt $T/run/round_1/progress.txt; }
run_slice() { # NAME STATE DONEFLAG(1/0) AGE_s EXPECT
  mk; echo "$2" > $T/state; [ "$3" = 1 ] && echo '{"done": true}' > $T/run/cx_r1.json; [ "$3" = 0 ] && echo '{"done": false, "stop": "x"}' > $T/run/cx_r1.json
  [ -n "$4" ] && touch -d "@$(( $(date +%s) - $4 ))" $T/run/run_metadata.txt $T/run/round_1/progress.txt
  : > $T/fin.log; : > $T/delta.md
  FAKE_STATE_FILE=$T/state FAKE_FIN_LOG=$T/fin.log R1_FIN=$T/fin.sh R1_DELTA=$T/delta.md POLL=1 STALL=100 timeout 60 $HERE/r1prime_slice_watch.sh 777 $T/run > /dev/null 2>&1
  got=$(grep -o -- '--state [A-Z]*' $T/fin.log | head -1 | cut -d' ' -f2); lastfin=$(tail -1 $T/fin.log | grep -c -- '--wake none')
  [ "$got" = "$5" ] && [ "$lastfin" = 1 ] && echo "ok   slice $1 -> $got (job_finish last, --wake none)" || { echo "FAIL slice $1: got '$got' expected $5"; fails=$((fails+1)); }
}
run_slice completed COMPLETED 1 "" COMPLETED; run_slice completed_notdone COMPLETED 0 "" FAILED; run_slice failed FAILED "" "" FAILED; run_slice timeout TIMEOUT "" "" TIMEOUT
run_slice cancelled CANCELLED_by_1 "" "" FAILED; run_slice stalled RUNNING "" 500 STALLED
# disappeared: empty sacct output 5 polls
mk; : > $T/state; : > $T/fin.log; FAKE_STATE_FILE=$T/state FAKE_FIN_LOG=$T/fin.log R1_FIN=$T/fin.sh R1_DELTA=$T/delta.md POLL=1 STALL=100 timeout 60 $HERE/r1prime_slice_watch.sh 777 $T/run >/dev/null 2>&1
grep -q -- '--state DISAPPEARED' $T/fin.log && echo "ok   slice disappeared" || { echo "FAIL slice disappeared"; fails=$((fails+1)); }
# step-50 projection: RUNNING job, pool_fit.json with 60 hist rows at 100 s (OK) then 130 s (ABOVE); then job completes
for sec in 100 130; do
  mk; echo RUNNING > $T/state; : > $T/delta.md; : > $T/fin.log; rm -f $T/run/projection_step50.txt
  python3 - $T/run $sec <<'PY'
import json, sys
R, s = sys.argv[1], float(sys.argv[2]); json.dump(dict(spec=dict(fit_sec=165000.0, max_steps=1500), fit=dict(hist=[dict(step=i + 1, sec=(500.0 if i == 0 else s)) for i in range(60)])), open(f'{R}/round_1/pool_fit.json', 'w'))
PY
  ( FAKE_STATE_FILE=$T/state FAKE_FIN_LOG=$T/fin.log R1_FIN=$T/fin.sh R1_DELTA=$T/delta.md POLL=1 STALL=1000 timeout 60 $HERE/r1prime_slice_watch.sh 777 $T/run >/dev/null 2>&1 & ); sleep 4; echo TIMEOUT > $T/state; sleep 3
  grep -q "step-50 projection" $T/run/projection_step50.txt 2>/dev/null && grep -q "\[watcher\]" $T/delta.md && echo "ok   slice step-50 ($sec s/step): $(cut -c40-200 $T/run/projection_step50.txt | head -c 170)" || { echo "FAIL step-50 $sec"; fails=$((fails+1)); }
done
# PDB watcher (lswo_pdb_watch.sh) with R1_SSH hook: the 'remote' command runs locally
cat > $T/ssh.sh <<'EOF'
#!/bin/bash
bash -c "$1"
EOF
chmod +x $T/ssh.sh
run_pdb() { # NAME STATE DONE AGE EXPECT
  mk; echo "$2" > $T/state; [ "$3" = 1 ] && echo '{"done": true}' > $T/run/cx_r1.json; [ -n "$4" ] && touch -d "@$(( $(date +%s) - $4 ))" $T/run/run_metadata.txt $T/run/round_1/progress.txt
  mkdir -p $T/loc; rm -rf $T/loc/*; cp -r $T/run/. $T/loc/ 2>/dev/null; : > $T/fin.log
  ( cd $T; FAKE_STATE_FILE=$T/state FAKE_FIN_LOG=$T/fin.log R1_FIN=$T/fin.sh R1_DELTA=$T/delta.md R1_SSH=$T/ssh.sh R1_REMOTE_PREFIX= R1_REMRUN=$T/run POLL=1 STALL=100 FAILSEC=5 timeout 90 $HERE/lswo_pdb_watch.sh 888 $T/loc > /dev/null 2>&1 )
  got=$(grep -o -- '--state [A-Z]*' $T/fin.log | head -1 | cut -d' ' -f2); lastfin=$(tail -1 $T/fin.log | grep -c -- '--wake none')
  [ "$got" = "$5" ] && [ "$lastfin" = 1 ] && echo "ok   pdb $1 -> $got (job_finish last, --wake none)" || { echo "FAIL pdb $1: got '$got' expected $5"; fails=$((fails+1)); }
}
run_pdb completed COMPLETED 1 "" COMPLETED; run_pdb failed FAILED "" "" FAILED; run_pdb timeout TIMEOUT "" "" TIMEOUT; run_pdb stalled RUNNING "" 500 STALLED
echo "fails=$fails ($T)"; exit $fails
