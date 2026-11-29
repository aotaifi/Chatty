#!/bin/bash
# Durable watcher for the R1' slice copy.  usage: r1prime_slice_watch.sh JOBID RUNDIR   (env STALL s, POLL s; test hooks R1_SACCT, R1_FIN, R1_DELTA)
# Fires on COMPLETED (cx_r1.json "done": true, no "stop"), FAILED/CANCELLED/NODE_FAIL/OOM, TIMEOUT, DISAPPEARED (5 polls with no sacct row),
# STALLED (RUNNING and the newest of round_1/progress.txt, run_metadata.txt older than STALL s; progress lines come every 10 steps = ~1000 s at 98.7 s/step, ~2200 s if the sibling slice is busy;
# theta checkpoints every 150 steps; STALL 5400 s = 2.4x the busy interval).  Also: once pool_fit.json holds >= 50 steps, writes RUN/projection_step50.txt and one '[watcher]' line in delta (not a VERDICT).
# Last step: job_finish.sh --wake none (VERDICT line in delta_today.md).
JOB=$1; RUN=$2; STALL=${STALL:-5400}; POLL=${POLL:-120}
FIN=${R1_FIN:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}
DELTA=${R1_DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}
SACCT=${R1_SACCT:-sacct}
miss=0; proj=0
while true; do
  st=$($SACCT -j "$JOB" -X -n -P -o State 2>/dev/null | head -1 | sed 's/ .*//')
  now=$(date +%s)
  if [ -z "$st" ]; then miss=$((miss+1)); [ $miss -ge 5 ] && { state=DISAPPEARED; break; }
  else miss=0
    case "$st" in
      COMPLETED) if grep -q '"done": true' "$RUN/cx_r1.json" 2>/dev/null && ! grep -q '"stop"' "$RUN/cx_r1.json"; then state=COMPLETED; else state=FAILED; fi; break;;
      FAILED|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL) state=FAILED; break;;
      TIMEOUT) state=TIMEOUT; break;;
      RUNNING)
        ref=$(stat -c %Y "$RUN/round_1/progress.txt" "$RUN/run_metadata.txt" 2>/dev/null | sort -n | tail -1)
        [ -n "$ref" ] && [ $((now-ref)) -gt "$STALL" ] && { state=STALLED; break; }
        if [ $proj -eq 0 ] && [ -s "$RUN/round_1/pool_fit.json" ]; then
          out=$(python3 - "$RUN" <<'PY' 2>/dev/null
import json, sys, numpy as np
R = sys.argv[1]; d = json.load(open(f'{R}/round_1/pool_fit.json')); h = d.get('fit', {}).get('hist', [])
if len(h) < 50: sys.exit(1)
m = float(np.median([x['sec'] for x in h[1:50]])); fs = d['spec']['fit_sec']; ms = d['spec']['max_steps']
tot = m * ms; ok = tot <= fs
print(f"step-50 projection (slice): median {m:.1f} s/step over steps 2..50 (step 1 = compile excluded) -> {ms} steps = {tot/3600:.1f} h vs fit_sec {fs/3600:.1f} h (wall 48 h): "
      + ('OK, finishes inside fit_sec' if ok else f'ABOVE fit_sec: the loop stops at ~step {int(fs/m)}, done=false; lead decides (Paderborn copy / cut)'))
PY
)
          if [ -n "$out" ]; then proj=1; echo "$out" > "$RUN/projection_step50.txt"; echo "$(date '+%Y-%m-%d %H:%M') [watcher] R1' slice job $JOB $out" >> "$DELTA"; fi
        fi;;
    esac
  fi
  sleep "$POLL"
done
echo "$state $(date -Is)" > "$RUN/watcher_verdict.txt"
exec "$FIN" --run "$RUN" --job "$JOB" --state "$state" --delta "$DELTA" --wake none
