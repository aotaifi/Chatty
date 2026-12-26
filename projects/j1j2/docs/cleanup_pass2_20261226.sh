#!/bin/bash
# Deletes the go / go_young rows of docs/cleanup_pass2_20261226.tsv (j1j2 amp-lead, storage pass 2).
# Usage: bash docs/cleanup_pass2_20261226.sh docs/cleanup_pass2_20261226_go.txt [--apply] [--only go|go_young]
# Default is a DRY RUN: lists what would go and the GiB (du blocks). --apply deletes.
# Each line of the list: a file -> rm -f; a directory -> rm -f of its table files only
# (*.npy *.npz *.h5 *.pkl *.pt *.msgpack, plus everything under numba_cache* dirs), json/logs/md stay;
# then rmdir of emptied subdirectories and a README_DELETED stub in the directory. Lines starting with # are skipped
# (the '# --- go' / '# --- go_young' headers select the section for --only).
set -u
L=${1:?path list}; shift
APPLY=0; ONLY=all
while [ $# -gt 0 ]; do case "$1" in --apply) APPLY=1;; --only) ONLY=$2; shift;; *) echo "unknown arg $1"; exit 2;; esac; shift; done
ROOTS='^(/scratch/a/A\.Otaifi/(exact_tables_6x6|onestep_target_data|fngrad_data|ampstep_6x6_data|imitation6_data|wsloop_8x8_data|reachable_share|ansatz_runs/consol_6x6)/.+|/scratch/a/A\.Otaifi/(onestep_target_data|fngrad_data|ampstep_6x6_data)|/project/theorie/a/A\.Otaifi/runs/j1j2/(consol_6x6/moments4/data|speed/grade6/cache|speed/pool_mixed/stage2/targets_mixed))$'
MANI='Chatty/organize/projects/j1j2/docs/cleanup_pass2_20261226.tsv'
# select lines
SEL=$(awk -v only="$ONLY" '/^# --- /{sec=$3; next} /^#/||/^$/{next} {if (only=="all" || only==sec) print}' "$L")
[ -n "$SEL" ] || { echo "nothing selected"; exit 1; }
# 1. every path inside the listed roots, no '..'
while read -r p; do
  [[ "$p" =~ $ROOTS ]] && [[ "$p" != *..* ]] || { echo "ABORT: $p outside the listed roots"; exit 1; }
done <<< "$SEL"
# 2. no job of this account works in or names a listed tree
Q=$(squeue -u "$USER" -h -o "%Z %o %j" 2>/dev/null)
while read -r p; do
  base=${p%/}; key=$(basename "$base")
  if grep -qF -- "$base" <<< "$Q"; then echo "ABORT: a queued/running job uses $base"; exit 1; fi
done <<< "$SEL"
for k in exact_tables_6x6 onestep_target imitation6 wsloop_8x8 reachable_share consol_6x6 ampstep fngrad moments4 grade6 pool_mixed; do
  grep -qF -- "$k" <<< "$Q" && { echo "ABORT: a job names campaign $k"; exit 1; }
done
is_table() { case "$1" in *.npy|*.npz|*.h5|*.pkl|*.pt|*.msgpack|*/numba_cache*/*) return 0;; *) return 1;; esac; }
tot=0
while read -r p; do
  if [ -f "$p" ]; then
    b=$(du -B1 -- "$p" | cut -f1); tot=$((tot+b))
    printf '%s %8.2f GiB  %s\n' "$([ $APPLY = 1 ] && echo DEL || echo dry)" "$(echo "$b/2^30" | bc -l)" "$p"
    [ $APPLY = 1 ] && rm -f -- "$p"
  elif [ -d "$p" ]; then
    b=0; n=0
    while IFS= read -r -d '' f; do
      if is_table "$f"; then fb=$(stat -c '%b*%B' -- "$f"); b=$((b + fb)); n=$((n+1)); [ $APPLY = 1 ] && rm -f -- "$f"; fi
    done < <(find "$p" -type f -print0)
    tot=$((tot+b))
    printf '%s %8.2f GiB  %s (%d table files)\n' "$([ $APPLY = 1 ] && echo DEL || echo dry)" "$(echo "$b/2^30" | bc -l)" "$p" "$n"
    if [ $APPLY = 1 ] && [ $n -gt 0 ]; then
      find "$p" -mindepth 1 -depth -type d -empty -exec rmdir {} \;
      if [ -d "$p" ]; then
        printf 'Deleted %s: table files (*.npy/*.npz/*.h5/*.pkl/*.pt/*.msgpack, numba caches), %d files (j1j2 amp-lead, storage pass 2). Manifest: %s\n' "$(date +%F)" "$n" "$MANI" > "$p/README_DELETED"
      else
        mkdir -p "$p" && printf 'Deleted %s (j1j2 amp-lead, storage pass 2). Manifest: %s\n' "$(date +%F)" "$MANI" > "$p/README_DELETED"
      fi
    fi
  else
    echo "skip (absent) $p"
  fi
done <<< "$SEL"
printf 'TOTAL %s %.2f GiB (du blocks), selection=%s\n' "$([ $APPLY = 1 ] && echo deleted || echo 'would free')" "$(echo "$tot/2^30" | bc -l)" "$ONLY"
if [ $APPLY = 1 ]; then
  echo "- $(date '+%Y-%m-%d %H:%M') amp-lead: storage pass 2 cleanup run ($ONLY rows, $(printf '%.1f' "$(echo "$tot/2^30" | bc -l)") GiB, manifest docs/cleanup_pass2_20261226.tsv)" >> "$(dirname "$0")/../delta_today.md"
fi
