#!/usr/bin/env bash
# Usage: bash cleanup_run_2026-12-01.sh docs/cleanup_paths_2026-12-01.tsv
# Deletes only the regular files listed (column 1), after re-checking: path under an allowed prefix, not a symlink,
# regular file, mtime >= 7 days. rm -f per file (no globs, no rm -r). Then removes directories under each group root
# that are empty (find -type d -empty -delete, bounded to the group root) and writes README_DELETED_<date>.txt in the
# group root (or its nearest existing parent). Logs to delta_today.md (this worktree) and docs/cleanup_deleted_2026-12-01.txt.
set -u
LIST="${1:?path list}"
HERE="$(cd "$(dirname "$0")" && pwd)"; DELTA="$HERE/../delta_today.md"; DONE="$HERE/cleanup_deleted_2026-12-01.txt"
ALLOW=("/scratch/a/A.Otaifi/ansatz_runs/" "/project/theorie/a/A.Otaifi/runs/j1j2/")
NOW=$(date +%s); STAMP=$(date '+%Y-%m-%d %H:%M')
# 1. validate everything before deleting anything
bad=0
while IFS=$'\t' read -r p conf grp root; do
  ok=0; for a in "${ALLOW[@]}"; do [[ "$p" == "$a"* ]] && ok=1; done
  case "$p" in *..*|*"*"*|*"?"*) ok=0;; esac
  [ $ok = 1 ] || { echo "ABORT outside allowed prefix: $p"; bad=1; continue; }
  if [ -L "$p" ]; then   # only links inside the copied python env (G1) are allowed
    t=$(readlink "$p"); case "$root" in */sign_r0/env/ed6x6/ls_env) ;; *) echo "ABORT symlink: $p"; bad=1; continue;; esac
    continue   # rm -f unlinks the link itself and never follows it, so the target does not matter
  fi
  [ -f "$p" ] || { echo "MISSING (skipped): $p"; continue; }
  m=$(stat -c %Y "$p"); [ $(( (NOW-m)/86400 )) -ge 7 ] || { echo "ABORT younger than 7 d: $p"; bad=1; }
done < "$LIST"
[ $bad = 0 ] || { echo "validation failed, nothing deleted"; exit 1; }
# 2. delete
: > "$DONE"; declare -A CNT BYTES ROOTS
while IFS=$'\t' read -r p conf grp root; do
  [ -f "$p" ] || [ -L "$p" ] || continue
  sz=$(stat -c %b "$p"); rm -f -- "$p" && { echo "$p" >> "$DONE"; CNT["$grp"]=$(( ${CNT["$grp"]:-0}+1 )); BYTES["$grp"]=$(( ${BYTES["$grp"]:-0}+sz*512 )); ROOTS["$grp"]="$root"; }
done < "$LIST"
# 3. empty dirs, stubs, log
for g in "${!ROOTS[@]}"; do
  r="${ROOTS[$g]}"; n=${CNT[$g]}; gb=$(awk -v b=${BYTES[$g]} 'BEGIN{printf "%.3f",b/1e9}')
  [ -d "$r" ] && find "$r" -depth -type d -empty -delete 2>/dev/null
  s="$r"; while [ ! -d "$s" ]; do s="$(dirname "$s")"; done
  echo "$STAMP j1j2 cleanup angle (2026-12-01): deleted $n files, $gb GB, group '$g' under $r (manifest docs/cleanup_manifest_2026-12-01_amp_cleanup.md; per-file list docs/cleanup_deleted_2026-12-01.txt)" > "$s/README_DELETED_20261201.txt"
  if [ "$n" -le 100 ]; then
    grep -F "$r/" "$DONE" | while read -r f; do echo "$STAMP cleanup deleted [$g] $f" >> "$DELTA"; done
  else
    echo "$STAMP cleanup deleted [$g] all $n files under $r ($gb GB); per-file list docs/cleanup_deleted_2026-12-01.txt" >> "$DELTA"
  fi
done
echo "deleted $(wc -l < "$DONE") files"
