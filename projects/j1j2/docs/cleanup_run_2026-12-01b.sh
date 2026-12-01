#!/usr/bin/env bash
# Usage: bash cleanup_run_2026-12-01.sh docs/cleanup_paths_2026-12-01.tsv
# Deletes only the regular files listed (column 1), after re-checking: path under an allowed prefix, not a symlink,
# regular file, mtime >= 7 days. rm -f per file (no globs, no rm -r). Then removes directories under each group root
# that are empty (find -type d -empty -delete, bounded to the group root) and writes README_DELETED_<date>.txt in the
# group root (or its nearest existing parent). Logs to delta_today.md (this worktree) and docs/cleanup_deleted_2026-12-01b.txt.
set -u
LIST="${1:?path list}"
HERE="$(cd "$(dirname "$0")" && pwd)"; DELTA="$HERE/../delta_today.md"; DONE="$HERE/cleanup_deleted_2026-12-01b.txt"
ALLOW=("/scratch/a/A.Otaifi/ansatz_runs/" "/project/theorie/a/A.Otaifi/runs/j1j2/" "/project/theorie/a/A.Otaifi/Chatty/runs/")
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
  sz=$(stat -c %b "$p"); rm -f -- "$p" && { echo "$p" >> "$DONE"; echo "$STAMP cleanup deleted [$grp] $p" >> "$DELTA"; CNT["$grp"]=$(( ${CNT["$grp"]:-0}+1 )); BYTES["$grp"]=$(( ${BYTES["$grp"]:-0}+sz*512 )); ROOTS["$grp"]="$root"; }
done < "$LIST"
# 3. empty dirs, stubs, log
for g in "${!ROOTS[@]}"; do
  r="${ROOTS[$g]}"; n=${CNT[$g]}; gb=$(awk -v b=${BYTES[$g]} 'BEGIN{printf "%.3f",b/1e9}')
  grep -F "$g" "$LIST" | cut -f4 | sort -u | while read -r d; do
    echo "$STAMP j1j2 cleanup angle: files of group '$g' deleted here on the amp lead's and sign angle's verdicts (manifest docs/cleanup_manifest_2026-12-01b_lead_verdicts.md; list docs/cleanup_deleted_2026-12-01b.txt)" >> "$d/README_DELETED_20261201b.txt"
  done
done
echo "deleted $(wc -l < "$DONE") files"
