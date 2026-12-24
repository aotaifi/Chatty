#!/bin/bash
# Deletes the High/Medium rows of docs/cleanup_manifest_2026-12-24_amp.md (consol_6x6, 13.5 GB). Usage: bash docs/cleanup_run_2026-12-24_amp.sh docs/cleanup_paths_2026-12-24_amp.txt
set -u; L=${1:?path list}
while read -r p; do case "$p" in /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/?*) ;; *) echo "ABORT: $p outside consol_6x6"; exit 1;; esac; done < "$L"
squeue -u "$USER" -h -o "%Z %o" | grep -q consol_6x6 && { echo "ABORT: a job uses consol_6x6"; exit 1; }
while read -r p; do
  [ -d "$p" ] || continue
  find "$p" -type f -delete; find "$p" -mindepth 1 -type d -empty -delete
  printf 'Deleted %s (j1j2 amp-lead quota cleanup). Manifest: Chatty/organize/projects/j1j2/docs/cleanup_manifest_2026-12-24_amp.md\n' "$(date +%F)" > "$p/README_DELETED"
done < "$L"
echo "- $(date '+%Y-%m-%d %H:%M') amp-lead: consol_6x6 cleanup run (13.5 GB, 7 folders, manifest docs/cleanup_manifest_2026-12-24_amp.md)" >> "$(dirname "$0")/../delta_today.md"
