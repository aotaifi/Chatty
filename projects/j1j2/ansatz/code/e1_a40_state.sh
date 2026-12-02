#!/bin/bash
# aggregate state of the 4 E1 A40 jobs given as args: PENDING if any pending, RUNNING if any running, COMPLETED if all, TIMEOUT if any, else FAILED; NOTFOUND if none known
s=$(sacct -X -n -P -j $(IFS=,; echo "$*") -o State | cut -d' ' -f1 | sed '/^$/d'); [ -z "$s" ] && { echo NOTFOUND; exit 0; }
echo "$s" | grep -qE '^(PENDING|CONFIGURING)' && { echo PENDING; exit 0; }
echo "$s" | grep -qE '^(RUNNING|COMPLETING)' && { echo RUNNING; exit 0; }
echo "$s" | grep -q '^TIMEOUT' && { echo TIMEOUT; exit 0; }
[ "$(echo "$s" | sort -u)" = COMPLETED ] && echo COMPLETED || echo FAILED
