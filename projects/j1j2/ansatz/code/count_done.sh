#!/bin/bash
# count_done.sh GRADE_DONE_FILE N: exit 0 iff the file has exactly N 'HL_DONE ... rc=0' lines (one per chain); prints the count (GATE helper)
n=$(grep -c "HL_DONE name=.* rc=0 " "$1" 2>/dev/null); echo "grade_done rc=0 count: $n of $2 ($1)"; [ "$n" -eq "$2" ]
