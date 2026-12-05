#!/bin/bash
# par.sh BIN SECS SEED INPUT OUT [engine args]  -- runs 2-line puzzle records 10-way parallel, stdout/stderr -> OUT.out/OUT.err
BIN=$1; SECS=$2; SEED=$3; IN=$4; OUT=$5; shift 5
D=$(mktemp -d); split -l 2 -a 3 $IN $D/p_
printf '#!/bin/sh\n%s %s %s %s < "$1" > "$1.out" 2> "$1.err"\n' "$BIN" "$SECS" "$SEED" "$*" > $D/run.sh; chmod +x $D/run.sh
ls $D/p_* | xargs -P 10 -n 1 $D/run.sh
cat $D/p_*.err > $OUT.err; cat $D/p_*.out > $OUT.out; rm -rf $D
