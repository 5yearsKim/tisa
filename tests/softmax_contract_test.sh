#!/usr/bin/env bash
set -euo pipefail
checker=$1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$2" "$work/goal.tisa"

cat > "$work/isa.tisa" <<'TISA'
isa row_unit {
  state { x: i32[24] y: i8[24] }
  instruction fill(index: u16, value: u16) {
    requires index < 24 && value <= 127
    reads none
    writes $y[index : index + 1]
    ensures $y'[index : index + 1] = scalar(value)
  }
}
TISA

check_fill() {
  local rows=$1 cols=$2 units=$3 value=$4 expected=$5
  cat > "$work/schedule.tisa" <<TISA
import isa row_unit from "isa.tisa"
import goal softmax_q7 from "goal.tisa"

schedule fill_weights implements softmax_q7 {
  input logits in \$x
  output weights in \$y
  for i in 0..R {
    for j in 0..N {
      >> fill(i*N+j, $value)
    }
  }
}
TISA
  if "$checker" "$work/schedule.tisa" --shape "R=$rows,N=$cols,D=$units" > "$work/result" 2>&1; then
    test "$expected" = verified
  else
    cat "$work/result"
    test "$expected" = rejected
    grep -F 'softmax accuracy counterexample' "$work/result"
  fi
}
# Every singleton has ideal weight 127. Both endpoints of the tolerance count.
check_fill 2 1 1 126 verified
check_fill 2 1 1 127 verified
check_fill 2 1 1 125 rejected

# Eight arbitrary int32 logits scaled by 2^-40 are nearly equal. Both
# schedules meet the one-count contract for all inputs, across three rows.
check_fill 3 8 1099511627776 15 verified
check_fill 3 8 1099511627776 16 verified
check_fill 3 8 1099511627776 14 rejected
# Equal output weights cannot implement unscaled softmax for arbitrary logits.
check_fill 1 2 1 63 rejected
