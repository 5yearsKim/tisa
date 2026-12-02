#!/usr/bin/env bash
set -euo pipefail

checker=$1
example=$2
matmul=$3
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$example" "$matmul" "$(dirname "$example")/instructions.tisa" \
  "$(dirname "$example")/state.tisa" "$work"

"$checker" "$work/dot2.tisa" | grep -Fx 'Verified dot2_sample'

check_failure() {
  local pattern=$1
  shift
  if "$checker" "$@" > "$work/result" 2>&1; then
    echo "Unexpected verification success for $*" >&2
    exit 1
  fi
  if ! grep -E "$pattern" "$work/result"; then
    cat "$work/result" >&2
    exit 1
  fi
}

check_dot2_edit() {
  local pattern=$1
  local edit=$2
  sed "$edit" "$work/dot2.tisa" > "$work/changed.tisa"
  check_failure "$pattern" "$work/changed.tisa"
}

check_dot2_edit 'counterexample at \$acc' '/>> zero(0)/d'
check_dot2_edit ':[0-9]+:[0-9]+: rejected .zero.: instruction violates an ISA precondition' 's/zero(0)/zero(2)/'
check_dot2_edit 'counterexample at \$acc' 's/A\[i,k\]/A[k,i]/'
check_dot2_edit 'counterexample at \$acc \(element offset 4\)' '/>> zero(0)/a\  >> zero(1)'
check_dot2_edit 'tensor index can go out of bounds' 's/in 0\.\.2/in 0..3/'
check_dot2_edit 'unknown TISA instruction' 's/>> zero/>> missing/'
check_dot2_edit 'wrong number of operands' 's/mma(0, 0, 1)/mma(0, 0)/'
check_dot2_edit 'operand 1 is out of range' 's/zero(0)/zero(-1)/'
check_dot2_edit 'missing placement for input' '/input  B/d'
check_dot2_edit 'unknown ISA' 's/on sample/on unknown/'

for shape in M=3,K=5,N=7 M=8,K=4,N=8 M=2,K=0,N=3 M=3,K=5,N=0; do
  "$checker" "$work/matmul.tisa" --shape "$shape" |
    grep -Fx "Verified matmul_tiled for $shape"
done

check_failure 'missing shape parameter' "$work/matmul.tisa"
check_failure 'does not fit' "$work/matmul.tisa" --shape M=8,K=5,N=8

shape=M=3,K=5,N=7
sed -e '/>> zero(c)/d' -e '/>> mma/i\        >> zero(c)' \
  "$work/matmul.tisa" > "$work/changed.tisa"
check_failure 'counterexample at \$host_i32' "$work/changed.tisa" --shape "$shape"

sed 's/clobber a, b, c/clobber a, b/' \
  "$work/matmul.tisa" > "$work/changed.tisa"
check_failure 'counterexample at \$acc' "$work/changed.tisa" --shape "$shape"

sed '/>> store/a\      >> store(c, 63, 1, 1, 1)' \
  "$work/matmul.tisa" > "$work/changed.tisa"
check_failure 'counterexample at \$host_i32 \(element offset 63\)' \
  "$work/changed.tisa" --shape "$shape"
