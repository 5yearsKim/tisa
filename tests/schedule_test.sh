#!/usr/bin/env bash
set -euo pipefail

checker=$1
example=$2
matmul=$3
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$example" "$matmul" "$4" "$5" "$(dirname "$example")/instructions.tisa" \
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
sed 's/isa sample with state/isa second with state/' "$work/instructions.tisa" > "$work/second.tisa"
sed '1a import isa second from "second.tisa"' "$work/dot2.tisa" > "$work/ambiguous.tisa"
check_failure 'ambiguous schedule ISA' "$work/ambiguous.tisa"
sed 's/implements dot2 {/implements dot2 uses second {/' "$work/ambiguous.tisa" > "$work/changed.tisa"
"$checker" "$work/changed.tisa" | grep -Fx 'Verified dot2_sample'
sed 's/implements dot2 {/implements dot2 on sample {/' "$work/dot2.tisa" > "$work/changed.tisa"
"$checker" "$work/changed.tisa" | grep -Fx 'Verified dot2_sample'
check_dot2_edit 'unknown ISA' 's/implements dot2 {/implements dot2 uses unknown {/'
sed 's/implements dot2 {/implements dot2 uses sample {/' "$work/dot2.tisa" > "$work/changed.tisa"
"$checker" "$work/changed.tisa" | grep -Fx 'Verified dot2_sample'
sed 's/import isa sample/import isa other/' "$work/dot2.tisa" > "$work/changed.tisa"
check_failure "ISA file declares 'sample', expected 'other'" "$work/changed.tisa"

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

sed 's/may_overwrite a, b, c/may_overwrite a, b/' \
  "$work/matmul.tisa" > "$work/changed.tisa"
check_failure 'counterexample at \$acc' "$work/changed.tisa" --shape "$shape"

sed '/>> store/a\      >> store(c, 63, 1, 1, 1)' \
  "$work/matmul.tisa" > "$work/changed.tisa"
check_failure 'counterexample at \$host_i32 \(element offset 63\)' \
  "$work/changed.tisa" --shape "$shape"

profile="$work/hardware.tisa"
cost_matmul() {
  "$checker" "$work/matmul.tisa" --shape "$1" --hardware "${2:-$profile}"
}
cost_matmul M=2,K=2,N=2 > "$work/full_cost"
grep -Fx 'Estimated cycles on sample_v1: 231' "$work/full_cost"
grep -Fx '  load: 2 calls, 164 cycles' "$work/full_cost"
grep -Fx '  store: 1 call, 62 cycles' "$work/full_cost"
cost_matmul M=1,K=1,N=1 | grep -Fx 'Estimated cycles on sample_v1: 118'
cost_matmul M=2,K=0,N=2 | grep -Fx 'Estimated cycles on sample_v1: 63'
cost_matmul M=3,K=5,N=0 | grep -Fx 'Estimated cycles on sample_v1: 0'

variant="$work/other.tisa"
sed 's/per_row/contiguous/' "$profile" > "$variant"
cost_matmul M=2,K=2,N=2 "$variant" | grep -Fx 'Estimated cycles on sample_v1: 118'
cost_matmul M=2,K=2,N=3 "$variant" | grep -Fx 'Estimated cycles on sample_v1: 380'
sed 's/16 B\/cycle/1 B\/cycle/' "$profile" > "$variant"
cost_matmul M=1,K=1,N=1 "$variant" | grep -Fx 'Estimated cycles on sample_v1: 121'

# Even a 1x1 load writes a full padded tile to the scratchpad (2 rows each).
sed 's/capacity = 8 B/capacity = 8 B read_latency = 0 cycles write_latency = 2 cycles bandwidth = 1 B\/cycle/' "$profile" > "$variant"
cost_matmul M=1,K=1,N=1 "$variant" | grep -Fx 'Estimated cycles on sample_v1: 134'
sed '/unit clear/i\  cost load = 7 cycles' "$profile" > "$variant"
cost_matmul M=2,K=2,N=2 "$variant" | grep -Fx 'Estimated cycles on sample_v1: 81'

sed 's/1 KiB/320 B/' "$profile" > "$variant"
cost_matmul M=2,K=2,N=2 "$variant" | grep -Fx 'Estimated cycles on sample_v1: 231'
sed 's/1 KiB/319 B/' "$profile" > "$variant"
check_failure 'dram needs 320 B but capacity is 319 B' "$work/dot2.tisa" --hardware "$variant"
sed 's/8 B/7 B/' "$profile" > "$variant"
check_failure 'scratchpad needs 8 B but capacity is 7 B' "$work/dot2.tisa" --hardware "$variant"
sed '/unit mac/d' "$profile" > "$variant"
check_failure 'cannot infer timing for mma' "$work/dot2.tisa" --hardware "$variant"
sed '/map \$spad/d' "$profile" > "$variant"
check_failure 'missing memory mapping' "$work/dot2.tisa" --hardware "$variant"
sed 's/16 B\/cycle/0 B\/cycle/' "$profile" > "$variant"
check_failure 'bandwidth must be positive' "$work/dot2.tisa" --hardware "$variant"
sed 's/instructions.tisa/state.tisa/' "$profile" > "$variant"
check_failure "model the schedule's imported ISA" "$work/dot2.tisa" --hardware "$variant"

bounded="$work/matmul_bounded.tisa"
shape=M=2,K=2,N=2
"$checker" "$bounded" --shape "$shape" | grep -Fx 'Objective (minimize cycles): 231'
check_failure 'requires failed: K > 0' "$bounded" --shape M=2,K=0,N=2 --hardware "$profile"
check_failure 'requires failed: M <= 2' "$bounded" --shape M=3,K=2,N=2 --hardware "$profile"
sed -e '/minimize cycles/d' -e '/on sample_v1/d' -e '1cimport isa sample from "instructions.tisa"' "$bounded" > "$work/changed.tisa"
check_failure 'cycles requires a goal hardware target or --hardware' "$work/changed.tisa" --shape "$shape"
sed -e '/constraint cycles/d' -e '/on sample_v1/d' -e '1cimport isa sample from "instructions.tisa"' "$bounded" > "$work/changed.tisa"
check_failure 'cycles requires a goal hardware target or --hardware' "$work/changed.tisa" --shape "$shape"
sed -e '/minimize cycles/d' -e '/constraint cycles/d' "$bounded" > "$work/changed.tisa"
"$checker" "$work/changed.tisa" --shape "$shape" | grep -Fx "Verified matmul_one_tile for $shape"
sed 's/cycles <= 300/cycles <= 230/' "$bounded" > "$work/changed.tisa"
check_failure 'constraint on sample_v1 failed: cycles <= 230 .*actual 231' "$work/changed.tisa" --shape "$shape" --hardware "$profile"
sed 's/300/225 + M * K + N/' "$bounded" > "$work/changed.tisa"
"$checker" "$work/changed.tisa" --shape "$shape" --hardware "$profile" | grep -Fx 'Objective (minimize cycles): 231'
sed 's/constraint cycles/constraint energy/' "$bounded" > "$work/changed.tisa"
check_failure "unknown schedule metric 'energy'" "$work/changed.tisa" --shape "$shape" --hardware "$profile"
sed 's/requires K > 0/requires cycles > 0/' "$bounded" > "$work/changed.tisa"
check_failure "unknown shape parameter 'cycles'" "$work/changed.tisa" --shape "$shape" --hardware "$profile"
sed '/minimize cycles/a\  minimize cycles' "$bounded" > "$work/changed.tisa"
check_failure 'only one objective' "$work/changed.tisa" --shape "$shape" --hardware "$profile"

# Optimize a verified schedule and check the generated TISA from another directory.
shape=M=2,K=2,N=4
check_failure 'require a goal hardware target or --hardware' "$work/dot2.tisa" --suggest
sed 's/on sample_v1/on absent/' "$bounded" > "$work/changed.tisa"
check_failure "unknown hardware 'absent'" "$work/changed.tisa" --shape "$shape"
sed 's/sample_v1/wrong/g' "$bounded" > "$work/changed.tisa"
check_failure "hardware file declares 'sample_v1', expected 'wrong'" "$work/changed.tisa" --shape "$shape"
"$checker" "$work/matmul.tisa" --shape "$shape" --suggest > "$work/suggestion"
grep -Fx 'Estimated cycles on sample_v1: 462 -> 380' "$work/suggestion"
grep -F 'Hoist load before loop n' "$work/suggestion"
grep -E '^\+ *>> load\(a,' "$work/suggestion"
mkdir "$work/optimized"
"$checker" "$work/matmul.tisa" --shape "$shape" --optimize \
  > "$work/optimized/matmul.tisa"
"$checker" "$work/optimized/matmul.tisa" --shape "$shape" |
  grep -Fx '  load: 3 calls, 246 cycles'
check_failure 'requires failed: K == 2' "$work/optimized/matmul.tisa" \
  --shape M=2,K=4,N=4 --hardware "$profile"

# A valid implementation can start above the goal budget.
sed '/on sample_v1/s/ {$/ constraint cycles <= 400 {/' "$work/matmul.tisa" > "$work/changed.tisa"
check_failure 'constraint .*failed.*actual 462' "$work/changed.tisa" --shape "$shape" --hardware "$profile"
"$checker" "$work/changed.tisa" --shape "$shape" --hardware "$profile" --suggest |
  grep -Fx 'Estimated cycles on sample_v1: 462 -> 380'

# These loops have differing A loads, no iterations, or a write that kills reuse.
for dimensions in M=2,K=4,N=4 M=2,K=2,N=0; do
  "$checker" "$work/matmul.tisa" --shape "$dimensions" --hardware "$profile" --suggest |
    grep -Fx 'No cheaper verified rewrite found'
done
sed '/>> zero(c)/a\      >> load(a, base(B) + n, N, 2, cols)' "$work/matmul.tisa" > "$work/changed.tisa"
"$checker" "$work/changed.tisa" --shape "$shape" --hardware "$profile" --suggest |
  grep -Fx 'No cheaper verified rewrite found'

# Register several schedules, select with a fresh index, and reuse evaluations.
matrix="$work/matmul_selection.tisa"
cp "$6" "$matrix"
catalog="$work/build/schedules.json"
"$checker" --index "$catalog" "$matrix" | grep -Fx 'Indexed 2 schedules'
select_matmul() {
  "$checker" --index "$catalog" --select matmul --shape M=2,K=2,N=4 \
    > "$work/winner" 2> "$work/selection" ||
    { cat "$work/selection" >&2; return 1; }
}
select_matmul
grep -F '#matmul_reuse_a (380 cycles)' "$work/winner"
grep -F 'Proofs computed: 2, reused: 0. Costs computed: 2, reused: 0' "$work/selection"
grep -F '"cycles": 380' "$catalog"
grep -F '"cycles": 462' "$catalog"
test "$(cat "$work/winner")" = "Selected $matrix#matmul_reuse_a (380 cycles)"

# A failing budget can be changed without discarding either evaluation.
sed -i 's/cycles <= 500/cycles <= 379/' "$matrix"
if select_matmul; then
  echo 'Unexpected selection under a 379-cycle budget' >&2
  exit 1
fi
grep -F 'No eligible verified schedule' "$work/selection"
grep -F 'Proofs computed: 0, reused: 2. Costs computed: 0, reused: 2' "$work/selection"
sed -i 's/cycles <= 379/cycles <= 500/' "$matrix"
select_matmul
grep -F 'Proofs computed: 0, reused: 2. Costs computed: 0, reused: 2' "$work/selection"

# Updated timing keeps the proofs and updates both cycle estimates.
sed -i 's/read_latency = 40/read_latency = 41/' "$profile"
select_matmul
grep -F '#matmul_reuse_a (386 cycles)' "$work/winner"
grep -F 'Proofs computed: 0, reused: 2. Costs computed: 2, reused: 0' "$work/selection"

# Switching the goal target reuses proofs and evaluates the new target.
sed -e 's/sample_v1/sample_v2/g' -e 's/read_latency = 41/read_latency = 42/' "$profile" > "$work/v2.tisa"
sed -i -e 's/sample_v1/sample_v2/g' -e 's/"hardware.tisa"/"v2.tisa"/' "$matrix"
select_matmul
grep -F '#matmul_reuse_a (392 cycles)' "$work/winner"
grep -F 'Proofs computed: 0, reused: 2. Costs computed: 2, reused: 0' "$work/selection"
# Selection reports the cost on the override profile.
"$checker" --index "$catalog" --select matmul --shape M=2,K=2,N=4 --hardware "$profile" |
  grep -Fx "Selected $matrix#matmul_reuse_a (386 cycles)"
sed -i -e 's/sample_v2/sample_v1/g' -e 's/"v2.tisa"/"hardware.tisa"/' "$matrix"

# Modified transitive ISA source invalidates the proof and expense estimates.
printf '\n' >> "$work/state.tisa"
select_matmul
grep -F 'Proofs computed: 2, reused: 0. Costs computed: 2, reused: 0' "$work/selection"
sed -i '$d' "$work/state.tisa"
sed -i 's/read_latency = 41/read_latency = 40/' "$profile"

# Both implementations can import the same goal from a different module.
mkdir "$work/specs"
sed '/^schedule /,$d; s@"hardware.tisa"@"../hardware.tisa"@; s/cycles <= 500/cycles <= 900/' "$matrix" > "$work/specs/goal.tisa"
{
  echo 'import goal matmul from "specs/goal.tisa"'
  sed '/^import hardware/d; /^goal /,/^schedule /{ /^schedule /!d; }' "$matrix"
} > "$work/strategies.tisa"
"$checker" --index "$catalog" "$work/strategies.tisa" | grep -Fx 'Indexed 2 schedules'
select_matmul
grep -F '#matmul_reuse_a (380 cycles)' "$work/winner"
"$checker" --index "$catalog" --select "$work/specs/goal.tisa#matmul" --shape M=2,K=4,N=4 \
  > "$work/winner" 2> "$work/selection"
grep -F '#matmul_tiled (798 cycles)' "$work/winner"
grep -F 'requires failed: K == 2' "$work/selection"
sed -i '/^schedule matmul_reuse_a/,$d' "$work/strategies.tisa"
"$checker" --index "$catalog" "$work/strategies.tisa" | grep -Fx 'Indexed 1 schedules'
select_matmul
grep -F '#matmul_tiled (462 cycles)' "$work/winner"

"$checker" "$work/strategies.tisa" --shape M=2,K=2,N=4 |
  grep -Fx 'Estimated cycles on sample_v1: 462'
"$checker" "$work/strategies.tisa" --shape M=2,K=2,N=4 --optimize > "$work/optimized/imported.tisa"
"$checker" "$work/optimized/imported.tisa" --shape M=2,K=2,N=4 |
  grep -Fx 'Estimated cycles on sample_v1: 380'

# A schedule can name another ISA, but that implementation cannot run on sample_v1.
sed -e '1i import isa second from "second.tisa"' \
    -e 's/implements matmul {/implements matmul uses second {/' "$work/strategies.tisa" > "$work/incompatible.tisa"
"$checker" --index "$catalog" "$work/incompatible.tisa" | grep -Fx 'Indexed 1 schedules'
check_failure 'ISA differs from the hardware profile' --index "$catalog" --select matmul --shape M=2,K=2,N=4

# Transfer inference follows the ISA equation even when the instruction is renamed.
sed -i 's/instruction load(/instruction fetch(/' "$work/instructions.tisa"
sed -i 's/>> load(/>> fetch(/' "$work/matmul.tisa"
cost_matmul M=2,K=2,N=2 | grep -Fx '  fetch: 2 calls, 164 cycles'

"$checker" "$work/matmul.tisa" --shape "$shape" --hardware "$profile" --suggest |
  grep -F 'Hoist fetch before loop n'

# Both timings follow the equations, including after renaming the instructions.
sed -i -e 's/instruction zero(/instruction reset_tile(/' -e 's/instruction mma(/instruction multiply(/' "$work/instructions.tisa"
sed -i -e 's/>> zero(/>> reset_tile(/' -e 's/>> mma(/>> multiply(/' "$work/dot2.tisa"
sed -e 's/4 i32\/cycle/3 i32\/cycle/' -e 's/2 MAC\/cycle/3 MAC\/cycle/' "$profile" > "$variant"
"$checker" "$work/dot2.tisa" --hardware "$variant" > "$work/compute_cost"
grep -Fx '  reset_tile: 1 call, 2 cycles' "$work/compute_cost"
grep -Fx '  multiply: 1 call, 3 cycles' "$work/compute_cost"
sed 's/2 MAC/0 MAC/' "$profile" > "$variant"
check_failure 'throughput must be positive' "$work/dot2.tisa" --hardware "$variant"

# Export the fixed kernel for the original shape with both reduction tiles.
gemmini_src=$(dirname "$(dirname "$7")")
mkdir "$work/gemmini"
cp -RL "$gemmini_src"/{isa,hardware,schedules} "$work/gemmini"
cp -RL "$gemmini_src/../goals" "$work"
gemmini_matmul="$work/gemmini/schedules/matmul"
gemmini_add="$work/gemmini/schedules/matmul_add"
gemmini="$gemmini_matmul/matmul_schedule.tisa"
"$checker" "$gemmini" --shape M=4,K=4,N=2 --emit-kernel gemmini > "$work/kernel.S"
test "$(grep -c '  # matmul_compute_' "$work/kernel.S")" -eq 4
grep -Fx '  addi t0, a0, 8' "$work/kernel.S"
grep -Fx '  addi t0, a1, 4' "$work/kernel.S"
check_failure 'assembly export requires the Gemmini ISA' "$example" --emit-gemmini-asm

# The looper does two 2x2 products and loads six DRAM rows. Check that
# changing the hardware specification changes the estimate without benchmarks.
hw="$work/gemmini/hardware"
grouped="$gemmini_matmul/matmul_grouped.tisa"
grouped_cycles() {
  "$checker" --index "$work/resource-index.json" --select matmul \
    --shape M=4,K=2,N=2 --hardware "$1" "$grouped" 2> "$work/resource.log" |
    sed -n 's/^Selected .* (\([0-9]*\) cycles)$/\1/p'
}
base=$(grouped_cycles "$hw/hardware.tisa")
test "$base" -gt 0
sed 's/throughput = 4 MAC/throughput = 2 MAC/' "$hw/hardware.tisa" > "$hw/slower-mac.tisa"
test "$(grouped_cycles "$hw/slower-mac.tisa")" -eq "$((base + 4))"
sed '/capacity = 262144 KiB/{n;s/read_latency = 0 cycles/read_latency = 3 cycles/;}' \
  "$hw/hardware.tisa" > "$hw/slower-dram.tisa"
test "$(grouped_cycles "$hw/slower-dram.tisa")" -eq "$((base + 18))"
"$checker" --index "$work/resource-index.json" --select matmul --shape M=4,K=2,N=2 \
  --cost-breakdown > "$work/grouped.cost" 2> "$work/grouped.log"
grep -Fx '  host traffic 44 B, peak scratchpad 12 B, peak accumulator 32 B' \
  "$work/grouped.log"
awk '$2 == "loop_ws" { matched = ($4 < $5 && $5 == expected) }
     END { exit !matched }' expected="$base" "$work/grouped.cost"

# The load for the next output slab can overlap the earlier tile's compute.
# The first compute and the final store must wait for their input.
"$checker" "$gemmini" --shape M=3,K=3,N=2 --cost-breakdown > "$work/primitive.cost"
grep -Fx 'Verified gemmini_matmul for M=3,K=3,N=2' "$work/primitive.cost"
awk '$2 == "mvin2" { durations[++loads] = $5 - $4 }
     $2 == "mvin" && !compute_start { load_finish = $5 }
     $2 == "mvin" && compute_start && !overlap {
       overlap = ($4 < compute_finish && $5 > compute_start)
     }
     $2 == "matmul_compute_preloaded" && !compute_start {
       compute_start = $4
       compute_finish = $5
       dependency = (compute_start >= load_finish)
     }
     $2 == "matmul_compute_accumulated" { last_compute_finish = $5 }
     $2 == "mvout" { last_store_start = $4 }
     END {
       exit !(dependency && overlap && loads == 2 && durations[1] > durations[2] &&
              last_store_start >= last_compute_finish)
     }' "$work/primitive.cost"

# The modeled DRAM bank includes B after A, but a DMA load through A must fit A.
sed '/  >> config_mvout/a\  >> mvin(address(A, 6), 0, 2, 2, 0)' \
  "$gemmini" > "$gemmini_matmul/overread.tisa"
"$checker" "$gemmini_matmul/overread.tisa" --shape M=2,K=4,N=2 |
  grep -Fx 'Verified gemmini_matmul for M=2,K=4,N=2'
if "$checker" "$gemmini_matmul/overread.tisa" --shape M=2,K=4,N=2 \
    --emit-gemmini-asm > "$work/rejected.S" 2> "$work/rejected"; then
  echo 'Unexpected assembly export for a DMA read past A' >&2
  exit 1
fi
test ! -s "$work/rejected.S"
grep -F 'mvin: DMA transfer exceeds its caller buffer' "$work/rejected"

# The index compares eligible schedules for the same goal and exports the
# cheapest verified kernel without mixing the selection report into stdout.
package=("$gemmini" "$gemmini_matmul/matmul_grouped.tisa"
  "$gemmini_matmul/matmul_split_k.tisa" "$gemmini_matmul/matmul_slab.tisa")
selection=(--index "$work/gemmini/index.json" --select matmul --shape M=4,K=2,N=2)
"$checker" "${selection[@]}" "${package[@]}" --emit-gemmini-asm \
  > "$work/selected.S" 2> "$work/selected.log"
grep -Fx '.globl tisa_matmul' "$work/selected.S"
test "$(grep -c ' = .* cycles$' "$work/selected.log")" -eq 3
selected=$(sed -n 's/^Selected \(.*\)#.* (.* cycles)$/\1/p' "$work/selected.log")
score=$(sed -n 's/^Selected .* (\([0-9]*\) cycles)$/\1/p' "$work/selected.log")
minimum=$(sed -n 's/^.* = \([0-9]*\) cycles$/\1/p' "$work/selected.log" | sort -n | head -1)
test "$score" -eq "$minimum"
"$checker" "$selected" --shape M=4,K=2,N=2 --emit-gemmini-asm > "$work/checked.S"
cmp "$work/selected.S" "$work/checked.S"
"$checker" "${selection[@]}" --cost-breakdown --emit-gemmini-asm \
  > "$work/cached.S" 2> "$work/cached.log"
cmp "$work/selected.S" "$work/cached.S"
grep -Fx 'Command timing (cycles)' "$work/cached.log"
grep -F 'Costs computed: 0, reused: 3' "$work/cached.log"
grep -E '^  host traffic [0-9]+ B, peak scratchpad [0-9]+ B, peak accumulator [0-9]+ B$' \
  "$work/cached.log"

# RTL loop slots do not inherit setup from the preceding launch.
awk '!/>> loop_ws_config_strides_ab/ || ++setup == 1' \
  "$gemmini_matmul/matmul_split_k.tisa" > "$gemmini_matmul/incomplete.tisa"
"$checker" "$gemmini_matmul/incomplete.tisa" --shape M=4,K=4,N=2 |
  grep -Fx 'Verified gemmini_matmul_split_k for M=4,K=4,N=2'
check_failure 'configure the matmul loop before launch' \
  "$gemmini_matmul/incomplete.tisa" --shape M=4,K=4,N=2 --emit-gemmini-asm

# The fused goal exports a separate four-buffer ABI. With a partial second
# K tile, both primitive orders are eligible and the fused looper is skipped.
add_index="$work/gemmini/add-index.json"
"$checker" --index "$add_index" --select matmul_add --shape M=2,K=3,N=4 \
  --emit-gemmini-asm "$gemmini_add"/matmul_add_{seeded,post,looper}.tisa \
  > "$work/add.S" 2> "$work/add.log"
grep -Fx '.globl tisa_matmul_add' "$work/add.S"
grep -Fx '  andi t3, a3, 3' "$work/add.S"
grep -Fx '  mv t0, a3' "$work/add.S"
grep -F 'matmul_add_looper skipped:' "$work/add.log"
add_score=$(sed -n 's/^Selected .* (\([0-9]*\) cycles)$/\1/p' "$work/add.log")
add_minimum=$(sed -n 's/^.* = \([0-9]*\) cycles$/\1/p' "$work/add.log" | sort -n | head -1)
test "$add_score" -eq "$add_minimum"
test "$(grep -c ' = .* cycles$' "$work/add.log")" -eq 2
"$checker" "$gemmini_add/matmul_add_looper.tisa" --shape M=2,K=2,N=4 \
  --emit-gemmini-asm > "$work/looper.S"
grep -Fx '  mv t0, a3' "$work/looper.S"
grep -Fx '  mv t1, a2' "$work/looper.S"
