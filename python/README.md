# Python DSL for TISA

## State layout

Declare the ISA's storage as annotated fields on a `@tisa.state` class.

```python
import tisa

@tisa.state
class SampleState:
    buf: tisa.i8[6]
    acc: tisa.i32[2, 2, 2]


sample = tisa.ISA("sample", state=SampleState)
```

All dimensions are positive, concrete integers. The ISA uses this layout for
field lookup in instructions and emits the fields in declaration order as
native TISA banks.

| Annotation | Layout |
| --- | --- |
| `tisa.i32` | Scalar register |
| `tisa.i8[N]` | Flat buffer of `N` elements |
| `tisa.i8[R, C]` | One `R × C` tile, selected with `bank[0]` |
| `tisa.i8[N, R, C]` | `N` tiles of shape `R × C`, selected with `bank[i]` |

The simulator takes initial values at execution time. To reuse a native state
file, pass `state=path` to `tisa.ISA`.

The sample combines [its state layout](examples/state.py) with
[slice copy and tile multiply-accumulate](examples/sample.py). The tests generate
temporary ISA modules for comparison with the native simulator.

```bash
bazel build //:tisa
cd python
uv run python -m unittest discover -s tests -v
```

## Instruction definitions

Define instructions with `@isa.instruction`. The decorator runs the definition
once with symbolic operands and records its equations.

Inside an instruction, use `s = tisa.get_state()` to access the owning ISA’s banks
by name, for example `s.spad[a]` and `s.acc.next[c]`.

- Annotate operands with `u16`, `u32`, or `u64`. Their declaration order is
  the simulator operand order.
- Pass symbolic comparisons to `tisa.requires(...)`. Multiple arguments form
  a conjunction. Index expressions support addition and comparisons
  `<`, `<=`, and `==`.
- Declare exact footprints with `tisa.reads(...)` and `tisa.writes(...)`.
  An empty argument list emits `none`.
- Read the incoming state with `bank[index]` or `bank[start:stop]`. Assign to
  `bank.next[...]` to define an outgoing value. TISA evaluates the equations
  against the incoming state and commits them together.
- Tile expressions support addition, `tisa.matmul_int`, and `tisa.wrap_i32`.
  The native validator checks bank names, shapes, bounds, and declared effects
  when it loads the generated module.

Python helpers and loops over concrete ranges run during definition. Symbolic
loops, conditional effects, and instruction encodings are outside this first
version.

## Goals and schedules

The matmul goal uses positional tensor inputs and one keyword-only tensor
output. Use `tisa.dims` to declare symbolic dimensions and `tisa.ensure` to
state the output equation. Attach an ordered schedule with
`@sample.schedule(implements=matmul)`. The decorators translate the Python
source so loop bounds can remain symbolic. [Goal](examples/goal.py) ·
[Schedule](examples/schedule.py)

Run the checker on a shape that exercises partial tiles.

```bash
bazel build //:tisa-check
cd python
uv run python -c 'from examples.schedule import matmul_tiled; import tisa; print(tisa.check(matmul_tiled, shape={"M": 3, "K": 3, "N": 3}, checker="../bazel-bin/tisa-check").stdout)'
```

`tisa.check` uses temporary native modules and verifies correctness using the
ISA semantics. Cycle estimation in the native checker requires a hardware
profile bound to the same emitted ISA.
