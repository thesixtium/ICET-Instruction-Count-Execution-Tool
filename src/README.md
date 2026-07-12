# wcet.py — BCET/WCET estimator for C functions

Compiles a C function to assembly, builds a control-flow graph (CFG) of
basic blocks, prices each instruction with a cycle-cost model, and then
searches the graph for the cheapest and most expensive execution path —
i.e. the **best-case execution time (BCET)** and **worst-case execution
time (WCET)**, in estimated cycles.

## Pipeline

```
C source --gcc -S--> assembly --parse--> basic-block CFG (networkx DiGraph)
    --cost model (cost_model.json)--> per-instruction/per-block cycles
    --loop bounds (you supply)--> collapse loops bottom-up (innermost first)
    --DAG longest/shortest path DP--> BCET & WCET + the paths that achieve them
```

Files:
- `main.py` — CLI entry point
- `asmcfg.py` — gcc invocation + assembly parsing into a basic-block CFG
- `costmodel.py` — loads `cost_model.json`, prices instructions/blocks
- `loops.py` — back-edge/natural-loop detection and bottom-up loop collapsing
- `path_search.py` — final longest/shortest path DP over the collapsed DAG
- `cost_model.json` — editable instruction → cycle-count table
- `examples/` — sample C files used while building/testing this

## Usage

There's no CLI — configuration is a block of constants at the top of
`main.py`:

```python
C_FILE = "examples/sumloop.c"          # C source file to analyze
FUNC_NAME = "sumloop"                  # function name to analyze
OPT_LEVEL = "O0"                       # gcc optimization level: O0/O1/O2/O3
COST_MODEL_PATH = os.path.join(HERE, "cost_model.json")
LOOP_BOUNDS_PATH = "examples/sumloop.loopbounds.json"
KEEP_ASM = False
SHOW_ASM_BLOCKS = False
```

Edit those, then just run:

```
python3 main.py
```

First run (before you have a bounds file) — set `LOOP_BOUNDS_PATH = None`
and the tool finds every loop and writes a template bounds file for you:

```
$ python3 main.py
Found 1 loop(s) in 'sumloop' that need iteration bounds.
Static analysis cannot know how many times a loop runs in general
(that's the halting problem) -- you need to supply [min, max]
iteration counts per loop.

  Loop header '.L2' (block 2): movl -8(%rbp), %eax; cmpl -20(%rbp), %eax; jl .L3

Wrote a template to examples/sumloop.loopbounds.json -- fill in the
missing bounds (min/max loop iteration counts), set LOOP_BOUNDS_PATH =
"examples/sumloop.loopbounds.json" at the top of main.py, and re-run.
```

Edit the generated JSON (`{"label": [min, max]}`, or just
`{"label": exact_count}`), point `LOOP_BOUNDS_PATH` at it, and run again:

```
$ python3 main.py
=== BCET/WCET estimate for 'sumloop' (compiled with -O0) ===
Best-case  (BCET): 16 cycles
Worst-case (WCET): 716 cycles

Best-case path:
  sumloop(+7) -> <loop .L2 x[0,100]>(+4) -> block3(+5)
Worst-case path:
  sumloop(+7) -> <loop .L2 x[0,100]>(+704) -> block3(+5)
```

Other constants:
- `OPT_LEVEL` — gcc optimization level (default `"O0"`; higher levels
  restructure/merge loops, which can make bound labels less stable across
  recompiles — stick to `O0` unless you specifically need to measure
  optimized code).
- `COST_MODEL_PATH` — swap in a different per-instruction cycle table.
- `SHOW_ASM_BLOCKS` — set `True` to dump every basic block and its
  instructions/cost.
- `KEEP_ASM` — set `True` to keep the generated `.s` file around.

## The cost model

`cost_model.json` maps instruction mnemonics (or prefixes, e.g. `mov`
matches `movl`/`movq`/`movzbl`/...) to a cycle count. It's a flat,
single-issue, in-order model — no pipelining, superscalar issue, cache
misses, or branch misprediction penalties (conditional jumps get a small
flat +1 over unconditional ones to loosely represent branch overhead).
Edit the JSON to model a different core; nothing else needs to change.

## Loop bounds: why you have to supply them

Whether a loop runs 3 times or 3 million times is, in general, undecidable
from the code alone (the halting problem). Every real WCET/BCET tool asks
the user (or a separate loop-bound analysis) for iteration bounds; this
tool does the same via the `--loop-bounds` JSON file, keyed by the loop's
assembly label (shown to you by the first run).

Bounds are per-loop, not per-nesting-context: in a nested loop the inner
loop's bound is a single worst-case number, not a function of the outer
loop's counter. If your inner loop's trip count actually depends on the
outer index (e.g. bubble sort's `j < n - i`), give the inner bound the
loosest value it can take (e.g. `n-1`) — the result is a safe but not
perfectly tight bound.

## Loop-shape handling

For a loop whose only entry is a single unconditional jump straight to
its condition check (the standard gcc `-O0` codegen for `for`/`while`:
jump to the check, run the check, maybe enter the body, then loop back
to the check), the header executes **bound + 1** times (once "true" per
body iteration, plus one final "false" check that exits) while the body
executes **bound** times. The tool detects and applies this automatically.

For a `do-while`-shaped loop (falls straight into the body with no
separate pre-check), the header/body both execute exactly **bound**
times — also detected automatically (single plain-fallthrough entry into
the loop).

Loops with early exits (`break`, or a `return` inside the loop body) are
handled: a block that can't reach back around to the loop's latch (e.g.
the `return` block) is correctly excluded from the loop and treated as an
extra exit edge from the collapsed loop node.

## Known limitations (read before trusting numbers for anything serious)

- **Not a certified/sound WCET tool.** It's a practical estimator. Treat
  the numbers as informative, not as a safety certification.
- **Calls aren't entered.** `call` is priced as a flat instruction cost
  (see `cost_model.json`); the callee's own body is not analyzed. For
  interprocedural analysis, run this tool on each callee separately and
  fold the result into a per-call-site override in the cost model.
- **No cache/memory-hierarchy modeling.** Every load/store costs the same
  regardless of whether it would hit or miss a cache in reality.
- **No pipeline/superscalar effects, no branch prediction.** Instruction
  costs are summed serially per block.
- **Independent per-loop bounds.** As noted above, correlated trip counts
  across nested loops (or bounds that depend on input data in complex
  ways) aren't modeled — you supply one worst-case number per loop.
- **Irreducible control flow** (rare, usually only from hand-written
  assembly or unusual `goto` patterns) isn't specifically handled; the
  back-edge/natural-loop algorithm assumes reducible CFGs, which is what
  gcc produces from structured C (`for`/`while`/`do-while`/`if`/`switch`).
- **Exit-path cost after a loop is computed generically**: if a loop has
  several distinct exits (e.g. a normal loop-condition exit and a `break`
  or early `return`), the worst-case path search may pair the loop's
  full worst-case iteration cost with whichever exit is individually most
  expensive, even though in reality taking an early exit implies you
  *didn't* run the full worst-case number of iterations. This makes the
  WCET estimate safely conservative (never an under-estimate) but
  sometimes looser than the true worst case.