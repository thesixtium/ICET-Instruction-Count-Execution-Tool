#!/usr/bin/env python3
"""
wcet.py -- estimate best-case (BCET) and worst-case (WCET) execution
cycles for a C function, from its compiled assembly.

Pipeline:
    C source --annotate (loop_bounds)--> marked-up C source, with every
        loop's trip count inferred from the AST wherever that's
        statically possible, and a stable per-loop marker injected so
        the loop survives compilation with a traceable identity
        --gcc -S--> assembly --parse--> basic-block CFG
        --cost model--> per-block cycles
        --match markers--> tie each discovered loop back to its C source
        --loop bounds--> collapse loops (bottom-up, innermost first)
        --DAG longest/shortest path--> best & worst cycle counts

Loop bounds fundamentally cannot be derived by static analysis alone in
general (that's the halting problem): a loop bounded by a function
parameter, a global, or any other runtime value can't be known ahead of
time. But a huge fraction of loops in real numeric-kernel C code ARE
statically bounded (`for (i = 0; i < 16; i++)`), and those no longer
need a human at all -- loop_bounds.py infers their exact trip count
straight from the C AST, before the file is ever handed to gcc.

Only the genuinely unresolvable loops (bound depends on something not
known at compile time) still need a human-supplied [min, max]. For
those, the tool prints the actual C loop header and its file:line --
never raw assembly, and never a compiler-chosen `.L4`/`.L9` label -- and
writes a ready-to-edit template keyed by a stable "loop_<id>" label that
is tied to that exact source loop no matter what gcc's internal block
numbering happens to be.
"""

import json
import os
import sys

from asmcfg import compile_c_to_asm, parse_function_to_cfg, list_functions
from costmodel import load_cost_model, annotate_block_costs
from loops import collapse_all_loops, label_loops_from_markers
from path_search import analyze_paths
from stats import show_stats
from inline_unroll import flatten_c_file, annotate_only

HERE = os.path.dirname(os.path.abspath(__file__))

# ============================= CONFIGURATION =============================
# Edit these constants and re-run: `python3 main.py`

C_FILE = "../examples/spiking_eegnet.c"          # C source file to analyze
FUNC_NAME = "entry"                  # function name to analyze

OPT_LEVEL = "O0"                       # gcc optimization level: O0/O1/O2/O3
                                        # (O0 recommended -- higher levels
                                        # restructure loops and may confuse
                                        # bound matching)

COST_MODEL_PATH = os.path.join(HERE, "cost_model.json")   # instruction cost table

FLATTEN = True                        # if True, first fully inline every
                                        # function call reachable from
                                        # FUNC_NAME into a single function,
                                        # and analyze that flattened
                                        # function instead. Real loops are
                                        # never touched by this -- it only
                                        # eliminates function calls. Loop
                                        # marking + bound inference happens
                                        # either way (see annotate_only).
FLATTEN_OUT = None                     # output path for the flattened .c
                                        # file; None -> C_FILE with a
                                        # ".flat.c" suffix

LOOP_BOUNDS_PATH = None #"../examples/sumloop.loopbounds.json"
# Path to a JSON file mapping loop label -> bound, either an int (exact)
# or [min, max]. Most loops no longer need an entry here at all: any
# loop with a statically-constant trip count (e.g. `for (i=0;i<16;i++)`)
# has its bound inferred automatically from the C source. This file only
# needs entries for loops whose bound genuinely depends on something not
# known at compile time (a parameter, a global, ...). Labels are stable
# "loop_<id>" identifiers tied to one specific loop in the source (see
# loop_bounds.py) -- NOT gcc's arbitrary .L4/.L9 assembly labels, which
# could silently shift between compiler versions/opt levels/unrelated
# edits. Set to None to have the tool generate a template for you (it
# will scan the code, print every loop that still needs a bound together
# with its actual C source line, write a ready-to-edit template file,
# and exit).

KEEP_ASM = True                       # keep the generated .s file around?
SHOW_ASM_BLOCKS = True                # print every basic block + its cost?

SHOW_STATS = True                     # print instruction/cycle stats and
                                       # save bar-chart PNGs at the end?
STATS_OUT_DIR = HERE                  # directory to save stat PNGs into
# ===========================================================================


def normalize_bounds(raw):
    """Accept either {"label": 10} (exact) or {"label": [min, max]}."""
    out = {}
    for k, v in raw.items():
        if isinstance(v, (list, tuple)):
            lo, hi = v
        else:
            lo = hi = v
        out[k] = (int(lo), int(hi))
    return out


def describe_block(g, node_id, n_insns=4):
    d = g.nodes[node_id]
    insns = d.get("insns", [])
    preview = "; ".join(line for _mnem, line in insns[:n_insns])
    if len(insns) > n_insns:
        preview += " ; ..."
    return preview


def describe_loop_body(g, entry, header):
    """Fallback-only: full raw-assembly dump of every block in a loop that
    label_loops_from_markers couldn't tie back to any source loop (no
    __wcet_marker_<id> call found in it at all). This should be rare --
    it means gcc synthesized a loop that doesn't correspond 1:1 to a
    source `for`/`while`/`do` -- but if it happens, this is the old
    "read the raw asm" view we fall back to, since there's no source
    line to point at instead."""
    from loops import find_back_edges, natural_loop
    back_edges = find_back_edges(g, entry)
    tails_by_header = {}
    for u, v in back_edges:
        tails_by_header.setdefault(v, []).append(u)
    tails = tails_by_header.get(header, [])
    loop_nodes = natural_loop(g, header, tails)

    lines = []
    entry_preds = sorted({p for n in loop_nodes for p in g.predecessors(n)
                           if p not in loop_nodes})
    if entry_preds:
        lines.append(f"    entered from block(s): {entry_preds}")
    for n in sorted(loop_nodes):
        d = g.nodes[n]
        tag = " <- HEADER" if n == header else (" <- LATCH (back-edge here)" if n in tails else "")
        lines.append(f"    block {n} [{d.get('label')}]{tag}")
        for _mnem, line in d["insns"]:
            lines.append(f"        {line}")
    return "\n".join(lines)


def format_path(g, path, cost_field):
    parts = []
    for n in path:
        d = g.nodes[n]
        label = d.get("label") or f"block{n}"
        cost = d.get(cost_field, d.get("cost", 0))
        parts.append(f"{label}(+{cost})")
    return " -> ".join(parts)


def main():
    c_file = C_FILE
    func_name = FUNC_NAME
    opt_level = OPT_LEVEL
    cost_model_path = COST_MODEL_PATH
    loop_bounds_path = LOOP_BOUNDS_PATH
    keep_asm = KEEP_ASM
    show_asm_blocks = SHOW_ASM_BLOCKS

    if FLATTEN:
        flat_path = FLATTEN_OUT or (os.path.splitext(c_file)[0] + ".flat.c")
        _, loop_infos = flatten_c_file(c_file, flat_path, entry=func_name)
        print(f"Flattened '{c_file}' -> '{flat_path}' (fully inlined; loops left intact)")
        c_file = flat_path
    else:
        annotated_path = os.path.splitext(c_file)[0] + ".annotated.c"
        _, loop_infos = annotate_only(c_file, annotated_path, entry=func_name)
        c_file = annotated_path

    n_resolved = sum(1 for li in loop_infos.values() if li.resolved)
    print(f"Found {len(loop_infos)} loop(s) in the C source; "
          f"{n_resolved} statically resolved from the source, "
          f"{len(loop_infos) - n_resolved} need a human-supplied bound.")

    asm_path, asm_text = compile_c_to_asm(c_file, opt_level=opt_level)

    funcs = list_functions(asm_text)
    if func_name not in funcs:
        print(f"Function '{func_name}' not found. Functions in this file: {funcs}",
              file=sys.stderr)
        sys.exit(1)

    g = parse_function_to_cfg(asm_text, func_name)
    cost_model = load_cost_model(cost_model_path)
    annotate_block_costs(g, cost_model)

    if show_asm_blocks:
        print(f"=== Basic blocks for {func_name} ({opt_level}) ===")
        for n in sorted(g.nodes):
            d = g.nodes[n]
            print(f"block {n} [{d.get('label')}] cost={d['cost']}")
            for mnem, line in d["insns"]:
                print(f"    {line}")
        print()

    entry = 0
    # Structural loop discovery (back-edges) is compiler-independent and
    # unchanged; what's new is *identifying* each discovered loop via its
    # injected source marker instead of gcc's .Lx label.
    loop_map = label_loops_from_markers(g, entry)  # label -> (header_node, marker_id)

    # Bounds auto-filled from static source analysis.
    bounds = {}
    for label, (_header, marker_id) in loop_map.items():
        if marker_id is not None and loop_infos[marker_id].resolved:
            bounds[label] = loop_infos[marker_id].bound

    # Human-supplied overrides/additions for the rest (or to override an
    # auto-inferred bound, if desired).
    if loop_bounds_path and os.path.exists(loop_bounds_path):
        with open(loop_bounds_path) as f:
            bounds.update(normalize_bounds(json.load(f)))

    missing = [lbl for lbl in loop_map if lbl not in bounds]
    if missing:
        # This pipeline is configured to run fully automatically: every
        # loop bound is expected to be statically inferable straight from
        # the C source (loop_bounds.py resolves plain literal bounds,
        # #define'd macros -- already flattened by the preprocessor --
        # const-qualified variables, and enum constants). A loop landing
        # here means its trip count genuinely isn't knowable at compile
        # time (e.g. it depends on a function parameter or a value
        # computed at runtime), which is a real halting-problem limit, not
        # something more analysis can paper over -- so we fail loudly and
        # immediately instead of pausing to ask a human.
        lines = [
            f"Found {len(loop_map)} loop(s) in '{func_name}'; "
            f"{len(loop_map) - len(missing)} bound automatically from the "
            f"C source, but {len(missing)} could NOT be statically resolved:",
            "",
        ]
        for lbl in missing:
            node, marker_id = loop_map[lbl]
            info = loop_infos.get(marker_id) if marker_id is not None else None
            if info is not None:
                lines.append(f"  Loop '{lbl}' -- {info.kind} loop at {info.file}:{info.line}")
                lines.append(f"      {info.header_text}")
            else:
                # Defensive fallback: no source marker found for this loop at
                # all (gcc synthesized it). Fall back to a raw asm dump.
                lines.append(f"  Loop '{lbl}' (header block {node}) -- could not be "
                              f"traced back to any source loop:")
                lines.append(describe_loop_body(g, entry, node))
            lines.append("")
        lines.append(
            "This tool is configured to require every bound to be inferred "
            "automatically -- rewrite the loop(s) above with a "
            "compile-time-constant trip count (a literal, a #define, a "
            "const-qualified variable, or an enum constant), or, if a bound "
            "truly depends on a runtime value, supply it yourself via a "
            "LOOP_BOUNDS_PATH JSON file mapping the label above to "
            "[min, max]."
        )
        if not keep_asm:
            os.remove(asm_path)
        raise RuntimeError("\n".join(lines))

    g, entry = collapse_all_loops(g, entry, bounds)
    result = analyze_paths(g, entry)

    print(f"=== BCET/WCET estimate for '{func_name}' (compiled with -{opt_level}) ===")
    print(f"Best-case  (BCET): {result['best_cycles']} cycles")
    print(f"Worst-case (WCET): {result['worst_cycles']} cycles")
    print()
    print("Best-case path:")
    print("  " + format_path(g, result["best_path"], "cost_best"))
    print("Worst-case path:")
    print("  " + format_path(g, result["worst_path"], "cost_worst"))

    if SHOW_STATS:
        show_stats(g, result, cost_model, func_name=func_name, out_dir=STATS_OUT_DIR)

    if not keep_asm:
        os.remove(asm_path)


if __name__ == "__main__":
    main()
    # FLATTEN is no longer needed for correct loop bounds -- those are now
    # inferred/marked straight from the C source by loop_bounds.py either
    # way (see annotate_only for the FLATTEN=False path). FLATTEN still
    # matters if `func_name` calls other functions you want inlined into
    # a single analyzed block (e.g. so their loops show up too), but for a
    # self-contained func_name with no callees, FLATTEN=False works fine
    # and skips the pycparser inlining pass entirely.