#!/usr/bin/env python3
"""
wcet.py -- estimate best-case (BCET) and worst-case (WCET) execution
cycles for a C function, from its compiled assembly.

Pipeline:
    C source --gcc -S--> assembly --parse--> basic-block CFG
        --cost model--> per-block cycles
        --loop bounds--> collapse loops (bottom-up, innermost first)
        --DAG longest/shortest path--> best & worst cycle counts

Loops fundamentally cannot be bounded by static analysis alone (halting
problem), so you must tell the tool how many times each loop can run via
a JSON "loop bounds" file. Run once without --loop-bounds (or with a
file missing some entries) and the tool will scan the code, print every
loop it found together with a ready-to-edit template, and exit.
"""

import json
import os
import sys

from asmcfg import compile_c_to_asm, parse_function_to_cfg, list_functions
from costmodel import load_cost_model, annotate_block_costs
from loops import find_all_loop_headers, collapse_all_loops, loop_header_label
from path_search import analyze_paths
from stats import show_stats
from inline_unroll import flatten_c_file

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
                                        # function call and fully unroll every
                                        # constant-bound for-loop in C_FILE
                                        # into a single function, and analyze
                                        # that flattened function instead
FLATTEN_OUT = None                     # output path for the flattened .c
                                        # file; None -> C_FILE with a
                                        # ".flat.c" suffix

LOOP_BOUNDS_PATH = "examples/sumloop.loopbounds.json"
# Path to a JSON file mapping loop header label -> bound, either an int
# (exact) or [min, max]. Set to None to have the tool generate a template
# for you (it will scan the code, print every loop it found, write a
# ready-to-edit template file, and exit).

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
        flatten_c_file(c_file, flat_path, entry=func_name)
        print(f"Flattened '{c_file}' -> '{flat_path}' (fully inlined + unrolled)")
        c_file = flat_path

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
    headers = find_all_loop_headers(g, entry)  # label -> node id

    bounds = {}
    if loop_bounds_path and os.path.exists(loop_bounds_path):
        with open(loop_bounds_path) as f:
            bounds = normalize_bounds(json.load(f))

    missing = [lbl for lbl in headers if lbl not in bounds]
    if missing:
        template = {lbl: [0, "FILL_IN_MAX"] for lbl in headers}
        # keep already-known bounds in the template too
        for lbl, (lo, hi) in bounds.items():
            if lbl in template:
                template[lbl] = [lo, hi]

        print(f"Found {len(headers)} loop(s) in '{func_name}' that need iteration bounds.")
        print("Static analysis cannot know how many times a loop runs in general "
              "(that's the halting problem) -- you need to supply [min, max] "
              "iteration counts per loop.\n")
        for lbl in missing:
            node = headers[lbl]
            print(f"  Loop header '{lbl}' (block {node}): {describe_block(g, node)}")
        bounds_path = loop_bounds_path or (
            os.path.splitext(c_file)[0] + ".loopbounds.json")
        with open(bounds_path, "w") as f:
            json.dump(template, f, indent=2)
        print(f"\nWrote a template to {bounds_path} -- fill in the missing bounds "
              f"(min/max loop iteration counts), set LOOP_BOUNDS_PATH = "
              f"\"{bounds_path}\" at the top of main.py, and re-run.")
        if not keep_asm:
            os.remove(asm_path)
        sys.exit(2)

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
    #Do I actually need to flatten stuff to get the correct results?
    #If not,t ake all of that stuff out