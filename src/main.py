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

from asmcfg import compile_c_to_asm, parse_function_to_cfg, list_functions
from costmodel import load_cost_model, annotate_block_costs
from loops import collapse_all_loops, label_loops_from_markers
from path_search import analyze_paths
from stats import show_stats, compare_processors, compare_models
from inline_unroll import flatten_c_file, annotate_only
from processors import get_processor_config, PROCESSOR_CONFIGS

HERE = os.path.dirname(os.path.abspath(__file__))

# ============================= CONFIGURATION =============================
# Edit these constants and re-run: `python3 main.py`

MODELS = {
    # label -> C source file. Every label is run through the exact same
    # pipeline (same FUNC_NAME, same processors, same opt level, same
    # onnx2c-bug-patched C), so results are directly comparable
    # model-to-model. `baseline_label` below picks which one the
    # overhead-ratio chart treats as "1.0x" -- everything else is
    # reported as a multiple of it. Add/remove entries here to compare
    # more than two models; nothing downstream is hardcoded to exactly 2.
    "baseline_eegnet":    "../examples/baseline_eegnet.c",
    "snnbaseline_eegnet": "../examples/snnbaseline_eegnet.c",
    "spiking_eegnet":     "../examples/spiking_eegnet.c",
}
BASELINE_LABEL = "baseline_eegnet"     # which MODELS key the overhead-ratio
                                        # chart normalizes against (must be
                                        # a key in MODELS)

PAIRWISE_COMPARISONS = [
    # In addition to the single all-models comparison (which normalizes
    # every model's overhead ratio against BASELINE_LABEL), also run a set
    # of focused two-model comparisons -- each gets its own subfolder under
    # results/_model_comparison_<name>/, with its own overhead-ratio
    # baseline so the "what did THIS specific change cost" question is
    # answered directly rather than needing to be inferred from the 3-way
    # chart. (subfolder_name, [model labels to include], overhead baseline)
    # cost of converting ANN EEGNet -> SNN as-is (no hyperparameter search)
    ("baseline_vs_snnbaseline",
     ["baseline_eegnet", "snnbaseline_eegnet"], "baseline_eegnet"),
    # effect of Optuna-searching the spiking hyperparameters, starting
    # from the naive SNN conversion
    ("snnbaseline_vs_spiking",
     ["snnbaseline_eegnet", "spiking_eegnet"], "snnbaseline_eegnet"),
]

FUNC_NAME = "entry"                   # function name to analyze -- must
                                        # exist under this same name in
                                        # every model's C file

OPT_LEVEL = "O0"                       # gcc optimization level: O0/O1/O2/O3
                                        # (O0 recommended -- higher levels
                                        # restructure loops and may confuse
                                        # bound matching)

PROCESSORS_DIR = os.path.join(HERE, "processors")
# Directory of cost-model JSON files, one per "processor" -- e.g.
# processors/ARMCortexM4F.json, processors/ATmega328.json. Every *.json
# file directly inside this directory (non-recursive) is treated as its
# own processor, AND -- this is the important part -- the C source is now
# actually cross-compiled separately for each one (see processors.py for
# the compiler/arch-flags/assembly-dialect registry), not just re-priced
# from a single host-gcc compilation. A processor's *.json basename must
# exactly match one of the fixed entries in processors.PROCESSOR_CONFIGS;
# this pipeline intentionally does not support adding a new processor by
# just dropping in a JSON file, since compiling and parsing its assembly
# also needs a matching cross-compiler + dialect entry in processors.py.
# Results for each processor are saved into their own subfolder under
# STATS_OUT_DIR/results/<processor_name>/, and a final comparison (CSV +
# bar charts of BCET/WCET across all processors) is saved under
# STATS_OUT_DIR/results/_comparison/.
#
# Legacy single-cost-model mode: if PROCESSORS_DIR does not exist or
# contains no *.json files, the tool falls back to running once using
# COST_MODEL_PATH below, compiled with the host's plain `gcc` (x86-64
# dialect) -- this mode is for quick local sanity-checking of the pipeline
# itself, not for characterizing any of the real embedded targets.

COST_MODEL_PATH = os.path.join(HERE, "cost_model.json")   # fallback single
                                                            # instruction cost
                                                            # table, used only
                                                            # if PROCESSORS_DIR
                                                            # has no *.json
                                                            # files in it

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


def discover_processors(processors_dir, fallback_cost_model_path):
    """Return a list of (processor_name, cost_model_path) pairs. Every
    *.json file directly inside processors_dir counts as one processor,
    named after its filename (without extension), sorted alphabetically.
    Falls back to a single ("default", fallback_cost_model_path) entry
    (compiled with the host's plain gcc, x86-64 dialect) if processors_dir
    doesn't exist or has no *.json files in it.

    Every discovered processor name is checked against
    processors.PROCESSOR_CONFIGS up front -- so a typo'd or genuinely new
    <name>.json fails immediately with a clear message, rather than
    quietly compiling with the wrong (or a fallback) toolchain later."""
    if os.path.isdir(processors_dir):
        paths = sorted(
            os.path.join(processors_dir, fn)
            for fn in os.listdir(processors_dir)
            if fn.endswith(".json")
        )
        if paths:
            result = [(os.path.splitext(os.path.basename(p))[0], p) for p in paths]
            unknown = [name for name, _ in result if name not in PROCESSOR_CONFIGS]
            if unknown:
                raise KeyError(
                    f"Found cost-model JSON file(s) for processor(s) "
                    f"{unknown} in '{processors_dir}', but there's no "
                    f"matching compiler/dialect entry in "
                    f"processors.PROCESSOR_CONFIGS for them. This pipeline "
                    f"only cross-compiles for a fixed, known set of "
                    f"targets: {sorted(PROCESSOR_CONFIGS)}. Add an entry "
                    f"to PROCESSOR_CONFIGS in processors.py first if this "
                    f"is really a new target you want to support.")
            return result
    print(f"No *.json files found in '{processors_dir}'; "
          f"falling back to single cost model '{fallback_cost_model_path}' "
          f"compiled with the host's gcc (x86-64) -- not a real embedded "
          f"target, just a sanity-check mode.")
    return [("default", fallback_cost_model_path)]


def resolve_loop_bounds(g, entry, loop_infos, loop_bounds_path, func_name):
    """Compiler-independent, cost-model-independent: discover loops via
    back-edges + source markers and resolve every bound (statically from
    the C source, or from a human-supplied LOOP_BOUNDS_PATH file). Raises
    RuntimeError with a human-readable report if any loop's bound is
    genuinely unresolvable. Returns (loop_map, bounds)."""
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
        raise RuntimeError("\n".join(lines))

    return loop_map, bounds


def build_cfg_for_processor(c_file, func_name, opt_level, processor_name):
    """Cross-compile `c_file` for one specific target and parse the result
    into a CFG, using that target's own compiler + assembly dialect (see
    processors.py). Returns (g, entry, asm_path, dialect).

    `processor_name=None` means the legacy single-cost-model fallback mode
    (no PROCESSORS_DIR / no matching *.json files): compile once with the
    host's plain `gcc`, x86-64 dialect -- this is a sanity-check mode, not
    a stand-in for any real embedded target."""
    if processor_name is None:
        from processors import DIALECT_X86_64
        compiler, arch_args, dialect = "gcc", [], DIALECT_X86_64
        out_suffix = "default"
    else:
        cfg = get_processor_config(processor_name)
        compiler, arch_args, dialect = cfg["compiler"], cfg["arch_args"], cfg["dialect"]
        out_suffix = processor_name

    asm_path, asm_text = compile_c_to_asm(
        c_file, opt_level=opt_level, compiler=compiler,
        extra_gcc_args=arch_args, out_suffix=out_suffix)

    funcs = list_functions(asm_text, dialect=dialect)
    if func_name not in funcs:
        raise ValueError(
            f"Function '{func_name}' not found for processor "
            f"'{processor_name}'. Functions in this file: {funcs}")

    g = parse_function_to_cfg(asm_text, func_name, dialect=dialect)
    entry = 0
    return g, entry, asm_path, dialect


def analyze_one_processor(c_file, func_name, opt_level, processor_name,
                           loop_infos, loop_bounds_path, cost_model_path,
                           out_dir, show_asm_blocks, keep_asm):
    """Full per-target pipeline: cross-compile for `processor_name`, parse
    its own CFG, resolve that CFG's loop bounds against the (shared,
    compiler-independent) `loop_infos`, price it with `cost_model_path`,
    collapse loops, and run the DAG path search. Returns the `result`
    dict from analyze_paths."""
    g, entry, asm_path, _dialect = build_cfg_for_processor(
        c_file, func_name, opt_level, processor_name)

    try:
        _loop_map, bounds = resolve_loop_bounds(
            g, entry, loop_infos, loop_bounds_path, func_name)
    except RuntimeError:
        if not keep_asm:
            os.remove(asm_path)
        raise

    cost_model = load_cost_model(cost_model_path)
    annotate_block_costs(g, cost_model)

    if show_asm_blocks:
        print(f"=== Basic blocks for {func_name} ({processor_name}, -{opt_level}) ===")
        for n in sorted(g.nodes):
            d = g.nodes[n]
            print(f"block {n} [{d.get('label')}] cost={d['cost']}")
            for mnem, line in d["insns"]:
                print(f"    {line}")
        print()

    g, collapsed_entry = collapse_all_loops(g, entry, bounds)
    result = analyze_paths(g, collapsed_entry)

    # Stash this target's physical characteristics (clock frequency in Hz,
    # active-mode wattage) alongside its cycle counts. Raw cycle counts are
    # NOT comparable across processors with different instruction sets and
    # clock speeds -- an AVR cycle at 16MHz and a Cortex-M7 cycle at 216MHz
    # represent wildly different amounts of wall-clock time, and a single
    # AVR instruction often does less work per cycle than a dual-issue M7
    # instruction. Carrying freq_hz/wattage through lets stats.py convert
    # every processor's result into real seconds and real joules, which
    # *are* an apples-to-apples basis for cross-processor comparison
    # regardless of ISA.
    #
    # NOTE: the cost-model JSON's "freq" field is expected to already be in
    # Hz (e.g. 216000000 for a 216 MHz Cortex-M7) -- NOT MHz or kHz. stats.py
    # uses this value as-is with no unit conversion.
    result["freq_hz"] = cost_model.get("freq")
    result["wattage"] = cost_model.get("wattage")

    print(f"=== BCET/WCET estimate for '{func_name}' on {processor_name} "
          f"(compiled with -{opt_level}) ===")
    print(f"Best-case  (BCET): {result['best_cycles']} cycles")
    print(f"Worst-case (WCET): {result['worst_cycles']} cycles")
    print()
    print("Best-case path:")
    print("  " + format_path(g, result["best_path"], "cost_best"))
    print("Worst-case path:")
    print("  " + format_path(g, result["worst_path"], "cost_worst"))

    if SHOW_STATS:
        show_stats(g, result, cost_model, func_name=func_name, out_dir=out_dir)

    if not keep_asm:
        os.remove(asm_path)

    return result


def analyze_one_model(label, c_file, func_name, opt_level, loop_bounds_path,
                       processors, results_root, show_asm_blocks, keep_asm):
    """Run the full flatten/annotate -> per-processor -> within-model
    processor-comparison pipeline for a single model's C file (this is
    exactly what main()'s body used to do inline, for the one hardcoded
    C_FILE -- now factored out so it can be called once per entry in
    MODELS). Returns {processor_name: result}, for use in the cross-model
    comparison in main()."""
    if FLATTEN:
        flat_path = FLATTEN_OUT or (os.path.splitext(c_file)[0] + ".flat.c")
        _, loop_infos = flatten_c_file(c_file, flat_path, entry=func_name)
        print(f"[{label}] Flattened '{c_file}' -> '{flat_path}' "
              f"(fully inlined; loops left intact)")
        c_file = flat_path
    else:
        annotated_path = os.path.splitext(c_file)[0] + ".annotated.c"
        _, loop_infos = annotate_only(c_file, annotated_path, entry=func_name)
        c_file = annotated_path

    n_resolved = sum(1 for li in loop_infos.values() if li.resolved)
    print(f"[{label}] Found {len(loop_infos)} loop(s) in the C source; "
          f"{n_resolved} statically resolved from the source, "
          f"{len(loop_infos) - n_resolved} need a human-supplied bound.")

    # NOTE: compilation, CFG parsing, and loop-bound resolution all happen
    # ONCE PER PROCESSOR, inside the loop below -- each target has its own
    # cross-compiler and its own compiled assembly (see processors.py), so
    # there is no single shared CFG to reuse across targets. `loop_infos`
    # (the AST-level loop info) is still computed once above per model,
    # since it comes from that model's C source itself and doesn't depend
    # on which compiler eventually consumes it.
    model_results_root = os.path.join(results_root, label)
    summaries = {}
    for name, cost_model_path in processors:
        # "default" only ever comes from discover_processors' legacy
        # fallback (no PROCESSORS_DIR / no *.json files); every other name
        # is one of the fixed, registered targets in processors.py.
        processor_name = None if name == "default" else name
        print(f"\n{'=' * 70}\nModel: {label}   Processor: {name}  "
              f"(cost model: {cost_model_path})\n{'=' * 70}")
        proc_out_dir = os.path.join(model_results_root, name)
        result = analyze_one_processor(
            c_file, func_name, opt_level, processor_name,
            loop_infos, loop_bounds_path, cost_model_path,
            proc_out_dir, show_asm_blocks, keep_asm)
        summaries[name] = result

    if len(summaries) > 1:
        compare_out_dir = os.path.join(model_results_root, "_comparison")
        compare_processors(summaries, func_name=func_name, out_dir=compare_out_dir)

    return summaries


def main():
    func_name = FUNC_NAME
    opt_level = OPT_LEVEL
    loop_bounds_path = LOOP_BOUNDS_PATH
    keep_asm = KEEP_ASM
    show_asm_blocks = SHOW_ASM_BLOCKS

    # Processors are discovered once and shared across every model -- all
    # models are compiled for, and priced on, the exact same set of
    # targets, which is what makes the cross-model comparison below a
    # fair, apples-to-apples one.
    processors = discover_processors(PROCESSORS_DIR, COST_MODEL_PATH)
    proc_names = [name for name, _ in processors] or ["default"]
    print(f"Running pipeline for {len(MODELS)} model(s) -- "
          f"{', '.join(MODELS)} -- across {len(processors)} processor(s): "
          f"{', '.join(proc_names)}\n")

    # Cost models loaded once per processor and handed to compare_models
    # so it can price instruction-mix differences between models into
    # cycles (not just raw counts) -- see compare_models' item #2.
    cost_models_by_processor = {
        name: load_cost_model(cost_model_path) for name, cost_model_path in processors
    }

    results_root = os.path.join(STATS_OUT_DIR, "results")
    all_summaries = {}
    for label, c_file in MODELS.items():
        print(f"\n{'#' * 70}\nModel: {label}  ({c_file})\n{'#' * 70}")
        all_summaries[label] = analyze_one_model(
            label, c_file, func_name, opt_level, loop_bounds_path,
            processors, results_root, show_asm_blocks, keep_asm)

    if len(all_summaries) > 1:
        model_compare_out_dir = os.path.join(results_root, "_model_comparison")
        compare_models(all_summaries, cost_models_by_processor=cost_models_by_processor,
                       baseline_label=BASELINE_LABEL, func_name=func_name,
                       out_dir=model_compare_out_dir)

        # Focused two-model comparisons (see PAIRWISE_COMPARISONS above) --
        # each is just compare_models() again on a 2-entry subset of
        # all_summaries, with its own baseline, so e.g. "snnbaseline vs
        # spiking" isn't diluted by baseline_eegnet also being on the chart.
        for name, labels, pair_baseline in PAIRWISE_COMPARISONS:
            missing = [l for l in labels if l not in all_summaries]
            if missing:
                print(f"Skipping pairwise comparison '{name}': "
                      f"model(s) {missing} not in MODELS -- add them to "
                      f"MODELS above to enable this comparison.")
                continue
            subset = {l: all_summaries[l] for l in labels}
            pair_out_dir = os.path.join(results_root, f"_model_comparison_{name}")
            print(f"\n{'#' * 70}\nPairwise model comparison: "
                  f"{' vs '.join(labels)}  ({pair_out_dir})\n{'#' * 70}")
            compare_models(subset, cost_models_by_processor=cost_models_by_processor,
                           baseline_label=pair_baseline, func_name=func_name,
                           out_dir=pair_out_dir)


if __name__ == "__main__":
    main()
    # FLATTEN is no longer needed for correct loop bounds -- those are now
    # inferred/marked straight from the C source by loop_bounds.py either
    # way (see annotate_only for the FLATTEN=False path). FLATTEN still
    # matters if `func_name` calls other functions you want inlined into
    # a single analyzed block (e.g. so their loops show up too), but for a
    # self-contained func_name with no callees, FLATTEN=False works fine
    # and skips the pycparser inlining pass entirely.