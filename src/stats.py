"""
stats.py
--------
Post-analysis statistics for a BCET/WCET run: instruction-mix bar charts
and cycle-cost breakdowns for the best-case and worst-case execution
paths found by path_search.analyze_paths(), plus a distribution of block
costs across the whole (loop-collapsed) CFG for context.

Instruction counts for the best/worst path already account for loop
iteration bounds -- they're propagated through loops.py's collapse step
and path_search.py's DP alongside the cycle costs, so a loop that runs
[3, 10] times contributes 3x / 10x its body's instructions here, not 1x.
"""

import csv
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from costmodel import instruction_cost


def _cycles_by_instruction(insn_counts, cost_model):
    """Counter: mnemonic -> total cycles spent executing that mnemonic."""
    return Counter({mnem: count * instruction_cost(mnem, cost_model)
                     for mnem, count in insn_counts.items()})


def _print_table(title, counter, unit=""):
    print(f"-- {title} --")
    if not counter:
        print("  (no instructions)")
        print()
        return
    width = max(len(k) for k in counter)
    for mnem, val in counter.most_common():
        print(f"  {mnem:<{width}}  {val}{unit}")
    print()


def _grouped_bar_chart(ax, counter_a, label_a, counter_b, label_b, ylabel, title):
    keys = sorted(set(counter_a) | set(counter_b),
                  key=lambda k: -(counter_a.get(k, 0) + counter_b.get(k, 0)))
    if not keys:
        ax.set_title(title + " (no data)")
        return
    x = range(len(keys))
    width = 0.38
    a_vals = [counter_a.get(k, 0) for k in keys]
    b_vals = [counter_b.get(k, 0) for k in keys]
    ax.bar([i - width / 2 for i in x], a_vals, width, label=label_a, color="#4C72B0")
    ax.bar([i + width / 2 for i in x], b_vals, width, label=label_b, color="#C44E52")
    ax.set_xticks(list(x))
    ax.set_xticklabels(keys, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()


def _path_block_costs(g, path, cost_field):
    labels, costs = [], []
    for n in path:
        d = g.nodes[n]
        labels.append(d.get("label") or f"block{n}")
        costs.append(d.get(cost_field, d.get("cost", 0)))
    return labels, costs


def write_insn_counts_csv(best_insns, worst_insns, cost_model, func_name="function", out_dir="."):
    """Write one CSV with instructions as rows and best-case / worst-case
    counts (plus their cycle contributions) as columns."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{func_name}_instruction_counts.csv")
    mnemonics = sorted(set(best_insns) | set(worst_insns),
                        key=lambda k: -(best_insns.get(k, 0) + worst_insns.get(k, 0)))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["instruction", "best_case_count", "worst_case_count",
                          "best_case_cycles", "worst_case_cycles"])
        for mnem in mnemonics:
            b, w = best_insns.get(mnem, 0), worst_insns.get(mnem, 0)
            cyc = instruction_cost(mnem, cost_model)
            writer.writerow([mnem, b, w, b * cyc, w * cyc])
        writer.writerow(["TOTAL",
                          sum(best_insns.values()), sum(worst_insns.values()),
                          sum(c * instruction_cost(m, cost_model) for m, c in best_insns.items()),
                          sum(c * instruction_cost(m, cost_model) for m, c in worst_insns.items())])
    return path


def show_stats(g, result, cost_model, func_name="function", out_dir="."):
    """Print instruction/cycle statistics for the best & worst paths, and
    save the following into out_dir:
      0. <func>_instruction_counts.csv    -- instructions as rows,
         best_case_count/worst_case_count/best_case_cycles/worst_case_cycles
         as columns (plus a TOTAL row)
      1. <func>_instruction_mix.png       -- instruction counts, best vs worst
      2. <func>_cycles_by_instruction.png -- cycles spent per instruction type
      3. <func>_path_block_costs.png      -- per-block cost along each path
      4. <func>_block_cost_distribution.png -- histogram of block costs
         across the whole loop-collapsed CFG (best-case & worst-case cost
         of every remaining node)

    Returns the list of saved file paths (CSV first, then PNGs).
    """
    os.makedirs(out_dir, exist_ok=True)

    best_insns = result.get("best_insn_counts", Counter())
    worst_insns = result.get("worst_insn_counts", Counter())
    best_cycles_by_insn = _cycles_by_instruction(best_insns, cost_model)
    worst_cycles_by_insn = _cycles_by_instruction(worst_insns, cost_model)

    print(f"\n=== Instruction statistics for '{func_name}' ===\n")
    _print_table("Best-case instruction counts (whole path incl. loop iterations)",
                 best_insns, unit="x")
    _print_table("Worst-case instruction counts (whole path incl. loop iterations)",
                 worst_insns, unit="x")
    _print_table("Best-case cycles by instruction type", best_cycles_by_insn, unit=" cyc")
    _print_table("Worst-case cycles by instruction type", worst_cycles_by_insn, unit=" cyc")

    saved = []

    # 0) CSV: instructions as rows, best/worst-case counts+cycles as columns
    csv_path = write_insn_counts_csv(best_insns, worst_insns, cost_model,
                                      func_name=func_name, out_dir=out_dir)
    saved.append(csv_path)

    # 1) instruction-count bar chart, best vs worst
    n_bars = max(1, len(set(best_insns) | set(worst_insns)))
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * n_bars), 5))
    _grouped_bar_chart(ax, best_insns, "Best case", worst_insns, "Worst case",
                        "Instruction count",
                        f"{func_name}: instruction mix (best vs worst path)")
    fig.tight_layout()
    p1 = os.path.join(out_dir, f"{func_name}_instruction_mix.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2) cycles-spent-per-instruction-type bar chart, best vs worst
    n_bars = max(1, len(set(best_cycles_by_insn) | set(worst_cycles_by_insn)))
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * n_bars), 5))
    _grouped_bar_chart(ax, best_cycles_by_insn, "Best case", worst_cycles_by_insn, "Worst case",
                        "Cycles", f"{func_name}: cycles spent per instruction type")
    fig.tight_layout()
    p2 = os.path.join(out_dir, f"{func_name}_cycles_by_instruction.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3) per-block cost along the two critical paths
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, path, field, title, color in (
        (axes[0], result["best_path"], "cost_best", "best-case path", "#4C72B0"),
        (axes[1], result["worst_path"], "cost_worst", "worst-case path", "#C44E52"),
    ):
        labels, costs = _path_block_costs(g, path, field)
        ax.bar(range(len(labels)), costs, color=color)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Cycles")
        ax.set_title(f"{func_name}: block cost along {title}")
    fig.tight_layout()
    p3 = os.path.join(out_dir, f"{func_name}_path_block_costs.png")
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4) distribution of block costs across the whole loop-collapsed CFG
    all_best = [d.get("cost_best", d.get("cost", 0)) for _n, d in g.nodes(data=True)]
    all_worst = [d.get("cost_worst", d.get("cost", 0)) for _n, d in g.nodes(data=True)]
    fig, ax = plt.subplots(figsize=(7, 5))
    bins = max(5, min(20, len(set(all_best + all_worst)) or 1))
    ax.hist(all_best, bins=bins, alpha=0.6, label="Best-case block cost", color="#4C72B0")
    ax.hist(all_worst, bins=bins, alpha=0.6, label="Worst-case block cost", color="#C44E52")
    ax.set_xlabel("Cycles per block")
    ax.set_ylabel("Number of blocks")
    ax.set_title(f"{func_name}: distribution of block costs (post loop-collapse)")
    ax.legend()
    fig.tight_layout()
    p4 = os.path.join(out_dir, f"{func_name}_block_cost_distribution.png")
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    print("Saved:")
    for p in saved:
        print(f"  {p}")

    return saved