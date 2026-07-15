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

In addition to the original best-vs-worst comparison charts, this module
also produces a set of charts focused purely on the worst case: ranked
(not side-by-side) bar charts limited to the top contributors, each
paired with a cumulative-% Pareto line, plus a "concentration" donut
chart. The worst-case path after loop collapsing can still contain
thousands of nodes (mostly tiny non-loop blocks), which is why the old
"every block on the path" chart rendered as an unreadable smear -- these
new charts aggregate and rank instead of plotting everything.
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


# --------------------------------------------------------------------------
# Worst-case-only helpers: ranked bar + cumulative-% Pareto line, and a
# ranked bar with an explicit "everything else" bucket so the chart stays
# readable no matter how many distinct items (instructions, blocks, loops)
# there are.
# --------------------------------------------------------------------------

def _ranked_pareto_chart(ax, counter, ylabel, title, top_n=20, unit=""):
    """Bar chart of the top `top_n` items (descending), plus a cumulative
    percentage-of-total line on a secondary axis -- makes it immediately
    clear how concentrated the cost is (e.g. "80% of cycles come from
    these 5 instructions")."""
    total = sum(counter.values())
    items = counter.most_common(top_n)
    if not items or total == 0:
        ax.set_title(title + " (no data)")
        return
    labels = [k for k, _v in items]
    vals = [v for _k, v in items]

    x = range(len(labels))
    ax.bar(x, vals, color="#C44E52")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    running = 0
    cum_pct = []
    for v in vals:
        running += v
        cum_pct.append(100.0 * running / total)

    ax2 = ax.twinx()
    ax2.plot(list(x), cum_pct, color="black", marker="o", markersize=3, linewidth=1.5)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Cumulative % of total")
    ax2.axhline(100, color="gray", linewidth=0.5, linestyle="--")

    shown_pct = 100.0 * sum(vals) / total
    ax.text(0.99, 0.95, f"top {len(labels)} = {shown_pct:.1f}% of total{unit}",
             transform=ax.transAxes, ha="right", va="top", fontsize=8,
             bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))


def _top_node_costs(g, nodes, cost_field, top_n=20):
    """Rank the given graph nodes (blocks and/or collapsed loops) by
    `cost_field` and return (top items, total-across-all-nodes) -- this
    is what keeps the worst-case "where does the time go" chart readable
    even when the collapsed CFG has thousands of nodes on the critical
    path."""
    items = []
    for n in nodes:
        d = g.nodes[n]
        label = d.get("label") or f"block{n}"
        cost = d.get(cost_field, d.get("cost", 0))
        if cost > 0:
            items.append((label, cost))
    items.sort(key=lambda t: -t[1])
    total = sum(c for _l, c in items)
    return items[:top_n], total


def _hotspot_bar_and_donut(fig, items_top, total, title_prefix, top_n=20):
    """One figure, two panels: a ranked bar+Pareto chart of the top
    contributors, and a donut chart showing how much of the total those
    top contributors account for vs. everything else."""
    ax_bar, ax_donut = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.2, 1]})

    if not items_top or total == 0:
        ax_bar.set_title(title_prefix + " (no data)")
        ax_donut.axis("off")
        return

    labels = [t[0] for t in items_top]
    vals = [t[1] for t in items_top]

    x = range(len(labels))
    ax_bar.bar(x, vals, color="#C44E52")
    ax_bar.set_xticks(list(x))
    ax_bar.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax_bar.set_ylabel("Worst-case cycles")
    ax_bar.set_title(f"{title_prefix}: top {len(labels)} contributors")

    running, cum_pct = 0, []
    for v in vals:
        running += v
        cum_pct.append(100.0 * running / total)
    ax2 = ax_bar.twinx()
    ax2.plot(list(x), cum_pct, color="black", marker="o", markersize=3, linewidth=1.5)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Cumulative % of shown total")

    shown = sum(vals)
    other = max(total - shown, 0)
    donut_vals = [shown, other] if other > 0 else [shown]
    donut_labels = [f"top {len(labels)}", "everything else"] if other > 0 else [f"top {len(labels)} (100%)"]
    colors = ["#C44E52", "#DDDDDD"] if other > 0 else ["#C44E52"]
    ax_donut.pie(
        donut_vals, labels=donut_labels, colors=colors, autopct="%1.1f%%",
        pctdistance=0.75, startangle=90,
        wedgeprops=dict(width=0.4))
    ax_donut.set_title("Share of worst-case cycles")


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


def write_processor_comparison_csv(summaries, func_name="function", out_dir="."):
    """Write one CSV comparing every processor: bcet_cycles, wcet_cycles,
    and wcet/bcet ratio, sorted fastest (lowest WCET) to slowest."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{func_name}_processor_comparison.csv")
    rows = sorted(summaries.items(), key=lambda kv: kv[1]["worst_cycles"])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["processor", "bcet_cycles", "wcet_cycles", "wcet_bcet_ratio"])
        for name, s in rows:
            b, w = s["best_cycles"], s["worst_cycles"]
            ratio = (w / b) if b else float("nan")
            writer.writerow([name, b, w, f"{ratio:.3f}"])
    return path


def compare_processors(summaries, func_name="function", out_dir=".", top_n=20):
    """Given `summaries`: {processor_name -> {"best_cycles", "worst_cycles",
    "best_insn_counts", "worst_insn_counts"}}, save:
      0. <func>_processor_comparison.csv   -- bcet/wcet/ratio per processor
      1. <func>_processor_bcet_vs_wcet.png -- grouped bar, BCET vs WCET per
         processor (x-axis sorted fastest -> slowest by WCET)
      2. <func>_processor_wcet_ranked.png  -- single ranked bar of WCET per
         processor, annotated with cycle counts, fastest -> slowest

    Returns the list of saved file paths (CSV first, then PNGs).
    """
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    if not summaries:
        print("No processor results to compare.")
        return saved

    csv_path = write_processor_comparison_csv(summaries, func_name=func_name, out_dir=out_dir)
    saved.append(csv_path)

    ordered_names = sorted(summaries, key=lambda n: summaries[n]["worst_cycles"])
    best_counter = Counter({n: summaries[n]["best_cycles"] for n in ordered_names})
    worst_counter = Counter({n: summaries[n]["worst_cycles"] for n in ordered_names})

    # 1) grouped bar: BCET vs WCET per processor
    n_bars = max(1, len(ordered_names))
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * n_bars), 5.5))
    x = range(len(ordered_names))
    width = 0.38
    b_vals = [best_counter[n] for n in ordered_names]
    w_vals = [worst_counter[n] for n in ordered_names]
    ax.bar([i - width / 2 for i in x], b_vals, width, label="Best case (BCET)", color="#4C72B0")
    ax.bar([i + width / 2 for i in x], w_vals, width, label="Worst case (WCET)", color="#C44E52")
    ax.set_xticks(list(x))
    ax.set_xticklabels(ordered_names, rotation=45, ha="right")
    ax.set_ylabel("Cycles")
    ax.set_title(f"{func_name}: BCET vs WCET across processors")
    ax.legend()
    fig.tight_layout()
    p1 = os.path.join(out_dir, f"{func_name}_processor_bcet_vs_wcet.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2) ranked WCET-only bar, annotated, fastest -> slowest
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * n_bars), 5.5))
    bars = ax.bar(list(x), w_vals, color="#C44E52")
    ax.set_xticks(list(x))
    ax.set_xticklabels(ordered_names, rotation=45, ha="right")
    ax.set_ylabel("Worst-case cycles (WCET)")
    ax.set_title(f"{func_name}: WCET ranked across processors (fastest -> slowest)")
    for rect, v in zip(bars, w_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                f"{v}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p2 = os.path.join(out_dir, f"{func_name}_processor_wcet_ranked.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    print(f"\n=== Processor comparison for '{func_name}' ===\n")
    width = max(len(n) for n in ordered_names)
    print(f"  {'processor':<{width}}  {'BCET':>10}  {'WCET':>10}  {'ratio':>7}")
    for n in ordered_names:
        b, w = best_counter[n], worst_counter[n]
        ratio = (w / b) if b else float("nan")
        print(f"  {n:<{width}}  {b:>10}  {w:>10}  {ratio:>7.3f}")
    print()

    print("Saved:")
    for p in saved:
        print(f"  {p}")

    return saved


def show_stats(g, result, cost_model, func_name="function", out_dir=".", top_n=20):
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

      Worst-case-only (ranked, not side-by-side, so they stay readable no
      matter how many distinct instructions/blocks there are):
      5. <func>_worst_instruction_mix_ranked.png -- top instructions by
         worst-case count, with a cumulative-% Pareto line
      6. <func>_worst_cycles_by_instruction_ranked.png -- top instructions
         by worst-case cycles, with a cumulative-% Pareto line
      7. <func>_worst_case_hotspots.png -- top blocks/loops on the
         worst-case path by cycle contribution, plus a donut showing how
         much of the total those top contributors account for
      8. <func>_worst_case_hotspots_all_nodes.png -- same as #7, but
         ranked across every node in the loop-collapsed graph rather than
         just the single worst-case path (useful when the worst path and
         the "biggest loops overall" differ)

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

    # 5) worst-case instruction counts, ranked + Pareto (no best-case clutter)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    _ranked_pareto_chart(ax, worst_insns, "Instruction count",
                          f"{func_name}: worst-case instruction mix (top {top_n})",
                          top_n=top_n, unit="x")
    fig.tight_layout()
    p5 = os.path.join(out_dir, f"{func_name}_worst_instruction_mix_ranked.png")
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6) worst-case cycles-by-instruction, ranked + Pareto
    fig, ax = plt.subplots(figsize=(10, 5.5))
    _ranked_pareto_chart(ax, worst_cycles_by_insn, "Cycles",
                          f"{func_name}: worst-case cycles by instruction (top {top_n})",
                          top_n=top_n, unit=" cyc")
    fig.tight_layout()
    p6 = os.path.join(out_dir, f"{func_name}_worst_cycles_by_instruction_ranked.png")
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # 7) worst-case hotspots along the worst-case path: which blocks/loops
    # actually account for the cycles, ranked + share-of-total donut. This
    # replaces "plot every block on the path" (unreadable once the path has
    # thousands of tiny blocks) with "plot what actually matters".
    top_items, path_total = _top_node_costs(g, result["worst_path"], "cost_worst", top_n=top_n)
    fig = plt.figure(figsize=(13, 5.5))
    _hotspot_bar_and_donut(fig, top_items, path_total,
                            f"{func_name}: worst-case path", top_n=top_n)
    fig.tight_layout()
    p7 = os.path.join(out_dir, f"{func_name}_worst_case_hotspots.png")
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7)

    # 8) same idea, but ranked across every node in the collapsed graph
    # (not just the single worst-case path) -- catches loops that are
    # individually huge but happen to sit on a branch other than the exact
    # worst path.
    all_items, all_total = _top_node_costs(g, list(g.nodes), "cost_worst", top_n=top_n)
    fig = plt.figure(figsize=(13, 5.5))
    _hotspot_bar_and_donut(fig, all_items, all_total,
                            f"{func_name}: whole graph", top_n=top_n)
    fig.tight_layout()
    p8 = os.path.join(out_dir, f"{func_name}_worst_case_hotspots_all_nodes.png")
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(p8)

    print("Saved:")
    for p in saved:
        print(f"  {p}")

    return saved