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
from matplotlib.ticker import ScalarFormatter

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


def _processor_physical_metrics(s):
    """Convert one processor's raw cycle counts into real, ISA-independent
    physical units using its clock frequency (freq_mhz) and active-mode
    wattage -- both carried on the summary dict by main.py, straight from
    that processor's cost-model JSON.

    Raw cycle counts are NOT a fair basis for comparing processors with
    different instruction sets: a "cycle" means a different amount of
    silicon work and a different amount of wall-clock time on an 8-bit AVR
    at 16MHz than it does on a dual-issue Cortex-M7 at 216MHz. Converting
    to seconds and joules removes both confounds -- what's left is the
    actual thing that matters: how long the entry function takes to run,
    and how much energy it burns doing it.

    Returns a dict with:
      freq_hz                         -- clock frequency, Hz
      bcet_time_s / wcet_time_s       -- entry-function runtime, seconds
      bcet_energy_j / wcet_energy_j   -- energy for one call, joules
                                          (= wattage * time)
      bcet_step_hz / wcet_step_hz     -- max sustainable call rate, Hz
                                          (= 1 / time)
    Missing freq_mhz/wattage (e.g. legacy "default" x86 sanity-check mode,
    which has no associated silicon) yield None for every derived field.
    """
    freq_mhz = s.get("freq_mhz")
    wattage = s.get("wattage")
    if not freq_mhz or wattage is None:
        return dict(freq_hz=None,
                    bcet_time_s=None, wcet_time_s=None,
                    bcet_energy_j=None, wcet_energy_j=None,
                    bcet_step_hz=None, wcet_step_hz=None)

    freq_hz = freq_mhz * 1e6
    b_cycles, w_cycles = s["best_cycles"], s["worst_cycles"]
    b_time = b_cycles / freq_hz
    w_time = w_cycles / freq_hz
    return dict(
        freq_hz=freq_hz,
        bcet_time_s=b_time, wcet_time_s=w_time,
        bcet_energy_j=wattage * b_time, wcet_energy_j=wattage * w_time,
        bcet_step_hz=(1.0 / b_time) if b_time else None,
        wcet_step_hz=(1.0 / w_time) if w_time else None,
    )


def write_processor_comparison_csv(summaries, func_name="function", out_dir="."):
    """Write one CSV comparing every processor: raw cycle counts AND their
    real-unit equivalents (seconds, joules, max sustainable call rate),
    sorted fastest (highest worst-case step frequency) to slowest. The
    real-unit columns are what actually supports comparing processors that
    don't share an instruction set -- see _processor_physical_metrics."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{func_name}_processor_comparison.csv")
    metrics = {name: _processor_physical_metrics(s) for name, s in summaries.items()}

    def sort_key(kv):
        name, s = kv
        step_hz = metrics[name]["wcet_step_hz"]
        # Processors with no freq/wattage (legacy sanity-check mode) sort
        # last, ranked amongst themselves by raw WCET cycles.
        return (step_hz is None, -(step_hz or 0), s["worst_cycles"])

    rows = sorted(summaries.items(), key=sort_key)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "processor", "freq_mhz", "wattage_w",
            "bcet_cycles", "wcet_cycles", "wcet_bcet_ratio",
            "bcet_time_s", "wcet_time_s",
            "bcet_energy_j", "wcet_energy_j",
            "bcet_max_step_hz", "wcet_max_step_hz",
        ])
        for name, s in rows:
            b, w = s["best_cycles"], s["worst_cycles"]
            ratio = (w / b) if b else float("nan")
            m = metrics[name]
            writer.writerow([
                name, s.get("freq_mhz"), s.get("wattage"),
                b, w, f"{ratio:.3f}",
                m["bcet_time_s"], m["wcet_time_s"],
                m["bcet_energy_j"], m["wcet_energy_j"],
                m["bcet_step_hz"], m["wcet_step_hz"],
            ])
    return path


def _place_nonoverlapping_labels(fig, ax, xs, ys, labels, color, fontsize=9):
    """Annotate each (x, y) point with its label, picking an offset that
    avoids overlapping any previously-placed label and stays inside the
    axes' own drawing area -- so nothing gets clipped off the edge of the
    figure. Pure matplotlib, no external dependency (no adjustText etc).

    `color` may be a single color (applied to every label) or a list the
    same length as `labels` (one color per point) -- the latter is what
    lets a combined best+worst chart color each label to match its point.

    Candidate offsets are tried in an order biased by each point's
    position within the data range: a point near the right edge prefers
    offsets that go left, a point near the top prefers offsets that go
    down, and so on -- so the common case (a point near a corner) tends
    to need only its first or second candidate rather than falling back
    to brute-force search every time.
    """
    fig.canvas.draw()  # need a renderer before any get_window_extent() call
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)

    colors = color if isinstance(color, (list, tuple)) else [color] * len(labels)

    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()

    base_offsets = [(10, 8), (10, -14), (-10, 8), (-10, -14),
                    (10, 22), (10, -28), (-10, 22), (-10, -28),
                    (28, 8), (-28, 8), (28, -14), (-28, -14)]

    placed_bboxes = []
    for x, y, label, color in zip(xs, ys, labels, colors):
        # Where is this point within the data range? Used to bias which
        # horizontal/vertical direction we try first.
        x_frac = (x - x_lo) / (x_hi - x_lo) if x_hi > x_lo else 0.5
        y_frac = (y - y_lo) / (y_hi - y_lo) if y_hi > y_lo else 0.5
        prefer_left = x_frac > 0.6
        prefer_down = y_frac > 0.6

        def _score(off):
            dx, dy = off
            s = 0
            if prefer_left and dx > 0:
                s += 1
            if prefer_down and dy > 0:
                s += 1
            return s

        candidates = sorted(base_offsets, key=_score)

        chosen_ann = None
        for dx, dy in candidates:
            ha = "right" if dx < 0 else "left"
            ann = ax.annotate(label, (x, y), textcoords="offset points",
                               xytext=(dx, dy), ha=ha, va="bottom",
                               fontsize=fontsize, color=color, fontweight="bold")
            fig.canvas.draw()
            bbox = ann.get_window_extent(renderer=renderer)
            inside = (bbox.x0 >= ax_bbox.x0 and bbox.x1 <= ax_bbox.x1 and
                      bbox.y0 >= ax_bbox.y0 and bbox.y1 <= ax_bbox.y1)
            overlaps = any(bbox.overlaps(pb) for pb in placed_bboxes)
            if inside and not overlaps:
                chosen_ann = ann
                break
            ann.remove()

        if chosen_ann is None:
            # Nothing avoided both overlap and clipping -- fall back to the
            # first candidate but nudge it back inside the axes rather than
            # leaving it hanging off the edge.
            dx, dy = candidates[0]
            ha = "right" if dx < 0 else "left"
            ann = ax.annotate(label, (x, y), textcoords="offset points",
                               xytext=(dx, dy), ha=ha, va="bottom",
                               fontsize=fontsize, color=color, fontweight="bold")
            fig.canvas.draw()
            bbox = ann.get_window_extent(renderer=renderer)
            shift_x = shift_y = 0
            if bbox.x1 > ax_bbox.x1:
                shift_x = ax_bbox.x1 - bbox.x1
            if bbox.x0 < ax_bbox.x0:
                shift_x = ax_bbox.x0 - bbox.x0
            if bbox.y1 > ax_bbox.y1:
                shift_y = ax_bbox.y1 - bbox.y1
            if bbox.y0 < ax_bbox.y0:
                shift_y = ax_bbox.y0 - bbox.y0
            if shift_x or shift_y:
                # convert the pixel shift into an updated offset-points tuple
                inv = ax.transData.inverted()
                disp_x, disp_y = ax.transData.transform((x, y))
                new_disp = (disp_x + dx * fig.dpi / 72 + shift_x,
                            disp_y + dy * fig.dpi / 72 + shift_y)
                ann.remove()
                ann = ax.annotate(label, (x, y), textcoords="offset points",
                                   xytext=(dx + shift_x * 72 / fig.dpi,
                                           dy + shift_y * 72 / fig.dpi),
                                   ha=ha, va="bottom", fontsize=fontsize,
                                   color=color, fontweight="bold")
                fig.canvas.draw()
                bbox = ann.get_window_extent(renderer=renderer)
            chosen_ann = ann

        placed_bboxes.append(bbox)


def _ranked_bar_chart(ax, ordered_names, vals, ylabel, title, color, value_fmt="{:.3g}"):
    """Single-series ranked bar chart (one bar per processor, already in
    the caller's chosen order), annotated with each bar's value. Used for
    the best-only and worst-only variants of the time/energy charts."""
    x = range(len(ordered_names))
    bars = ax.bar(list(x), vals, color=color)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(ordered_names, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                 value_fmt.format(v), ha="center", va="bottom", fontsize=8)


def _performance_vs_energy_scatter(out_path, series, title):
    """Plot one performance-vs-energy chart. `series` is a list of dicts,
    each `{"names": [...], "xs": [...], "ys": [...], "color": "#...",
    "suffix": "...", "legend": "..." or None}`.

    One dict -> a plain best-only or worst-only chart (empty suffix, no
    legend needed). Two dicts (best and worst) -> both cases plotted
    together: every processor gets two points, a thin gray line connects
    a processor's best-case point to its worst-case point so the spread
    is visible at a glance, and each label gets a " (best)"/" (worst)"
    suffix plus a matching point color so the two points for the same
    processor stay distinguishable. Linear axes with plain-decimal tick
    labels throughout (no scientific notation), and every label is placed
    to avoid overlapping any other label or spilling outside the axes.
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    all_xs = [x for s in series for x in s["xs"]]
    all_ys = [y for s in series for y in s["ys"]]

    # Connect same-processor best/worst points with a thin line so the
    # two-series ("both") chart reads as a spread, not just a scatter of
    # unrelated dots.
    if len(series) == 2:
        names_a, names_b = series[0]["names"], series[1]["names"]
        idx_b = {n: j for j, n in enumerate(names_b)}
        for i, n in enumerate(names_a):
            if n in idx_b:
                j = idx_b[n]
                ax.plot([series[0]["xs"][i], series[1]["xs"][j]],
                        [series[0]["ys"][i], series[1]["ys"][j]],
                        color="#AAAAAA", linewidth=1, zorder=1)

    for s in series:
        ax.scatter(s["xs"], s["ys"], s=90, color=s["color"], zorder=3,
                    label=s.get("legend"))

    x_span = max(all_xs) - min(all_xs) if len(all_xs) > 1 else (max(all_xs, default=1) or 1)
    y_span = max(all_ys) - min(all_ys) if len(all_ys) > 1 else (max(all_ys, default=1) or 1)
    ax.set_xlim(min(all_xs) - 0.18 * x_span, max(all_xs) + 0.22 * x_span)
    ax.set_ylim(min(all_ys) - 0.18 * y_span, max(all_ys) + 0.22 * y_span)

    label_xs, label_ys, label_texts, label_colors = [], [], [], []
    for s in series:
        for n, x, y in zip(s["names"], s["xs"], s["ys"]):
            label_texts.append(n + s["suffix"])
            label_xs.append(x)
            label_ys.append(y)
            label_colors.append(s["color"])
    _place_nonoverlapping_labels(fig, ax, label_xs, label_ys, label_texts, label_colors)

    ax.set_xlabel("Maximum Step Frequency (Hz)")
    ax.set_ylabel("Energy per Step (J)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    plain_fmt = ScalarFormatter(useOffset=False)
    plain_fmt.set_scientific(False)
    ax.xaxis.set_major_formatter(plain_fmt)
    ax.yaxis.set_major_formatter(plain_fmt)

    if len(series) > 1 and any(s.get("legend") for s in series):
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compare_processors(summaries, func_name="function", out_dir=".", top_n=20):
    """Given `summaries`: {processor_name -> {"best_cycles", "worst_cycles",
    "best_insn_counts", "worst_insn_counts", "freq_mhz", "wattage"}}, save:

      0. <func>_processor_comparison.csv -- cycles AND their real-unit
         equivalents (seconds, joules, max sustainable call rate Hz) per
         processor -- see _processor_physical_metrics for why raw cycles
         alone aren't a fair cross-ISA comparison.

    Every remaining chart is produced in three variants -- best-case only,
    worst-case only, and both cases together -- since sometimes you want
    to see just one bound and sometimes you want the spread between them:

      <func>_processor_time_best.png / _worst.png / _both.png
         Runtime in microseconds (log scale), one bar per processor.
         _both.png is the grouped bar (BCET and WCET side by side); the
         best/worst-only versions are single-series ranked bars.
      <func>_processor_energy_best.png / _worst.png / _both.png
         Energy per call in microjoules (log scale), same layout.
      <func>_processor_performance_vs_energy_best.png / _worst.png / _both.png
         Scatter of max sustainable call rate (Hz, x-axis) vs energy per
         call (J, y-axis), linear axes with plain-decimal tick labels.
         _best.png / _worst.png plot one point per processor (its
         best-case or worst-case figures respectively); _both.png plots
         BOTH points for every processor -- twice as many points as the
         single-case charts -- colored and labeled by case, with a thin
         line connecting each processor's best-case point to its
         worst-case point so the spread is visible at a glance.

    Processors missing freq_mhz/wattage (the legacy x86 "default" sanity
    -check mode, which has no real silicon behind it) are included in the
    CSV but skipped in every chart below, since there's nothing physical
    to convert their cycle counts into.

    Returns the list of saved file paths (CSV first, then PNGs).
    """
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    if not summaries:
        print("No processor results to compare.")
        return saved

    csv_path = write_processor_comparison_csv(summaries, func_name=func_name, out_dir=out_dir)
    saved.append(csv_path)

    metrics = {name: _processor_physical_metrics(s) for name, s in summaries.items()}
    # Only processors with a real freq_mhz/wattage can be converted to
    # actual time/energy -- everything downstream of here is restricted to
    # those, so the physical-unit charts never silently plot a nonsense
    # zero/None for the legacy sanity-check target.
    physical_names = [n for n in summaries if metrics[n]["wcet_step_hz"] is not None]
    skipped = [n for n in summaries if n not in physical_names]
    if skipped:
        print(f"Note: skipping physical-unit charts for {skipped} "
              f"(no freq_mhz/wattage in their cost model).")

    if not physical_names:
        print("No processor has freq/wattage info -- skipping time/energy/"
              "scatter charts (only the cycle-count CSV was written).")
        print("Saved:")
        for p in saved:
            print(f"  {p}")
        return saved

    BEST_COLOR, WORST_COLOR = "#4C72B0", "#C44E52"

    # Two separate orderings: each single-case chart is ranked by its own
    # metric (fastest -> slowest for that case), while the combined "both"
    # charts use the worst-case ordering throughout so every processor's
    # best/worst bars or points line up consistently within that chart.
    order_by_best = sorted(physical_names, key=lambda n: -metrics[n]["bcet_step_hz"])
    order_by_worst = sorted(physical_names, key=lambda n: -metrics[n]["wcet_step_hz"])
    ordered_names = order_by_worst  # kept for the printed summary table below

    # ---- time charts (microseconds) ----------------------------------
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(order_by_best)), 5.5))
    _ranked_bar_chart(ax, order_by_best,
                       [metrics[n]["bcet_time_s"] * 1e6 for n in order_by_best],
                       "Entry-function runtime (\u00b5s, log scale)",
                       f"{func_name}: best-case runtime across processors", BEST_COLOR,
                       value_fmt="{:.3g}\u00b5s")
    fig.tight_layout()
    p = os.path.join(out_dir, f"{func_name}_processor_time_best.png")
    fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(order_by_worst)), 5.5))
    _ranked_bar_chart(ax, order_by_worst,
                       [metrics[n]["wcet_time_s"] * 1e6 for n in order_by_worst],
                       "Entry-function runtime (\u00b5s, log scale)",
                       f"{func_name}: worst-case runtime across processors", WORST_COLOR,
                       value_fmt="{:.3g}\u00b5s")
    fig.tight_layout()
    p = os.path.join(out_dir, f"{func_name}_processor_time_worst.png")
    fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    n_bars = max(1, len(order_by_worst))
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * n_bars), 5.5))
    x = range(len(order_by_worst))
    width = 0.38
    b_us = [metrics[n]["bcet_time_s"] * 1e6 for n in order_by_worst]
    w_us = [metrics[n]["wcet_time_s"] * 1e6 for n in order_by_worst]
    ax.bar([i - width / 2 for i in x], b_us, width, label="Best case (BCET)", color=BEST_COLOR)
    ax.bar([i + width / 2 for i in x], w_us, width, label="Worst case (WCET)", color=WORST_COLOR)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(order_by_worst, rotation=45, ha="right")
    ax.set_ylabel("Entry-function runtime (\u00b5s, log scale)")
    ax.set_title(f"{func_name}: runtime across processors (real time, not raw cycles)")
    ax.legend()
    fig.tight_layout()
    p1 = os.path.join(out_dir, f"{func_name}_processor_time_both.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # ---- energy charts (microjoules) ----------------------------------
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(order_by_best)), 5.5))
    _ranked_bar_chart(ax, order_by_best,
                       [metrics[n]["bcet_energy_j"] * 1e6 for n in order_by_best],
                       "Energy per call (\u00b5J, log scale)",
                       f"{func_name}: best-case energy per call across processors", BEST_COLOR,
                       value_fmt="{:.3g}\u00b5J")
    fig.tight_layout()
    p = os.path.join(out_dir, f"{func_name}_processor_energy_best.png")
    fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(order_by_worst)), 5.5))
    _ranked_bar_chart(ax, order_by_worst,
                       [metrics[n]["wcet_energy_j"] * 1e6 for n in order_by_worst],
                       "Energy per call (\u00b5J, log scale)",
                       f"{func_name}: worst-case energy per call across processors", WORST_COLOR,
                       value_fmt="{:.3g}\u00b5J")
    fig.tight_layout()
    p = os.path.join(out_dir, f"{func_name}_processor_energy_worst.png")
    fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    fig, ax = plt.subplots(figsize=(max(6, 0.8 * n_bars), 5.5))
    b_uj = [metrics[n]["bcet_energy_j"] * 1e6 for n in order_by_worst]
    w_uj = [metrics[n]["wcet_energy_j"] * 1e6 for n in order_by_worst]
    ax.bar([i - width / 2 for i in x], b_uj, width, label="Best case (BCET)", color=BEST_COLOR)
    ax.bar([i + width / 2 for i in x], w_uj, width, label="Worst case (WCET)", color=WORST_COLOR)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(order_by_worst, rotation=45, ha="right")
    ax.set_ylabel("Energy per call (\u00b5J, log scale)")
    ax.set_title(f"{func_name}: energy per call across processors")
    ax.legend()
    fig.tight_layout()
    p2 = os.path.join(out_dir, f"{func_name}_processor_energy_both.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # ---- performance-vs-energy scatter (best / worst / both) ----------
    p3_best = os.path.join(out_dir, f"{func_name}_processor_performance_vs_energy_best.png")
    _performance_vs_energy_scatter(
        p3_best,
        [dict(names=order_by_best,
              xs=[metrics[n]["bcet_step_hz"] for n in order_by_best],
              ys=[metrics[n]["bcet_energy_j"] for n in order_by_best],
              color=BEST_COLOR, suffix="", legend=None)],
        "Microcontroller Performance vs Energy Consumption (best case)")
    saved.append(p3_best)

    p3_worst = os.path.join(out_dir, f"{func_name}_processor_performance_vs_energy_worst.png")
    _performance_vs_energy_scatter(
        p3_worst,
        [dict(names=order_by_worst,
              xs=[metrics[n]["wcet_step_hz"] for n in order_by_worst],
              ys=[metrics[n]["wcet_energy_j"] for n in order_by_worst],
              color=WORST_COLOR, suffix="", legend=None)],
        "Microcontroller Performance vs Energy Consumption (worst case)")
    saved.append(p3_worst)

    p3_both = os.path.join(out_dir, f"{func_name}_processor_performance_vs_energy_both.png")
    _performance_vs_energy_scatter(
        p3_both,
        [dict(names=order_by_worst,
              xs=[metrics[n]["bcet_step_hz"] for n in order_by_worst],
              ys=[metrics[n]["bcet_energy_j"] for n in order_by_worst],
              color=BEST_COLOR, suffix=" (best)", legend="Best case (BCET)"),
         dict(names=order_by_worst,
              xs=[metrics[n]["wcet_step_hz"] for n in order_by_worst],
              ys=[metrics[n]["wcet_energy_j"] for n in order_by_worst],
              color=WORST_COLOR, suffix=" (worst)", legend="Worst case (WCET)")],
        "Microcontroller Performance vs Energy Consumption (best & worst case)")
    saved.append(p3_both)

    print(f"\n=== Processor comparison for '{func_name}' ===\n")
    width = max(len(n) for n in ordered_names)
    print(f"  {'processor':<{width}}  {'BCET (s)':>12}  {'WCET (s)':>12}  "
          f"{'BCET (J)':>12}  {'WCET (J)':>12}  {'max Hz':>12}")
    for n in ordered_names:
        m = metrics[n]
        print(f"  {n:<{width}}  {m['bcet_time_s']:>12.3e}  {m['wcet_time_s']:>12.3e}  "
              f"{m['bcet_energy_j']:>12.3e}  {m['wcet_energy_j']:>12.3e}  "
              f"{m['wcet_step_hz']:>12.3e}")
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