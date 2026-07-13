"""
path_search.py
---------------
Once the CFG is a DAG (all loops collapsed into single super-nodes with
cost_best/cost_worst already multiplied by their bounds), compute the
overall best-case (shortest) and worst-case (longest) path cost from the
entry node to any exit (`ret`) node, plus the actual path taken for each,
via straightforward DP over a topological order.
"""

from collections import Counter

import networkx as nx


def _cost_best(g, n):
    d = g.nodes[n]
    return d["cost_best"] if "cost_best" in d else d["cost"]


def _cost_worst(g, n):
    d = g.nodes[n]
    return d["cost_worst"] if "cost_worst" in d else d["cost"]


def _insn_counts_best(g, n):
    d = g.nodes[n]
    return d["insn_counts_best"] if "insn_counts_best" in d else d.get("insn_counts", Counter())


def _insn_counts_worst(g, n):
    d = g.nodes[n]
    return d["insn_counts_worst"] if "insn_counts_worst" in d else d.get("insn_counts", Counter())


def analyze_paths(g, entry):
    """Returns dict with best/worst total cycle counts and the node path
    achieving each."""
    topo = list(nx.topological_sort(g))

    dp_best = {}
    dp_worst = {}
    parent_best = {}
    parent_worst = {}
    insn_best = {}
    insn_worst = {}

    for n in topo:
        preds = list(g.predecessors(n))
        preds = [p for p in preds if p in dp_best]  # only already-processed preds
        if n == entry or not preds:
            dp_best[n] = _cost_best(g, n)
            dp_worst[n] = _cost_worst(g, n)
            parent_best[n] = None
            parent_worst[n] = None
            insn_best[n] = _insn_counts_best(g, n)
            insn_worst[n] = _insn_counts_worst(g, n)
        else:
            bp = min(preds, key=lambda p: dp_best[p])
            wp = max(preds, key=lambda p: dp_worst[p])
            dp_best[n] = _cost_best(g, n) + dp_best[bp]
            dp_worst[n] = _cost_worst(g, n) + dp_worst[wp]
            parent_best[n] = bp
            parent_worst[n] = wp
            insn_best[n] = _insn_counts_best(g, n) + insn_best[bp]
            insn_worst[n] = _insn_counts_worst(g, n) + insn_worst[wp]

    exit_nodes = [n for n, d in g.nodes(data=True) if d.get("is_exit")]
    if not exit_nodes:
        # fall back: any node with no successors
        exit_nodes = [n for n in g.nodes if g.out_degree(n) == 0]

    best_exit = min(exit_nodes, key=lambda n: dp_best[n])
    worst_exit = max(exit_nodes, key=lambda n: dp_worst[n])

    def trace(parent, n):
        path = []
        while n is not None:
            path.append(n)
            n = parent.get(n)
        return list(reversed(path))

    return {
        "best_cycles": dp_best[best_exit],
        "worst_cycles": dp_worst[worst_exit],
        "best_path": trace(parent_best, best_exit),
        "worst_path": trace(parent_worst, worst_exit),
        "best_insn_counts": insn_best[best_exit],
        "worst_insn_counts": insn_worst[worst_exit],
    }
