"""
loops.py
--------
Detects loops (back edges + natural loop bodies) in the block CFG and
collapses each loop (innermost first) into a single super-node whose
best/worst cost equals bound * per-iteration cost, using user supplied
loop bounds. After all loops are collapsed the graph is a DAG and a
straightforward longest/shortest-path DP gives the WCET/BCET.
"""

from collections import defaultdict, Counter
import networkx as nx


def find_back_edges(g, entry):
    """Classic DFS-based back-edge detection (edges to a node still on the
    recursion stack). Returns list of (u, v) edges."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in g.nodes}
    back_edges = []

    def visit(u):
        color[u] = GRAY
        for v in g.successors(u):
            if color[v] == WHITE:
                visit(v)
            elif color[v] == GRAY:
                back_edges.append((u, v))
            # BLACK => forward/cross edge, ignore
        color[u] = BLACK

    # visit from entry, and from any unreached node too (defensive)
    if entry in g:
        visit(entry)
    for n in list(g.nodes):
        if color[n] == WHITE:
            visit(n)
    return back_edges


def natural_loop(g, header, tails):
    """Standard natural-loop algorithm, extended to multiple latches
    (multiple back edges into the same header)."""
    loop = {header}
    stack = []
    for t in tails:
        if t not in loop:
            loop.add(t)
            stack.append(t)
    while stack:
        m = stack.pop()
        for p in g.predecessors(m):
            if p not in loop:
                loop.add(p)
                stack.append(p)
    return loop


def loop_header_label(g, header):
    data = g.nodes[header]
    return data.get("loop_header_label") or data.get("label") or f"__block_{header}"


def find_all_loop_headers(g, entry):
    """One-shot scan (no collapsing) to report every loop's header label,
    used up front to ask the user for bounds before doing real work."""
    back_edges = find_back_edges(g, entry)
    headers = defaultdict(list)
    for u, v in back_edges:
        headers[v].append(u)
    return {loop_header_label(g, h): h for h in headers}


def _node_cost_best(g, n):
    d = g.nodes[n]
    return d["cost_best"] if "cost_best" in d else d["cost"]


def _node_cost_worst(g, n):
    d = g.nodes[n]
    return d["cost_worst"] if "cost_worst" in d else d["cost"]


def _node_insn_counts_best(g, n):
    d = g.nodes[n]
    return d["insn_counts_best"] if "insn_counts_best" in d else d.get("insn_counts", Counter())


def _node_insn_counts_worst(g, n):
    d = g.nodes[n]
    return d["insn_counts_worst"] if "insn_counts_worst" in d else d.get("insn_counts", Counter())


def _scale_counter(counter, factor):
    return Counter({k: v * factor for k, v in counter.items()})


def _collapse_one_loop(g, header, tails, loop_nodes, bounds, next_id):
    # Sub-DAG: induced edges among loop_nodes, minus the back edges themselves.
    back_edge_set = {(t, header) for t in tails}
    sub = nx.DiGraph()
    sub.add_nodes_from(loop_nodes)
    for u in loop_nodes:
        for v in g.successors(u):
            if v in loop_nodes and (u, v) not in back_edge_set:
                sub.add_edge(u, v)

    topo = list(nx.topological_sort(sub))
    dp_best = {}
    dp_worst = {}
    parent_best = {}
    parent_worst = {}
    for n in topo:
        preds = list(sub.predecessors(n))
        if n == header or not preds:
            dp_best[n] = _node_cost_best(g, n)
            dp_worst[n] = _node_cost_worst(g, n)
            parent_best[n] = None
            parent_worst[n] = None
        else:
            bp = min(preds, key=lambda p: dp_best[p])
            wp = max(preds, key=lambda p: dp_worst[p])
            dp_best[n] = _node_cost_best(g, n) + dp_best[bp]
            dp_worst[n] = _node_cost_worst(g, n) + dp_worst[wp]
            parent_best[n] = bp
            parent_worst[n] = wp

    iter_best = min(dp_best[t] for t in tails)
    iter_worst = max(dp_worst[t] for t in tails)
    best_tail = min(tails, key=lambda t: dp_best[t])
    worst_tail = max(tails, key=lambda t: dp_worst[t])

    def trace_insn_counts(parent, node_fn, tail):
        counts = Counter()
        n = tail
        while n is not None:
            counts += node_fn(g, n)
            n = parent.get(n)
        return counts

    # instruction mix for a single traversal of the loop body along the
    # same best/worst chain used to derive iter_best/iter_worst above
    iter_insn_best = trace_insn_counts(parent_best, _node_insn_counts_best, best_tail)
    iter_insn_worst = trace_insn_counts(parent_worst, _node_insn_counts_worst, worst_tail)

    label = loop_header_label(g, header)
    if label not in bounds:
        raise KeyError(label)
    bound_min, bound_max = bounds[label]

    # Gather boundary edges before we mutate the graph.
    entry_edges = []   # (outside_node, header, kind) -> redirect to new node
    exit_edges = []    # (loop_node, outside_node) -> redirect from new node
    for u in loop_nodes:
        for p in g.predecessors(u):
            if p not in loop_nodes:
                entry_edges.append((p, u, g.edges[p, u].get("kind")))
        for s in g.successors(u):
            if s not in loop_nodes:
                exit_edges.append(s)

    # Detect loop shape: a "pretest" loop (for/while, compiled by gcc as a
    # jump straight to the header's condition check before the first
    # iteration) executes the header bound+1 times: once "true" per body
    # iteration plus one final "false" check that exits. A "do-while" loop
    # is instead entered by falling straight into the body with no separate
    # pre-check, and the header runs exactly bound times. We default to
    # assuming pretest (the common case for `for`/`while`) unless the only
    # entry is a single plain fallthrough into the header itself, which is
    # the do-while signature.
    header_entries = [e for e in entry_edges if e[1] == header]
    is_do_while = (len(header_entries) == 1 and header_entries[0][2] == "fallthrough")

    if is_do_while:
        new_cost_best = bound_min * iter_best
        new_cost_worst = bound_max * iter_worst
        new_insn_best = _scale_counter(iter_insn_best, bound_min)
        new_insn_worst = _scale_counter(iter_insn_worst, bound_max)
    else:
        new_cost_best = bound_min * iter_best + _node_cost_best(g, header)
        new_cost_worst = bound_max * iter_worst + _node_cost_worst(g, header)
        new_insn_best = _scale_counter(iter_insn_best, bound_min) + _node_insn_counts_best(g, header)
        new_insn_worst = _scale_counter(iter_insn_worst, bound_max) + _node_insn_counts_worst(g, header)

    entry_preds = [p for p, _u, _k in entry_edges]

    g.add_node(next_id, cost_best=new_cost_best, cost_worst=new_cost_worst,
               insn_counts_best=new_insn_best, insn_counts_worst=new_insn_worst,
               is_exit=False, is_loop=True, loop_header_label=label,
               bound_min=bound_min, bound_max=bound_max,
               iter_best=iter_best, iter_worst=iter_worst,
               label=f"<loop {label} x[{bound_min},{bound_max}]>")

    for p in set(entry_preds):
        g.add_edge(p, next_id, kind="loop-entry")
    for s in set(exit_edges):
        g.add_edge(next_id, s, kind="loop-exit")

    g.remove_nodes_from(loop_nodes)
    return next_id


def collapse_all_loops(g, entry, bounds):
    """Repeatedly find the smallest (innermost) remaining loop and collapse
    it, until the graph has no back edges (i.e. is a DAG). Mutates g in
    place. Raises KeyError(label) if a needed bound is missing.
    Returns the (possibly updated) entry node id, since the original entry
    node may itself be absorbed into a collapsed loop."""
    next_id = max(g.nodes) + 1
    while True:
        back_edges = find_back_edges(g, entry)
        if not back_edges:
            break
        headers = defaultdict(list)
        for u, v in back_edges:
            headers[v].append(u)

        candidates = []
        for header, tails in headers.items():
            nodes = natural_loop(g, header, tails)
            candidates.append((len(nodes), header, tails, nodes))
        candidates.sort(key=lambda c: c[0])
        _, header, tails, loop_nodes = candidates[0]

        collapsed_id = _collapse_one_loop(g, header, tails, loop_nodes, bounds, next_id)
        if entry in loop_nodes:
            entry = collapsed_id
        next_id += 1
    return g, entry
