"""
loop_bounds.py
--------------
Two jobs, both done on the C **source** AST, before anything is handed to
gcc:

1.  MARK every `for`/`while`/`do-while` loop reachable from the entry
    function with a globally-unique, stable id, by injecting a call to a
    fictitious extern function `__wcet_marker_<id>(void)` as the first
    statement of the loop body. This function is never defined and never
    linked (we only ever run `gcc -S`), so it costs nothing at runtime --
    it exists purely so that a `call __wcet_marker_<id>` instruction shows
    up, verbatim, inside the compiled block that belongs to that loop.
    That instruction is then used (see asmcfg.find_loop_markers) to
    recover which loop is which in the compiled CFG, instead of depending
    on gcc's arbitrary, compiler-version/opt-level-dependent `.L4`/`.L9`
    label numbering.

2.  INFER the trip count of every loop that has a simple, static
    "counting" shape directly from the AST:

        for (i = <const>; i <cmp> <const-ish>; i += <const>) ...

    where the bound and step don't depend on anything computed at run
    time. When this succeeds we get an exact [min, max] bound and the
    human is never asked about that loop at all. When it doesn't (the
    bound depends on a parameter, a global, a computed value, or the loop
    is a `while`/`do-while` whose condition isn't a simple counter), we
    fall back to asking the human -- but we show them the actual C loop
    header and its source location, not a wall of assembly.

This module only ever touches the AST of the *entry* function (the one
that is about to be compiled and analyzed); by the time it runs, any
inlining (inline_unroll.flatten_c_file) has already happened, so every
loop reachable from the entry point already lives inside that one
function body.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from pycparser import c_ast, c_generator


MARKER_PREFIX = "__wcet_marker_"

# Matches the call instruction a marker compiles down to, so the compiled
# CFG can be tied back to the exact source loop that produced each block --
# this is the only place in the whole pipeline that ever looks at a raw
# assembly line to find a loop, and it's looking for OUR label, not gcc's.
#
# The mnemonic itself is architecture-dependent even though the callee name
# is always literally "__wcet_marker_<id>": x86-64 emits `call`, ARM
# (Thumb-2 or classic) emits `bl`, and AVR emits `call` for calls to an
# external/undefined symbol like this marker (or, rarely, `rcall` if a
# future AVR toolchain decided it was in relative-branch range) -- so all
# of those are accepted here rather than hard-coding just `call`.
MARKER_CALL_RE = re.compile(
    r"^(?:call|bl|rcall)\s+" + re.escape(MARKER_PREFIX) + r"(\d+)(?:@PLT)?\b")


@dataclass
class LoopInfo:
    marker_id: int
    kind: str                      # 'for' | 'while' | 'do-while'
    file: str
    line: int
    header_text: str               # e.g. "for (i = 0; i < n; i++)"
    resolved: bool
    bound: Optional[tuple] = None  # (min, max) if resolved
    estimated: bool = False        # True if bound is a calculated [min, max]
                                    # bracket (e.g. because it depends on an
                                    # enclosing loop's counter) rather than
                                    # one exact trip count


# --------------------------------------------------------------------------
# Constant folding over the tiny subset of C expressions that show up in
# loop bounds ("N", "N+1", "SIZE-1", "-1", ...).
# --------------------------------------------------------------------------

def _eval_const(node, consts=None):
    """Best-effort constant fold. Returns int or None if not statically
    knowable (e.g. it references something whose value isn't fixed at
    compile time).

    `consts` is an optional {name: int} table of compile-time-constant
    variables (const-qualified globals/locals with a literal initializer,
    and enum enumerators -- see _collect_known_consts) so that a bound
    expressed through a named constant, e.g.

        const int N = 16;
        for (i = 0; i < N; i++) ...

    resolves to the exact same trip count a literal `16` would. Plain
    `#define`d macros never need this: the C preprocessor (`gcc -E`,
    already run by parse_c before pycparser ever sees the file) expands
    those to literals long before we get here."""
    consts = consts or {}
    if node is None:
        return None
    if isinstance(node, c_ast.ID):
        return consts.get(node.name)
    if isinstance(node, c_ast.Constant):
        if node.type not in ("int", "unsigned int", "long", "unsigned long",
                              "long long", "unsigned long long", "char"):
            return None
        text = node.value.rstrip("uUlL")
        try:
            return int(text, 0)
        except ValueError:
            return None
    if isinstance(node, c_ast.UnaryOp):
        v = _eval_const(node.expr, consts)
        if v is None:
            return None
        if node.op == "-":
            return -v
        if node.op == "+":
            return v
        if node.op == "~":
            return ~v
        return None
    if isinstance(node, c_ast.BinaryOp):
        l = _eval_const(node.left, consts)
        r = _eval_const(node.right, consts)
        if l is None or r is None:
            return None
        try:
            if node.op == "+":
                return l + r
            if node.op == "-":
                return l - r
            if node.op == "*":
                return l * r
            if node.op == "/":
                return int(l / r) if r != 0 else None
            if node.op == "%":
                return l % r if r != 0 else None
            if node.op == "<<":
                return l << r
            if node.op == ">>":
                return l >> r
            if node.op == "&":
                return l & r
            if node.op == "|":
                return l | r
            if node.op == "^":
                return l ^ r
        except ZeroDivisionError:
            return None
        return None
    if isinstance(node, c_ast.Cast):
        return _eval_const(node.expr, consts)
    if isinstance(node, c_ast.TernaryOp):
        cond = _eval_const(node.cond, consts)
        if cond is None:
            return None
        return _eval_const(node.iftrue if cond else node.iffalse, consts)
    return None


def _eval_range(node, consts=None, var_bounds=None):
    """Best-effort *interval* evaluation. Returns (lo, hi) or None if the
    expression depends on something with no known range at all.

    This generalizes `_eval_const` (which only ever succeeds for a single
    exact value) to also handle expressions built out of *bounded but
    non-constant* variables -- specifically, enclosing loops' own counters.
    `var_bounds` is a {name: (lo, hi)} table of such variables (populated
    by the Walker below as it descends into nested loops, using each
    outer loop's own inferred value range).

    This is what lets a pattern like

        for (uint32_t m = go * g; m < go * (g + 1); m++)

    (where `go`/`g` are themselves bounded loop counters, not compile-time
    constants) resolve to a calculated [min, max] trip-count bracket
    instead of falling through to "ask a human", via ordinary interval
    arithmetic over +, -, and * (the only operators that actually show up
    in loop-bound expressions in practice). Anything else (/, %, shifts,
    bitwise ops) is only evaluated when both operands already collapse to
    a single exact point, in which case it defers to `_eval_const`.
    """
    consts = consts or {}
    var_bounds = var_bounds or {}

    if node is None:
        return None

    if isinstance(node, c_ast.ID):
        if node.name in consts:
            v = consts[node.name]
            return (v, v)
        if node.name in var_bounds:
            return var_bounds[node.name]
        return None

    if isinstance(node, c_ast.Constant):
        v = _eval_const(node, consts)
        return None if v is None else (v, v)

    if isinstance(node, c_ast.UnaryOp):
        r = _eval_range(node.expr, consts, var_bounds)
        if r is None:
            return None
        lo, hi = r
        if node.op == "-":
            return (-hi, -lo)
        if node.op == "+":
            return (lo, hi)
        if node.op == "~":
            return (~hi, ~lo)
        return None

    if isinstance(node, c_ast.BinaryOp):
        l = _eval_range(node.left, consts, var_bounds)
        r = _eval_range(node.right, consts, var_bounds)
        if l is None or r is None:
            return None
        l_lo, l_hi = l
        r_lo, r_hi = r
        op = node.op
        if op == "+":
            return (l_lo + r_lo, l_hi + r_hi)
        if op == "-":
            return (l_lo - r_hi, l_hi - r_lo)
        if op == "*":
            products = (l_lo * r_lo, l_lo * r_hi, l_hi * r_lo, l_hi * r_hi)
            return (min(products), max(products))
        if l_lo == l_hi and r_lo == r_hi:
            v = _eval_const(node, consts)
            return None if v is None else (v, v)
        return None

    if isinstance(node, c_ast.Cast):
        return _eval_range(node.expr, consts, var_bounds)

    if isinstance(node, c_ast.TernaryOp):
        cond = _eval_const(node.cond, consts)
        if cond is not None:
            branch = node.iftrue if cond else node.iffalse
            return _eval_range(branch, consts, var_bounds)
        t = _eval_range(node.iftrue, consts, var_bounds)
        f = _eval_range(node.iffalse, consts, var_bounds)
        if t is None or f is None:
            return None
        return (min(t[0], f[0]), max(t[1], f[1]))

    return None


def _var_name(node):
    if isinstance(node, c_ast.ID):
        return node.name
    return None


def _is_const_decl(decl):
    """True if `decl` is qualified `const` -- either directly on the Decl
    node or on the TypeDecl nested inside it (pycparser places qualifiers
    in slightly different spots depending on the declaration shape)."""
    if "const" in (decl.quals or []):
        return True
    t = decl.type
    while t is not None and not isinstance(t, c_ast.TypeDecl):
        t = getattr(t, "type", None)
    if isinstance(t, c_ast.TypeDecl):
        return "const" in (t.quals or [])
    return False


def _collect_known_consts(nodes):
    """Scan `nodes` (top-level external declarations and/or a function
    body) for compile-time-constant integer symbols:

      - `const <int-ish> NAME = <const-expr>;` declarations (globals or
        locals), and
      - enum enumerators (`enum { A, B, C=5, D };`), including gaps left
        by an explicit value and implicit +1 continuation afterwards.
      - plain (non-`const`-qualified) locals that are initialized with a
        foldable expression and never written to again anywhere else in
        the scanned nodes. This is deliberately a bit more permissive
        than the `const`-qualified case above, but it's what a callee's
        *parameter* turns into after function-call inlining: `void
        f(int g) {...}` called as `f(4)` becomes, post-inlining, a local
        `int g_123 = 4;` that's never reassigned -- not textually
        `const`, but a compile-time constant all the same. Anything
        that's written to more than once (a real loop counter, an
        accumulator, ...) is excluded by the write-count check, so this
        can't accidentally fold away a genuine variable.

    Returns {name: int}. Runs multiple passes so a constant that
    references an earlier constant (`const int M = N + 1;`, or the
    inlined-parameter equivalent) resolves too, regardless of
    declaration order within a single pass."""
    consts = {}

    class ConstWalker(c_ast.NodeVisitor):
        def visit_Decl(self, node):
            if node.name and node.init is not None and _is_const_decl(node):
                val = _eval_const(node.init, consts)
                if val is not None:
                    consts[node.name] = val
            self.generic_visit(node)

        def visit_Enum(self, node):
            if node.values:
                next_val = 0
                for enumerator in node.values.enumerators:
                    if enumerator.value is not None:
                        v = _eval_const(enumerator.value, consts)
                        if v is not None:
                            next_val = v
                    consts[enumerator.name] = next_val
                    next_val += 1
            self.generic_visit(node)

    walker = ConstWalker()
    for _ in range(2):
        for n in nodes:
            walker.visit(n)

    # Second heuristic: single-assignment plain locals (see docstring).
    write_counts = Counter()
    candidate_init = {}

    class WriteCounter(c_ast.NodeVisitor):
        def visit_Decl(self, node):
            if node.name and node.init is not None:
                write_counts[node.name] += 1
                if not _is_const_decl(node):
                    candidate_init[node.name] = node.init
            self.generic_visit(node)

        def visit_Assignment(self, node):
            name = _var_name(node.lvalue)
            if name is not None:
                write_counts[name] += 1
            self.generic_visit(node)

        def visit_UnaryOp(self, node):
            if node.op in ("p++", "++", "p--", "--"):
                name = _var_name(node.expr)
                if name is not None:
                    write_counts[name] += 1
            self.generic_visit(node)

    wc = WriteCounter()
    for n in nodes:
        wc.visit(n)

    changed = True
    while changed:
        changed = False
        for name, init in candidate_init.items():
            if name in consts or write_counts[name] != 1:
                continue
            val = _eval_const(init, consts)
            if val is not None:
                consts[name] = val
                changed = True

    return consts


def _parse_init(init, consts=None, var_bounds=None):
    """Returns (var_name, start_range) or (None, None) if not a simple
    `i = <const-ish>` / `int i = <const-ish>` initializer. `start_range`
    is a (lo, hi) interval -- a single point (v, v) for an ordinary
    compile-time-constant start, or a wider bracket when the start
    expression involves an enclosing loop's counter (see _eval_range)."""
    if isinstance(init, c_ast.DeclList) and len(init.decls) == 1:
        decl = init.decls[0]
        return decl.name, _eval_range(decl.init, consts, var_bounds)
    if isinstance(init, c_ast.Assignment) and init.op == "=":
        return _var_name(init.lvalue), _eval_range(init.rvalue, consts, var_bounds)
    if isinstance(init, c_ast.Decl):
        return init.name, _eval_range(init.init, consts, var_bounds)
    return None, None


def _parse_cond(cond, var, consts=None, var_bounds=None):
    """Returns (op, limit_range) for `var <op> <const-ish>` (or the
    mirrored `<const-ish> <op> var`, normalized so var is always the left
    side), or (None, None). `limit_range` is a (lo, hi) interval, same
    convention as _parse_init's start_range."""
    if not isinstance(cond, c_ast.BinaryOp):
        return None, None
    if cond.op in ("<", "<=", ">", ">=", "!="):
        if _var_name(cond.left) == var:
            limit = _eval_range(cond.right, consts, var_bounds)
            return cond.op, limit
        if _var_name(cond.right) == var:
            limit = _eval_range(cond.left, consts, var_bounds)
            mirror = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "!=": "!="}
            return mirror[cond.op], limit
    return None, None


def _parse_step(nxt, var, consts=None):
    """Returns integer step, or None if `nxt` isn't a simple constant
    increment/decrement of `var`."""
    if isinstance(nxt, c_ast.UnaryOp):
        if _var_name(nxt.expr) == var:
            if nxt.op in ("p++", "++"):
                return 1
            if nxt.op in ("p--", "--"):
                return -1
        return None
    if isinstance(nxt, c_ast.Assignment):
        if _var_name(nxt.lvalue) != var:
            return None
        if nxt.op == "+=":
            v = _eval_const(nxt.rvalue, consts)
            return v
        if nxt.op == "-=":
            v = _eval_const(nxt.rvalue, consts)
            return -v if v is not None else None
        if nxt.op == "=" and isinstance(nxt.rvalue, c_ast.BinaryOp):
            b = nxt.rvalue
            if b.op == "+":
                if _var_name(b.left) == var:
                    return _eval_const(b.right, consts)
                if _var_name(b.right) == var:
                    return _eval_const(b.left, consts)
            if b.op == "-" and _var_name(b.left) == var:
                v = _eval_const(b.right, consts)
                return -v if v is not None else None
        return None
    return None


def _trip_count_from_diff(diff, step, op):
    """Exact iteration count given diff = (limit - start), or None if the
    shape doesn't statically terminate/isn't recognized."""
    if diff is None or step is None or step == 0:
        return None
    if op == "<":
        if step <= 0:
            return None
        return max(0, -(-diff // step))  # ceil division
    if op == "<=":
        if step <= 0:
            return None
        return 0 if diff < 0 else diff // step + 1
    if op == ">":
        if step >= 0:
            return None
        diff = -diff
        return max(0, -(-diff // (-step)))
    if op == ">=":
        if step >= 0:
            return None
        diff = -diff
        return 0 if diff < 0 else diff // (-step) + 1
    if op == "!=":
        if diff == 0:
            return 0
        if (diff > 0) != (step > 0):
            return None
        if diff % step != 0:
            return None
        return diff // step
    return None


def _trip_count(start, limit, step, op):
    """Exact iteration count for `for (i = start; i <op> limit; i += step)`,
    or None if the shape doesn't statically terminate/isn't recognized."""
    if start is None or limit is None:
        return None
    return _trip_count_from_diff(limit - start, step, op)


def _trip_count_range(start_range, limit_range, step, op):
    """Bracket the trip count between a min and max when `start`/`limit`
    are intervals rather than single points (i.e. at least one of them
    depends on an enclosing loop's counter). Trip count is monotonic in
    (limit - start), so evaluating at the two "extreme corners" of the
    interval box soundly brackets it -- this is exact (min==max) when
    both ranges happen to be single points, which keeps ordinary
    compile-time-constant loops behaving exactly as before."""
    if start_range is None or limit_range is None:
        return None
    s_lo, s_hi = start_range
    l_lo, l_hi = limit_range
    diff_lo = l_lo - s_hi
    diff_hi = l_hi - s_lo
    n_a = _trip_count_from_diff(diff_lo, step, op)
    n_b = _trip_count_from_diff(diff_hi, step, op)
    if n_a is None or n_b is None:
        return None
    return (min(n_a, n_b), max(n_a, n_b))


def _loop_var_value_range(start_range, limit_range, step, op):
    """Estimate the range of values the loop counter itself takes on
    during execution, so a *nested* loop that references it (e.g. an
    inner loop bounded by an outer loop's `go`) has something to look
    the variable up in via `var_bounds`. Deliberately conservative/loose
    -- exactness isn't the goal here, a sane bracket is."""
    s_lo, s_hi = start_range
    l_lo, l_hi = limit_range
    if step is not None and step > 0:
        lo = s_lo
        hi = l_hi if op == "<=" else l_hi - 1
    elif step is not None and step < 0:
        hi = s_hi
        lo = l_lo if op == ">=" else l_lo + 1
    else:
        lo, hi = min(s_lo, l_lo), max(s_hi, l_hi)
    if hi < lo:
        hi = lo
    return (lo, hi)


def _infer_for_bound(node, consts=None, var_bounds=None):
    """Try to statically resolve a `for` loop's trip count. Returns
    (bound_range, loop_var, loop_var_range) where bound_range is a
    (min, max) trip-count bracket (min==max for an exact bound), or
    (None, None, None) if the loop's shape can't be pinned down at all.

    Handles the ordinary single-counter shape
    (`for (i = 0; i < N; i++)`), but also comma-separated init/update
    clauses (`for (i = 0, j = 10; i < N; i++, j--)`) by trying each
    init clause as the candidate loop counter and matching it against
    the condition and whichever update clause updates that same
    variable -- the trip count only needs one internally-consistent
    counter to be pinned down, even if the loop carries extra variables
    alongside it.

    `var_bounds` (a {name: (lo, hi)} table of enclosing loops' own
    counters) lets this resolve loops whose start/limit expressions
    reference an outer loop's induction variable (e.g.
    `for (m = go * g; m < go * (g + 1); m++)`) with a calculated
    [min, max] bracket instead of giving up -- see _eval_range."""
    consts = consts or {}
    var_bounds = var_bounds or {}

    if isinstance(node.init, c_ast.ExprList):
        init_items = node.init.exprs
    elif isinstance(node.init, c_ast.DeclList):
        init_items = node.init.decls
    else:
        init_items = [node.init]
    next_items = (node.next.exprs if isinstance(node.next, c_ast.ExprList)
                  else [node.next])

    for init_item in init_items:
        var, start_range = _parse_init(init_item, consts, var_bounds)
        if var is None or start_range is None:
            continue
        op, limit_range = _parse_cond(node.cond, var, consts, var_bounds)
        if op is None or limit_range is None:
            continue
        step = None
        for next_item in next_items:
            step = _parse_step(next_item, var, consts)
            if step is not None:
                break
        if step is None:
            continue
        n_range = _trip_count_range(start_range, limit_range, step, op)
        if n_range is not None:
            own_range = _loop_var_value_range(start_range, limit_range, step, op)
            return n_range, var, own_range
    return None, None, None


def _header_text(node, kind):
    gen = c_generator.CGenerator()
    try:
        if kind == "for":
            init = gen.visit(node.init) if node.init else ""
            cond = gen.visit(node.cond) if node.cond else ""
            nxt = gen.visit(node.next) if node.next else ""
            return f"for ({init}; {cond}; {nxt})"
        if kind == "while":
            return f"while ({gen.visit(node.cond)})"
        if kind == "do-while":
            return f"do {{ ... }} while ({gen.visit(node.cond)})"
    except Exception:
        return f"<{kind} loop>"
    return f"<{kind} loop>"


def _marker_call(marker_id):
    return c_ast.FuncCall(
        name=c_ast.ID(name=f"{MARKER_PREFIX}{marker_id}"),
        args=c_ast.ExprList(exprs=[]))


def _ensure_body_is_compound(loop_node, attr):
    body = getattr(loop_node, attr)
    if not isinstance(body, c_ast.Compound):
        # Should already be true if _braceify ran first, but be defensive.
        body = c_ast.Compound(block_items=[body] if body is not None else [])
        setattr(loop_node, attr, body)
    if body.block_items is None:
        body.block_items = []
    return body


def annotate_loops(entry_funcdef, filename="<source>", ast_root=None):
    """Walk `entry_funcdef`'s body, assign every for/while/do-while loop a
    unique marker id, inject the marker call as the first statement of its
    body, and try to statically infer its trip count.

    `ast_root` is the full translation-unit AST (if available). Passing it
    lets bound inference resolve `for` loops whose bound is expressed
    through a `const`-qualified global/local variable or an enum constant
    (not just a literal or a `#define`d macro, which the preprocessor
    already flattens to a literal before pycparser ever sees the file) --
    see _collect_known_consts.

    Mutates the AST in place (adds the marker calls). Returns
    {marker_id: LoopInfo}.
    """
    infos = {}
    counter = [0]

    scan_nodes = ([ext for ext in ast_root.ext if ext is not entry_funcdef]
                  if ast_root is not None else [])
    scan_nodes.append(entry_funcdef)
    consts = _collect_known_consts(scan_nodes)

    class Walker(c_ast.NodeVisitor):
        def __init__(self):
            # {name: (lo, hi)} for loop counters of loops we're currently
            # nested inside, so an inner loop's bound expression can
            # reference an outer loop's counter (see _eval_range /
            # _infer_for_bound). Grown on entry to a loop, shrunk again
            # once we're done walking its body.
            self.var_bounds = {}

        def _handle(self, node, kind, body_attr):
            counter[0] += 1
            marker_id = counter[0]
            line = node.coord.line if node.coord else -1

            loop_var = None
            own_range = None
            if kind == "for":
                bound, loop_var, own_range = _infer_for_bound(
                    node, consts, self.var_bounds)
            else:
                bound = None  # while/do-while: ask a human (see docstring)

            estimated = bound is not None and bound[0] != bound[1]

            infos[marker_id] = LoopInfo(
                marker_id=marker_id, kind=kind, file=filename, line=line,
                header_text=_header_text(node, kind),
                resolved=bound is not None, bound=bound,
                estimated=estimated)

            added_var = False
            if loop_var is not None and own_range is not None:
                self.var_bounds[loop_var] = own_range
                added_var = True

            body = _ensure_body_is_compound(node, body_attr)
            body.block_items.insert(0, _marker_call(marker_id))

            # recurse into the (possibly nested) body to find inner loops
            self.generic_visit(node)

            if added_var:
                del self.var_bounds[loop_var]

        def visit_For(self, node):
            self._handle(node, "for", "stmt")

        def visit_While(self, node):
            self._handle(node, "while", "stmt")

        def visit_DoWhile(self, node):
            self._handle(node, "do-while", "stmt")

    Walker().visit(entry_funcdef)
    return infos


def marker_declarations(infos):
    """`extern void __wcet_marker_N(void);` forward declarations to prepend
    to the generated C file so the injected calls compile cleanly."""
    return "\n".join(
        f"extern void {MARKER_PREFIX}{mid}(void);" for mid in sorted(infos)
    )