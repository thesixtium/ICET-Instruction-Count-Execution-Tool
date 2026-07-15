#!/usr/bin/env python3
"""
inline_unroll.py -- fully inline all function calls and fully unroll all
constant-bound `for` loops in a C file, collapsing everything into ONE
function.

This is a best-effort SOURCE-TO-SOURCE transform aimed at the common
"flat numeric kernel" style of C (the kind wcet.py/main.py analyzes), not
a general-purpose compiler pass. It handles:

    - `for (TYPE i = LO; i < HI; i++)`  (also `<=`, and `i += STEP`)
      where LO/HI/STEP are compile-time integer constants.
    - calls to ordinary functions defined in the same file (no recursion,
      no function pointers, no varargs).

It deliberately does NOT try to handle: while/do-while loops, recursive
functions, non-constant loop bounds, or functions with multiple
mid-body returns inside deeply nested control flow that themselves
contain further un-inlined calls in the return expression (rare in
practice, but possible in adversarial input).

Requires:
    pip install pycparser --break-system-packages

Usage:
    python3 inline_unroll.py input.c output.c --entry entry
"""

import argparse
import copy

from pycparser import c_parser, c_ast, c_generator, parse_file
import os


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def parse_c(path):
    fake_libc = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "fake_libc_include"))
    cpp_args = ["-E", "-nostdinc"]
    if os.path.isdir(fake_libc):
        cpp_args.append(f"-I{fake_libc}")
    else:
        raise RuntimeError(
            f"fake_libc_include not found at {fake_libc} -- "
            "download it from https://github.com/eliben/pycparser/tree/main/utils/fake_libc_include")
    print(f"[DEBUG] parse_c: starting parse_file on {path}", flush=True)
    result = parse_file(path, use_cpp=True, cpp_path="gcc", cpp_args=cpp_args)
    print(f"[DEBUG] parse_c: finished parse_file on {path}", flush=True)
    return result


# --------------------------------------------------------------------------
# Small AST helpers
# --------------------------------------------------------------------------

def _set_declname(type_node, name):
    node = type_node
    while not isinstance(node, c_ast.TypeDecl):
        node = node.type
    node.declname = name


def make_decl(name, type_node, init=None):
    type_node = copy.deepcopy(type_node)
    _set_declname(type_node, name)
    return c_ast.Decl(name=name, quals=[], storage=[], funcspec=[],
                       type=type_node, init=init, bitsize=None, align=[])


def rename_param_decl(param_decl, new_name, init_expr):
    d = copy.deepcopy(param_decl)
    d.name = new_name
    _set_declname(d.type, new_name)
    d.init = init_expr
    return d


def _base_type_names(type_node):
    while not isinstance(type_node, c_ast.IdentifierType):
        if hasattr(type_node, "type"):
            type_node = type_node.type
        else:
            return None
    return type_node.names


def _return_type_node(funcdef):
    return funcdef.decl.type.type


def _is_void_return(funcdef):
    return _base_type_names(_return_type_node(funcdef)) == ["void"]


def _node_attrs(node):
    """pycparser AST nodes are defined with __slots__ (no __dict__), so
    vars()/dir() can't enumerate their fields the normal way. Walk the
    class's __slots__ instead, skipping bookkeeping fields."""
    return [s for s in getattr(type(node), "__slots__", ())
            if s not in ("coord", "__weakref__")]


def _find_node(node, predicate):
    if predicate(node):
        return node
    for attr in _node_attrs(node):
        val = getattr(node, attr)
        if isinstance(val, c_ast.Node):
            found = _find_node(val, predicate)
            if found is not None:
                return found
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, c_ast.Node):
                    found = _find_node(item, predicate)
                    if found is not None:
                        return found
    return None


def _replace_node(root, target, replacement):
    """Replace `target` (matched by identity) with `replacement` somewhere
    inside root's attribute tree. Returns True if it found and replaced it."""
    for attr in _node_attrs(root):
        val = getattr(root, attr)
        if val is target:
            setattr(root, attr, replacement)
            return True
        if isinstance(val, c_ast.Node):
            if _replace_node(val, target, replacement):
                return True
        elif isinstance(val, list):
            for i, item in enumerate(val):
                if item is target:
                    val[i] = replacement
                    return True
                elif isinstance(item, c_ast.Node):
                    if _replace_node(item, target, replacement):
                        return True
    return False


def _replace_returns(node, result_var, end_label):
    """In-place: turn every `return expr;` inside node into a small block
    that assigns expr to result_var (if any) and jumps to end_label."""
    for attr in _node_attrs(node):
        val = getattr(node, attr)
        if isinstance(val, c_ast.Node):
            if isinstance(val, c_ast.Return):
                setattr(node, attr, _return_replacement(val, result_var, end_label))
            else:
                _replace_returns(val, result_var, end_label)
        elif isinstance(val, list):
            for i, item in enumerate(val):
                if isinstance(item, c_ast.Return):
                    val[i] = _return_replacement(item, result_var, end_label)
                elif isinstance(item, c_ast.Node):
                    _replace_returns(item, result_var, end_label)


def _return_replacement(ret_node, result_var, end_label):
    items = []
    if ret_node.expr is not None and result_var is not None:
        items.append(c_ast.Assignment(op="=", lvalue=c_ast.ID(name=result_var),
                                       rvalue=ret_node.expr))
    items.append(c_ast.Goto(name=end_label))
    return c_ast.Compound(block_items=items)


# --------------------------------------------------------------------------
# Pass 0: braceify -- wrap bare if/for/while single-statement bodies in {}
# so later passes only ever have to deal with Compound blocks / lists.
# --------------------------------------------------------------------------

def _braceify(node):
    class Walker(c_ast.NodeVisitor):
        def _wrap(self, stmt):
            if stmt is None or isinstance(stmt, c_ast.Compound):
                return stmt
            return c_ast.Compound(block_items=[stmt])

        def visit_If(self, n):
            n.iftrue = self._wrap(n.iftrue)
            n.iffalse = self._wrap(n.iffalse)
            self.generic_visit(n)

        def visit_For(self, n):
            n.stmt = self._wrap(n.stmt)
            self.generic_visit(n)

        def visit_While(self, n):
            n.stmt = self._wrap(n.stmt)
            self.generic_visit(n)

        def visit_DoWhile(self, n):
            n.stmt = self._wrap(n.stmt)
            self.generic_visit(n)

    Walker().visit(node)


# --------------------------------------------------------------------------
# Pass 1: loop unrolling
# --------------------------------------------------------------------------

class LoopUnroller(c_ast.NodeVisitor):
    """Fully unrolls `for` loops with a compile-time-constant trip count."""

    def __init__(self):
        self.changed = False

    def _const_int(self, node):
        if isinstance(node, c_ast.Constant) and node.type in ("int", "long", "unsigned int"):
            try:
                return int(node.value.rstrip("uUlL"))
            except ValueError:
                return None
        if isinstance(node, c_ast.UnaryOp) and node.op == "-":
            v = self._const_int(node.expr)
            return None if v is None else -v
        return None

    def _try_unroll(self, node):
        if not isinstance(node, c_ast.For):
            return None
        if node.init is None or node.cond is None or node.next is None:
            return None

        decl_stub = None
        if isinstance(node.init, c_ast.DeclList) and len(node.init.decls) == 1:
            decl = node.init.decls[0]
            var_name = decl.name
            lo = self._const_int(decl.init)
            decl_stub = copy.deepcopy(decl)
            decl_stub.init = None
        elif isinstance(node.init, c_ast.Assignment):
            var_name = node.init.lvalue.name
            lo = self._const_int(node.init.rvalue)
        else:
            return None
        if lo is None:
            return None

        cond = node.cond
        if not (isinstance(cond, c_ast.BinaryOp) and isinstance(cond.left, c_ast.ID)
                and cond.left.name == var_name and cond.op in ("<", "<=")):
            return None
        hi = self._const_int(cond.right)
        if hi is None:
            return None
        limit = hi + 1 if cond.op == "<=" else hi

        step = None
        nxt = node.next
        if isinstance(nxt, c_ast.UnaryOp) and nxt.op in ("p++", "++"):
            step = 1
        elif isinstance(nxt, c_ast.Assignment) and nxt.op == "+=":
            step = self._const_int(nxt.rvalue)
        if not step or step <= 0:
            return None

        values = list(range(lo, limit, step))
        print(f"[DEBUG] _try_unroll: var={var_name} lo={lo} limit={limit} step={step} trip_count={len(values)}", flush=True)
        if len(values) > 200000:
            print(f"[DEBUG] _try_unroll: refusing absurdly large unroll ({len(values)} > 200000)", flush=True)
            return None  # refuse absurdly large unrolls

        body = node.stmt
        body_items = (body.block_items or []) if isinstance(body, c_ast.Compound) else [body]

        items = []
        if decl_stub is not None:
            items.append(decl_stub)
        for v in values:
            items.append(c_ast.Assignment(op="=", lvalue=c_ast.ID(name=var_name),
                                           rvalue=c_ast.Constant(type="int", value=str(v))))
            items.extend(copy.deepcopy(item) for item in body_items)
        return c_ast.Compound(block_items=items)

    def visit_Compound(self, node):
        if node.block_items:
            new_items = []
            for item in node.block_items:
                unrolled = self._try_unroll(item)
                if unrolled is not None:
                    self.changed = True
                    new_items.append(unrolled)
                else:
                    new_items.append(item)
            node.block_items = new_items
        self.generic_visit(node)


def unroll_all_loops(node, rounds=6):
    for i in range(rounds):
        print(f"[DEBUG] unroll_all_loops: round {i+1}/{rounds} starting", flush=True)
        unroller = LoopUnroller()
        unroller.visit(node)
        print(f"[DEBUG] unroll_all_loops: round {i+1}/{rounds} done, changed={unroller.changed}", flush=True)
        if not unroller.changed:
            break


# --------------------------------------------------------------------------
# Pass 2: function inlining
# --------------------------------------------------------------------------

class _Names(c_ast.NodeVisitor):
    def __init__(self):
        self.names = set()

    def visit_Decl(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)


class _Renamer(c_ast.NodeVisitor):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_ID(self, node):
        if node.name in self.mapping:
            node.name = self.mapping[node.name]

    def visit_Decl(self, node):
        if node.name in self.mapping:
            node.name = self.mapping[node.name]
            _set_declname(node.type, node.name)
        self.generic_visit(node)


def _find_call_shallow(node, funcdefs, call_stack):
    """Find the first inlinable call reachable from `node` WITHOUT crossing
    into a nested Compound. Nested compounds (loop bodies, if/else arms,
    etc, all braceified beforehand) are their own separate statement-list
    scope and get walked -- and their calls expanded -- independently, in
    place, when the Walker recurses into them. If we didn't stop at that
    boundary here, a call several blocks deep would get spliced out and its
    inlined body hoisted up above the block it actually lives in, outside
    the scope of any locals (e.g. a loop counter) it depends on."""
    if isinstance(node, c_ast.Compound):
        return None
    if isinstance(node, c_ast.FuncCall) and isinstance(node.name, c_ast.ID) \
            and node.name.name in funcdefs and node.name.name not in call_stack:
        return node
    for attr in _node_attrs(node):
        val = getattr(node, attr)
        if isinstance(val, c_ast.Node):
            found = _find_call_shallow(val, funcdefs, call_stack)
            if found is not None:
                return found
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, c_ast.Node):
                    found = _find_call_shallow(item, funcdefs, call_stack)
                    if found is not None:
                        return found
    return None


def _expand_stmt(stmt, funcdefs, call_stack, fresh):
    call = _find_call_shallow(stmt, funcdefs, call_stack)
    if call is None:
        return None

    fname = call.name.name
    print(f"[DEBUG] _expand_stmt: inlining call to '{fname}' (call_stack={call_stack})", flush=True)
    callee = funcdefs[fname]
    body = copy.deepcopy(callee.body)

    # give every local name in the callee (params + locals) a fresh globally
    # unique name so it can never collide with the caller's names
    collector = _Names()
    collector.visit(body)
    local_names = set(collector.names)
    params = callee.decl.type.args.params if callee.decl.type.args else []
    for p in params:
        if p.name:
            local_names.add(p.name)
    rename = {n: fresh(n) for n in local_names}
    _Renamer(rename).visit(body)

    args = call.args.exprs if call.args else []
    prelude = [rename_param_decl(p, rename[p.name], arg)
               for p, arg in zip(params, args) if p.name]

    result_var = None
    if not _is_void_return(callee):
        result_var = fresh(f"{fname}_ret")
        prelude.append(make_decl(result_var, _return_type_node(callee)))

    end_label = fresh(f"{fname}_end")
    _replace_returns(body, result_var, end_label)
    body_items = list(body.block_items or [])
    body_items.append(c_ast.Label(name=end_label, stmt=c_ast.EmptyStatement()))

    if stmt is call:
        # the whole statement was just `foo(...);` -- no result to splice in
        return prelude + body_items
    replacement = c_ast.ID(name=result_var) if result_var else c_ast.Constant(type="int", value="0")
    _replace_node(stmt, call, replacement)
    return prelude + body_items + [stmt]


def inline_all_calls(root, funcdefs, fresh, call_stack):
    class Walker(c_ast.NodeVisitor):
        def visit_Compound(self, n):
            if n.block_items:
                print(f"[DEBUG] inline_all_calls: visiting Compound with {len(n.block_items)} block_items", flush=True)
                new_items = []
                for stmt in n.block_items:
                    expanded = _expand_stmt(stmt, funcdefs, call_stack, fresh)
                    if expanded is not None:
                        print(f"[DEBUG] inline_all_calls: expanded a stmt into {len(expanded)} items", flush=True)
                        new_items.extend(expanded)
                    else:
                        new_items.append(stmt)
                n.block_items = new_items
            self.generic_visit(n)
    Walker().visit(root)


# --------------------------------------------------------------------------
# Top-level driver
# --------------------------------------------------------------------------

def flatten_c_file(in_path, out_path, entry="main", rounds=6):
    ast = parse_c(in_path)

    funcdefs = {ext.decl.name: ext for ext in ast.ext if isinstance(ext, c_ast.FuncDef)}
    if entry not in funcdefs:
        raise ValueError(f"entry function '{entry}' not found; have: {list(funcdefs)}")

    print("[DEBUG] flatten_c_file: _braceify starting", flush=True)
    _braceify(ast)
    print("[DEBUG] flatten_c_file: _braceify done", flush=True)

    counter = [0]

    def fresh(base):
        counter[0] += 1
        safe = "".join(c if c.isalnum() or c == "_" else "_" for c in base)
        return f"__f_{safe}_{counter[0]}"

    entry_def = funcdefs[entry]
    for r in range(rounds):
        print(f"[DEBUG] flatten_c_file: driver round {r+1}/{rounds} -- unroll_all_loops start", flush=True)
        unroll_all_loops(entry_def.body)
        print(f"[DEBUG] flatten_c_file: driver round {r+1}/{rounds} -- inline_all_calls start", flush=True)
        inline_all_calls(entry_def.body, funcdefs, fresh, call_stack={entry})
        print(f"[DEBUG] flatten_c_file: driver round {r+1}/{rounds} -- done", flush=True)
    print("[DEBUG] flatten_c_file: final unroll_all_loops pass starting", flush=True)
    unroll_all_loops(entry_def.body)  # one more pass in case inlining exposed new constant loops
    print("[DEBUG] flatten_c_file: final unroll_all_loops pass done", flush=True)

    # keep only the entry function definition (everything else is inlined now)
    ast.ext = [ext for ext in ast.ext if not isinstance(ext, c_ast.FuncDef)]
    ast.ext.append(entry_def)

    print("[DEBUG] flatten_c_file: CGenerator.visit starting", flush=True)
    generator = c_generator.CGenerator()
    generated = generator.visit(ast)
    print("[DEBUG] flatten_c_file: CGenerator.visit done, writing output file", flush=True)
    with open(out_path, "w") as f:
        f.write(generated)
    print("[DEBUG] flatten_c_file: output file written", flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="input .c file")
    ap.add_argument("output", help="output .c file (fully flattened)")
    ap.add_argument("--entry", default="main", help="function to flatten (default: main)")
    ap.add_argument("--rounds", type=int, default=6, help="max unroll/inline rounds")
    args = ap.parse_args()
    flatten_c_file(args.input, args.output, entry=args.entry, rounds=args.rounds)
    print(f"Wrote flattened '{args.entry}' to {args.output}")


if __name__ == "__main__":
    main()