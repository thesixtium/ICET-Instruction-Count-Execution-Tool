#!/usr/bin/env python3
"""
inline_unroll.py -- fully inline all function calls in a C file, collapsing
everything into ONE function. Real control flow (for/while/do-while loops,
if/else, etc.) is left completely alone -- this pass only ever eliminates
FuncCall nodes, it never eliminates a `for`/`while`/`do` loop. Loops are
expected to survive into the compiled assembly with real back-edges, which
is what loops.py's loop-collapsing pass (bounds-based, not unrolling) is
for.

This is a best-effort SOURCE-TO-SOURCE transform aimed at the common
"flat numeric kernel" style of C (the kind wcet.py/main.py analyzes), not
a general-purpose compiler pass. It handles:

    - calls to ordinary functions defined in the same file (no recursion,
      no function pointers, no varargs).

It deliberately does NOT try to handle: recursive functions, or functions
with multiple mid-body returns inside deeply nested control flow that
themselves contain further un-inlined calls in the return expression
(rare in practice, but possible in adversarial input).

Note: the module/function names ("inline_unroll.py", "flatten_c_file")
are kept for backwards compatibility with main.py and existing tests,
even though this file no longer unrolls anything.

Requires:
    pip install pycparser --break-system-packages

Usage:
    python3 inline_unroll.py input.c output.c --entry entry
"""

import argparse
import copy

from pycparser import c_parser, c_ast, c_generator, parse_file
import os

import loop_bounds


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


def _decay_array_param_type(type_node):
    """A C function parameter declared with array syntax (`float x[16]`,
    `float x[16][16][1][1]`) is really a pointer -- to the remaining
    dimensions, for multi-dimensional arrays. pycparser preserves the
    literal ArrayDecl from the signature, so if we reuse that node as-is
    for the local variable we create during inlining, we end up trying to
    initialize an array from another array/pointer with `=`, which is
    invalid C. Strip exactly the outermost array dimension into a
    PtrDecl, same as a real compiler would."""
    if isinstance(type_node, c_ast.ArrayDecl):
        return c_ast.PtrDecl(quals=[], type=type_node.type)
    return type_node


def rename_param_decl(param_decl, new_name, init_expr):
    d = copy.deepcopy(param_decl)
    d.name = new_name
    d.type = _decay_array_param_type(d.type)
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
# This matters even without loop-unrolling: a real `for (...) stmt;` with
# a single bare statement body still needs a Compound wrapper so the
# inliner's "stop at Compound boundary" scoping logic (see
# _find_call_shallow below) has a well-defined scope to work within.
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
# Function inlining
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
    the scope of any locals (e.g. a loop counter) it depends on.

    This boundary is exactly what makes it safe to leave real for/while
    loops in place: a call inside a loop body is inlined *inside* that
    loop body (once, in the source), and the loop itself -- and its
    back-edge in the compiled assembly -- is left completely untouched.
    """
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
    """Inline every inlinable call reachable from `root`, recursing into
    nested Compounds (loop bodies, if/else arms, ...) in place so real
    loops are never disturbed. Returns True if anything was inlined."""
    changed = [False]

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
                        changed[0] = True
                    else:
                        new_items.append(stmt)
                n.block_items = new_items
            self.generic_visit(n)
    Walker().visit(root)
    return changed[0]


# --------------------------------------------------------------------------
# Top-level driver
# --------------------------------------------------------------------------

def flatten_c_file(in_path, out_path, entry="main", rounds=6):
    """Inline every function call reachable from `entry` (repeating until
    a fixed point, in case inlining one call exposes another -- e.g. a
    call nested inside the body of a function that itself just got
    inlined). Loops are left completely alone: any `for`/`while`/`do`
    loop in the input survives verbatim (aside from calls inside its body
    being inlined) in the output -- except that each one gets a
    `__wcet_marker_<id>()` call injected as its first statement (see
    loop_bounds.annotate_loops), so the compiled CFG can later identify
    each loop by source identity instead of by gcc's `.Lx` label.

    Returns (out_path, loop_infos) where loop_infos is
    {marker_id: loop_bounds.LoopInfo} for every loop reachable from
    `entry`, with exact bounds already filled in wherever they could be
    statically inferred from the C source.
    """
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
        print(f"[DEBUG] flatten_c_file: driver round {r+1}/{rounds} -- inline_all_calls start", flush=True)
        changed = inline_all_calls(entry_def.body, funcdefs, fresh, call_stack={entry})
        print(f"[DEBUG] flatten_c_file: driver round {r+1}/{rounds} done, changed={changed}", flush=True)
        if not changed:
            break

    # keep only the entry function definition (everything else is inlined now)
    ast.ext = [ext for ext in ast.ext if not isinstance(ext, c_ast.FuncDef)]
    ast.ext.append(entry_def)

    print("[DEBUG] flatten_c_file: annotating loops (markers + static bound inference)", flush=True)
    loop_infos = loop_bounds.annotate_loops(entry_def, filename=in_path, ast_root=ast)

    print("[DEBUG] flatten_c_file: CGenerator.visit starting", flush=True)
    generator = c_generator.CGenerator()
    generated = generator.visit(ast)
    print("[DEBUG] flatten_c_file: CGenerator.visit done, writing output file", flush=True)
    with open(out_path, "w") as f:
        if loop_infos:
            f.write(loop_bounds.marker_declarations(loop_infos))
            f.write("\n")
        f.write(generated)
    print("[DEBUG] flatten_c_file: output file written", flush=True)
    return out_path, loop_infos


def annotate_only(in_path, out_path, entry="main"):
    """Like flatten_c_file, but for when FLATTEN is turned off: skip
    inlining entirely, just braceify + inject loop markers + infer
    static bounds for `entry`'s own loops, and write the result. Used so
    the marker-based loop identification and source-level bound
    inference work identically whether or not inlining happens.

    Returns (out_path, loop_infos).
    """
    ast = parse_c(in_path)
    funcdefs = {ext.decl.name: ext for ext in ast.ext if isinstance(ext, c_ast.FuncDef)}
    if entry not in funcdefs:
        raise ValueError(f"entry function '{entry}' not found; have: {list(funcdefs)}")

    _braceify(ast)
    entry_def = funcdefs[entry]
    loop_infos = loop_bounds.annotate_loops(entry_def, filename=in_path, ast_root=ast)

    generator = c_generator.CGenerator()
    generated = generator.visit(ast)
    with open(out_path, "w") as f:
        if loop_infos:
            f.write(loop_bounds.marker_declarations(loop_infos))
            f.write("\n")
        f.write(generated)
    return out_path, loop_infos


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="input .c file")
    ap.add_argument("output", help="output .c file (fully inlined)")
    ap.add_argument("--entry", default="main", help="function to inline into (default: main)")
    ap.add_argument("--rounds", type=int, default=6, help="max inline rounds")
    args = ap.parse_args()
    _, loop_infos = flatten_c_file(args.input, args.output, entry=args.entry, rounds=args.rounds)
    print(f"Wrote inlined '{args.entry}' to {args.output}")
    resolved = sum(1 for li in loop_infos.values() if li.resolved)
    print(f"Found {len(loop_infos)} loop(s), statically resolved {resolved} of them.")


if __name__ == "__main__":
    main()