"""
asmcfg.py
---------
Compile a C source file to x86-64 assembly (AT&T syntax, gcc -S) and parse
the assembly for one function into a control-flow graph (CFG) of basic
blocks, where each block carries a list of (mnemonic, full_line) tuples.

The CFG is a networkx.DiGraph. Nodes are block ids (int). Node attributes:
    label      : the asm label of the block's first instruction (or None)
    insns      : list of (mnemonic, raw_line) tuples
    is_entry   : bool
    is_exit    : bool  (block ends in `ret`)
Edges have attribute:
    kind : 'fallthrough' | 'jump' | 'branch-taken'
"""

import re
import subprocess
import sys
import networkx as nx

# Instructions that end a basic block (change control flow).
JUMP_MNEMONICS = {
    "jmp",
}
COND_JUMP_PREFIX = re.compile(
    r"^(je|jne|jz|jnz|jg|jge|jl|jle|ja|jae|jb|jbe|js|jns|jo|jno|jp|jnp|jc|jnc|"
    r"loop|loope|loopne|loopz|loopnz)$"
)
RET_MNEMONICS = {"ret", "retq"}


def compile_c_to_asm(c_path, opt_level="O0", extra_gcc_args=None):
    """Compile a .c file to AT&T-syntax assembly using gcc -S. Returns asm text."""
    asm_path = c_path.rsplit(".", 1)[0] + ".s"
    cmd = ["gcc", f"-{opt_level}", "-S", "-fno-asynchronous-unwind-tables",
           "-fno-stack-protector", "-fverbose-asm", c_path, "-o", asm_path]
    if extra_gcc_args:
        cmd[1:1] = extra_gcc_args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"gcc failed:\n{proc.stderr}")
    with open(asm_path) as f:
        return asm_path, f.read()


def _extract_function_lines(asm_text, func_name):
    """Pull out the raw assembly lines belonging to one function body."""
    lines = asm_text.splitlines()
    start = None
    label_re = re.compile(rf"^_?{re.escape(func_name)}\s*:")
    for i, line in enumerate(lines):
        if label_re.match(line.strip()):
            start = i
            break
    if start is None:
        raise ValueError(f"Could not find function '{func_name}' in assembly")

    end = len(lines)
    for i in range(start + 1, len(lines)):
        stripped = lines[i].strip()
        if stripped.startswith(".size") and func_name in stripped:
            end = i
            break
        # a new top-level (non-local, non-dot) label means a new function started
        m = re.match(r"^([A-Za-z_.][A-Za-z0-9_.]*)\s*:", stripped)
        if m and not m.group(1).startswith(".L") and i > start:
            end = i
            break
    return lines[start:end]


def _clean_operand_line(line):
    """Strip gcc -fverbose-asm trailing '#' commentary, keep leading text."""
    # Only strip comment if it's not inside the mnemonic itself (labels don't have #)
    if "#" in line:
        line = line.split("#", 1)[0]
    return line.rstrip()


def parse_function_to_cfg(asm_text, func_name):
    """Parse one function's assembly into a networkx CFG of basic blocks."""
    raw_lines = _extract_function_lines(asm_text, func_name)

    # Step 1: tokenize into ('label', name) / ('insn', mnemonic, line) / ignore directives
    items = []
    label_re = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.]*)\s*:\s*(.*)$")
    for raw in raw_lines:
        line = _clean_operand_line(raw).strip()
        if not line:
            continue
        m = label_re.match(line)
        if m:
            # local labels (e.g. ".L2:") also start with a dot, so the label
            # check must run before the directive-skip check below.
            items.append(("label", m.group(1)))
            rest = m.group(2).strip()
            if rest and not rest.startswith("."):
                mnem = rest.split()[0]
                items.append(("insn", mnem, rest))
            continue
        if line.startswith("."):
            # assembler directive (.cfi_*, .align, .size, ...) - not an instruction
            continue
        mnem = line.split()[0]
        items.append(("insn", mnem, line))

    # Step 2: split into basic blocks
    blocks = []  # list of dicts: {label, insns:[(mnem,line)]}
    label_to_block = {}
    current = {"label": None, "insns": []}

    def is_block_ender(mnem):
        return (mnem in JUMP_MNEMONICS or mnem in RET_MNEMONICS
                or COND_JUMP_PREFIX.match(mnem))

    def flush(next_label=None):
        nonlocal current
        if current["insns"] or current["label"] is not None:
            blocks.append(current)
            if current["label"] is not None:
                label_to_block[current["label"]] = len(blocks) - 1
        current = {"label": next_label, "insns": []}

    pending_label = None
    i = 0
    ended_in_control_flow = False
    for item in items:
        if item[0] == "label":
            lbl = item[1]
            if current["insns"] or current["label"] is None:
                flush(next_label=lbl)
            else:
                current["label"] = lbl
        else:
            _, mnem, line = item
            current["insns"].append((mnem, line))
            if is_block_ender(mnem):
                flush()
    flush()
    blocks = [b for b in blocks if b["insns"]]  # drop any trailing empty block
    # rebuild label_to_block after filtering
    label_to_block = {}
    for idx, b in enumerate(blocks):
        if b["label"] is not None:
            label_to_block[b["label"]] = idx

    # Step 3: build graph + edges
    g = nx.DiGraph()
    for idx, b in enumerate(blocks):
        last_mnem = b["insns"][-1][0]
        is_exit = last_mnem in RET_MNEMONICS
        g.add_node(idx, label=b["label"], insns=b["insns"],
                    is_entry=(idx == 0), is_exit=is_exit)

    def branch_target(line):
        # e.g. "jne .L4" or "jmp .L2  # comment(stripped already)"
        parts = line.split()
        for tok in parts[1:]:
            tok = tok.strip(",")
            if tok:
                return tok
        return None

    for idx, b in enumerate(blocks):
        last_mnem, last_line = b["insns"][-1]
        if last_mnem in RET_MNEMONICS:
            continue  # no outgoing edges
        elif last_mnem in JUMP_MNEMONICS:
            tgt = branch_target(last_line)
            if tgt in label_to_block:
                g.add_edge(idx, label_to_block[tgt], kind="jump")
            # else: jump to something outside this function (tail call) -> ignore
        elif COND_JUMP_PREFIX.match(last_mnem):
            tgt = branch_target(last_line)
            if tgt in label_to_block:
                g.add_edge(idx, label_to_block[tgt], kind="branch-taken")
            if idx + 1 < len(blocks):
                g.add_edge(idx, idx + 1, kind="fallthrough")
        else:
            # normal fallthrough (shouldn't usually be the last insn unless
            # function falls off the end without ret, but handle gracefully)
            if idx + 1 < len(blocks):
                g.add_edge(idx, idx + 1, kind="fallthrough")

    return g


def list_functions(asm_text):
    """Return names of functions defined in the asm (best effort).

    Linux gcc emits ELF-style `.type name, @function`. MinGW/Windows gcc
    emits COFF-style assembly instead, which has no such directive (it
    uses `.def`/`.scl`/`.type 32` or nothing at all), so `.globl name` is
    used as the primary, more portable signal, with `.type ..., @function`
    kept as a secondary source for anything not already found.
    """
    names = []
    seen = set()

    def add(name):
        if name not in seen:
            seen.add(name)
            names.append(name)

    for line in asm_text.splitlines():
        m = re.match(r"^\s*\.globl?\s+([A-Za-z_.][A-Za-z0-9_.$]*)", line)
        if m:
            add(m.group(1))
            continue
        m = re.match(r"^\s*\.type\s+([A-Za-z_.][A-Za-z0-9_.$]*)\s*,\s*@function", line)
        if m:
            add(m.group(1))
    return names