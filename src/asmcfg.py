"""
asmcfg.py
---------
Compile a C source file to target assembly (gcc-family `-S` output, one
cross-compiler per target architecture) and parse the assembly for one
function into a control-flow graph (CFG) of basic blocks, where each block
carries a list of (mnemonic, full_line) tuples.

This used to hard-code x86-64 AT&T syntax everywhere (host `gcc`, `jmp`/
`je`/`ret`, '#' comments, ...). It now takes a `Dialect` (see processors.py)
that supplies the architecture-specific pieces -- which mnemonics end a
block, what a conditional branch/return looks like, and what the
assembler's comment character is -- so the same CFG-building logic works
for x86-64, ARM Thumb-2, classic ARM, and AVR without duplicating the
block-splitting/edge-building algorithm per architecture.

The CFG is a networkx.DiGraph. Nodes are block ids (int). Node attributes:
    label      : the asm label of the block's first instruction (or None)
    insns      : list of (mnemonic, raw_line) tuples
    is_entry   : bool
    is_exit    : bool  (block ends in a return, per the active dialect)
Edges have attribute:
    kind : 'fallthrough' | 'jump' | 'branch-taken'
"""

import re
import subprocess
import networkx as nx

from processors import DIALECT_X86_64


def compile_c_to_asm(c_path, opt_level="O0", compiler="gcc",
                      extra_gcc_args=None, out_suffix=None):
    """Cross-compile a .c file to assembly using `-S` (compile only, never
    link -- so no startup files / linker script / libc concerns even when
    `compiler` is a bare-metal cross-compiler like arm-none-eabi-gcc or
    avr-gcc). Returns (asm_path, asm_text).

    `compiler` picks the toolchain (e.g. "gcc", "arm-none-eabi-gcc",
    "avr-gcc"); `extra_gcc_args` should carry the arch-selecting flags
    (-mcpu=..., -mmcu=..., -mthumb, ...) for that target.

    `out_suffix`, if given, is inserted before ".s" so compiling the same
    C file for multiple processors in the same run doesn't have each one
    overwrite the previous one's assembly output (e.g. "foo.ARMCortexM4F.s"
    vs "foo.ATmega328.s")."""
    base = c_path.rsplit(".", 1)[0]
    asm_path = f"{base}.{out_suffix}.s" if out_suffix else f"{base}.s"
    cmd = [compiler, f"-{opt_level}", "-S", "-fno-asynchronous-unwind-tables",
           "-fno-stack-protector", "-fverbose-asm", c_path, "-o", asm_path]
    if extra_gcc_args:
        cmd[1:1] = extra_gcc_args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{compiler} failed:\n{proc.stderr}")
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


def _clean_operand_line(line, comment_char="#"):
    """Strip the dialect's end-of-line commentary, keep leading text.

    x86/AVR gcc output uses '#' for -fverbose-asm commentary; ARM (both
    Thumb-2 and classic) uses '@' instead, since ARM syntax uses a bare
    '#' as the immediate-value prefix (e.g. "mov r0, #5") and would
    otherwise be ambiguous."""
    if comment_char in line:
        line = line.split(comment_char, 1)[0]
    return line.rstrip()


def parse_function_to_cfg(asm_text, func_name, dialect=DIALECT_X86_64):
    """Parse one function's assembly into a networkx CFG of basic blocks,
    using `dialect` (see processors.py) to decide what ends a block, what
    a conditional branch/return looks like, and how to strip comments."""
    raw_lines = _extract_function_lines(asm_text, func_name)

    # Step 1: tokenize into ('label', name) / ('insn', mnemonic, line) / ignore directives
    items = []
    label_re = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.]*)\s*:\s*(.*)$")
    for raw in raw_lines:
        line = _clean_operand_line(raw, dialect.comment_char).strip()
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
            # assembler directive (.cfi_*, .align, .size, .thumb_func, ...) -
            # not an instruction, for any of the supported dialects
            continue
        mnem = line.split()[0]
        items.append(("insn", mnem, line))

    # Dialect-specific item rewriting -- currently only AVR uses this, to
    # turn skip instructions (sbrc/sbrs/sbic/sbis/cpse), which have no label
    # operand at all, into something branch_target() below can resolve like
    # any other conditional branch. A no-op for every other dialect.
    items = dialect.preprocess_items(items)

    # Step 2: split into basic blocks
    blocks = []  # list of dicts: {label, insns:[(mnem,line)]}
    label_to_block = {}
    current = {"label": None, "insns": []}

    def flush(next_label=None):
        nonlocal current
        if current["insns"] or current["label"] is not None:
            blocks.append(current)
            if current["label"] is not None:
                label_to_block[current["label"]] = len(blocks) - 1
        current = {"label": next_label, "insns": []}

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
            if dialect.is_block_ender(mnem, line):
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
        last_mnem, last_line = b["insns"][-1]
        is_exit = dialect.is_return(last_mnem.lower(), last_line)
        g.add_node(idx, label=b["label"], insns=b["insns"],
                    is_entry=(idx == 0), is_exit=is_exit)

    def branch_target(line):
        # e.g. "jne .L4" or "bne .L4" or "brne .L4  __avr_skip_target_0"
        parts = line.split()
        target = None
        for tok in parts[1:]:
            tok = tok.strip(",")
            if tok:
                target = tok
        return target

    for idx, b in enumerate(blocks):
        last_mnem, last_line = b["insns"][-1]
        m = last_mnem.lower()
        if dialect.is_return(m, last_line):
            continue  # no outgoing edges
        elif m in dialect.jump_mnemonics:
            tgt = branch_target(last_line)
            if tgt in label_to_block:
                g.add_edge(idx, label_to_block[tgt], kind="jump")
            # else: jump to something outside this function (tail call) -> ignore
        elif dialect.is_cond_jump(m):
            tgt = branch_target(last_line)
            if tgt in label_to_block:
                g.add_edge(idx, label_to_block[tgt], kind="branch-taken")
            if idx + 1 < len(blocks):
                g.add_edge(idx, idx + 1, kind="fallthrough")
        else:
            # normal fallthrough (shouldn't usually be the last insn unless
            # function falls off the end without a return, but handle gracefully)
            if idx + 1 < len(blocks):
                g.add_edge(idx, idx + 1, kind="fallthrough")

    return g


def list_functions(asm_text, dialect=DIALECT_X86_64):
    """Return names of functions defined in the asm (best effort).

    ELF-targeting gcc (x86-64 Linux, AVR, ARM) emits `.type name,
    @function` -- except GNU-as for ARM conventionally spells it `%function`
    instead, hence `dialect.type_attr_re` accepting either. `.globl name` is
    used as the primary, more portable signal across all of these, with the
    `.type` line kept as a secondary source for anything not already found.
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
        m = dialect.type_attr_re.match(line)
        if m:
            add(m.group(1))
    return names