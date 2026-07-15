"""
processors.py
-------------
Maps each of the *fixed* set of target boards this pipeline supports to
the cross-compiler and assembly dialect needed to actually compile and
parse code for it. This is intentionally a closed registry (not an
"any *.json in the folder" auto-discovery) because -- unlike a plain
per-instruction cost table -- knowing *which compiler* and *which
assembly dialect* to use isn't something you can infer from a JSON file
of cycle costs.

Every key here must exactly match the basename (no ".json") of one of
the cost-model files next to it, e.g. "ARMCortexM4F" <-> ARMCortexM4F.json.
Add a target here ONLY alongside its cost-model JSON.
"""

import re
import shutil


# --------------------------------------------------------------------------
# Assembly dialects
# --------------------------------------------------------------------------
#
# asmcfg.py used to hard-code x86-64 AT&T-syntax rules (which mnemonics end
# a block, how a branch target is written, what a comment looks like, what
# "return" looks like). Each real target below needs its own answers to
# those questions, so a Dialect just bundles them up.

class Dialect:
    def __init__(self, name, jump_mnemonics, cond_jump_re, is_return,
                 comment_char="#", type_attr_re=None, preprocess_items=None):
        self.name = name
        # mnemonics that unconditionally leave the block (no fallthrough edge)
        self.jump_mnemonics = jump_mnemonics
        # compiled regex matched against a lowercased mnemonic: conditional
        # branch (block gets BOTH a branch-taken edge and a fallthrough edge)
        self.cond_jump_re = cond_jump_re
        # is_return(mnem, full_line) -> bool. Needs the whole line, not just
        # the mnemonic, for dialects (ARM) whose "return" is a pattern over
        # an instruction that also does something else (e.g. "pop {r4, pc}").
        self.is_return = is_return
        # end-of-line comment leader used by this target's assembler output
        self.comment_char = comment_char
        # regex recognizing ".type name, @function" / "%function" variants
        self.type_attr_re = type_attr_re or re.compile(
            r"^\s*\.type\s+([A-Za-z_.][A-Za-z0-9_.$]*)\s*,\s*[@%]function")
        # optional item-list preprocessing pass (see AVR skip instructions)
        self.preprocess_items = preprocess_items or (lambda items: items)

    def is_cond_jump(self, mnem):
        return bool(self.cond_jump_re.match(mnem))

    def is_block_ender(self, mnem, line):
        m = mnem.lower()
        return m in self.jump_mnemonics or self.is_cond_jump(m) or self.is_return(m, line)


# --- x86-64 (unchanged behavior from the original asmcfg.py) --------------

_X86_COND_RE = re.compile(
    r"^(je|jne|jz|jnz|jg|jge|jl|jle|ja|jae|jb|jbe|js|jns|jo|jno|jp|jnp|jc|jnc|"
    r"loop|loope|loopne|loopz|loopnz)$")

DIALECT_X86_64 = Dialect(
    name="x86-64",
    jump_mnemonics={"jmp"},
    cond_jump_re=_X86_COND_RE,
    is_return=lambda m, line: m in {"ret", "retq"},
    comment_char="#",
)


# --- ARM Thumb-2 (Cortex-M3 / M4F / M7, e.g. via arm-none-eabi-gcc) -------
#
# Thumb has no "ret" mnemonic. A function return is a pattern:
#   bx lr                      -- branch-and-exchange straight to the link reg
#   pop {..., pc}               -- pop saved registers, load pc last == return
#   ldmia/ldmfd sp!, {..., pc}  -- same idea, spelled with a full ldm
#
# Predicated (IT-block) instructions are NOT modeled as conditional control
# flow here -- gcc only emits IT blocks starting at -O1+, and this pipeline
# defaults to -O0, so this is a known, deliberate simplification rather than
# a hole in the -O0 path.

_ARM_THUMB_COND_RE = re.compile(
    r"^(beq|bne|bcs|bhs|bcc|blo|bmi|bpl|bvs|bvc|bhi|bls|bge|blt|bgt|ble|"
    r"cbz|cbnz)(\.n|\.w)?$")


def _arm_is_return(mnem, line):
    if mnem == "bx" and re.search(r"\blr\b", line):
        return True
    if (mnem.startswith("pop") or mnem.startswith("ldm")) and re.search(r"\bpc\b", line):
        return True
    return False


DIALECT_ARM_THUMB = Dialect(
    name="arm-thumb",
    jump_mnemonics={"b", "b.n", "b.w"},
    cond_jump_re=_ARM_THUMB_COND_RE,
    is_return=_arm_is_return,
    comment_char="@",
)


# --- classic 32-bit ARM (e.g. ARM920T core inside the Micro2440 SDK's
#     S3C2440 -- predates Thumb-2, so no cbz/cbnz/IT blocks at all) --------

_ARM_CLASSIC_COND_RE = re.compile(
    r"^b(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)$")

DIALECT_ARM_CLASSIC = Dialect(
    name="arm-arm",
    jump_mnemonics={"b"},
    cond_jump_re=_ARM_CLASSIC_COND_RE,
    is_return=_arm_is_return,
    comment_char="@",
)


# --- AVR (ATmega328 / ATmega2560, via avr-gcc) ----------------------------
#
# AVR actually has a plain "ret"/"reti", so return detection is trivial.
# The tricky part is the "skip" family (sbrc/sbrs/sbic/sbis/cpse): they
# skip exactly the next instruction if a condition holds, with no label
# operand naming a target at all -- so there's nothing for the generic
# branch_target() operand-scan in asmcfg.py to find. _avr_expand_skips()
# below splices in a synthetic label right after the one instruction being
# skipped and rewrites the skip instruction's line to point at it, which
# makes "skip taken" look exactly like an ordinary conditional branch to
# the rest of the pipeline (and the normal fallthrough edge already
# generated for that block covers the "not skipped" path).

_AVR_COND_RE = re.compile(
    r"^(breq|brne|brcs|brcc|brsh|brlo|brmi|brpl|brge|brlt|brhs|brhc|"
    r"brts|brtc|brvs|brvc|brie|brid|sbrc|sbrs|sbic|sbis|cpse)$")

_AVR_SKIP_MNEMONICS = {"sbrc", "sbrs", "sbic", "sbis", "cpse"}


def _avr_expand_skips(items):
    out = []
    n = 0
    i = 0
    while i < len(items):
        item = items[i]
        if item[0] == "insn" and item[1].lower() in _AVR_SKIP_MNEMONICS:
            mnem, line = item[1], item[2]
            label = f"__avr_skip_target_{n}"
            n += 1
            # Append the synthetic target as a fake trailing operand so the
            # existing generic branch_target() (which just grabs the last
            # whitespace-separated token) resolves it like any other branch.
            out.append(("insn", mnem, f"{line.rstrip()}  {label}"))
            i += 1
            # Copy through anything (rare stray local label) up to and
            # including the single next real instruction -- that's the one
            # instruction the hardware actually skips.
            while i < len(items) and items[i][0] != "insn":
                out.append(items[i])
                i += 1
            if i < len(items):
                out.append(items[i])
                i += 1
            out.append(("label", label))
            continue
        out.append(item)
        i += 1
    return out


DIALECT_AVR = Dialect(
    name="avr",
    jump_mnemonics={"rjmp", "jmp", "ijmp", "eijmp"},
    cond_jump_re=_AVR_COND_RE,
    is_return=lambda m, line: m in {"ret", "reti"},
    # NOT "#": avr-gcc's -fverbose-asm commentary uses ';', the traditional
    # AVR-assembler comment leader. Getting this wrong doesn't just leave
    # ugly trailing text -- it silently breaks branch_target() in
    # asmcfg.py, which grabs the *last* whitespace-separated token on the
    # line as the jump target: an unstripped trailing "; some comment"
    # token gets picked up as the "target" instead of the real ".Lxx"
    # label, so every branch/jump edge in the CFG goes missing. Confirmed
    # against real avr-gcc output before relying on this.
    comment_char=";",
    preprocess_items=_avr_expand_skips,
)


# --------------------------------------------------------------------------
# Processor registry
# --------------------------------------------------------------------------
#
# compiler       : cross-compiler binary to invoke with `-S`
# arch_args      : flags that pick the exact core/FPU/ABI (compile-only, so
#                  no linking/startup-file/libc concerns -- `-S` never links)
# apt_hint       : what to tell the user to install if the binary is missing
# dialect        : which Dialect (above) to parse the resulting assembly with

PROCESSOR_CONFIGS = {
    "ARMCortexM3": dict(
        compiler="arm-none-eabi-gcc",
        arch_args=["-mcpu=cortex-m3", "-mthumb"],
        apt_hint="gcc-arm-none-eabi",
        dialect=DIALECT_ARM_THUMB,
    ),
    "ARMCortexM4F": dict(
        compiler="arm-none-eabi-gcc",
        arch_args=["-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"],
        apt_hint="gcc-arm-none-eabi",
        dialect=DIALECT_ARM_THUMB,
    ),
    "ARMCortexM7": dict(
        compiler="arm-none-eabi-gcc",
        arch_args=["-mcpu=cortex-m7", "-mthumb", "-mfpu=fpv5-d16", "-mfloat-abi=hard"],
        apt_hint="gcc-arm-none-eabi",
        dialect=DIALECT_ARM_THUMB,
    ),
    "STM32L433": dict(
        # STM32L433 is a Cortex-M4F core.
        compiler="arm-none-eabi-gcc",
        arch_args=["-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"],
        apt_hint="gcc-arm-none-eabi",
        dialect=DIALECT_ARM_THUMB,
    ),
    "Micro2440SDK": dict(
        # FriendlyARM Micro2440 -> Samsung S3C2440A -> ARM920T (ARMv4T),
        # predates Thumb-2, so compile in classic 32-bit ARM mode.
        compiler="arm-none-eabi-gcc",
        arch_args=["-march=armv4t", "-marm"],
        apt_hint="gcc-arm-none-eabi",
        dialect=DIALECT_ARM_CLASSIC,
    ),
    "ATmega328": dict(
        compiler="avr-gcc",
        arch_args=["-mmcu=atmega328p"],
        apt_hint="gcc-avr avr-libc",
        dialect=DIALECT_AVR,
    ),
    "ATmega2560": dict(
        compiler="avr-gcc",
        arch_args=["-mmcu=atmega2560"],
        apt_hint="gcc-avr avr-libc",
        dialect=DIALECT_AVR,
    ),
}


def get_processor_config(name):
    """Look up a processor's compiler/dialect config, and fail loudly (with
    an apt-get hint) if its cross-compiler isn't actually installed -- much
    better than silently falling back to the host's gcc, which is exactly
    the bug this module exists to prevent."""
    if name not in PROCESSOR_CONFIGS:
        raise KeyError(
            f"No compiler/dialect configuration for processor '{name}'. "
            f"This pipeline only knows about a fixed set of targets: "
            f"{sorted(PROCESSOR_CONFIGS)}. If you've added a new "
            f"<name>.json cost model, add a matching entry to "
            f"PROCESSOR_CONFIGS in processors.py first.")
    cfg = PROCESSOR_CONFIGS[name]
    if shutil.which(cfg["compiler"]) is None:
        raise RuntimeError(
            f"Processor '{name}' needs '{cfg['compiler']}', which isn't "
            f"installed (or isn't on PATH). Install it with:\n"
            f"    sudo apt-get install {cfg['apt_hint']}")
    return cfg