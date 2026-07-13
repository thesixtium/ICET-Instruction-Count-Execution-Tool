"""
costmodel.py
------------
Load an instruction -> cycle-cost table and use it to price basic blocks.
"""

import json
from collections import Counter


def load_cost_model(path):
    with open(path) as f:
        raw = json.load(f)
    raw.pop("_comment", None)
    return raw


def instruction_cost(mnemonic, model):
    mnemonic = mnemonic.lower()
    if mnemonic in model:
        return model[mnemonic]
    # longest-prefix match (handles suffixed forms like movl, addq, cmpb, jle etc.)
    best = None
    for key in model:
        if key == "default":
            continue
        if mnemonic.startswith(key):
            if best is None or len(key) > len(best):
                best = key
    if best is not None:
        return model[best]
    return model.get("default", 1)


def block_cost(insns, model):
    return sum(instruction_cost(mnem, model) for mnem, _line in insns)


def instruction_histogram(insns):
    """Counter of mnemonic -> occurrence count for one block's instructions."""
    return Counter(mnem.lower() for mnem, _line in insns)


def annotate_block_costs(g, model):
    for n, data in g.nodes(data=True):
        data["cost"] = block_cost(data["insns"], model)
        data["insn_counts"] = instruction_histogram(data["insns"])
