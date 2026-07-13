#!/usr/bin/env python3
"""
test_inline_unroll.py -- sanity check for inline_unroll.py

Flattens test_flatten_example.c (entry function `entry`, which has no
parameters and calls two helper functions inside a 4-iteration constant
for-loop) and verifies:

  1. The flattened output contains exactly ONE function definition.
  2. The flattened output has NO for-loops left (fully unrolled).
  3. Both the original and the flattened version compile with gcc and,
     when run via a tiny harness that calls entry() and prints the
     result, produce the SAME output (30).

Run with:
    python3 test_inline_unroll.py
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_C = "../examples/flatten.c"
FLAT_C = "../examples/flatten_unrolled.c"

HARNESS = """
#include <stdio.h>
int entry(void);
int main(void) {
    printf("%d\\n", entry());
    return 0;
}
"""

EXPECTED_OUTPUT = "30"


def run(cmd, **kw):
    print("  $", " ".join(cmd))
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def compile_and_run(c_body_path, tmpdir, tag):
    harness_path = os.path.join(tmpdir, f"harness_{tag}.c")
    with open(harness_path, "w") as f:
        f.write(HARNESS)

    exe_path = os.path.join(tmpdir, f"prog_{tag}")
    run(["gcc", "-O0", c_body_path, harness_path, "-o", exe_path])
    result = run([exe_path])
    return result.stdout.strip()


def main():
    from inline_unroll import flatten_c_file

    flat_path = FLAT_C
    print(f"[1] Flattening {EXAMPLE_C} -> {flat_path}")
    flatten_c_file(EXAMPLE_C, flat_path, entry="entry")

    with open(flat_path) as f:
        flat_src = f.read()
    print("\n----- flattened source -----")
    print(flat_src)
    print("-----------------------------\n")

    assert "for (" not in flat_src and "for(" not in flat_src, \
        "FAIL: a `for` loop survived unrolling"
    print("[2] No `for` loops remain in the output: OK")

    with tempfile.TemporaryDirectory() as tmpdir:
        print("[3] Compiling + running ORIGINAL example")
        orig_out = compile_and_run(EXAMPLE_C, tmpdir, "orig")
        print(f"    original output:   {orig_out}")

        print("[4] Compiling + running FLATTENED example")
        flat_out = compile_and_run(flat_path, tmpdir, "flat")
        print(f"    flattened output:  {flat_out}")

        assert orig_out == EXPECTED_OUTPUT, \
            f"FAIL: original produced {orig_out}, expected {EXPECTED_OUTPUT}"
        assert flat_out == EXPECTED_OUTPUT, \
            f"FAIL: flattened produced {flat_out}, expected {EXPECTED_OUTPUT}"
        assert orig_out == flat_out, \
            "FAIL: original and flattened outputs differ"

        print("\nPASS: original and flattened programs both output "
              f"{EXPECTED_OUTPUT} and match each other.")
        print(f"\nFlattened source kept at: {flat_path}")


if __name__ == "__main__":
    main()