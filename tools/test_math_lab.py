"""Unit tests for calc/ scripts and tools/math_lab.py."""

import ast
import sys
import unittest
from pathlib import Path

import math_lab

STDLIB = getattr(sys, "stdlib_module_names", None)
FALLBACK_ALLOWED = {
    "__future__",
    "argparse",
    "collections",
    "dataclasses",
    "decimal",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "json",
    "math",
    "os",
    "pathlib",
    "random",
    "statistics",
    "struct",
    "sys",
    "typing",
}
ALLOWED_IMPORTS = STDLIB if STDLIB is not None else FALLBACK_ALLOWED


class MathLabTests(unittest.TestCase):
    def test_all_20_calc_scripts_exist_and_use_stdlib_only(self):
        scripts = math_lab.available_scripts()
        self.assertEqual(len(scripts), 20, "expected 20 chapter calc scripts")
        self.assertEqual([p.stem for p in scripts], [f"{i:02d}" for i in range(1, 21)])
        for p in scripts:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(
                            top, ALLOWED_IMPORTS, f"{p.name} imports non-stdlib {top!r}"
                        )
                elif (
                    isinstance(node, ast.ImportFrom) and node.module and node.level == 0
                ):
                    top = node.module.split(".")[0]
                    self.assertIn(
                        top, ALLOWED_IMPORTS, f"{p.name} imports non-stdlib {top!r}"
                    )

    def test_representative_scripts_run_cleanly(self):
        # Fast representative chapters covering all 4 volumes (total < 2s)
        for num in ("01", "02", "03", "04", "07", "09", "10", "17"):
            path = Path(math_lab.CALC_DIR) / f"{num}.py"
            rc, _ = math_lab.run_script(path, quiet=True)
            self.assertEqual(rc, 0, f"calc/{num}.py failed")


if __name__ == "__main__":
    unittest.main()
