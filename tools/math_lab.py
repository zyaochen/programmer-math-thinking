#!/usr/bin/env python3
"""Run the zero-dependency Python verification scripts for 《程序员的数学思维》.

Usage:
  python3 tools/math_lab.py list        # list all 26 chapter scripts
  python3 tools/math_lab.py 01 17 26    # run selected chapters
  python3 tools/math_lab.py --all       # run every chapter script and report summary
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALC_DIR = ROOT / "calc"
BOOK_DIR = ROOT / "book"


def chapter_titles() -> dict[str, str]:
    titles: dict[str, str] = {}
    for md in sorted(BOOK_DIR.glob("[0-9][0-9]-*.md")):
        first = md.read_text(encoding="utf-8").splitlines()[0]
        titles[md.name[:2]] = first.lstrip("# ").strip()
    return titles


def available_scripts() -> list[Path]:
    return sorted(CALC_DIR.glob("[0-9][0-9].py"))


def run_script(path: Path, quiet: bool = False) -> tuple[int, float]:
    t0 = time.monotonic()
    if quiet:
        proc = subprocess.run(
            [sys.executable, str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
    else:
        proc = subprocess.run([sys.executable, str(path)], check=False)
    return proc.returncode, time.monotonic() - t0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run pure-stdlib numerical verification scripts in calc/."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Chapter numbers (e.g. 01 17 20) or 'list'",
    )
    parser.add_argument("--all", action="store_true", help="Run all 26 chapter scripts")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress script stdout unless a script fails",
    )
    args = parser.parse_args(argv)

    scripts = available_scripts()
    titles = chapter_titles()

    if not args.all and (not args.targets or args.targets == ["list"]):
        for p in scripts:
            num = p.stem
            print(f"calc/{p.name}  {titles.get(num, '')}")
        return 0

    if args.all:
        selected = scripts
    else:
        wanted = {t.zfill(2) for t in args.targets}
        selected = [p for p in scripts if p.stem in wanted]
        missing = sorted(wanted - {p.stem for p in selected})
        if missing:
            print(f"unknown chapter(s): {', '.join(missing)}", file=sys.stderr)
            return 2

    failed = 0
    total_t = 0.0
    for p in selected:
        if not args.quiet:
            print(f"\n>>> Running calc/{p.name} ({titles.get(p.stem, '')})")
        rc, dt = run_script(p, quiet=args.quiet)
        total_t += dt
        status = "OK  " if rc == 0 else "FAIL"
        print(f"{status} calc/{p.name} ({dt:.2f}s)")
        failed += rc != 0
    print(f"\n{len(selected) - failed}/{len(selected)} scripts ok ({total_t:.2f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
