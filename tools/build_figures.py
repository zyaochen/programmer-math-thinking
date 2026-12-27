#!/usr/bin/env python3
"""Build all hand-drawn book figures from their JSON specs.

Every figure is a spec, figures/<article>/NN.json, rendered to book/assets/<article>/fig-NN.svg
by one of two visually unified hand-drawn pure-SVG engines:
  - math_* types (math_plot, math_vectors, math_contour, math_dist, math_matrix)
    -> local tools/sketch_math.py
  - concept/topology types (evolution_chain, spacetime, log_tape, quorum_ring,
    matrix_diff, decision_tree, state_machine)
    -> sketch-figure engine (set SKETCH_FIGURE, default ~/.claude/skills/sketch-figure/scripts/sketch.py)

Usage:
  python3 tools/build_figures.py                 # every chapter
  python3 tools/build_figures.py 01 09           # articles whose folder starts with prefix
  python3 tools/build_figures.py --preview 01    # also save 2x PNG previews to figures/.preview/
  python3 tools/build_figures.py --check         # rebuild into temp dir, fail if committed SVG differs
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
ASSETS = ROOT / "book" / "assets"
MATH_ENGINE = Path(__file__).resolve().parent / "sketch_math.py"
SKETCH_ENGINE = Path(
    os.environ.get(
        "SKETCH_FIGURE",
        os.path.expanduser("~/.claude/skills/sketch-figure/scripts/sketch.py"),
    )
)
MATH_TYPES = {"math_plot", "math_vectors", "math_contour", "math_dist", "math_matrix"}


def specs(prefixes: list[str]) -> list[Path]:
    out = sorted(Path(p) for p in glob.glob(str(FIG / "*" / "[0-9][0-9].json")))
    if prefixes:
        out = [p for p in out if any(p.parent.name.startswith(x) for x in prefixes)]
    return out


def build_one(
    spec_path: Path, tmp_dir: Path, preview: bool
) -> tuple[str | None, list[str]]:
    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return None, [f"invalid JSON: {exc}"]
    kind = str(data.get("type", ""))
    out_svg = tmp_dir / f"{spec_path.stem}.svg"

    if kind in MATH_TYPES:
        cmd = [
            sys.executable,
            str(MATH_ENGINE),
            "build",
            str(spec_path),
            "-o",
            str(out_svg),
        ]
        if preview:
            cmd.append("--preview")
    else:
        if not SKETCH_ENGINE.is_file():
            return None, [
                f"sketch-figure engine not found at {SKETCH_ENGINE}; set SKETCH_FIGURE"
            ]
        cmd = [
            sys.executable,
            str(SKETCH_ENGINE),
            "build",
            str(spec_path),
            "-o",
            str(out_svg),
        ]
        if preview:
            cmd.append("--preview")

    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if r.returncode != 0 or not out_svg.is_file():
        msgs = [ln for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip()]
        return None, msgs or [f"engine exited {r.returncode}"]
    return out_svg.read_text(encoding="utf-8"), []


def main(argv: list[str]) -> int:
    check = "--check" in argv
    preview = "--preview" in argv or "--png" in argv
    prefixes = [a for a in argv if not a.startswith("--")]
    todo = specs(prefixes)
    if not todo:
        print("no figure specs matched", file=sys.stderr)
        return 1
    bad = 0
    for spec_path in todo:
        rel = spec_path.relative_to(ROOT)
        article = spec_path.parent.name
        target = ASSETS / article / f"fig-{spec_path.stem}.svg"
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            svg, problems = build_one(spec_path, tmp_dir, preview and not check)
            if preview and not check and svg is not None:
                png_src = tmp_dir / f"{spec_path.stem}.png"
                if png_src.is_file():
                    prev_dir = FIG / ".preview" / article
                    prev_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy(png_src, prev_dir / f"{spec_path.stem}.png")
        if svg is None or problems:
            bad += 1
            print(f"FAIL  {rel}")
            for p in problems:
                print(f"      {p}")
            continue
        if check:
            old = target.read_text(encoding="utf-8") if target.is_file() else None
            if old != svg:
                bad += 1
                print(
                    f"STALE {target.relative_to(ROOT)}: rebuild with tools/build_figures.py"
                )
                continue
            print(f"OK    {rel}")
        else:
            target.write_text(svg, encoding="utf-8")
            print(f"BUILT {target.relative_to(ROOT)}")
    print(f"{len(todo) - bad}/{len(todo)} figures ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
