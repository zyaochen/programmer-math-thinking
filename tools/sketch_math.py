#!/usr/bin/env python3
"""Hand-drawn (sketchbook style) pure-SVG mathematical diagram engine.

Shares the exact visual grammar of sketch-figure (#FCFBF7 dotted paper, 8-tone palette,
double-pass sketchy strokes, highlighter verdict title, sticky-note callout, zero
<foreignObject> / <script>, deterministic SHA-256 jitter, geometry linter).

Supported math diagram types (5):
  - math_plot     : 2D coordinate axes, curves, cobweb iterations, thresholds & annotations
  - math_vectors  : 2D vectors, projections, rotation arcs & linear transforms (1 or 2 panels)
  - math_contour  : 2D contour ellipses with optimization trajectories & optima/saddle markers
  - math_dist     : Probability density / distribution curves with hatched area regions
  - math_matrix   : Heatmap / Grid-World policy matrices or block-matrix factorizations (SVD/LoRA)

Usage:
  python3 tools/sketch_math.py types
  python3 tools/sketch_math.py example math_plot
  python3 tools/sketch_math.py build fig.json -o out.svg [--preview]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

FONT_HAND = (
    "'HanziPen SC', 'Kaiti SC', 'STKaiti', 'LXGW WenKai', "
    "'Comic Sans MS', 'PingFang SC', 'Hiragino Sans GB', "
    "'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif"
)
FONT_UI = (
    "'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', "
    "'Noto Sans CJK SC', -apple-system, BlinkMacSystemFont, sans-serif"
)
FONT_MONO = "'SF Mono', 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace"

PAPER_BG = "#FCFBF7"
PAPER_BORDER = "#DFD8C8"
PAPER_DOT = "#E7E1D3"
SHADOW_COLOR = "#E4DEC9"
MUTED_TEXT = "#5C6378"
GRID_LINE = "#E5DFD0"

PALETTE: dict[str, dict[str, str]] = {
    "ink": {
        "stroke": "#2B2D42",
        "fill": "#F3EFE6",
        "text": "#2B2D42",
        "accent": "#2B2D42",
    },
    "blue": {
        "stroke": "#2563EB",
        "fill": "#DBEAFE",
        "text": "#1E3A8A",
        "accent": "#3B82F6",
    },
    "amber": {
        "stroke": "#B45309",
        "fill": "#FEF3C7",
        "text": "#78350F",
        "accent": "#F59E0B",
    },
    "red": {
        "stroke": "#DC2626",
        "fill": "#FEE2E2",
        "text": "#991B1B",
        "accent": "#EF4444",
    },
    "green": {
        "stroke": "#15803D",
        "fill": "#DCFCE7",
        "text": "#14532D",
        "accent": "#22C55E",
    },
    "purple": {
        "stroke": "#6D28D9",
        "fill": "#EDE9FE",
        "text": "#4C1D95",
        "accent": "#8B5CF6",
    },
    "teal": {
        "stroke": "#0F766E",
        "fill": "#CCFBF1",
        "text": "#134E4A",
        "accent": "#14B8A6",
    },
    "slate": {
        "stroke": "#475569",
        "fill": "#F1F5F9",
        "text": "#334155",
        "accent": "#64748B",
    },
}

MATH_TYPES = ("math_plot", "math_vectors", "math_contour", "math_dist", "math_matrix")


def tone_of(name: str | None, default: str = "blue") -> dict[str, str]:
    return PALETTE.get(name or default, PALETTE[default])


def f1(v: float) -> str:
    s = f"{v:.1f}"
    return "0.0" if s == "-0.0" else s


def sub_rng(root_seed: str, elem_id: str) -> random.Random:
    digest = hashlib.sha256(f"{root_seed}::{elem_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def measure_px(
    text: str, font_size: float, bold: bool = False, mono: bool = False
) -> float:
    total = 0.0
    for ch in text:
        eaw = unicodedata.east_asian_width(ch)
        if eaw in ("W", "F"):
            total += 1.04
        elif eaw == "A":
            total += 0.84
        elif mono:
            total += 0.62
        elif ch in "ilIj1.,:;!|()[] `'\"":
            total += 0.36
        elif ch in "MWmw@%#":
            total += 0.78
        elif ch.isupper():
            total += 0.68
        else:
            total += 0.56
    if bold:
        total *= 1.07
    return total * 1.12 * font_size


def wrap_lines(text: str, max_px: float, font_size: float) -> list[str]:
    if not text:
        return [""]
    out: list[str] = []
    for para in str(text).split("\n"):
        cur = ""
        for ch in para:
            if cur and measure_px(cur + ch, font_size) > max_px:
                out.append(cur)
                cur = ch
            else:
                cur += ch
        if cur or not para:
            out.append(cur)
    return out or [""]


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    group: str = "peer"


@dataclass
class MathCanvas:
    width: float
    height: float
    title: str
    root_seed: str
    defs: list[str] = field(default_factory=list)
    body: list[str] = field(default_factory=list)
    text_boxes: list[BBox] = field(default_factory=list)
    clip_violations: list[str] = field(default_factory=list)
    _clip_seq: int = 0

    def next_clip_id(self) -> str:
        self._clip_seq += 1
        return f"mc{self._clip_seq}"

    def add(self, svg: str) -> None:
        self.body.append(svg)

    def add_def(self, svg: str) -> None:
        self.defs.append(svg)

    def record_text(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str,
        group: str = "peer",
    ) -> None:
        self.text_boxes.append(BBox(x1, y1, x2, y2, label, group))

    def lint(self) -> list[str]:
        errs = list(self.clip_violations)
        if self.width < 680 or self.width > 1320:
            errs.append(f"E-CANVAS width {self.width:.0f} out of [680, 1320]")
        if self.height > 2600:
            errs.append(f"E-CANVAS height {self.height:.0f} exceeds 2600")
        margin = 6.0
        for b in self.text_boxes:
            if (
                b.x1 < margin
                or b.y1 < margin
                or b.x2 > self.width - margin
                or b.y2 > self.height - margin
            ):
                errs.append(
                    f"E-CLIP text {b.label!r} ({b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f}) "
                    f"hits canvas border ({self.width:.0f}x{self.height:.0f})"
                )
        peers = [b for b in self.text_boxes if b.group == "peer"]
        for i in range(len(peers)):
            a = peers[i]
            for j in range(i + 1, len(peers)):
                b = peers[j]
                ox = min(a.x2, b.x2) - max(a.x1, b.x1)
                oy = min(a.y2, b.y2) - max(a.y1, b.y1)
                if ox > 5.0 and oy > 5.0:
                    errs.append(
                        f"E-OVERLAP {a.label!r} overlaps {b.label!r} by {ox:.0f}x{oy:.0f}"
                    )
        return errs

    def to_svg(self) -> str:
        w, h = round(self.width), round(self.height)
        defs_block = [
            (
                '<pattern id="dotgrid" width="22" height="22" patternUnits="userSpaceOnUse">'
                f'<circle cx="11" cy="11" r="1.0" fill="{PAPER_DOT}"/>'
                "</pattern>"
            )
        ] + self.defs
        lines = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(self.title)}" '
                f'font-family="{escape(FONT_UI)}">'
            ),
            "<defs>",
            *defs_block,
            "</defs>",
            (
                f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" '
                f'fill="{PAPER_BG}" stroke="{PAPER_BORDER}" stroke-width="1.5"/>'
            ),
            (
                f'<rect x="10" y="10" width="{w - 20}" height="{h - 20}" rx="8" '
                f'fill="url(#dotgrid)" opacity="0.7"/>'
            ),
            *self.body,
            "</svg>",
        ]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Hand-drawn primitives matching sketch-figure
# ---------------------------------------------------------------------------


def sketch_line(
    rng: random.Random,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = "#2B2D42",
    width: float = 1.9,
    roughness: float = 1.0,
    dashed: bool = False,
    double: bool = True,
    opacity: float = 0.96,
) -> str:
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return ""
    amp = min(roughness * (0.55 + min(dist, 240.0) / 300.0), 2.3)
    dash = ' stroke-dasharray="7 5"' if dashed else ""

    def _pass(sw: float, op: float, scale: float) -> str:
        nx, ny = -(y2 - y1) / dist, (x2 - x1) / dist
        c1x = x1 + (x2 - x1) * 0.33 + nx * rng.uniform(-amp, amp) * scale
        c1y = y1 + (y2 - y1) * 0.33 + ny * rng.uniform(-amp, amp) * scale
        c2x = x1 + (x2 - x1) * 0.67 + nx * rng.uniform(-amp, amp) * scale
        c2y = y1 + (y2 - y1) * 0.67 + ny * rng.uniform(-amp, amp) * scale
        sx = x1 + rng.uniform(-0.4, 0.4) * scale
        sy = y1 + rng.uniform(-0.4, 0.4) * scale
        ex = x2 + rng.uniform(-0.4, 0.4) * scale
        ey = y2 + rng.uniform(-0.4, 0.4) * scale
        d = (
            f"M {f1(sx)} {f1(sy)} C {f1(c1x)} {f1(c1y)}, "
            f"{f1(c2x)} {f1(c2y)}, {f1(ex)} {f1(ey)}"
        )
        return (
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{f1(sw)}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{f1(op)}"{dash}/>'
        )

    out = [_pass(width, opacity, 1.0)]
    if double and not dashed:
        out.append(_pass(max(0.9, width * 0.65), opacity * 0.56, 1.25))
    return "".join(out)


def sketch_arrow(
    rng: random.Random,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = "#2B2D42",
    width: float = 2.0,
    dashed: bool = False,
    head_len: float = 10.0,
    double: bool = True,
) -> str:
    dx, dy = x2 - x1, y2 - y1
    if math.hypot(dx, dy) < 2.0:
        return ""
    parts = [
        sketch_line(
            rng,
            x1,
            y1,
            x2,
            y2,
            stroke=stroke,
            width=width,
            dashed=dashed,
            double=double,
        )
    ]
    ang = math.atan2(dy, dx)
    for side in (-1, 1):
        ha = ang + math.pi + side * 0.43
        hx = x2 + head_len * math.cos(ha)
        hy = y2 + head_len * math.sin(ha)
        parts.append(
            sketch_line(
                rng,
                x2,
                y2,
                hx,
                hy,
                stroke=stroke,
                width=width,
                roughness=0.4,
                double=False,
            )
        )
    return "".join(parts)


def sketch_rect(
    rng: random.Random,
    x: float,
    y: float,
    w: float,
    h: float,
    stroke: str = "#2B2D42",
    fill: str = "#FFFFFF",
    rx: float = 8.0,
    shadow: bool = True,
    dashed: bool = False,
    stroke_width: float = 1.8,
    fill_opacity: float = 0.90,
) -> str:
    parts: list[str] = []
    if shadow:
        parts.append(
            f'<rect x="{f1(x + 3.0)}" y="{f1(y + 3.0)}" width="{f1(w)}" height="{f1(h)}" '
            f'rx="{f1(rx)}" fill="{SHADOW_COLOR}" opacity="0.62"/>'
        )
    parts.append(
        f'<rect x="{f1(x)}" y="{f1(y)}" width="{f1(w)}" height="{f1(h)}" '
        f'rx="{f1(rx)}" fill="{fill}" fill-opacity="{f1(fill_opacity)}"/>'
    )
    r = min(rx, w * 0.25, h * 0.25)
    dash = ' stroke-dasharray="7 5"' if dashed else ""

    def _outline(sw: float, op: float, scale: float) -> str:
        def j(v: float, a: float = 0.9) -> str:
            return f1(v + rng.uniform(-a, a) * scale)

        x2, y2 = x + w, y + h
        mx, my = x + w * 0.5, y + h * 0.5
        d = (
            f"M {j(x + r, 0.6)} {j(y, 0.6)} "
            f"Q {j(mx, 1.1)} {j(y, 1.0)}, {j(x2 - r, 0.6)} {j(y, 0.6)} "
            f"Q {j(x2, 0.6)} {j(y, 0.6)}, {j(x2, 0.6)} {j(y + r, 0.6)} "
            f"Q {j(x2, 1.0)} {j(my, 1.1)}, {j(x2, 0.6)} {j(y2 - r, 0.6)} "
            f"Q {j(x2, 0.6)} {j(y2, 0.6)}, {j(x2 - r, 0.6)} {j(y2, 0.6)} "
            f"Q {j(mx, 1.1)} {j(y2, 1.0)}, {j(x + r, 0.6)} {j(y2, 0.6)} "
            f"Q {j(x, 0.6)} {j(y2, 0.6)}, {j(x, 0.6)} {j(y2 - r, 0.6)} "
            f"Q {j(x, 1.0)} {j(my, 1.1)}, {j(x, 0.6)} {j(y + r, 0.6)} "
            f"Q {j(x, 0.6)} {j(y, 0.6)}, {j(x + r, 0.6)} {j(y, 0.6)}"
        )
        return (
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{f1(sw)}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{f1(op)}"{dash}/>'
        )

    parts.append(_outline(stroke_width, 0.96, 1.0))
    if not dashed:
        parts.append(_outline(max(0.9, stroke_width * 0.65), 0.52, 1.3))
    return "".join(parts)


def sketch_polyline(
    rng: random.Random,
    pts: list[tuple[float, float]],
    stroke: str = "#2563EB",
    width: float = 2.4,
    smooth: bool = True,
    dashed: bool = False,
    double: bool = True,
    jitter: float = 0.65,
) -> str:
    if len(pts) < 2:
        return ""
    dash = ' stroke-dasharray="8 5"' if dashed else ""

    def _build_path(jit: float) -> str:
        jpts = [
            (px + rng.uniform(-jit, jit), py + rng.uniform(-jit, jit)) for px, py in pts
        ]
        if not smooth or len(jpts) == 2:
            return "M " + " L ".join(f"{f1(px)} {f1(py)}" for px, py in jpts)
        # Catmull-Rom-like quadratic midpoint smoothing
        segs = [f"M {f1(jpts[0][0])} {f1(jpts[0][1])}"]
        for i in range(1, len(jpts) - 1):
            mx = (jpts[i][0] + jpts[i + 1][0]) * 0.5
            my = (jpts[i][1] + jpts[i + 1][1]) * 0.5
            segs.append(f"Q {f1(jpts[i][0])} {f1(jpts[i][1])}, {f1(mx)} {f1(my)}")
        segs.append(f"L {f1(jpts[-1][0])} {f1(jpts[-1][1])}")
        return " ".join(segs)

    d1 = _build_path(jitter)
    out = [
        (
            f'<path d="{d1}" fill="none" stroke="{stroke}" stroke-width="{f1(width)}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="0.96"{dash}/>'
        )
    ]
    if double and not dashed:
        d2 = _build_path(jitter * 1.45)
        out.append(
            f'<path d="{d2}" fill="none" stroke="{stroke}" stroke-width="{f1(max(1.0, width * 0.62))}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="0.46"/>'
        )
    return "".join(out)


def sketch_ellipse_rot(
    rng: random.Random,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float = 0.0,
    stroke: str = "#2563EB",
    fill: str = "none",
    fill_opacity: float = 0.14,
    width: float = 1.8,
    dashed: bool = False,
    double: bool = True,
) -> str:
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dash = ' stroke-dasharray="7 5"' if dashed else ""
    parts: list[str] = []
    if fill != "none":
        parts.append(
            f'<ellipse cx="{f1(cx)}" cy="{f1(cy)}" rx="{f1(rx)}" ry="{f1(ry)}" '
            f'transform="rotate({f1(angle_deg)} {f1(cx)} {f1(cy)})" '
            f'fill="{fill}" fill-opacity="{f1(fill_opacity)}"/>'
        )
    steps = 28
    passes = [(width, 0.94, 0.8)]
    if double and not dashed:
        passes.append((max(0.9, width * 0.6), 0.45, 1.3))
    for sw, op, jit in passes:
        pts = []
        for i in range(steps + 1):
            t = 2.0 * math.pi * (i / steps)
            lx = (rx + rng.uniform(-jit, jit)) * math.cos(t)
            ly = (ry + rng.uniform(-jit, jit)) * math.sin(t)
            px = cx + lx * ca - ly * sa
            py = cy + lx * sa + ly * ca
            pts.append((px, py))
        d = f"M {f1(pts[0][0])} {f1(pts[0][1])}"
        for i in range(1, len(pts)):
            d += f" L {f1(pts[i][0])} {f1(pts[i][1])}"
        d += " Z"
        parts.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{f1(sw)}" '
            f'stroke-linecap="round" opacity="{f1(op)}"{dash}/>'
        )
    return "".join(parts)


def add_hatch_pattern(canvas: MathCanvas, color: str, spacing: float = 9.0) -> str:
    pid = f"hatch_{canvas.next_clip_id()}"
    canvas.add_def(
        f'<pattern id="{pid}" width="{f1(spacing)}" height="{f1(spacing)}" '
        f'patternUnits="userSpaceOnUse" patternTransform="rotate(42)">'
        f'<line x1="0" y1="0" x2="0" y2="{f1(spacing)}" stroke="{color}" '
        f'stroke-width="1.3" opacity="0.34"/>'
        "</pattern>"
    )
    return pid


def add_header(canvas: MathCanvas, spec: dict) -> float:
    rng = sub_rng(canvas.root_seed, "header")
    title = str(spec.get("title", "")).strip()
    subtitle = str(spec.get("subtitle", "")).strip()
    badge = str(spec.get("badge", "")).strip()
    left = 34.0
    if badge:
        bw = max(56.0, measure_px(badge, 12, bold=True) + 20)
        canvas.add(
            sketch_rect(
                rng,
                left,
                24,
                bw,
                24,
                stroke="#2B2D42",
                fill="#FEF3C7",
                rx=6,
                shadow=False,
                stroke_width=1.5,
            )
        )
        canvas.add(
            f'<text x="{f1(left + bw * 0.5)}" y="40.5" text-anchor="middle" '
            f'font-size="12" font-weight="700" fill="#78350F">{escape(badge)}</text>'
        )
        tx = left + bw + 14
    else:
        tx = left
    tw = min(canvas.width - tx - 34, measure_px(title, 20, bold=True) + 14)
    # Highlighter bar behind title
    hy = 37.5
    d = (
        f"M {f1(tx - 4)} {f1(hy)} "
        f"Q {f1(tx + tw * 0.5)} {f1(hy + rng.uniform(-1.4, 1.4))}, {f1(tx + tw)} {f1(hy - 0.5)}"
    )
    canvas.add(
        f'<path d="{d}" fill="none" stroke="#FFE66D" stroke-width="14" stroke-linecap="round" opacity="0.56"/>'
    )
    canvas.add(
        f'<text x="{f1(tx)}" y="43" font-family="{escape(FONT_HAND)}" '
        f'font-size="20" font-weight="700" fill="#2B2D42">{escape(title)}</text>'
    )
    canvas.record_text(tx, 20, tx + tw, 48, "title", group="header")
    y = 56.0
    if subtitle:
        canvas.add(
            f'<text x="{f1(left)}" y="{f1(y + 11)}" font-size="12.5" fill="{MUTED_TEXT}">'
            f"{escape(subtitle)}</text>"
        )
        sw = measure_px(subtitle, 12.5)
        canvas.record_text(left, y - 2, left + sw, y + 16, "subtitle", group="header")
        y += 24.0
    return y + 10.0


def add_sticky_note(
    canvas: MathCanvas, x: float, y: float, w: float, note: dict | str | None
) -> float:
    if not note:
        return 0.0
    if isinstance(note, str):
        note = {"title": "数学直觉便签", "lines": [note], "tone": "amber"}
    rng = sub_rng(canvas.root_seed, f"sticky_{y}")
    title = str(note.get("title", "数学直觉便签"))
    tone = str(note.get("tone", "amber"))
    pal = tone_of(tone, "amber")
    raw_lines = note.get("lines") or ([note["text"]] if "text" in note else [])
    wrapped: list[str] = []
    for ln in raw_lines:
        wrapped.extend(wrap_lines(str(ln), w - 28, 12.5))
    lh = 18.5
    h = 30.0 + len(wrapped) * lh + 10.0
    angle = rng.uniform(-0.8, 0.8)
    cx, cy = x + w * 0.5, y + h * 0.5
    parts = [f'<g transform="rotate({f1(angle)} {f1(cx)} {f1(cy)})">']
    parts.append(
        sketch_rect(
            rng, x, y, w, h, stroke=pal["stroke"], fill=pal["fill"], rx=5, shadow=True
        )
    )
    tw = min(64.0, w * 0.16)
    parts.append(
        f'<rect x="{f1(cx - tw * 0.5)}" y="{f1(y - 6)}" width="{f1(tw)}" height="12" rx="2" '
        f'fill="#EDE5D2" stroke="#D1C7B0" stroke-width="1" opacity="0.88"/>'
    )
    parts.append(
        f'<text x="{f1(x + 14)}" y="{f1(y + 21)}" font-family="{escape(FONT_HAND)}" '
        f'font-size="13.5" font-weight="700" fill="{pal["text"]}">{escape(title)}</text>'
    )
    ty = y + 40.0
    for ln in wrapped:
        parts.append(
            f'<text x="{f1(x + 14)}" y="{f1(ty)}" font-size="12.5" fill="{pal["text"]}">'
            f"{escape(ln)}</text>"
        )
        ty += lh
    parts.append("</g>")
    canvas.add("".join(parts))
    canvas.record_text(x, y, x + w, y + h, f"sticky:{title}", group="sticky")
    return h


def add_footer(canvas: MathCanvas, spec: dict, y: float) -> float:
    source = str(spec.get("source", "")).strip()
    if not source:
        return y
    canvas.add(
        f'<text x="{f1(canvas.width - 30)}" y="{f1(y + 12)}" text-anchor="end" '
        f'font-size="11" fill="{MUTED_TEXT}">{escape(source)}</text>'
    )
    return y + 22.0


def fmt_num(v: float) -> str:
    if abs(v) < 1e-9:
        return "0"
    if abs(v - round(v)) < 1e-6:
        return str(round(v))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def auto_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    step = (hi - lo) / max(1, count - 1)
    return [lo + i * step for i in range(count)]


# ---------------------------------------------------------------------------
# Helper: coordinate system mapping & axes drawing
# ---------------------------------------------------------------------------


@dataclass
class AxesBox:
    x: float
    y: float
    w: float
    h: float
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def px(self, vx: float) -> float:
        return self.x + (vx - self.xmin) / (self.xmax - self.xmin) * self.w

    def py(self, vy: float) -> float:
        return self.y + self.h - (vy - self.ymin) / (self.ymax - self.ymin) * self.h


def draw_axes(
    canvas: MathCanvas,
    rng: random.Random,
    ax: AxesBox,
    x_label: str = "",
    y_label: str = "",
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
    origin_cross: bool = False,
) -> None:
    # Subtle paper background box for plot area
    canvas.add(
        f'<rect x="{f1(ax.x)}" y="{f1(ax.y)}" width="{f1(ax.w)}" height="{f1(ax.h)}" '
        f'rx="6" fill="#FFFFFF" fill-opacity="0.58" stroke="{GRID_LINE}" stroke-width="1"/>'
    )
    xt = x_ticks if x_ticks is not None else auto_ticks(ax.xmin, ax.xmax, 5)
    yt = y_ticks if y_ticks is not None else auto_ticks(ax.ymin, ax.ymax, 5)

    # Light grid lines
    for xv in xt:
        gx = ax.px(xv)
        canvas.add(
            f'<line x1="{f1(gx)}" y1="{f1(ax.y)}" x2="{f1(gx)}" y2="{f1(ax.y + ax.h)}" '
            f'stroke="{GRID_LINE}" stroke-width="1" stroke-dasharray="4 4"/>'
        )
        lbl = fmt_num(xv)
        canvas.add(
            f'<text x="{f1(gx)}" y="{f1(ax.y + ax.h + 18)}" text-anchor="middle" '
            f'font-family="{escape(FONT_MONO)}" font-size="11" fill="{MUTED_TEXT}">{escape(lbl)}</text>'
        )
    for yv in yt:
        gy = ax.py(yv)
        canvas.add(
            f'<line x1="{f1(ax.x)}" y1="{f1(gy)}" x2="{f1(ax.x + ax.w)}" y2="{f1(gy)}" '
            f'stroke="{GRID_LINE}" stroke-width="1" stroke-dasharray="4 4"/>'
        )
        lbl = fmt_num(yv)
        canvas.add(
            f'<text x="{f1(ax.x - 10)}" y="{f1(gy + 4)}" text-anchor="end" '
            f'font-family="{escape(FONT_MONO)}" font-size="11" fill="{MUTED_TEXT}">{escape(lbl)}</text>'
        )

    # Axes arrows
    if origin_cross and ax.xmin < 0 < ax.xmax and ax.ymin < 0 < ax.ymax:
        ox, oy = ax.px(0.0), ax.py(0.0)
        canvas.add(
            sketch_arrow(
                rng, ax.x - 4, oy, ax.x + ax.w + 10, oy, stroke="#2B2D42", width=1.8
            )
        )
        canvas.add(
            sketch_arrow(
                rng, ox, ax.y + ax.h + 4, ox, ax.y - 10, stroke="#2B2D42", width=1.8
            )
        )
    else:
        canvas.add(
            sketch_arrow(
                rng,
                ax.x,
                ax.y + ax.h,
                ax.x + ax.w + 10,
                ax.y + ax.h,
                stroke="#2B2D42",
                width=1.9,
            )
        )
        canvas.add(
            sketch_arrow(
                rng, ax.x, ax.y + ax.h, ax.x, ax.y - 10, stroke="#2B2D42", width=1.9
            )
        )

    if x_label:
        lx = ax.x + ax.w * 0.5
        ly = ax.y + ax.h + 38
        canvas.add(
            f'<text x="{f1(lx)}" y="{f1(ly)}" text-anchor="middle" font-size="12.5" '
            f'font-weight="600" fill="#2B2D42">{escape(x_label)}</text>'
        )
        lw = measure_px(x_label, 12.5, bold=True)
        canvas.record_text(
            lx - lw * 0.5,
            ly - 13,
            lx + lw * 0.5,
            ly + 3,
            f"xlabel:{x_label}",
            group="axis",
        )
    if y_label:
        canvas.add(
            f'<text x="{f1(ax.x + 6)}" y="{f1(ax.y - 14)}" font-size="12.5" '
            f'font-weight="600" fill="#2B2D42">{escape(y_label)}</text>'
        )


def draw_legend(
    canvas: MathCanvas,
    rng: random.Random,
    items: list[tuple[str, str, bool]],
    x: float,
    y: float,
    max_w: float,
) -> float:
    """Horizontal legend bar above plot; returns height consumed."""
    if not items:
        return 0.0
    cx = x
    cy = y + 12.0
    rows = 1
    for label, tone_name, dashed in items:
        pal = tone_of(tone_name, "blue")
        iw = 28 + measure_px(label, 12) + 18
        if cx + iw > x + max_w and cx > x:
            cx = x
            cy += 22.0
            rows += 1
        canvas.add(
            sketch_line(
                rng,
                cx,
                cy - 3,
                cx + 22,
                cy - 3,
                stroke=pal["stroke"],
                width=2.4,
                dashed=dashed,
                double=False,
            )
        )
        canvas.add(
            f'<text x="{f1(cx + 28)}" y="{f1(cy + 1)}" font-size="12" fill="#2B2D42">{escape(label)}</text>'
        )
        cx += iw
    return rows * 22.0 + 4.0


def draw_annotations(
    canvas: MathCanvas, rng: random.Random, ax: AxesBox, annotations: list[dict]
) -> None:
    for idx, ann in enumerate(annotations):
        vx, vy = float(ann["x"]), float(ann["y"])
        dx = float(ann.get("dx", 48))
        dy = float(ann.get("dy", -36))
        text = str(ann["text"])
        pal = tone_of(ann.get("tone"), "ink")
        px, py = ax.px(vx), ax.py(vy)
        tx, ty = px + dx, py + dy
        bw = measure_px(text, 11.5, bold=True) + 18
        bh = 24.0
        # Clamp box inside canvas
        bx = max(16.0, min(canvas.width - bw - 16.0, tx - bw * 0.5))
        by = max(16.0, min(canvas.height - bh - 16.0, ty - bh * 0.5))
        # Target dot
        canvas.add(
            f'<circle cx="{f1(px)}" cy="{f1(py)}" r="4.5" fill="{pal["fill"]}" '
            f'stroke="{pal["stroke"]}" stroke-width="2"/>'
        )
        # Arrow from box edge to point
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        ang = math.atan2(py - cy, px - cx)
        sx = cx + math.cos(ang) * min(bw * 0.45, 28)
        sy = cy + math.sin(ang) * min(bh * 0.5, 13)
        ex = px - math.cos(ang) * 7.0
        ey = py - math.sin(ang) * 7.0
        canvas.add(
            sketch_arrow(
                rng,
                sx,
                sy,
                ex,
                ey,
                stroke=pal["stroke"],
                width=1.4,
                head_len=7.5,
                double=False,
            )
        )
        canvas.add(
            sketch_rect(
                rng,
                bx,
                by,
                bw,
                bh,
                stroke=pal["stroke"],
                fill=pal["fill"],
                rx=6,
                shadow=False,
                stroke_width=1.4,
            )
        )
        canvas.add(
            f'<text x="{f1(bx + bw * 0.5)}" y="{f1(by + 16)}" text-anchor="middle" '
            f'font-size="11.5" font-weight="600" fill="{pal["text"]}">{escape(text)}</text>'
        )
        canvas.record_text(bx, by, bx + bw, by + bh, f"ann:{idx}:{text}", group="peer")


# ---------------------------------------------------------------------------
# Renderer 1: math_plot
# ---------------------------------------------------------------------------


def render_math_plot(spec: dict) -> MathCanvas:
    width = float(spec.get("width", 960))
    plot_h = float(spec.get("plot_height", 350))
    note = spec.get("note")
    note_est = 95.0 if note else 0.0
    canvas = MathCanvas(
        width=width,
        height=580 + note_est,
        title=str(spec["title"]),
        root_seed=json.dumps(spec, sort_keys=True),
    )
    rng = sub_rng(canvas.root_seed, "plot")
    y = add_header(canvas, spec)

    curves = spec.get("curves", [])
    legend_items = [
        (
            str(c.get("label", "")),
            str(c.get("tone", "blue")),
            bool(c.get("dashed", False)),
        )
        for c in curves
        if c.get("label")
    ]
    y += draw_legend(canvas, rng, legend_items, 78.0, y, width - 110.0) + 12.0

    xr = spec.get("x_range", [0, 10])
    yr = spec.get("y_range", [0, 10])
    ax = AxesBox(
        x=78.0,
        y=y + 8.0,
        w=width - 122.0,
        h=plot_h,
        xmin=float(xr[0]),
        xmax=float(xr[1]),
        ymin=float(yr[0]),
        ymax=float(yr[1]),
    )
    draw_axes(
        canvas,
        rng,
        ax,
        x_label=str(spec.get("x_label", "")),
        y_label=str(spec.get("y_label", "")),
        x_ticks=spec.get("x_ticks"),
        y_ticks=spec.get("y_ticks"),
        origin_cross=bool(spec.get("origin_cross", False)),
    )

    # Clip plot contents cleanly to plot rect
    cid = canvas.next_clip_id()
    canvas.add_def(
        f'<clipPath id="{cid}">'
        f'<rect x="{f1(ax.x)}" y="{f1(ax.y)}" width="{f1(ax.w)}" height="{f1(ax.h)}"/>'
        "</clipPath>"
    )

    # Threshold vertical/horizontal lines
    for vl in spec.get("vlines", []):
        vx = float(vl["x"])
        px = ax.px(vx)
        pal = tone_of(vl.get("tone"), "red")
        canvas.add(
            sketch_line(
                rng,
                px,
                ax.y,
                px,
                ax.y + ax.h,
                stroke=pal["stroke"],
                width=1.6,
                dashed=True,
                double=False,
            )
        )
        if vl.get("label"):
            lbl = str(vl["label"])
            lw = measure_px(lbl, 11.5, bold=True)
            lx = min(ax.x + ax.w - lw - 4, px + 6)
            ly = ax.y + 18 + float(vl.get("y_offset", 0))
            canvas.add(
                f'<text x="{f1(lx)}" y="{f1(ly)}" font-size="11.5" font-weight="600" '
                f'fill="{pal["text"]}">{escape(lbl)}</text>'
            )
            canvas.record_text(
                lx, ly - 13, lx + lw, ly + 3, f"vline:{lbl}", group="peer"
            )

    for hl in spec.get("hlines", []):
        vy = float(hl["y"])
        py = ax.py(vy)
        pal = tone_of(hl.get("tone"), "slate")
        canvas.add(
            sketch_line(
                rng,
                ax.x,
                py,
                ax.x + ax.w,
                py,
                stroke=pal["stroke"],
                width=1.6,
                dashed=True,
                double=False,
            )
        )
        if hl.get("label"):
            lbl = str(hl["label"])
            lw = measure_px(lbl, 11.5, bold=True)
            lx = ax.x + ax.w - lw - 8
            ly = py - 6
            canvas.add(
                f'<text x="{f1(lx)}" y="{f1(ly)}" font-size="11.5" font-weight="600" '
                f'fill="{pal["text"]}">{escape(lbl)}</text>'
            )
            canvas.record_text(
                lx, ly - 13, lx + lw, ly + 3, f"hline:{lbl}", group="peer"
            )

    # Curves
    canvas.add(f'<g clip-path="url(#{cid})">')
    for ci, c in enumerate(curves):
        pal = tone_of(c.get("tone"), "blue")
        pts = [(ax.px(float(p[0])), ax.py(float(p[1]))) for p in c["points"]]
        if c.get("fill_below") and len(pts) >= 2:
            base_y = ax.py(max(ax.ymin, 0.0))
            poly = " ".join(
                [f"{f1(pts[0][0])},{f1(base_y)}"]
                + [f"{f1(px)},{f1(py)}" for px, py in pts]
                + [f"{f1(pts[-1][0])},{f1(base_y)}"]
            )
            pid = add_hatch_pattern(canvas, pal["stroke"])
            canvas.add(
                f'<polygon points="{poly}" fill="{pal["fill"]}" fill-opacity="0.35"/>'
            )
            canvas.add(f'<polygon points="{poly}" fill="url(#{pid})"/>')
        canvas.add(
            sketch_polyline(
                sub_rng(canvas.root_seed, f"curve_{ci}"),
                pts,
                stroke=pal["stroke"],
                width=float(c.get("width", 2.4)),
                smooth=bool(c.get("smooth", True)),
                dashed=bool(c.get("dashed", False)),
            )
        )
        if c.get("markers"):
            for px, py in pts:
                canvas.add(
                    f'<circle cx="{f1(px)}" cy="{f1(py)}" r="3.8" fill="{pal["fill"]}" '
                    f'stroke="{pal["stroke"]}" stroke-width="1.8"/>'
                )

    # Optional cobweb staircase
    cobweb = spec.get("cobweb")
    if cobweb:
        pal = tone_of(cobweb.get("tone"), "red")
        cpts = [(ax.px(float(p[0])), ax.py(float(p[1]))) for p in cobweb["points"]]
        for i in range(len(cpts) - 1):
            p1, p2 = cpts[i], cpts[i + 1]
            canvas.add(
                sketch_arrow(
                    rng,
                    p1[0],
                    p1[1],
                    p2[0],
                    p2[1],
                    stroke=pal["stroke"],
                    width=1.6,
                    head_len=7.0,
                    double=False,
                )
            )
    canvas.add("</g>")

    draw_annotations(canvas, rng, ax, spec.get("annotations", []))

    cur_y = ax.y + ax.h + 52.0
    if note:
        nh = add_sticky_note(canvas, 34.0, cur_y, width - 68.0, note)
        cur_y += nh + 16.0
    cur_y = add_footer(canvas, spec, cur_y)
    canvas.height = cur_y + 18.0
    return canvas


# ---------------------------------------------------------------------------
# Renderer 2: math_vectors (1 or 2 panels of 2D vector / transform geometry)
# ---------------------------------------------------------------------------


def _draw_vector_panel(
    canvas: MathCanvas,
    rng: random.Random,
    panel: dict,
    bx: float,
    by: float,
    bw: float,
    bh: float,
) -> None:
    title = str(panel.get("title", ""))
    if title:
        canvas.add(
            f'<text x="{f1(bx + bw * 0.5)}" y="{f1(by + 16)}" text-anchor="middle" '
            f'font-family="{escape(FONT_HAND)}" font-size="14.5" font-weight="700" fill="#2B2D42">{escape(title)}</text>'
        )
    xr = panel.get("x_range", [-3, 3])
    yr = panel.get("y_range", [-3, 3])
    ax = AxesBox(
        x=bx + 44.0,
        y=by + 30.0,
        w=bw - 64.0,
        h=bh - 66.0,
        xmin=float(xr[0]),
        xmax=float(xr[1]),
        ymin=float(yr[0]),
        ymax=float(yr[1]),
    )
    draw_axes(
        canvas,
        rng,
        ax,
        x_label=str(panel.get("x_label", "")),
        y_label=str(panel.get("y_label", "")),
        x_ticks=panel.get("x_ticks"),
        y_ticks=panel.get("y_ticks"),
        origin_cross=True,
    )
    # Ellipses / circles (e.g., unit circle -> SVD ellipse)
    for el in panel.get("ellipses", []):
        pal = tone_of(el.get("tone"), "slate")
        cx, cy = ax.px(float(el.get("cx", 0))), ax.py(float(el.get("cy", 0)))
        rx = abs(ax.px(float(el.get("rx", 1))) - ax.px(0))
        ry = abs(ax.py(0) - ax.py(float(el.get("ry", 1))))
        canvas.add(
            sketch_ellipse_rot(
                rng,
                cx,
                cy,
                rx,
                ry,
                angle_deg=-float(el.get("angle", 0)),
                stroke=pal["stroke"],
                fill=pal["fill"] if el.get("fill", False) else "none",
                fill_opacity=0.22,
                dashed=bool(el.get("dashed", False)),
            )
        )
    # Dashed projection guides
    for g in panel.get("guides", []):
        pal = tone_of(g.get("tone"), "slate")
        x1, y1 = ax.px(float(g["from"][0])), ax.py(float(g["from"][1]))
        x2, y2 = ax.px(float(g["to"][0])), ax.py(float(g["to"][1]))
        canvas.add(
            sketch_line(
                rng,
                x1,
                y1,
                x2,
                y2,
                stroke=pal["stroke"],
                width=1.6,
                dashed=True,
                double=False,
            )
        )
    # Angle arcs
    for arc in panel.get("arcs", []):
        pal = tone_of(arc.get("tone"), "amber")
        cx, cy = ax.px(float(arc.get("cx", 0))), ax.py(float(arc.get("cy", 0)))
        r_px = float(arc.get("radius_px", 38))
        a1 = math.radians(float(arc["start_deg"]))
        a2 = math.radians(float(arc["end_deg"]))
        pts = []
        for i in range(13):
            t = a1 + (a2 - a1) * (i / 12)
            pts.append((cx + r_px * math.cos(t), cy - r_px * math.sin(t)))
        canvas.add(
            sketch_polyline(
                rng,
                pts,
                stroke=pal["stroke"],
                width=1.8,
                smooth=True,
                double=False,
                jitter=0.2,
            )
        )
        if arc.get("label"):
            am = 0.5 * (a1 + a2)
            lx = cx + (r_px + 18) * math.cos(am)
            ly = cy - (r_px + 18) * math.sin(am) + 4
            lbl = str(arc["label"])
            lw = measure_px(lbl, 11.5, bold=True)
            canvas.add(
                f'<text x="{f1(lx)}" y="{f1(ly)}" text-anchor="middle" font-size="11.5" '
                f'font-weight="700" fill="{pal["text"]}">{escape(lbl)}</text>'
            )
            canvas.record_text(
                lx - lw * 0.5,
                ly - 12,
                lx + lw * 0.5,
                ly + 3,
                f"arc:{lbl}",
                group="peer",
            )
    # Vectors
    for vi, vec in enumerate(panel.get("vectors", [])):
        pal = tone_of(vec.get("tone"), "blue")
        fr = vec.get("from", [0, 0])
        to = vec["to"]
        x1, y1 = ax.px(float(fr[0])), ax.py(float(fr[1]))
        x2, y2 = ax.px(float(to[0])), ax.py(float(to[1]))
        canvas.add(
            sketch_arrow(
                rng,
                x1,
                y1,
                x2,
                y2,
                stroke=pal["stroke"],
                width=2.5,
                dashed=bool(vec.get("dashed", False)),
                head_len=11.0,
            )
        )
        if vec.get("label"):
            lbl = str(vec["label"])
            dx = float(vec.get("label_dx", 10))
            dy = float(vec.get("label_dy", -8))
            lx, ly = x2 + dx, y2 + dy
            lw = measure_px(lbl, 12, bold=True)
            canvas.add(
                f'<text x="{f1(lx)}" y="{f1(ly)}" font-size="12" font-weight="700" '
                f'fill="{pal["text"]}">{escape(lbl)}</text>'
            )
            canvas.record_text(
                lx, ly - 13, lx + lw, ly + 3, f"vec:{vi}:{lbl}", group="peer"
            )
    draw_annotations(canvas, rng, ax, panel.get("annotations", []))


def render_math_vectors(spec: dict) -> MathCanvas:
    width = float(spec.get("width", 960))
    panels = spec.get("panels") or [spec]
    panel_h = float(spec.get("panel_height", 360))
    note = spec.get("note")
    canvas = MathCanvas(
        width=width,
        height=620,
        title=str(spec["title"]),
        root_seed=json.dumps(spec, sort_keys=True),
    )
    rng = sub_rng(canvas.root_seed, "vectors")
    y = add_header(canvas, spec) + 4.0

    if len(panels) == 1:
        _draw_vector_panel(canvas, rng, panels[0], 34.0, y, width - 68.0, panel_h)
    else:
        gap = 44.0
        pw = (width - 68.0 - gap) * 0.5
        _draw_vector_panel(canvas, rng, panels[0], 34.0, y, pw, panel_h)
        # Transition arrow between panels
        mx1 = 34.0 + pw + 6.0
        mx2 = mx1 + gap - 12.0
        my = y + panel_h * 0.5
        canvas.add(
            sketch_arrow(
                rng, mx1, my, mx2, my, stroke="#B45309", width=2.4, head_len=10.0
            )
        )
        if spec.get("transform_label"):
            tl = str(spec["transform_label"])
            canvas.add(
                f'<text x="{f1((mx1 + mx2) * 0.5)}" y="{f1(my - 12)}" text-anchor="middle" '
                f'font-size="12" font-weight="700" fill="#78350F">{escape(tl)}</text>'
            )
        _draw_vector_panel(canvas, rng, panels[1], 34.0 + pw + gap, y, pw, panel_h)

    cur_y = y + panel_h + 18.0
    if note:
        nh = add_sticky_note(canvas, 34.0, cur_y, width - 68.0, note)
        cur_y += nh + 16.0
    cur_y = add_footer(canvas, spec, cur_y)
    canvas.height = cur_y + 18.0
    return canvas


# ---------------------------------------------------------------------------
# Renderer 3: math_contour (2D level sets + optimization trajectories)
# ---------------------------------------------------------------------------


def render_math_contour(spec: dict) -> MathCanvas:
    width = float(spec.get("width", 960))
    plot_h = float(spec.get("plot_height", 360))
    note = spec.get("note")
    canvas = MathCanvas(
        width=width,
        height=620,
        title=str(spec["title"]),
        root_seed=json.dumps(spec, sort_keys=True),
    )
    rng = sub_rng(canvas.root_seed, "contour")
    y = add_header(canvas, spec)

    trajs = spec.get("trajectories", [])
    legend_items = [
        (
            str(t.get("label", "")),
            str(t.get("tone", "red")),
            bool(t.get("dashed", False)),
        )
        for t in trajs
        if t.get("label")
    ]
    y += draw_legend(canvas, rng, legend_items, 78.0, y, width - 110.0) + 10.0

    xr = spec.get("x_range", [-4, 4])
    yr = spec.get("y_range", [-3, 3])
    ax = AxesBox(
        78.0,
        y + 8.0,
        width - 122.0,
        plot_h,
        float(xr[0]),
        float(xr[1]),
        float(yr[0]),
        float(yr[1]),
    )
    draw_axes(
        canvas,
        rng,
        ax,
        x_label=str(spec.get("x_label", "w₁")),
        y_label=str(spec.get("y_label", "w₂")),
        x_ticks=spec.get("x_ticks"),
        y_ticks=spec.get("y_ticks"),
        origin_cross=bool(spec.get("origin_cross", True)),
    )

    cid = canvas.next_clip_id()
    canvas.add_def(
        f'<clipPath id="{cid}">'
        f'<rect x="{f1(ax.x)}" y="{f1(ax.y)}" width="{f1(ax.w)}" height="{f1(ax.h)}"/>'
        "</clipPath>"
    )
    canvas.add(f'<g clip-path="url(#{cid})">')
    for idx, el in enumerate(spec.get("contours", [])):
        pal = tone_of(el.get("tone"), "slate")
        cx, cy = ax.px(float(el.get("cx", 0))), ax.py(float(el.get("cy", 0)))
        rx = abs(ax.px(float(el["rx"])) - ax.px(0))
        ry = abs(ax.py(0) - ax.py(float(el["ry"])))
        canvas.add(
            sketch_ellipse_rot(
                sub_rng(canvas.root_seed, f"cnt_{idx}"),
                cx,
                cy,
                rx,
                ry,
                angle_deg=-float(el.get("angle", 0)),
                stroke=pal["stroke"],
                fill=pal["fill"] if idx == 0 else "none",
                fill_opacity=0.18,
                width=1.35,
                dashed=bool(el.get("dashed", False)),
                double=False,
            )
        )

    for ti, tr in enumerate(trajs):
        pal = tone_of(tr.get("tone"), "red")
        pts = [(ax.px(float(p[0])), ax.py(float(p[1]))) for p in tr["points"]]
        canvas.add(
            sketch_polyline(
                sub_rng(canvas.root_seed, f"traj_{ti}"),
                pts,
                stroke=pal["stroke"],
                width=2.3,
                smooth=bool(tr.get("smooth", False)),
                dashed=bool(tr.get("dashed", False)),
                jitter=0.45,
            )
        )
        for pi, (px, py) in enumerate(pts):
            r = 4.5 if pi in (0, len(pts) - 1) else 3.0
            fill = pal["stroke"] if pi == 0 else pal["fill"]
            canvas.add(
                f'<circle cx="{f1(px)}" cy="{f1(py)}" r="{f1(r)}" fill="{fill}" stroke="{pal["stroke"]}" stroke-width="1.6"/>'
            )

    for opt in spec.get("optima", []):
        pal = tone_of(opt.get("tone"), "green")
        px, py = ax.px(float(opt["x"])), ax.py(float(opt["y"]))
        canvas.add(
            f'<circle cx="{f1(px)}" cy="{f1(py)}" r="6.5" fill="{pal["fill"]}" stroke="{pal["stroke"]}" stroke-width="2.2"/>'
        )
        canvas.add(
            f'<circle cx="{f1(px)}" cy="{f1(py)}" r="2.2" fill="{pal["stroke"]}"/>'
        )
    canvas.add("</g>")

    draw_annotations(canvas, rng, ax, spec.get("annotations", []))
    cur_y = ax.y + ax.h + 52.0
    if note:
        nh = add_sticky_note(canvas, 34.0, cur_y, width - 68.0, note)
        cur_y += nh + 16.0
    cur_y = add_footer(canvas, spec, cur_y)
    canvas.height = cur_y + 18.0
    return canvas


# ---------------------------------------------------------------------------
# Renderer 4: math_dist (Probability distributions + hatched regions)
# ---------------------------------------------------------------------------


def _eval_dist_points(
    dist: dict, xmin: float, xmax: float, n: int = 80
) -> list[tuple[float, float]]:
    if "points" in dist:
        return [(float(p[0]), float(p[1])) for p in dist["points"]]
    kind = dist.get("kind", "normal")
    pts: list[tuple[float, float]] = []
    for i in range(n + 1):
        x = xmin + (xmax - xmin) * (i / n)
        if kind == "normal":
            mu = float(dist.get("mu", 0.0))
            sigma = max(1e-6, float(dist.get("sigma", 1.0)))
            y = math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (
                sigma * math.sqrt(2.0 * math.pi)
            )
        elif kind == "gmm":
            y = 0.0
            for comp in dist.get("components", []):
                w = float(comp.get("w", 0.5))
                mu = float(comp.get("mu", 0.0))
                s = max(1e-6, float(comp.get("sigma", 1.0)))
                y += (
                    w
                    * math.exp(-0.5 * ((x - mu) / s) ** 2)
                    / (s * math.sqrt(2.0 * math.pi))
                )
        elif kind == "pareto":
            alpha = float(dist.get("alpha", 1.5))
            xm = float(dist.get("xm", 1.0))
            y = 0.0 if x < xm else alpha * (xm**alpha) / (x ** (alpha + 1.0))
        elif kind == "beta":
            a = float(dist.get("a", 2.0))
            b = float(dist.get("b", 5.0))
            if x <= 0.001 or x >= 0.999:
                y = 0.0
            else:
                norm = math.gamma(a + b) / (math.gamma(a) * math.gamma(b))
                y = norm * (x ** (a - 1.0)) * ((1.0 - x) ** (b - 1.0))
        else:
            y = 0.0
        pts.append((x, y))
    return pts


def render_math_dist(spec: dict) -> MathCanvas:
    width = float(spec.get("width", 960))
    plot_h = float(spec.get("plot_height", 340))
    note = spec.get("note")
    canvas = MathCanvas(
        width=width,
        height=600,
        title=str(spec["title"]),
        root_seed=json.dumps(spec, sort_keys=True),
    )
    rng = sub_rng(canvas.root_seed, "dist")
    y = add_header(canvas, spec)

    dists = spec.get("distributions", [])
    legend_items = [
        (
            str(d.get("label", "")),
            str(d.get("tone", "blue")),
            bool(d.get("dashed", False)),
        )
        for d in dists
        if d.get("label")
    ]
    y += draw_legend(canvas, rng, legend_items, 78.0, y, width - 110.0) + 10.0

    xr = spec.get("x_range", [-4, 4])
    yr = spec.get("y_range", [0, 0.5])
    ax = AxesBox(
        78.0,
        y + 8.0,
        width - 122.0,
        plot_h,
        float(xr[0]),
        float(xr[1]),
        float(yr[0]),
        float(yr[1]),
    )
    draw_axes(
        canvas,
        rng,
        ax,
        x_label=str(spec.get("x_label", "x")),
        y_label=str(spec.get("y_label", "p(x)")),
        x_ticks=spec.get("x_ticks"),
        y_ticks=spec.get("y_ticks"),
    )

    cid = canvas.next_clip_id()
    canvas.add_def(
        f'<clipPath id="{cid}">'
        f'<rect x="{f1(ax.x)}" y="{f1(ax.y)}" width="{f1(ax.w)}" height="{f1(ax.h)}"/>'
        "</clipPath>"
    )
    canvas.add(f'<g clip-path="url(#{cid})">')
    eval_cache: list[list[tuple[float, float]]] = []
    for di, d in enumerate(dists):
        raw_pts = _eval_dist_points(d, ax.xmin, ax.xmax)
        eval_cache.append(raw_pts)
        pal = tone_of(d.get("tone"), "blue")
        spts = [(ax.px(vx), ax.py(vy)) for vx, vy in raw_pts]
        if d.get("fill", True):
            base_y = ax.py(ax.ymin)
            poly = " ".join(
                [f"{f1(spts[0][0])},{f1(base_y)}"]
                + [f"{f1(px)},{f1(py)}" for px, py in spts]
                + [f"{f1(spts[-1][0])},{f1(base_y)}"]
            )
            canvas.add(
                f'<polygon points="{poly}" fill="{pal["fill"]}" fill-opacity="0.34"/>'
            )
        canvas.add(
            sketch_polyline(
                sub_rng(canvas.root_seed, f"dist_{di}"),
                spts,
                stroke=pal["stroke"],
                width=2.5,
                smooth=True,
                dashed=bool(d.get("dashed", False)),
                jitter=0.4,
            )
        )

    for reg in spec.get("shaded_regions", []):
        d_idx = int(reg.get("dist_index", 0))
        x1, x2 = float(reg["x1"]), float(reg["x2"])
        pal = tone_of(reg.get("tone"), "red")
        sub = [(vx, vy) for vx, vy in eval_cache[d_idx] if x1 <= vx <= x2]
        if len(sub) >= 2:
            base_y = ax.py(ax.ymin)
            spts = [(ax.px(vx), ax.py(vy)) for vx, vy in sub]
            poly = " ".join(
                [f"{f1(spts[0][0])},{f1(base_y)}"]
                + [f"{f1(px)},{f1(py)}" for px, py in spts]
                + [f"{f1(spts[-1][0])},{f1(base_y)}"]
            )
            pid = add_hatch_pattern(canvas, pal["stroke"], spacing=8.0)
            canvas.add(
                f'<polygon points="{poly}" fill="{pal["fill"]}" fill-opacity="0.48"/>'
            )
            canvas.add(f'<polygon points="{poly}" fill="url(#{pid})"/>')

    for vl in spec.get("vlines", []):
        px = ax.px(float(vl["x"]))
        pal = tone_of(vl.get("tone"), "amber")
        canvas.add(
            sketch_line(
                rng,
                px,
                ax.y,
                px,
                ax.y + ax.h,
                stroke=pal["stroke"],
                width=1.6,
                dashed=True,
                double=False,
            )
        )
        if vl.get("label"):
            lbl = str(vl["label"])
            lw = measure_px(lbl, 11.5, bold=True)
            lx = min(ax.x + ax.w - lw - 4, px + 6)
            ly = ax.y + 18 + float(vl.get("y_offset", 0))
            canvas.add(
                f'<text x="{f1(lx)}" y="{f1(ly)}" font-size="11.5" font-weight="600" '
                f'fill="{pal["text"]}">{escape(lbl)}</text>'
            )
            canvas.record_text(
                lx, ly - 13, lx + lw, ly + 3, f"dvline:{lbl}", group="peer"
            )
    canvas.add("</g>")

    draw_annotations(canvas, rng, ax, spec.get("annotations", []))
    cur_y = ax.y + ax.h + 52.0
    if note:
        nh = add_sticky_note(canvas, 34.0, cur_y, width - 68.0, note)
        cur_y += nh + 16.0
    cur_y = add_footer(canvas, spec, cur_y)
    canvas.height = cur_y + 18.0
    return canvas


# ---------------------------------------------------------------------------
# Renderer 5: math_matrix (Heatmap / GridWorld OR Block-Matrix equations)
# ---------------------------------------------------------------------------


def _blend_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    return f"#{round(r1 + (r2 - r1) * t):02X}{round(g1 + (g2 - g1) * t):02X}{round(b1 + (b2 - b1) * t):02X}"


def render_math_matrix(spec: dict) -> MathCanvas:
    width = float(spec.get("width", 960))
    mode = str(spec.get("mode", "heatmap"))
    note = spec.get("note")
    canvas = MathCanvas(
        width=width,
        height=560,
        title=str(spec["title"]),
        root_seed=json.dumps(spec, sort_keys=True),
    )
    rng = sub_rng(canvas.root_seed, "matrix")
    y = add_header(canvas, spec) + 8.0

    if mode == "heatmap":
        grids = spec.get("grids") or [spec]
        gap = 38.0
        total_w = width - 68.0
        gw_each = (total_w - gap * (len(grids) - 1)) / len(grids)
        max_bottom = y
        for gi, g in enumerate(grids):
            gx0 = 34.0 + gi * (gw_each + gap)
            rows = g["values"]
            nrows, ncols = len(rows), len(rows[0])
            row_labels = g.get("row_labels", [])
            col_labels = g.get("col_labels", [])
            cell_marks = g.get("marks")  # optional overlay strings like ↑↓←→★
            cell_tones = g.get("cell_tones")  # optional per-cell tone overrides
            label_pad_l = 54.0 if row_labels else 8.0
            label_pad_t = 30.0 if col_labels else 8.0
            gy0 = y + (26.0 if g.get("subtitle") else 0.0)
            if g.get("subtitle"):
                canvas.add(
                    f'<text x="{f1(gx0 + gw_each * 0.5)}" y="{f1(y + 16)}" text-anchor="middle" '
                    f'font-family="{escape(FONT_HAND)}" font-size="14.5" font-weight="700" fill="#2B2D42">'
                    f"{escape(str(g['subtitle']))}</text>"
                )
            cell = min((gw_each - label_pad_l - 8.0) / ncols, 64.0)
            grid_w = cell * ncols
            start_x = (
                gx0 + label_pad_l + max(0.0, (gw_each - label_pad_l - grid_w) * 0.5)
            )
            start_y = gy0 + label_pad_t
            flat = [float(v) for row in rows for v in row if v is not None]
            vmin, vmax = (min(flat), max(flat)) if flat else (0.0, 1.0)
            span = max(1e-9, vmax - vmin)
            pal = tone_of(g.get("tone"), "blue")

            for c_i, cl in enumerate(col_labels):
                cx = start_x + (c_i + 0.5) * cell
                canvas.add(
                    f'<text x="{f1(cx)}" y="{f1(start_y - 10)}" text-anchor="middle" '
                    f'font-size="11.5" font-weight="600" fill="{MUTED_TEXT}">{escape(str(cl))}</text>'
                )
            for r_i, rl in enumerate(row_labels):
                ry = start_y + (r_i + 0.5) * cell + 4
                canvas.add(
                    f'<text x="{f1(start_x - 10)}" y="{f1(ry)}" text-anchor="end" '
                    f'font-size="11.5" font-weight="600" fill="{MUTED_TEXT}">{escape(str(rl))}</text>'
                )

            for r_i in range(nrows):
                for c_i in range(ncols):
                    cx = start_x + c_i * cell
                    cy = start_y + r_i * cell
                    val = rows[r_i][c_i]
                    override_tone = cell_tones[r_i][c_i] if cell_tones else None
                    if override_tone:
                        cpal = tone_of(override_tone, "amber")
                        fill = cpal["fill"]
                        stroke = cpal["stroke"]
                        tcol = cpal["text"]
                    else:
                        t = 0.0 if val is None else (float(val) - vmin) / span
                        fill = _blend_hex("#FCFBF7", pal["accent"], 0.10 + 0.58 * t)
                        stroke = "#475569"
                        tcol = "#1E293B" if t < 0.75 else "#FFFFFF"
                    canvas.add(
                        sketch_rect(
                            rng,
                            cx + 1.5,
                            cy + 1.5,
                            cell - 3.0,
                            cell - 3.0,
                            stroke=stroke,
                            fill=fill,
                            rx=5,
                            shadow=False,
                            stroke_width=1.35,
                        )
                    )
                    mark = cell_marks[r_i][c_i] if cell_marks else ""
                    if mark and val is not None:
                        canvas.add(
                            f'<text x="{f1(cx + cell * 0.5)}" y="{f1(cy + cell * 0.43)}" text-anchor="middle" '
                            f'font-size="15" font-weight="700" fill="{tcol}">{escape(str(mark))}</text>'
                        )
                        canvas.add(
                            f'<text x="{f1(cx + cell * 0.5)}" y="{f1(cy + cell * 0.78)}" text-anchor="middle" '
                            f'font-family="{escape(FONT_MONO)}" font-size="10.5" fill="{tcol}">{escape(fmt_num(float(val)))}</text>'
                        )
                    elif mark:
                        canvas.add(
                            f'<text x="{f1(cx + cell * 0.5)}" y="{f1(cy + cell * 0.58)}" text-anchor="middle" '
                            f'font-size="14" font-weight="700" fill="{tcol}">{escape(str(mark))}</text>'
                        )
                    elif val is not None:
                        canvas.add(
                            f'<text x="{f1(cx + cell * 0.5)}" y="{f1(cy + cell * 0.57)}" text-anchor="middle" '
                            f'font-family="{escape(FONT_MONO)}" font-size="12" font-weight="600" fill="{tcol}">{escape(fmt_num(float(val)))}</text>'
                        )
            max_bottom = max(max_bottom, start_y + nrows * cell + 14.0)
        cur_y = max_bottom + 10.0
    else:
        # Block-matrix equation diagram (e.g. W ≈ U · Σ · V^T or ΔW = B · A)
        blocks = spec.get("blocks", [])
        cy_mid = y + 130.0
        # Compute total width to center horizontally
        total_bw = 0.0
        for b in blocks:
            total_bw += float(b.get("w", 40 if b.get("op") else 110)) + 16.0
        sx = max(34.0, (width - total_bw + 16.0) * 0.5)
        max_b = cy_mid + 80.0
        for bi, b in enumerate(blocks):
            if b.get("op"):
                bw = float(b.get("w", 36))
                canvas.add(
                    f'<text x="{f1(sx + bw * 0.5)}" y="{f1(cy_mid + 8)}" text-anchor="middle" '
                    f'font-family="{escape(FONT_HAND)}" font-size="24" font-weight="700" fill="#2B2D42">'
                    f"{escape(str(b['op']))}</text>"
                )
                sx += bw + 16.0
                continue
            bw = float(b.get("w", 120))
            bh = float(b.get("h", 120))
            by = cy_mid - bh * 0.5
            pal = tone_of(b.get("tone"), "blue")
            canvas.add(
                sketch_rect(
                    rng,
                    sx,
                    by,
                    bw,
                    bh,
                    stroke=pal["stroke"],
                    fill=pal["fill"],
                    rx=8,
                    shadow=True,
                )
            )
            if b.get("hatch"):
                pid = add_hatch_pattern(canvas, pal["stroke"], spacing=10.0)
                canvas.add(
                    f'<rect x="{f1(sx)}" y="{f1(by)}" width="{f1(bw)}" height="{f1(bh)}" rx="8" fill="url(#{pid})"/>'
                )
            # Main symbol inside block (adapt placement for narrow/flat blocks)
            sym = str(b.get("label", ""))
            sub_txt = str(b.get("sub", ""))
            if bh < 66:
                canvas.add(
                    f'<text x="{f1(sx + bw * 0.5)}" y="{f1(cy_mid + 6)}" text-anchor="middle" '
                    f'font-family="{escape(FONT_HAND)}" font-size="17" font-weight="700" fill="{pal["text"]}">'
                    f"{escape(sym)}</text>"
                )
                if sub_txt:
                    canvas.add(
                        f'<text x="{f1(sx + bw * 0.5)}" y="{f1(by + bh + 38)}" text-anchor="middle" '
                        f'font-size="11" fill="{pal["text"]}">{escape(sub_txt)}</text>'
                    )
                    max_b = max(max_b, by + bh + 48.0)
            else:
                sym_y = cy_mid - 2 if (sub_txt and bw >= 72) else cy_mid + 6
                canvas.add(
                    f'<text x="{f1(sx + bw * 0.5)}" y="{f1(sym_y)}" text-anchor="middle" '
                    f'font-family="{escape(FONT_HAND)}" font-size="18" font-weight="700" fill="{pal["text"]}">'
                    f"{escape(sym)}</text>"
                )
                if sub_txt:
                    if bw >= 72:
                        canvas.add(
                            f'<text x="{f1(sx + bw * 0.5)}" y="{f1(cy_mid + 20)}" text-anchor="middle" '
                            f'font-size="11.5" fill="{pal["text"]}">{escape(sub_txt)}</text>'
                        )
                    else:
                        canvas.add(
                            f'<text x="{f1(sx + bw * 0.5)}" y="{f1(by + bh + 38)}" text-anchor="middle" '
                            f'font-size="11" fill="{pal["text"]}">{escape(sub_txt)}</text>'
                        )
                        max_b = max(max_b, by + bh + 48.0)
            if b.get("dim"):
                dim = str(b["dim"])
                canvas.add(
                    f'<text x="{f1(sx + bw * 0.5)}" y="{f1(by + bh + 22)}" text-anchor="middle" '
                    f'font-family="{escape(FONT_MONO)}" font-size="12" font-weight="600" fill="{MUTED_TEXT}">'
                    f"{escape(dim)}</text>"
                )
            if b.get("top_note"):
                tn = str(b["top_note"])
                canvas.add(
                    f'<text x="{f1(sx + bw * 0.5)}" y="{f1(by - 10)}" text-anchor="middle" '
                    f'font-size="11.5" font-weight="600" fill="{pal["text"]}">{escape(tn)}</text>'
                )
            max_b = max(max_b, by + bh + 34.0)
            sx += bw + 16.0
        cur_y = max_b + 12.0

    if note:
        nh = add_sticky_note(canvas, 34.0, cur_y, width - 68.0, note)
        cur_y += nh + 16.0
    cur_y = add_footer(canvas, spec, cur_y)
    canvas.height = cur_y + 18.0
    return canvas


RENDERERS = {
    "math_plot": render_math_plot,
    "math_vectors": render_math_vectors,
    "math_contour": render_math_contour,
    "math_dist": render_math_dist,
    "math_matrix": render_math_matrix,
}


def render_spec(spec: dict) -> tuple[str, list[str]]:
    kind = spec.get("type")
    if kind not in RENDERERS:
        return "", [f"unknown math type {kind!r}; expected one of {MATH_TYPES}"]
    canvas = RENDERERS[kind](spec)
    svg = canvas.to_svg()
    errs = canvas.lint()
    try:
        ET.fromstring(svg)
    except ET.ParseError as exc:
        errs.append(f"E-XML {exc}")
    for forbidden in ("<foreignObject", "<script"):
        if forbidden in svg:
            errs.append(f"E-UNSAFE contains {forbidden}")
    return svg, errs


def preview_png(svg_path: Path, png_path: Path) -> bool:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not chrome and mac_chrome.is_file():
        chrome = str(mac_chrome)
    if not chrome:
        return False
    svg_text = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    w = int(float(root.attrib.get("width", "960")))
    h = int(float(root.attrib.get("height", "560")))
    with tempfile.NamedTemporaryFile(
        "w", suffix=".html", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(
            "<!doctype html><html><body style='margin:0;background:#fff;'>"
            f"{svg_text}</body></html>"
        )
        html_path = Path(tf.name)
    try:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={w},{h}",
                f"--screenshot={png_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return png_path.is_file()
    except subprocess.CalledProcessError:
        return False
    finally:
        html_path.unlink(missing_ok=True)


EXAMPLES: dict[str, dict] = {
    "math_plot": {
        "type": "math_plot",
        "badge": "MATH-09",
        "title": "压缩率 γ = 0.6 时误差按几何级数衰减，大于 1 则发散",
        "subtitle": "Banach 不动点迭代误差 ||x_k - x*|| 随迭代轮数 k 的演化对比",
        "x_range": [0, 10],
        "y_range": [0, 1.2],
        "x_label": "迭代轮数 k",
        "y_label": "误差 ||x_k - x*||",
        "curves": [
            {
                "label": "γ = 0.60（严格压缩收敛）",
                "tone": "green",
                "markers": True,
                "points": [[k, round(0.6**k, 4)] for k in range(11)],
            },
            {
                "label": "γ = 0.85（PageRank 阻尼收敛）",
                "tone": "blue",
                "markers": True,
                "points": [[k, round(0.85**k, 4)] for k in range(11)],
            },
            {
                "label": "γ = 1.05（越过 1 边界发散）",
                "tone": "red",
                "dashed": True,
                "points": [
                    [k, min(1.2, round(0.75 * (1.05**k), 4))] for k in range(11)
                ],
            },
        ],
        "hlines": [{"y": 0.05, "label": "容差 ε = 0.05", "tone": "amber"}],
        "annotations": [
            {
                "x": 6,
                "y": 0.0467,
                "dx": 42,
                "dy": -46,
                "text": "k=6 跌破 0.05",
                "tone": "green",
            }
        ],
        "note": {
            "title": "手账直觉",
            "lines": [
                "只要压缩系数 γ < 1，无论初值离不动点多远，误差每步都按 γ 倍收缩。"
            ],
            "tone": "amber",
        },
        "source": "来源：Banach (1922) 与本文 calc/09.py 数值验算",
    },
    "math_vectors": {
        "type": "math_vectors",
        "badge": "MATH-03",
        "title": "矩阵 A 把正交单位圆拉伸成主轴为 σ₁、σ₂ 的椭圆",
        "subtitle": "奇异值分解 A = U Σ Vᵀ 的几何本质：旋转 → 按奇异值缩放 → 再旋转",
        "transform_label": "× A",
        "panels": [
            {
                "title": "输入空间：单位圆与右奇异基 V",
                "x_range": [-2.5, 2.5],
                "y_range": [-2.5, 2.5],
                "ellipses": [
                    {
                        "cx": 0,
                        "cy": 0,
                        "rx": 1.0,
                        "ry": 1.0,
                        "tone": "slate",
                        "fill": True,
                    }
                ],
                "vectors": [
                    {
                        "to": [0.85, 0.53],
                        "label": "v₁",
                        "tone": "blue",
                        "label_dx": 8,
                        "label_dy": -6,
                    },
                    {
                        "to": [-0.53, 0.85],
                        "label": "v₂",
                        "tone": "teal",
                        "label_dx": -24,
                        "label_dy": -4,
                    },
                ],
            },
            {
                "title": "输出空间：椭圆主轴 σ₁u₁ 与 σ₂u₂",
                "x_range": [-2.5, 2.5],
                "y_range": [-2.5, 2.5],
                "ellipses": [
                    {
                        "cx": 0,
                        "cy": 0,
                        "rx": 2.1,
                        "ry": 0.7,
                        "angle": 25,
                        "tone": "blue",
                        "fill": True,
                    }
                ],
                "vectors": [
                    {
                        "to": [1.90, 0.89],
                        "label": "σ₁u₁",
                        "tone": "red",
                        "label_dx": -18,
                        "label_dy": -12,
                    },
                    {
                        "to": [-0.30, 0.63],
                        "label": "σ₂u₂",
                        "tone": "teal",
                        "label_dx": -34,
                        "label_dy": -6,
                    },
                ],
            },
        ],
        "note": {
            "title": "SVD 一句话",
            "lines": [
                "任何实矩阵都存在一组正交输入方向，经矩阵映射后仍保持正交，只是长度被缩放为 σᵢ。"
            ],
            "tone": "amber",
        },
        "source": "来源：Strang《Introduction to Linear Algebra》几何示意",
    },
    "math_contour": {
        "type": "math_contour",
        "badge": "MATH-08",
        "title": "高条件数狭长峡谷让纯 SGD 剧烈之字震荡，动量直切谷底",
        "subtitle": "二次目标 L(w₁,w₂) = 0.5(w₁² + 25w₂²) 在 κ = 25 下的优化轨迹对比",
        "x_range": [-4.0, 1.0],
        "y_range": [-1.2, 1.2],
        "x_label": "平缓方向 w₁（曲率 μ = 1）",
        "y_label": "陡峭方向 w₂（曲率 L = 25）",
        "contours": [
            {"cx": 0, "cy": 0, "rx": 0.9, "ry": 0.18, "tone": "slate"},
            {"cx": 0, "cy": 0, "rx": 1.9, "ry": 0.38, "tone": "slate"},
            {"cx": 0, "cy": 0, "rx": 3.1, "ry": 0.62, "tone": "slate"},
            {"cx": 0, "cy": 0, "rx": 4.2, "ry": 0.84, "tone": "slate"},
        ],
        "trajectories": [
            {
                "label": "标准 GD（步长 η=0.075，峡谷壁反复反弹）",
                "tone": "red",
                "points": [
                    [-3.6, 0.8],
                    [-3.33, -0.7],
                    [-3.08, 0.61],
                    [-2.85, -0.53],
                    [-2.64, 0.46],
                    [-2.44, -0.40],
                ],
            },
            {
                "label": "Polyak 动量（β=0.8，抵消垂向震荡）",
                "tone": "green",
                "points": [
                    [-3.6, 0.8],
                    [-3.1, 0.1],
                    [-2.3, -0.15],
                    [-1.3, 0.04],
                    [-0.45, -0.01],
                    [-0.08, 0.0],
                ],
            },
        ],
        "optima": [{"x": 0.0, "y": 0.0, "tone": "green"}],
        "annotations": [
            {
                "x": 0.0,
                "y": 0.0,
                "dx": 40,
                "dy": -36,
                "text": "全局极小 w*",
                "tone": "green",
            }
        ],
        "note": {
            "title": "曲率陷阱",
            "lines": [
                "步长被最陡方向 2/L 锁死，导致平缓方向步子极小；动量把正负交替的横向梯度互相抵消。"
            ],
            "tone": "amber",
        },
        "source": "来源：本文 calc/08.py 二次碗数值实验",
    },
    "math_dist": {
        "type": "math_dist",
        "badge": "MATH-06",
        "title": "Forward KL 铺平覆盖双峰，Reverse KL 锁定单峰",
        "subtitle": "用单峰高斯 q 逼近双峰真实分布 p 时，KL 不对称性决定拟合几何形态",
        "x_range": [-5, 5],
        "y_range": [0, 0.62],
        "x_label": "样本空间 x",
        "y_label": "概率密度 p(x)",
        "distributions": [
            {
                "label": "真实双峰 p(x)",
                "kind": "gmm",
                "components": [
                    {"w": 0.5, "mu": -2.0, "sigma": 0.7},
                    {"w": 0.5, "mu": 2.0, "sigma": 0.7},
                ],
                "tone": "ink",
            },
            {
                "label": "最小化 KL(p||q)：Mean-seeking 覆盖双峰",
                "kind": "normal",
                "mu": 0.0,
                "sigma": 2.12,
                "tone": "blue",
            },
            {
                "label": "最小化 KL(q||p)：Mode-seeking 锁死右峰",
                "kind": "normal",
                "mu": 2.0,
                "sigma": 0.7,
                "tone": "red",
                "dashed": True,
                "fill": False,
            },
        ],
        "annotations": [
            {
                "x": 0.0,
                "y": 0.188,
                "dx": 0,
                "dy": -48,
                "text": "宁可给谷底分配概率",
                "tone": "blue",
            },
            {
                "x": 2.0,
                "y": 0.42,
                "dx": 95,
                "dy": 14,
                "text": "集中火力只保一峰",
                "tone": "red",
            },
        ],
        "note": {
            "title": "为什么重要",
            "lines": [
                "MLE 对应 Forward KL（倾向分散覆盖）；变分推断与 RLHF 惩罚常用 Reverse KL（倾向集中不胡说）。"
            ],
            "tone": "amber",
        },
        "source": "来源：本文 calc/06.py 双峰高斯数值拟合",
    },
    "math_matrix": {
        "type": "math_matrix",
        "badge": "MATH-03",
        "mode": "blocks",
        "title": "LoRA 用两个秩 r = 8 的窄矩阵替代全参数更新，省下 256 倍显存",
        "subtitle": "权重增量 ΔW = B · A 的低秩矩阵分解尺寸对照（d = 4096, r = 8）",
        "blocks": [
            {
                "label": "W₀",
                "sub": "冻结主权重",
                "dim": "4096 × 4096",
                "top_note": "16.78M 参数",
                "w": 150,
                "h": 150,
                "tone": "slate",
            },
            {"op": "+"},
            {
                "label": "B",
                "sub": "零初始化",
                "dim": "4096 × 8",
                "top_note": "32.8K",
                "w": 46,
                "h": 150,
                "tone": "blue",
                "hatch": True,
            },
            {"op": "×"},
            {
                "label": "A",
                "sub": "高斯初始化",
                "dim": "8 × 4096",
                "top_note": "32.8K",
                "w": 150,
                "h": 46,
                "tone": "green",
                "hatch": True,
            },
            {"op": "="},
            {
                "label": "W′",
                "sub": "推理零额外延迟",
                "dim": "4096 × 4096",
                "top_note": "训练仅占 0.39%",
                "w": 150,
                "h": 150,
                "tone": "amber",
            },
        ],
        "note": {
            "title": "线性代数红利",
            "lines": [
                "4096² = 16,777,216 参数压缩为 2 × 4096 × 8 = 65,536，压缩比恰好为 d / (2r) = 256×。"
            ],
            "tone": "amber",
        },
        "source": "来源：Hu et al. LoRA (ICLR 2022) 与本文算例",
    },
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hand-drawn math pure-SVG engine")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("types")
    ex = sub.add_parser("example")
    ex.add_argument("type", choices=MATH_TYPES)
    bd = sub.add_parser("build")
    bd.add_argument("spec")
    bd.add_argument("-o", "--out", required=True)
    bd.add_argument("--preview", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "types":
        for t in MATH_TYPES:
            print(t)
        return 0
    if args.cmd == "example":
        print(json.dumps(EXAMPLES[args.type], ensure_ascii=False, indent=2))
        return 0
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    svg, errs = render_spec(spec)
    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    if args.preview:
        preview_png(out_path, out_path.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
