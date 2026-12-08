#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure 1 — study design and analytical workflow (BMC / J. Cheminformatics spec).

Redesign of the Illustrator draft `Figure_1_editable_workflow.svg` with the
specification defects removed:

  * no title / subtitle inside the artwork (the caption supplies them)
  * every glyph >= MIN_PT (7.2 pt) at the final 169 mm print width
  * explicit physical size in the SVG header (width/height in mm)
  * no mid-word line splits, no inline literature call-outs
  * quantitative expression of the coverage gap restored
    (none of the 2,389 candidates inside the consensus domain)

Coordinates are millimetres: the axes span 0..WIDTH_MM and 0..height, with y
increasing downwards.  Font sizes are given in points and converted to mm, so
the printed size is correct by construction whatever the canvas height is.

Outputs (into ROOT/figures/):
    Fig1_workflow.svg   editable vector, real <text> nodes
    Fig1_workflow.pdf   vector, TrueType-embedded
    Fig1_workflow.png   600 dpi raster

Run:  python code/tools/make_fig1_bmc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[2]
# optional argv[1] = output directory; needed when this script is executed from
# the flat release layout, where the project root is not parents[2]
def _default_out() -> Path:
    for cand in (ROOT / "figures", Path(__file__).resolve().parents[1] / "figures"):
        if cand.is_dir():
            return cand
    return ROOT / "figures"


OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else _default_out()

# --------------------------------------------------------------------------
# specification
# --------------------------------------------------------------------------
WIDTH_MM = 169.0          # J. Cheminformatics / BMC full width
MIN_PT = 7.2              # hard floor for every glyph
PT2MM = 25.4 / 72.0       # 0.352778 mm per point

FS_HEAD = 8.4             # card header bars
FS_LABEL = 7.4            # row label (small caps style)
FS_BODY = 7.4             # body text
FS_TAG = 7.2              # "INPUT" / "OUTPUT" tags
FS_BAND = 7.8             # integration band

LH = 1.30                 # line height multiple

# palette (from the original draft)
TEAL = "#2d827c"
NAVY = "#253447"
ORANGE = "#b87920"
BLUE = "#3e6f9e"
PURPLE = "#69528b"
DARK = "#203a5b"
GREY = "#5f6f7f"
BG_BLUE = "#eaf1f8"
BG_TEAL = "#e7f3f1"
BG_ORANGE = "#fbf1e2"
BG_PURPLE = "#f0ecf6"
ED_BLUE = "#c8d7e5"
ED_TEAL = "#c8dfdc"
ED_ORANGE = "#e7d7bf"
ED_PURPLE = "#d7cde4"

REG = "C:/Windows/Fonts/arial.ttf"
BOLD = "C:/Windows/Fonts/arialbd.ttf"
_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font(bold: bool, probe: int = 1000) -> ImageFont.FreeTypeFont:
    key = ("b" if bold else "r", probe)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(BOLD if bold else REG, probe)
    return _font_cache[key]


def text_mm(s: str, pt: float, bold: bool = False) -> float:
    """Rendered width of *s* in millimetres at *pt* points."""
    probe = 1000
    return _font(bold, probe).getlength(s) / probe * pt * PT2MM


def wrap(s: str, max_mm: float, pt: float, bold: bool = False) -> list[str]:
    """Greedy word wrap measured with the real Arial metrics.

    Parenthesised groups are kept on one line (a break inside "(Tier I = 100)"
    reads badly and breaks copy-paste).
    """
    import re
    protected = re.sub(r"\([^()]*\)", lambda m: m.group(0).replace(" ", "\x01"), s)
    words = [w.replace("\x01", " ") for w in re.split(r"\s+", protected) if w]
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if text_mm(trial, pt, bold) <= max_mm or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    for ln in lines:
        assert text_mm(ln, pt, bold) <= max_mm + 0.01, f"line overflows: {ln!r}"
    return lines


# --------------------------------------------------------------------------
# content
# --------------------------------------------------------------------------
HEAD_CARDS = [
    dict(label="STRUCTURAL INVENTORY", colour=BLUE, bg=BG_BLUE, edge=ED_BLUE,
         title="PFASSTRUCT V6 suspect list",
         line="21,028 records → 19,767 unique structures"),
    dict(label="BIOACTIVITY DATASET", colour=TEAL, bg=BG_TEAL, edge=ED_TEAL,
         title="Public PFAS bioactivity panel",
         line="1,012 substances · 26 endpoints (22 modelled)"),
]

WS = [
    dict(num="01", name="MODEL PERFORMANCE", colour=BLUE, bg=BG_BLUE, edge=ED_BLUE,
         lead=("Input", "Labelled PFAS bioactivity panel"),
         bullets=["Assess endpoints meeting the modelling criteria",
                  "Compare random and structure-aware validation"],
         out="Differences in estimated model performance across endpoints and "
             "validation schemes"),
    dict(num="02", name="APPLICABILITY DOMAIN", colour=TEAL, bg=BG_TEAL, edge=ED_TEAL,
         lead=("Criteria", "Five complementary AD criteria"),
         bullets=["Four established: kNN Tanimoto, descriptor range, PCA leverage, Mahalanobis",
                  "Plus PFAS-oriented chemical-class coverage"],
         out="Evaluation against 20 regulated or marketed reference substances and against "
             "compound-level prediction error"),
    dict(num="03", name="INDEPENDENT READ-ACROSS", colour=ORANGE, bg=BG_ORANGE, edge=ED_ORANGE,
         lead=("Input", "PFASSTRUCT V6 inventory"),
         bullets=["Chemical-grouping workflow informed by read-across",
                  "Independent of the activity models"],
         out="2,389 prioritised candidates (Tier I = 100), set against "
             "model-supported chemical-space coverage"),
]

BAND_TITLE = "INTEGRATED CHEMICAL-SPACE COMPARISON"
BAND_LINES = [
    [("None of the ", False), ("2,389", True), (" read-across candidates fell inside the ", False),
     ("consensus domain", True), (" (0 of 2,389; 0.0%)", False)],
    [("and none entered the model-driven ", False), ("Tier A/B/C", True), (" hierarchy", False)],
]

OUT_CARDS = [
    dict(roman="i", name="MODEL VALIDATION", colour=BLUE, bg=BG_BLUE, edge=ED_BLUE,
         body="Quantify performance differences between random and structure-aware validation."),
    dict(roman="ii", name="AD EVALUATION", colour=TEAL, bg=BG_TEAL, edge=ED_TEAL,
         body="Compare AD classifications across criteria and test whether they distinguish "
              "prediction errors."),
    dict(roman="iii", name="COVERAGE AND CANDIDATES", colour=ORANGE, bg=BG_ORANGE, edge=ED_ORANGE,
         body="Characterise the coverage gap and release a reproducible candidate list for "
              "follow-up hazard evaluation."),
]

# --------------------------------------------------------------------------
# layout metrics
# --------------------------------------------------------------------------
M = 2.0                  # outer margin
GAP = 3.0                # gap between columns
PAD = 3.0                # inner padding of cards
COL_W = (WIDTH_MM - 2 * M - 2 * GAP) / 3.0

FS_KEYS = (FS_HEAD, FS_LABEL, FS_BODY, FS_TAG, FS_BAND)
assert min(FS_KEYS) >= MIN_PT, f"font below floor: {min(FS_KEYS)} < {MIN_PT}"


def lh(pt: float) -> float:
    return pt * PT2MM * LH


# pre-wrap every body block so card heights can be computed exactly
for c in HEAD_CARDS:
    c["title_lines"] = wrap(c["title"], COL_W * 1.5 - 2 * PAD, FS_BODY, True)
    c["line_lines"] = wrap(c["line"], COL_W * 1.5 - 2 * PAD, FS_BODY, False)

for w in WS:
    inner = COL_W - 2 * PAD
    w["name_lines"] = wrap(f'{w["num"]}  {w["name"]}', inner, FS_HEAD, True)
    w["lead_lines"] = wrap(w["lead"][1], inner, FS_BODY, False)
    w["bullet_lines"] = []
    for b in w["bullets"]:
        w["bullet_lines"].append(wrap(b, inner - 3.4, FS_BODY, False))
    w["out_lines"] = wrap(w["out"], inner, FS_BODY, False)

# one header-bar height for the whole row so the three bodies start level
BAR_H = max(len(w["name_lines"]) for w in WS) * lh(FS_HEAD) + 3.4

# body height of a workstream card
for w in WS:
    h = PAD + BAR_H + 2.4
    h += lh(FS_TAG) + 0.6                              # INPUT / CRITERIA tag
    h += len(w["lead_lines"]) * lh(FS_BODY)
    for bl in w["bullet_lines"]:
        h += len(bl) * lh(FS_BODY)
    h += 1.8 + 2.2                                     # divider + spacing
    h += lh(FS_TAG) + 0.6                              # OUTPUT tag
    h += len(w["out_lines"]) * lh(FS_BODY)
    h += PAD
    w["height"] = h

WS_H = max(w["height"] for w in WS)

for c in OUT_CARDS:
    c["name_lines"] = wrap(c["name"], COL_W - 2 * PAD - 9.0, FS_BODY, True)
    c["body_lines"] = wrap(c["body"], COL_W - 2 * PAD, FS_BODY, False)
OUT_H = max(c["name_lines"].__len__() * lh(FS_BODY) for c in OUT_CARDS)
OUT_H = max(OUT_H, lh(FS_BODY)) + max(len(c["body_lines"]) for c in OUT_CARDS) * lh(FS_BODY) + 2 * PAD + 2.0

HEAD_H = PAD + lh(FS_LABEL) + max(len(c["title_lines"]) for c in HEAD_CARDS) * lh(FS_BODY) \
         + max(len(c["line_lines"]) for c in HEAD_CARDS) * lh(FS_BODY) + PAD

BAND_INNER = WIDTH_MM - 2 * M - 2 * PAD
BAND_WRAP = []
for seg_line in BAND_LINES:
    plain = "".join(t for t, _ in seg_line)
    if text_mm(plain, FS_BAND) <= BAND_INNER:
        BAND_WRAP.append(seg_line)
    else:
        raise SystemExit("band line too wide — shorten BAND_LINES")

BAND_H = 2 * PAD + lh(FS_BAND) * (1 + len(BAND_WRAP)) + 1.2

# vertical assembly
y = 0.0
Y_HEAD = y
y += HEAD_H + 4.5
Y_WS = y
y += WS_H + 3.0
Y_ARROW1 = y
y += 4.0
Y_BAND = y
y += BAND_H + 3.0
Y_ARROW2 = y
y += 4.0
Y_OUT = y
y += OUT_H
HEIGHT_MM = y + 2.0

# --------------------------------------------------------------------------
# drawing
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": FS_BODY,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH_MM)
ax.set_ylim(HEIGHT_MM, 0)          # y downwards
ax.axis("off")


def card(x, ytop, w, h, bg, edge, accent=None, accent_w=1.4, radius=2.2):
    ax.add_patch(FancyBboxPatch(
        (x, ytop), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=0.7, facecolor=bg, edgecolor=edge, zorder=2))
    if accent:
        ax.add_patch(FancyBboxPatch(
            (x, ytop), accent_w, h,
            boxstyle=f"round,pad=0,rounding_size={radius*0.55}",
            linewidth=0, facecolor=accent, zorder=3))


def header_bar(x, ytop, w, h, colour, lines):
    ax.add_patch(FancyBboxPatch(
        (x, ytop), w, h,
        boxstyle="round,pad=0,rounding_size=2.0",
        linewidth=0, facecolor=colour, zorder=4))
    ty = ytop + h / 2 - (len(lines) - 1) * lh(FS_HEAD) / 2
    for ln in lines:
        ax.text(x + w / 2, ty, ln, ha="center", va="center", color="white",
                fontsize=FS_HEAD, fontweight="bold", zorder=5)
        ty += lh(FS_HEAD)


def tag(x, ytop, text, colour=GREY):
    ax.text(x, ytop, text.upper(), ha="left", va="top", color=colour,
            fontsize=FS_TAG, fontweight="bold", zorder=5)
    return lh(FS_TAG)


def rich_line(x, ytop, segments, pt=FS_BAND):
    cx = x
    for t, bold in segments:
        ax.text(cx, ytop, t, ha="left", va="top", color=NAVY, fontsize=pt,
                fontweight="bold" if bold else "normal", zorder=5)
        cx += text_mm(t, pt, bold)


# ---- header cards -------------------------------------------------------
hw = (WIDTH_MM - 2 * M - GAP) / 2
for i, c in enumerate(HEAD_CARDS):
    x = M + i * (hw + GAP)
    card(x, Y_HEAD, hw, HEAD_H, c["bg"], c["edge"], accent=c["colour"], accent_w=2.0)
    ty = Y_HEAD + PAD
    ax.text(x + PAD + 1.6, ty, c["label"], ha="left", va="top", color=c["colour"],
            fontsize=FS_LABEL, fontweight="bold", zorder=5)
    ty += lh(FS_LABEL) + 1.0
    ax.text(x + PAD + 1.6, ty, c["title"], ha="left", va="top", color=NAVY,
            fontsize=FS_BODY, fontweight="bold", zorder=5)
    ty += lh(FS_BODY)
    ax.text(x + PAD + 1.6, ty, c["line"], ha="left", va="top", color=NAVY,
            fontsize=FS_BODY, zorder=5)

# ---- workstream cards ---------------------------------------------------
for i, w in enumerate(WS):
    x = M + i * (COL_W + GAP)
    card(x, Y_WS, COL_W, WS_H, w["bg"], w["edge"])
    header_bar(x + 0.8, Y_WS + 0.8, COL_W - 1.6, BAR_H, w["colour"], w["name_lines"])

    ty = Y_WS + BAR_H + 2.4
    inner = COL_W - 2 * PAD
    ax.text(x + PAD, ty, w["lead"][0].upper(), ha="left", va="top", color=w["colour"],
            fontsize=FS_TAG, fontweight="bold", zorder=5)
    ty += lh(FS_TAG) + 0.6
    for ln in w["lead_lines"]:
        ax.text(x + PAD, ty, ln, ha="left", va="top", color=NAVY, fontsize=FS_BODY, zorder=5)
        ty += lh(FS_BODY)

    for bl in w["bullet_lines"]:
        ax.text(x + PAD + 1.2, ty, "·", ha="left", va="top", color=w["colour"],
                fontsize=FS_BODY, fontweight="bold", zorder=5)
        for ln in bl:
            ax.text(x + PAD + 3.7, ty, ln, ha="left", va="top", color=NAVY,
                    fontsize=FS_BODY, zorder=5)
            ty += lh(FS_BODY)

    ty += 1.8
    ax.plot([x + PAD, x + COL_W - PAD], [ty, ty], color=w["edge"], lw=0.7, zorder=4)
    ty += 2.2
    ax.text(x + PAD, ty, "OUTPUT", ha="left", va="top", color=w["colour"],
            fontsize=FS_TAG, fontweight="bold", zorder=5)
    ty += lh(FS_TAG) + 0.6
    for ln in w["out_lines"]:
        ax.text(x + PAD, ty, ln, ha="left", va="top", color=NAVY, fontsize=FS_BODY, zorder=5)
        ty += lh(FS_BODY)

# ---- arrows: workstreams -> band ---------------------------------------
for i in range(3):
    xc = M + i * (COL_W + GAP) + COL_W / 2
    ax.annotate("", xy=(xc, Y_BAND - 0.6), xytext=(xc, Y_WS + WS_H + 0.4),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=0.9,
                                shrinkA=0, shrinkB=0, mutation_scale=7), zorder=3)

# ---- integration band ---------------------------------------------------
card(M, Y_BAND, WIDTH_MM - 2 * M, BAND_H, BG_PURPLE, ED_PURPLE, accent=PURPLE, accent_w=2.0)
ty = Y_BAND + PAD * 0.8
ax.text(WIDTH_MM / 2, ty, BAND_TITLE, ha="center", va="top", color=PURPLE,
        fontsize=FS_LABEL, fontweight="bold", zorder=5)
ty += lh(FS_LABEL) + 0.8
for line in BAND_WRAP:
    total = sum(text_mm(t, FS_BAND, b) for t, b in line)
    rich_line(WIDTH_MM / 2 - total / 2, ty, line)
    ty += lh(FS_BAND)

# ---- arrows: band -> outputs -------------------------------------------
for i in range(3):
    xc = M + i * (COL_W + GAP) + COL_W / 2
    ax.annotate("", xy=(xc, Y_OUT - 0.6), xytext=(xc, Y_BAND + BAND_H + 0.4),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=0.9,
                                shrinkA=0, shrinkB=0, mutation_scale=7), zorder=3)

# ---- output cards -------------------------------------------------------
for i, c in enumerate(OUT_CARDS):
    x = M + i * (COL_W + GAP)
    card(x, Y_OUT, COL_W, OUT_H, c["bg"], c["edge"])
    cy = Y_OUT + PAD + 0.4
    ax.add_patch(plt.Circle((x + PAD + 3.0, cy + lh(FS_BODY) * 0.45), 3.0,
                            facecolor=c["colour"], edgecolor="none", zorder=4))
    ax.text(x + PAD + 3.0, cy + lh(FS_BODY) * 0.45, c["roman"], ha="center",
            va="center", color="white", fontsize=FS_TAG, fontweight="bold", zorder=5)
    ax.text(x + PAD + 7.4, cy, c["name"], ha="left", va="top", color=c["colour"],
            fontsize=FS_BODY, fontweight="bold", zorder=5)
    ty = cy + lh(FS_BODY) * (1.15 + 0.1)
    for ln in c["body_lines"]:
        ax.text(x + PAD, ty, ln, ha="left", va="top", color=NAVY, fontsize=FS_BODY, zorder=5)
        ty += lh(FS_BODY)
    assert ty <= Y_OUT + OUT_H + 0.2, f"card {c['roman']} overflows by {ty - (Y_OUT + OUT_H):.2f} mm"

# --------------------------------------------------------------------------
# save
# --------------------------------------------------------------------------
OUT.mkdir(parents=True, exist_ok=True)
stem = OUT / "Fig1_workflow"

fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
fig.savefig(stem.with_suffix(".svg"), facecolor="white")

# stamp the physical size into the SVG header (matplotlib writes pt)
svg_path = stem.with_suffix(".svg")
head = svg_path.read_text(encoding="utf-8")
import re
head = re.sub(r'width="[\d.]+pt" height="[\d.]+pt"',
              f'width="{WIDTH_MM:g}mm" height="{HEIGHT_MM:.1f}mm"', head, count=1)
svg_path.write_text(head, encoding="utf-8")

print(f"canvas : {WIDTH_MM:g} x {HEIGHT_MM:.1f} mm   (aspect {WIDTH_MM/HEIGHT_MM:.2f}:1)")
print(f"fonts  : min {min(FS_KEYS)} pt, max {max(FS_KEYS)} pt")
print(f"png    : {stem.with_suffix('.png').stat().st_size/1024:.0f} KB @600 dpi")
print(f"pdf    : {stem.with_suffix('.pdf').stat().st_size/1024:.0f} KB")
print(f"svg    : {stem.with_suffix('.svg').stat().st_size/1024:.0f} KB")
print("OK")
