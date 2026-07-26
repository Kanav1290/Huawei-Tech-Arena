"""Draw Figure 1 for the report: shared preprocessing feeding two backbones
into a validation-fitted, frozen per-contour fusion stage.

    python3 tools/make_figure1.py [-o figure1_architecture.png]
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#1f2430"
MUTED = "#5b6472"
BLUE = "#3d6fb4"
TEAL = "#2e8b8b"
AMBER = "#b8801f"
BAND = "#eef1f6"

TITLE_GAP = 0.070      # top of box -> title baseline
FIRST_LINE = 0.135     # top of box -> first body line
LINE_STEP = 0.050
BOTTOM_PAD = 0.030


def box_height(lines):
    if not lines:
        return TITLE_GAP + BOTTOM_PAD + 0.03
    return FIRST_LINE + (len(lines) - 1) * LINE_STEP + BOTTOM_PAD


def box(ax, cx, top, w, title, lines, accent, fill="white"):
    """Draw a box centred horizontally on cx with its top edge at `top`.
    Height is derived from the content so text can never overflow."""
    h = box_height(lines)
    x, y = cx - w / 2, top - h
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
        linewidth=1.3, edgecolor=accent, facecolor=fill, zorder=3))
    ax.text(cx, top - TITLE_GAP, title, ha="center", va="baseline",
            fontsize=9.0, fontweight="bold", color=accent, zorder=4)
    for i, line in enumerate(lines):
        ax.text(cx, top - FIRST_LINE - i * LINE_STEP, line, ha="center",
                va="baseline", fontsize=7.3, color=MUTED, zorder=4)
    return {"cx": cx, "top": top, "bot": y, "mid": y + h / 2,
            "left": x, "right": x + w}


def arrow(ax, p, q, color=MUTED, lw=1.3):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-|>", mutation_scale=11, linewidth=lw,
        color=color, shrinkA=0, shrinkB=0, zorder=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="figure1_architecture.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---------- shared preprocessing ----------
    mesh = box(ax, 0.093, 0.86, 0.145,
               "Input mesh", ["head + torso scan", "~366k vertices"], INK)
    prep = box(ax, 0.286, 0.86, 0.180, "Crop & features",
               ["right ear: reflect Y", "fixed box + 5 mm pad",
                "normals + curvature", "32768 pts -> FPS 8192"], INK)

    band_top, band_bot = 0.95, min(mesh["bot"], prep["bot"]) - 0.035
    ax.add_patch(FancyBboxPatch(
        (0.008, band_bot), 0.378, band_top - band_bot,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        linewidth=0, facecolor=BAND, zorder=1))
    ax.text(0.197, 0.905, "Shared preprocessing contract", ha="center",
            va="baseline", fontsize=8.4, fontweight="bold", color=INK, zorder=4)

    arrow(ax, (mesh["right"], mesh["mid"]), (prep["left"], prep["mid"]))

    # ---------- backbones ----------
    pn2 = box(ax, 0.545, 0.86, 0.205, "PointNet++ (MSG)",
              ["1.84M parameters", "multi-scale set abstraction",
               "radius-ball max-pooling"], BLUE)
    ptv3 = box(ax, 0.545, 0.42, 0.205, "Point Transformer V3",
               ["8.99M parameters", "Morton serialisation",
                "shifted-window attention"], TEAL)

    arrow(ax, (prep["right"], prep["mid"]), (pn2["left"], pn2["mid"]), BLUE)
    arrow(ax, (prep["right"], prep["mid"]), (ptv3["left"], ptv3["mid"]), TEAL)

    # ---------- heads ----------
    h_pn2 = box(ax, 0.735, pn2["top"] - 0.03, 0.105, "Heads",
                ["4 contours", "soft-argmax"], BLUE)
    h_ptv3 = box(ax, 0.735, ptv3["top"] - 0.03, 0.105, "Heads",
                 ["4 contours", "soft-argmax"], TEAL)
    arrow(ax, (pn2["right"], pn2["mid"]), (h_pn2["left"], h_pn2["mid"]), BLUE)
    arrow(ax, (ptv3["right"], ptv3["mid"]), (h_ptv3["left"], h_ptv3["mid"]), TEAL)

    # ---------- fusion ----------
    fuse = box(ax, 0.905, 0.760, 0.170, "Per-contour fusion",
               ["weight per", "(contour, axis)", "fitted on validation,",
                "then frozen"], AMBER, fill="#fdf6e9")
    out = box(ax, 0.905, 0.330, 0.170, "Output",
              ["85 x 3 landmarks per ear", "left + right"], INK)

    # into the fusion box's left edge, so neither arrow crosses a box
    arrow(ax, (h_pn2["right"], h_pn2["mid"]),
          (fuse["left"], fuse["top"] - 0.10), BLUE)
    arrow(ax, (h_ptv3["right"], h_ptv3["mid"]),
          (fuse["left"], fuse["bot"] + 0.10), TEAL)
    arrow(ax, (fuse["cx"], fuse["bot"]), (out["cx"], out["top"]), AMBER)

    ax.text(0.905, out["bot"] - 0.050,
            "scored as mean 3D Euclidean error (mm)", ha="center",
            va="baseline", fontsize=7.0, color=MUTED, style="italic")

    ax.text(0.545, (pn2["bot"] + ptv3["top"]) / 2,
            "identical inputs and identical output contract\n"
            "-> directly comparable, and fusible",
            ha="center", va="center", fontsize=7.4, color=MUTED,
            style="italic", zorder=4)

    fig.savefig(args.out, dpi=220, bbox_inches="tight",
                pad_inches=0.25, facecolor="white")
    print(f"wrote {args.out} ({os.path.getsize(args.out)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
