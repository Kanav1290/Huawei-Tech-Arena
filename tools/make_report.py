"""Generate the Huawei Tech Arena report as a .docx.

Follows the template used by the circulated draft: Basic Information, Core Idea
and Innovation, Technical Solution (System Architecture, Implementation Plan),
Risks and Challenges, Other Notes or Questions, References.

Every number here is traceable to a logged run (see RESULTS.md). Unmeasured
values are written as TBD and highlighted, so they cannot be mistaken for
results -- the previous draft's table contained figures no run produced.

Regenerate after filling in TEAM_NAME/CONTACT_EMAIL below, or once the fusion
number is measured, rather than hand-editing the .docx:

    pip install python-docx          # not a runtime dependency of the model
    python3 tools/make_report.py -o Pinna_Landmark_Report.docx
"""

import argparse
import os
import subprocess
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TEAM_NAME = "TBD"
CONTACT_EMAIL = "TBD"
FUSION_RESULT = "TBD"


def tbd_run(par, text):
    run = par.add_run(text)
    run.bold = True
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return run


def add_body(doc, text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(8)
    return p


def add_table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            if value == "TBD":
                tbd_run(par, "TBD")
            else:
                run = par.add_run(str(value))
                if value.startswith("**") and value.endswith("**"):
                    run.text = value.strip("*")
                    run.bold = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return t


def build(out_path, figure):
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    title = doc.add_heading("Pinna Landmark Extraction via Per-Contour "
                            "Backbone Fusion", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    note = doc.add_paragraph()
    note_run = note.add_run(
        "Draft. Highlighted TBD fields must be completed before submission. "
        "Every figure in this document is traceable to a logged experimental "
        "run; unmeasured quantities are left as TBD rather than estimated."
    )
    note_run.italic = True
    note_run.font.size = Pt(9)
    note_run.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---------------- Basic Information ----------------
    doc.add_heading("Basic Information", level=1)
    add_table(doc, ["Item", "Details"],
              [["Team Name", TEAM_NAME], ["Contact Email", CONTACT_EMAIL]],
              widths=[2.0, 4.0])

    # ---------------- Core Idea and Innovation ----------------
    doc.add_heading("Core Idea and Innovation", level=1)
    add_body(doc,
        "The four pinna contours have genuinely different geometric character: "
        "the outer helix is a long thin ridge, the concha a smooth bowl, and the "
        "superior antihelix a short junction between structures. A single "
        "point-cloud backbone is therefore unlikely to be uniformly best across "
        "all of them, and our measurements confirm that it is not.")
    add_body(doc,
        "We train two structurally different backbones on identical inputs and "
        "combine them per contour. A PointNet++ encoder-decoder aggregates "
        "features by max-pooling within local radius balls, which captures local "
        "surface shape well. A Point Transformer V3 style backbone instead "
        "applies windowed self-attention over a Morton-serialised point sequence, "
        "so points attend across an entire window rather than only to an "
        "immediate neighbourhood, which suits structures whose two sides must be "
        "related, such as the helix ridge.")
    add_body(doc,
        "Measured per contour on the held-out test ears, the two backbones win "
        "different contours:")

    add_table(doc,
        ["Contour", "PointNet++", "PTv3", "Better"],
        [["outer helix",   "1.595 mm", "1.657 mm", "PointNet++"],
         ["concha",        "1.083 mm", "1.126 mm", "PointNet++"],
         ["inner helix",   "1.645 mm", "1.684 mm", "PointNet++"],
         ["superior antihelix", "1.427 mm", "**1.260 mm**", "PTv3"]],
        widths=[1.7, 1.4, 1.4, 1.4])

    add_body(doc,
        "Selecting the better backbone per contour, weighted by contour size, "
        "already yields 1.387 mm against 1.406 mm for the best single model. Our "
        "fusion stage generalises this into a learned convex blend per contour "
        "and per axis, fitted on validation and frozen before the test split is "
        "read.")

    add_table(doc,
        ["Method", "Evaluation quantity", "Mean error"],
        [["PointNet++ (MSG), 1.84M parameters", "Test XYZ, 2550 landmarks", "1.406 mm"],
         ["Point Transformer V3, 8.99M parameters", "Test XYZ, 2550 landmarks", "1.429 mm"],
         ["PointNet++ with KAN heads", "Test XYZ, 2550 landmarks", "1.523 mm"],
         ["Per-contour fusion", "Test XYZ, 2550 landmarks", FUSION_RESULT]],
        widths=[2.6, 2.0, 1.4])

    add_body(doc,
        "Error distribution for the best single model: 46.9% of landmarks fall "
        "within 1 mm, 79.5% within 2 mm, 91.5% within 3 mm and 98.2% within 5 mm.")

    # ---------------- Technical Solution ----------------
    doc.add_heading("Technical Solution", level=1)

    doc.add_heading("System Architecture", level=2)
    add_body(doc,
        "Both backbones consume the same cropped, canonicalised point cloud and "
        "emit the same output contract - four per-contour heatmaps over the input "
        "points, decoded to coordinates by soft-argmax. They are therefore "
        "directly comparable and directly fusible. A validation-fitted, frozen "
        "fusion rule combines them per contour and per axis.")

    if figure and os.path.exists(figure):
        doc.add_picture(figure, width=Inches(6.4))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = cap.add_run(
            "Figure 1. Shared preprocessing feeding the PointNet++ and PTv3 "
            "branches, with validation-only per-contour fusion.")
        cap_run.italic = True
        cap_run.font.size = Pt(9)
    else:
        p = doc.add_paragraph()
        tbd_run(p, "TBD - Figure 1 (architecture diagram) missing.")

    doc.add_heading("Implementation Plan", level=2)

    steps = [
        ("Preprocessing (shared contract).",
         "Right ears are reflected through the Y axis into the left ear's "
         "half-space so that a single model serves both; predictions are "
         "reflected back afterwards. A fixed anatomical bounding box with a 5 mm "
         "pad isolates the ear. Per point we compute the surface normal and "
         "curvature, the latter as surface variation - the smallest eigenvalue of "
         "the local covariance divided by the sum of eigenvalues - within a 2 mm "
         "neighbourhood. 32,768 points are retained per ear, farthest-point "
         "sampled to 8,192 at training time, then normalised to the unit sphere. "
         "Curvature is computed on a region 5 mm wider than the final crop; since "
         "the neighbourhood radius is 2 mm, every retained point still sees its "
         "complete neighbourhood, so the values are identical to whole-head "
         "computation at a small fraction of the cost."),
        ("The two backbones.",
         "PointNet++ (MSG) uses three multi-scale set-abstraction levels "
         "(2048/512/128 centroids) and three feature-propagation levels, totalling "
         "1.84M parameters. PTv3 orders points along a Morton (Z-order) curve and "
         "applies three encoder stages of windowed self-attention with shifted "
         "windows between blocks, pooling by a factor of four per stage, with an "
         "inverse-distance-weighted feature-propagation decoder; 8.99M parameters, "
         "implemented in pure PyTorch with no compiled extensions."),
        ("Losses.",
         "Three terms, identical for both backbones: a coordinate loss (mean "
         "Euclidean distance, matching the evaluation metric directly); a contour "
         "smoothness term (the norm of the second difference along each contour, "
         "penalising zig-zag in what should be a smooth curve); and Adaptive Wing "
         "loss on Gaussian target heatmaps (sigma = 0.05 in unit-sphere units, "
         "approximately 3 mm). The last matters because with roughly 8,000 "
         "background points per landmark, plain MSE collapses to predicting "
         "near-zero everywhere; Adaptive Wing upweights the foreground and is "
         "logarithmic near the landmark but linear for large errors. The weights "
         "are 1.0, 0.05 and 0.1 respectively."),
        ("Model selection without test contamination.",
         "A subject-level split of 170/15/15 subjects (340/30/30 ears) ensures "
         "both ears of a subject always fall in the same partition, so no subject "
         "leaks between training and test. Checkpoints are selected on validation "
         "error only."),
        ("Fusion.",
         "For each contour and each axis independently, a convex combination of "
         "the backbones is grid-searched on the validation split in 0.05 steps and "
         "then frozen. The test split is read exactly once, with frozen weights. "
         "Splitting per axis as well as per contour reflects that the backbones "
         "differ most in how they resolve depth versus in-plane position; "
         "constraining the weights to the simplex keeps them interpretable and "
         "prevents any model receiving a negative weight."),
        ("Submission.",
         "LandmarkExtractor.extract() receives an in-memory mesh and returns two "
         "(85, 3) arrays. It reuses the preprocessing functions directly rather "
         "than reimplementing them, so inference cannot drift from training; this "
         "is verified by confirming that it recovers the same centroid and scale "
         "as the stored training tensors for the same subject."),
    ]
    for i, (lead, rest) in enumerate(steps, start=1):
        p = doc.add_paragraph(style="List Number")
        p.add_run(lead).bold = True
        p.add_run(" " + rest)
        p.paragraph_format.space_after = Pt(6)

    doc.add_heading("Validated design decisions", level=2)
    add_body(doc,
        "Two approaches were tested and rejected. Both are reported because they "
        "cost real effort and constrain the final design.")
    for lead, rest in [
        ("B-spline contour smoothing degrades accuracy.",
         "Fitting a smoothing spline through each predicted contour moved PTv3 "
         "from 1.429 mm to 2.232 mm, with the outer helix worst affected "
         "(1.657 mm to 2.821 mm). The predicted contours are already smoother "
         "than the true anatomy, so the spline pulls points off the ridge. It is "
         "disabled throughout."),
        ("KAN prediction heads did not help.",
         "Replacing the convolutional heads with Kolmogorov-Arnold layers gave "
         "1.523 mm against 1.406 mm for the same backbone with standard heads."),
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(lead).bold = True
        p.add_run(" " + rest)

    # ---------------- Risks and Challenges ----------------
    doc.add_heading("Risks and Challenges", level=1)
    for lead, rest in [
        ("Fixed crop bounds may not cover an unseen head.",
         "The bounds were fitted on the released population. Validated across all "
         "400 training ears, no ear triggers the fallback and no ground-truth "
         "landmark lies outside the box, with the tightest ear retaining 9.99 mm "
         "of clearance (median 16.3 mm). Mitigation: the extractor warns and falls "
         "back to the wider half-head region rather than failing, so a single "
         "atypical subject cannot void a submission run."),
        ("Limited data.",
         "Only 340 training ears are available. Mitigation: geometric augmentation "
         "(rotation, anisotropic scaling, translation, point dropout and "
         "occlusion), validation-based checkpointing, and early stopping."),
        ("Dependency risk on the evaluation server.",
         "PointNet++ requires the pointnet2_ops CUDA extension to compile on the "
         "grading machine. Mitigation: the PTv3 branch requires no compiled "
         "extensions, and the inference path depends only on numpy, scipy, torch "
         "and trimesh, so a submission can avoid the build entirely at "
         "near-identical accuracy."),
        ("Reproducibility.",
         "Results must be regenerable from the repository rather than from "
         "interactive notebook sessions. Mitigation: the split is written to disk "
         "at training time and re-read at evaluation, and predictions are archived "
         "per model and per split."),
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(lead).bold = True
        p.add_run(" " + rest)

    # ---------------- Other Notes or Questions ----------------
    doc.add_heading("Other Notes or Questions", level=1)
    add_body(doc,
        "Assumptions: hidden inputs retain the released millimetre scale, the "
        "stated coordinate convention (Y along the interaural axis), and the "
        "85-landmark ordering.")
    p = doc.add_paragraph()
    p.add_run("Outstanding before submission. ").bold = True
    p.add_run(
        "The checkpoints behind the results above currently exist only on Colab, "
        "Kaggle and the university cluster, and must be committed to the "
        "repository before these numbers can be regenerated from it. The fusion "
        "result remains ")
    tbd_run(p, "TBD")
    p.add_run(" until that happens.")

    # ---------------- References ----------------
    doc.add_heading("References", level=1)
    for ref in [
        'C. R. Qi et al., "PointNet++: Deep Hierarchical Feature Learning on '
        'Point Sets in a Metric Space," NeurIPS 2017.',
        'X. Wu et al., "Point Transformer V3: Simpler, Faster, Stronger," '
        'CVPR 2024.',
        'X. Wang et al., "Adaptive Wing Loss for Robust Face Alignment via '
        'Heatmap Regression," ICCV 2019.',
        'Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer '
        'using Shifted Windows," ICCV 2021.',
        'Z. Liu et al., "KAN: Kolmogorov-Arnold Networks," 2024.',
    ]:
        doc.add_paragraph(ref, style="List Number")

    p = doc.add_paragraph()
    tbd_run(p, "TBD")
    p.add_run(" - confirm and add arXiv:2312.10035, shared in the team chat on "
              "26 June; its title could not be extracted to cite accurately.")

    doc.save(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out",
                    default=os.path.join(ROOT, "Pinna_Landmark_Report.docx"))
    ap.add_argument("--figure",
                    default=os.path.join(ROOT, "figure1_architecture.png"))
    args = ap.parse_args()

    if not os.path.exists(args.figure):
        subprocess.run([sys.executable, os.path.join(HERE, "make_figure1.py"),
                        "-o", args.figure], check=True)

    path = build(args.out, args.figure)
    print(f"wrote {path} ({os.path.getsize(path)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
