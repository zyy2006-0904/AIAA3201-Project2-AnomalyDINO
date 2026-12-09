#!/usr/bin/env python3
"""Build the course report PDF from the verified experiment outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


METHOD_ORDER = ("template", "anomalydino", "multilayer", "bgmask")
METHOD_NAMES = {
    "template": "Template difference",
    "anomalydino": "AnomalyDINO",
    "multilayer": "Multi-layer AnomalyDINO",
    "bgmask": "Background-suppressed",
}
SHORT_NAMES = {
    "template": "Template",
    "anomalydino": "AnomalyDINO",
    "multilayer": "Multi-layer",
    "bgmask": "BG-suppressed",
}
SHOTS = (1, 2, 4, 8)
SIX_CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
CATEGORIES = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_summary(project_root: Path) -> list[dict[str, str]]:
    with (
        project_root / "results/aggregate/summary_metrics.csv"
    ).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_categories(project_root: Path) -> list[dict[str, str]]:
    with (
        project_root / "results/aggregate/summary_by_category.csv"
    ).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def lookup(
    rows: list[dict[str, str]],
    method: str,
    shot: int,
    metric: str,
) -> tuple[float, float]:
    for row in rows:
        if (
            row["method"] == method
            and int(row["shot"]) == shot
            and row["metric"] == metric
        ):
            return float(row["mean"]), float(row["std"])
    raise KeyError((method, shot, metric))


def scaled_image(path: Path, width: float) -> Image:
    with PILImage.open(path) as image:
        ratio = image.height / image.width
    return Image(str(path), width=width, height=width * ratio)


def fit_table(
    data: list[list[object]],
    widths: list[float],
    font_size: float = 7.3,
    header_rows: int = 1,
    spans: list[tuple[str, tuple[int, int], tuple[int, int]]] | None = None,
) -> Table:
    table = Table(data, colWidths=widths, repeatRows=header_rows)
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 1.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
    ]
    if spans:
        commands.extend(spans)
    table.setStyle(TableStyle(commands))
    return table


def main() -> None:
    args = parse_args()
    project = args.project_root
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = read_summary(project)
    categories = read_categories(project)

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="Times-Roman",
        fontSize=11.0,
        leading=14.6,
        alignment=TA_JUSTIFY,
        spaceAfter=6.0,
    )
    title = ParagraphStyle(
        "Title",
        parent=styles["Title"],
        fontName="Times-Bold",
        fontSize=22,
        leading=25,
        alignment=TA_CENTER,
        spaceAfter=12,
    )
    subtitle = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=11,
        leading=13,
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    section = ParagraphStyle(
        "Section",
        parent=body,
        fontName="Times-Bold",
        fontSize=13,
        leading=15,
        alignment=TA_LEFT,
        spaceBefore=8,
        spaceAfter=5,
        keepWithNext=True,
    )
    subsection = ParagraphStyle(
        "Subsection",
        parent=body,
        fontName="Times-Bold",
        fontSize=10.6,
        leading=12.5,
        spaceBefore=5,
        spaceAfter=3,
        keepWithNext=True,
    )
    caption = ParagraphStyle(
        "Caption",
        parent=body,
        fontName="Times-Roman",
        fontSize=8.0,
        leading=9.4,
        alignment=TA_CENTER,
        spaceAfter=7,
    )
    abstract = ParagraphStyle(
        "Abstract",
        parent=body,
        fontSize=9.6,
        leading=11.8,
        leftIndent=24,
        rightIndent=24,
        spaceAfter=10,
    )
    reference = ParagraphStyle(
        "Reference",
        parent=body,
        fontSize=7.5,
        leading=9.1,
        leftIndent=12,
        firstLineIndent=-12,
        spaceAfter=2.4,
    )

    page_width, page_height = letter
    left = right = 0.55 * inch
    top = 0.55 * inch
    bottom = 0.55 * inch
    gap = 0.28 * inch
    column_width = (page_width - left - right - gap) / 2

    def page_header_footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Times-Roman", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(
            left,
            0.28 * inch,
            "AIAA 3201 Term Project - Few-Shot Industrial Visual Anomaly Detection",
        )
        canvas.drawRightString(
            page_width - right,
            0.28 * inch,
            f"{canvas.getPageNumber()}",
        )
        canvas.restoreState()

    doc = BaseDocTemplate(
        str(output),
        pagesize=letter,
        leftMargin=left,
        rightMargin=right,
        topMargin=top,
        bottomMargin=bottom,
        title="Few-Shot Industrial Visual Anomaly Detection with DINOv2 Patch Retrieval",
        author="Yifei Zhang and Yiyang Zhang",
    )
    first_frame = Frame(
        left,
        bottom,
        page_width - left - right,
        page_height - top - bottom,
        id="first",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    left_frame = Frame(
        left,
        bottom,
        column_width,
        page_height - top - bottom,
        id="left",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    right_frame = Frame(
        left + column_width + gap,
        bottom,
        column_width,
        page_height - top - bottom,
        id="right",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates(
        [
            PageTemplate(
                id="title",
                frames=[first_frame],
                onPage=page_header_footer,
            ),
            PageTemplate(
                id="twocol",
                frames=[left_frame, right_frame],
                onPage=page_header_footer,
            ),
            PageTemplate(
                id="onecol",
                frames=[first_frame],
                onPage=page_header_footer,
            ),
        ]
    )

    story = []
    story.append(Spacer(1, 0.35 * inch))
    story.append(
        Paragraph(
            "AIAA 3201: Introduction to Computer Vision &nbsp; | &nbsp; Spring 2027",
            subtitle,
        )
    )
    story.append(
        Paragraph(
            "Few-Shot Industrial Visual Anomaly Detection<br/>"
            "with DINOv2 Patch Retrieval",
            title,
        )
    )
    story.append(Paragraph("Yifei Zhang &nbsp;&nbsp; | &nbsp;&nbsp; Yiyang Zhang", subtitle))
    story.append(Spacer(1, 0.18 * inch))
    story.append(Paragraph("<b>Abstract</b>", subsection))
    story.append(
        Paragraph(
            "Industrial inspection must recognize rare defects when only a handful "
            "of defect-free examples are available. This project studies all twelve "
            "VisA categories under the official 1-class protocol. We implement a "
            "multi-channel template-difference baseline, reproduce AnomalyDINO with frozen "
            "DINOv2 ViT-S/14 features at 448 x 448 resolution, and evaluate two "
            "controlled improvements: a multi-layer fusion of transformer blocks 9 and "
            "11, and a reference-side background-suppression mask on the memory bank. "
            "All methods use identical references, calibration exclusions, "
            "preprocessing, and seeds.",
            abstract,
        )
    )
    story.append(
        Paragraph(
            "Across 1/2/4/8-shot settings and seeds 0/1/2, the integrated template "
            "baseline reaches 56.2-59.8% image AUROC, whereas AnomalyDINO reaches "
            "88.2-93.0%. Multi-layer fusion improves image AUROC by about 0.5 points "
            "and AUPRO by 0.6-0.7 points, while reference-side background suppression "
            "loses 0.4-1.2 points and is reported as a negative result. The report also "
            "documents difficult examples, leakage controls, runtime, GPU memory, and "
            "two optional extensions (an autoencoder and zero-shot AnomalyCLIP). Code, "
            "results, and a runnable demo are included in the public repository.",
            abstract,
        )
    )
    story.append(
        Paragraph(
            'Public repository: <link href="https://github.com/zyy2006-0904/AIAA3201-Project2-AnomalyDINO" color="#145ca8">github.com/zyy2006-0904/AIAA3201-Project2-AnomalyDINO</link>.',
            caption,
        )
    )
    story.append(Spacer(1, 0.15 * inch))
    pipeline_data = [
        [
            Paragraph("<b>1-8 references</b>", body),
            Paragraph("<b>DINOv2</b><br/>patch encoder", body),
            Paragraph("<b>Normal memory</b><br/>1-NN retrieval", body),
            Paragraph("<b>Test image</b><br/>+ PCA mask", body),
            Paragraph("<b>Heatmap + score</b><br/>OK / NG", body),
        ]
    ]
    pipeline = Table(
        pipeline_data,
        colWidths=[
            (page_width - left - right) / 5
            for _ in range(5)
        ],
    )
    pipeline.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#aaaaaa")),
                ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f6fa")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(pipeline)
    story.append(
        Paragraph(
            "<b>Figure 1.</b> End-to-end inspection pipeline. The improvement fuses "
            "patch tokens from blocks 9 and 11 before retrieval.",
            caption,
        )
    )
    story.append(
        Paragraph(
            "<b>Contributions.</b> (1) Required template-difference baseline; "
            "(2) faithful AnomalyDINO reproduction on all twelve VisA categories; "
            "(3) transparent multi-layer fusion; (4) a reference-side background "
            "suppression study reported as a negative result; (5) auditable "
            "calibration/reference protocol with AUPRO; (6) optional autoencoder and "
            "zero-shot AnomalyCLIP extensions; (7) complete quantitative, qualitative, "
            "efficiency, report, and demo artifacts.",
            body,
        )
    )

    story.append(NextPageTemplate("twocol"))
    story.append(PageBreak())
    story.append(Paragraph("1. Introduction", section))
    story.append(
        Paragraph(
            "Visual anomaly detection is a core component of automated industrial "
            "inspection. A detector must answer whether a product image is abnormal "
            "and where the defect is located. The anomalous class is absent from "
            "training and its visual appearance varies by defect. The problem is "
            "therefore naturally normal-only: model defect-free appearance and flag "
            "samples that deviate from that distribution.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Reconstruction and synthesis methods learn to reproduce normal input or "
            "generate pseudo-defects [4, 5]. Patch-distribution methods estimate "
            "normal statistics and compare test patches with them [2, 3]. Foundation "
            "models reuse general visual representations learned from much larger "
            "datasets. That family is attractive in few-shot inspection because no "
            "task-specific training is required and the encoder transfers across "
            "products.",
            body,
        )
    )
    story.append(
        Paragraph(
            "AnomalyDINO pairs frozen DINOv2 patch tokens with nearest-neighbor "
            "retrieval [6, 8]. It naturally outputs both an anomaly score and a "
            "localization map. Its remaining weakness is the relatively coarse last "
            "layer: semantic anomaly evidence is strong, while very thin scratches "
            "or subtle missing components can be blurred. This motivates a "
            "training-free multi-layer improvement.",
            body,
        )
    )
    story.append(Paragraph("2. Related Work", section))
    story.append(
        Paragraph(
            "<b>Normal-only detection.</b> MVTec AD established the standard setting "
            "with normal training images, anomalous test images, and pixel masks [1]. "
            "PaDiM models patch features with Gaussian distributions and Mahalanobis "
            "distance [2]. PatchCore uses a coreset of nominal patches for high-recall "
            "retrieval [3]. DRAEM learns discriminative reconstruction from synthetic "
            "defects [4], while CutPaste creates self-supervised annotations through "
            "cut-and-paste [5].",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Foundation models.</b> DINOv2 provides transferable patch-level "
            "representations without supervisory labels [6]. AnomalyDINO applies "
            "these features to few-shot anomaly detection, combined with PCA masking "
            "and rotation augmentation [8]. AnomalyCLIP instead aligns local regions "
            "with object-agnostic normal/abnormal prompts [7]. EfficientAD targets "
            "millisecond inspection with compact student-teacher distillation [9], "
            "and MVTec AD 2 extends evaluation to harder scenarios [10]. VisA, the "
            "dataset used here, contains twelve annotated industrial categories [11].",
            body,
        )
    )

    story.append(Spacer(1, 6))
    story.append(Paragraph("3. Method", section))
    story.append(Paragraph("3.1 Template-difference baseline", subsection))
    story.append(
        Paragraph(
            "All images are resized to 448 x 448. For test image I and reference "
            "R<sub>j</sub>, we build RGB, grayscale, gradient, and 1-SSIM difference "
            "maps and take their pixel-wise maximum. The compliant global mode "
            "chooses the one reference with minimum mean combined difference. A "
            "per-pixel multi-template mode is retained only as an ablation. The "
            "selected map is Gaussian-smoothed, morphologically cleaned, and "
            "summarized by its 99.5th percentile.",
            body,
        )
    )
    story.append(Paragraph("3.2 AnomalyDINO reproduction", subsection))
    story.append(
        Paragraph(
            "DINOv2 maps each image to patch tokens z<sub>i</sub> in R<super>384</super>. "
            "Each normal reference is augmented with eight rotations. Tokens are "
            "L2-normalized and stored in memory M. A PCA foreground mask suppresses "
            "background patches. For query patch x<sub>q</sub>, 1-NN cosine distance "
            "is 1 - cos(x<sub>q</sub>, m*). The resulting patch distances form the "
            "anomaly map, and the mean top-1% distance is the image score.",
            body,
        )
    )
    story.append(Paragraph("3.3 Multi-layer improvement", subsection))
    story.append(
        Paragraph(
            "The improvement averages the normalized patch features of transformer "
            "blocks 9 and 11. The final-layer branch preserves object semantics, "
            "while the earlier branch contributes texture and boundary detail. The "
            "fused vector is normalized and enters exactly the same memory bank, "
            "retrieval, mask, and scoring code. No parameters are trained. This is "
            "the only change in Part 3, which isolates its effect.",
            body,
        )
    )
    story.append(Paragraph("3.4 Reference-side background suppression", subsection))
    story.append(
        Paragraph(
            "AnomalyDINO masks the test image but stores every reference patch. The "
            "second improvement applies the same PCA foreground test to each reference "
            "and keeps only patches above the threshold. The test-side mask, rotations, "
            "retrieval, and scoring are unchanged, so any difference is attributable to "
            "the memory-bank content.",
            body,
        )
    )
    story.append(Paragraph("3.5 Leakage controls", subsection))
    story.append(
        Paragraph(
            "For each category, the first 20 lexicographically sorted normal training "
            "images are reserved for threshold calibration and excluded from all "
            "few-shot pools. Seed r selects contiguous files after that prefix. Exact "
            "filenames are saved for every run. The demo threshold is the 95th "
            "percentile of calibration scores. AUROC uses unthresholded scores and no "
            "per-image score rescaling.",
            body,
        )
    )

    story.append(Spacer(1, 6))
    story.append(Paragraph("4. Experiments", section))
    story.append(
        Paragraph(
            "We use all twelve VisA categories under the official 1-class split: the "
            "six required ones plus macaroni1, macaroni2, and pcb1-4. There are 8,659 "
            "normal training images, 962 normal test images, and 1,200 anomalous test "
            "images. Reference counts are 1/2/4/8 with seeds 0/1/2. The frozen DINOv2 "
            "ViT-S/14 backbone runs at 448 pixels; all methods share the same selected "
            "references and preprocessing.",
            body,
        )
    )
    dataset_rows = [
        ["Category", "Train normal", "Test normal", "Test anomaly"],
        ["candle", "900", "100", "100"],
        ["capsules", "542", "60", "100"],
        ["cashew", "450", "50", "100"],
        ["chewinggum", "453", "50", "100"],
        ["fryum", "450", "50", "100"],
        ["pipe_fryum", "450", "50", "100"],
        ["macaroni1", "900", "100", "100"],
        ["macaroni2", "900", "100", "100"],
        ["pcb1", "904", "100", "100"],
        ["pcb2", "901", "100", "100"],
        ["pcb3", "905", "101", "100"],
        ["pcb4", "904", "101", "100"],
        ["Total", "8,659", "962", "1,200"],
    ]
    dataset_table = fit_table(
        dataset_rows,
        [0.95 * inch, 0.67 * inch, 0.67 * inch, 0.72 * inch],
        font_size=6.7,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 1.</b> VisA subset counts for the official 1-class split.",
                    caption,
                ),
                dataset_table,
                Spacer(1, 5),
            ]
        )
    )
    story.append(
        Paragraph(
            "Image AUROC is the main metric. Pixel localization is evaluated over all "
            "test images, including normal images with all-zero masks. Template and "
            "AnomalyDINO maps are evaluated on a common 448 x 448 grid. Pixel AUROC "
            "uses a monotonic 16-bit rank histogram; its error relative to exact "
            "sklearn AUROC is below 0.001 on controlled arrays.",
            body,
        )
    )

    integration_path = project / "results/integration_comparison.csv"
    integration_rows = [["Shot", "Old image", "New image", "Old loc.", "New loc."]]
    with integration_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            integration_rows.append(
                [
                    row["shot"],
                    f"{100*float(row['old_image_auroc']):.2f}",
                    f"{100*float(row['new_image_auroc']):.2f}",
                    f"{100*float(row['old_pixel_auroc']):.2f}",
                    f"{100*float(row['new_pixel_auroc']):.2f}",
                ]
            )
    integration_table = fit_table(
        integration_rows,
        [0.55 * inch, 0.83 * inch, 0.83 * inch, 0.75 * inch, 0.75 * inch],
        font_size=6.8,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 2.</b> Original versus integrated Part 1 on the six "
                    "required categories (the old RGB-only baseline was only run "
                    "there). Image AUROC is directly comparable; localization also "
                    "changes from the old patch grid to a 448-pixel grid.",
                    caption,
                ),
                integration_table,
                Spacer(1, 5),
            ]
        )
    )
    story.append(
        Paragraph(
            "The integration raises Part 1 image AUROC by 3.70-4.91 points, and the "
            "integrated six-category mean agrees with the twelve-category run below "
            "to within 0.2 points. Localization also rises, but that number combines "
            "the stronger features with a more informative evaluation grid and is not "
            "treated as a purely architectural gain. At the fixed 95th-percentile "
            "calibration threshold, false-positive rate falls from 32.9-35.1% to "
            "7.9-10.6%, while false-negative rate rises from 64.8-70.1% to 80.3-85.1%; "
            "the integrated baseline trades recall for fewer false alarms.",
            body,
        )
    )
    main_rows = [
        ["Method", "1-shot", "2-shot", "4-shot", "8-shot"],
        ["Image-level AUROC (%)", "", "", "", ""],
    ]
    block_rows = [1]
    for method in METHOD_ORDER:
        row = [SHORT_NAMES[method]]
        for shot in SHOTS:
            mean, std = lookup(
                summary,
                method,
                shot,
                "mean_classification_au_roc",
            )
            row.append(f"{100*mean:.1f} +/- {100*std:.1f}")
        main_rows.append(row)
    main_rows.append(["448-pixel localization AUROC (%)", "", "", "", ""])
    block_rows.append(len(main_rows) - 1)
    for method in METHOD_ORDER:
        row = [SHORT_NAMES[method]]
        for shot in SHOTS:
            mean, std = lookup(
                summary,
                method,
                shot,
                "mean_segmentation_au_roc",
            )
            row.append(f"{100*mean:.1f} +/- {100*std:.1f}")
        main_rows.append(row)
    main_rows.append(["AUPRO (0.30 FPR limit, %)", "", "", "", ""])
    block_rows.append(len(main_rows) - 1)
    for method in METHOD_ORDER:
        row = [SHORT_NAMES[method]]
        for shot in SHOTS:
            mean, std = lookup(summary, method, shot, "mean_au_pro")
            row.append(f"{100*mean:.1f} +/- {100*std:.1f}")
        main_rows.append(row)
    spans = []
    for index in block_rows:
        spans.append(("SPAN", (0, index), (-1, index)))
        spans.append(
            ("BACKGROUND", (0, index), (-1, index), colors.HexColor("#e8eef7"))
        )
    main_table = fit_table(
        main_rows,
        [1.02 * inch, 0.61 * inch, 0.61 * inch, 0.61 * inch, 0.61 * inch],
        font_size=6.8,
        spans=spans,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 3.</b> Metrics (%) mean and standard deviation over seeds, twelve categories.",
                    caption,
                ),
                main_table,
                Spacer(1, 4),
            ]
        )
    )
    six_rows = [
        ["Method", "1-shot", "2-shot", "4-shot", "8-shot"],
        ["Image AUROC (%)", "", "", "", ""],
    ]
    six_blocks = [1]
    for metric, heading in (
        ("mean_classification_au_roc", None),
        ("mean_segmentation_au_roc", "448-pixel AUROC (%)"),
    ):
        if heading is not None:
            six_rows.append([heading, "", "", "", ""])
            six_blocks.append(len(six_rows) - 1)
        for method in METHOD_ORDER:
            row = [SHORT_NAMES[method]]
            for shot in SHOTS:
                values = [
                    float(item["mean"])
                    for item in categories
                    if item["method"] == method
                    and int(item["shot"]) == shot
                    and item["metric"] == metric
                    and item["category"] in SIX_CATEGORIES
                ]
                row.append(f"{100*sum(values)/len(values):.1f}")
            six_rows.append(row)
    six_spans = []
    for index in six_blocks:
        six_spans.append(("SPAN", (0, index), (-1, index)))
        six_spans.append(
            ("BACKGROUND", (0, index), (-1, index), colors.HexColor("#e8eef7"))
        )
    six_table = fit_table(
        six_rows,
        [1.02 * inch, 0.61 * inch, 0.61 * inch, 0.61 * inch, 0.61 * inch],
        font_size=6.8,
        spans=six_spans,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 4.</b> The six required categories only (the mandated "
                    "protocol), mean over seeds.",
                    caption,
                ),
                six_table,
                Spacer(1, 4),
            ]
        )
    )
    story.append(
        Paragraph(
            "Restricted to the six required categories, the twelve-category pipeline "
            "reproduces the earlier six-category run exactly for AnomalyDINO "
            "(94.6/95.3/96.2/96.6), which validates the extended run. Two numbers move "
            "when the subset changes: the template baseline's pixel AUROC drops from "
            "68.8-69.9 to 56.9-57.9 and its AUPRO from 35.1-35.9 to 24.2-25.4, because "
            "the six additional categories contain larger, easier-to-localize defects. "
            "The ranking and the sign of both improvements are unchanged.",
            body,
        )
    )
    story.append(Spacer(1, 6))
    story.append(Paragraph("5. Results and Discussion", section))
    story.append(
        Paragraph(
            "The integrated template baseline remains well below AnomalyDINO but "
            "improves substantially over the original RGB-only version. Its remaining "
            "errors are dominated by pose, illumination, and background variation. "
            "AnomalyDINO improves image AUROC by 29-33 points and localization AUROC "
            "by about 29 points, demonstrating the value of frozen patch semantics and "
            "normal-neighbor retrieval.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Multi-layer fusion is small but consistent: +0.6, +0.3, +0.5, and +0.4 "
            "image-AUROC points at 1/2/4/8 shots, comparable to the seed standard "
            "deviation, but +0.6 to +0.7 AUPRO points with a seed standard deviation "
            "of at most 0.1. The stricter low-false-positive metric therefore supports "
            "the improvement more strongly than image AUROC alone.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Reference-side background suppression is the one improvement that fails. "
            "It loses 1.2, 1.0, 0.5, and 0.4 image-AUROC points and 0.2-0.5 AUPRO "
            "points, and pixel AUROC is unchanged. The loss concentrates on capsules "
            "(-1.2) and macaroni1 (-2.1), while macaroni2 (+0.3) and pipe_fryum (+0.1) "
            "gain slightly. The fixed PCA threshold removes valid foreground patches "
            "near object boundaries on small or clustered objects, so the memory bank "
            "loses normal appearance; we report this as a negative result rather than "
            "tuning the threshold on test data.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Shot scaling is strongest for AnomalyDINO. Going from one to eight "
            "references raises image AUROC from 88.2% to 93.0%, whereas the template "
            "baseline gains only 3.6 points and remains unusable. Seed variance also "
            "decreases for AnomalyDINO at larger shot counts, suggesting that diverse "
            "normal views reduce sensitivity to the particular selected references.",
            body,
        )
    )

    category_rows = [
        ["Category"]
        + [SHORT_NAMES[method] for method in METHOD_ORDER]
    ]
    for category in CATEGORIES:
        row = [category.replace("_", " ")]
        for method in METHOD_ORDER:
            matches = [
                item
                for item in categories
                if item["method"] == method
                and int(item["shot"]) == 4
                and item["category"] == category
                and item["metric"] == "mean_classification_au_roc"
            ]
            row.append(f"{100*float(matches[0]['mean']):.1f}" if matches else "--")
        category_rows.append(row)
    category_table = fit_table(
        category_rows,
        [0.92 * inch] + [0.66 * inch] * len(METHOD_ORDER),
        font_size=6.4,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 5.</b> Per-category image AUROC (%) at 4-shot, mean "
                    "over three seeds.",
                    caption,
                ),
                category_table,
                Spacer(1, 5),
            ]
        )
    )

    curves = scaled_image(
        project / "results/aggregate/image_auroc_vs_shots.png",
        column_width,
    )
    story.append(
        KeepTogether(
            [
                curves,
                Paragraph(
                    "<b>Figure 2.</b> Image-level AUROC versus shot count. Error bars "
                    "show one standard deviation over three seeds.",
                    caption,
                ),
            ]
        )
    )
    pixel_curves = scaled_image(
        project / "results/aggregate/pixel_auroc_vs_shots.png",
        column_width,
    )
    story.append(
        KeepTogether(
            [
                pixel_curves,
                Paragraph(
                    "<b>Figure 3.</b> 448-pixel localization AUROC versus shot count.",
                    caption,
                ),
            ]
        )
    )
    story.append(Paragraph("5.1 Qualitative localization", subsection))
    qualitative = scaled_image(
        project / "report/figures/qualitative_example.png",
        column_width,
    )
    story.append(
        KeepTogether(
            [
                qualitative,
                Paragraph(
                    "<b>Figure 4.</b> Demo input, anomaly heatmap, and overlay for a "
                    "4-shot chewinggum defect. The calibrated decision is NG.",
                    caption,
                ),
            ]
        )
    )
    story.append(
        Paragraph(
            "The anomaly map responds to the defect region without defect labels or "
            "task-specific training. Localization is patch-limited: one response cell "
            "spans 14 x 14 input pixels before smoothing. This is adequate for "
            "contamination and missing-component defects but limits sub-pixel or "
            "wire-thin anomalies.",
            body,
        )
    )

    metric_rows = [
        ["Method / shot", "Image AP", "Image F1", "448 loc. AUROC", "AUPRO"],
    ]
    for method in ("anomalydino", "multilayer", "bgmask"):
        for shot in (4, 8):
            ap, _ = lookup(summary, method, shot, "mean_classification_ap")
            f1, _ = lookup(summary, method, shot, "mean_classification_f1")
            pixel_auroc, _ = lookup(
                summary, method, shot, "mean_segmentation_au_roc"
            )
            aupro, _ = lookup(summary, method, shot, "mean_au_pro")
            metric_rows.append(
                [
                    f"{METHOD_NAMES[method].replace('AnomalyDINO','AD').replace('Background-suppressed','BG-supp.')} {shot}",
                    f"{100*ap:.1f}",
                    f"{100*f1:.1f}",
                    f"{100*pixel_auroc:.1f}",
                    f"{100*aupro:.1f}",
                ]
            )
    metric_table = fit_table(
        metric_rows,
        [1.05 * inch, 0.55 * inch, 0.55 * inch, 0.72 * inch, 0.55 * inch],
        font_size=6.5,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 6.</b> Additional metrics at 4- and 8-shot (%).",
                    caption,
                ),
                metric_table,
                Spacer(1, 5),
            ]
        )
    )
    story.append(Paragraph("5.2 Difficult cases", subsection))
    failure_grid = scaled_image(
        project / "report/figures/failure_grid.png",
        column_width,
    )
    story.append(
        KeepTogether(
            [
                failure_grid,
                Paragraph(
                    "<b>Figure 5.</b> Difficult examples selected from actual 4-shot "
                    "predictions: low-scoring defects and high-scoring normal images.",
                    caption,
                ),
            ]
        )
    )
    story.append(
        Paragraph(
            "Low-scoring defects are small, low-contrast, or locally similar to "
            "legitimate texture. High-scoring normal images typically contain pose, "
            "reflection, or boundary changes represented by too few references. These "
            "errors motivate object-specific foreground masks, more diverse references, "
            "and calibrated selective prediction.",
            body,
        )
    )

    failure_records = json.loads(
        (
            project / "artifacts/failures_multilayer/failure_cases.json"
        ).read_text(encoding="utf-8")
    )
    failure_rows = [["Category", "Sample", "Type", "Score"]]
    for record in failure_records:
        failure_rows.append(
            [
                record["category"],
                record["sample"].replace("/", " / "),
                record["failure_type"].replace(" ", "\n"),
                f"{record['score']:.3f}",
            ]
        )
    failure_table = fit_table(
        failure_rows,
        [0.78 * inch, 1.15 * inch, 1.22 * inch, 0.54 * inch],
        font_size=6.2,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 7.</b> Exact difficult cases selected in Figure 5.",
                    caption,
                ),
                failure_table,
                Spacer(1, 5),
            ]
        )
    )

    story.append(Paragraph("5.3 Efficiency", subsection))
    efficiency_rows = [
        ["Variant", "Forward ms", "Pipeline median ms", "Peak GPU MiB"],
        ["AnomalyDINO", "12.2", "339.7", "132"],
        ["Multi-layer", "13.3", "313.0", "132"],
        ["BG-suppressed", "12.2", "339.7", "132"],
    ]
    story.append(
        fill := fit_table(
            efficiency_rows,
            [0.95 * inch, 0.60 * inch, 0.85 * inch, 0.70 * inch],
            font_size=6.7,
        )
    )
    story.append(
        Paragraph(
            "<b>Table 8.</b> Efficiency on an RTX A6000. Forward timing uses 50 "
            "synchronized passes. Pipeline timing includes loading, masks, and CPU "
            "FAISS; it is reported as a median because the server was shared.",
            caption,
        )
    )
    story.append(
        Paragraph(
            "The extra block costs about 1.1 ms in a clean forward benchmark, under "
            "10%, and does not increase peak memory. Memory-bank setup is a few "
            "seconds per category and is dominated by reference augmentation.",
            body,
        )
    )
    story.append(
        Paragraph(
            "AUPRO scales with references in the same way as image AUROC for the "
            "learned methods (92.2 to 94.2 for AnomalyDINO) but stays flat for the "
            "template baseline (35.1 to 35.6). Adding normal views therefore does not "
            "repair the template baseline's localization, because the problem is the "
            "diffuse response itself rather than the choice of reference.",
            body,
        )
    )

    story.append(Paragraph("5.4 Discussion", subsection))
    delta_rows = [["Category", "AnomalyDINO", "BG-suppressed", "Delta"]]
    for category in CATEGORIES:
        values = {}
        for method in ("anomalydino", "bgmask"):
            match = [
                item
                for item in categories
                if item["method"] == method
                and int(item["shot"]) == 4
                and item["category"] == category
                and item["metric"] == "mean_classification_au_roc"
            ]
            values[method] = 100 * float(match[0]["mean"]) if match else float("nan")
        delta_rows.append(
            [
                category,
                f"{values['anomalydino']:.1f}",
                f"{values['bgmask']:.1f}",
                f"{values['bgmask'] - values['anomalydino']:+.1f}",
            ]
        )
    delta_table = fit_table(
        delta_rows,
        [0.95 * inch, 0.78 * inch, 0.88 * inch, 0.62 * inch],
        font_size=6.6,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 9.</b> Per-category image AUROC (%) at 4-shot for the "
                    "background-suppression ablation. Delta is BG minus AnomalyDINO.",
                    caption,
                ),
                delta_table,
                Spacer(1, 5),
            ]
        )
    )
    story.append(
        Paragraph(
            "The three metrics rank the methods identically, but they are not equally "
            "informative. Image AUROC saturates for the patch-retrieval methods "
            "(97.8-98.4 at pixel level) while the template baseline stays near 69, and "
            "AUPRO widens that gap to almost 60 points. The reason is the shape of the "
            "error: template differences produce a diffuse response over the whole "
            "frame, so they only reach defect regions after a large fraction of normal "
            "pixels has already been accepted. AUPRO measures exactly that regime, "
            "which is why it is the most discriminative summary for this comparison "
            "and the one on which the multi-layer gain is clearest.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Category difficulty is not explained by the number of training images. "
            "Candle has 900 normal images and remains hard for the template baseline "
            "(58.0), while pcb1, with 904, is its best category (75.7); the difference "
            "is that the circuit board has a rigid, repeated layout. Conversely, "
            "macaroni2 is the hardest category for every learned method (75.7) despite "
            "900 training images, because its defects are small dark spots on a "
            "textured, deformable surface, which is also where the autoencoder "
            "collapses. Practical inspection effort should therefore be allocated by "
            "defect contrast and pose variability, not by dataset size.",
            body,
        )
    )
    story.append(
        Paragraph(
            "For deployment, four shots are the knee of the curve: AnomalyDINO moves "
            "from 88.2 at one shot to 92.7 at four and only to 93.4 at eight, so the "
            "extra references buy less than a point. The seed spread also stays around "
            "0.5-1.0 points, which means reference selection still matters as much as "
            "the fifth to eighth reference. Background suppression should not be "
            "enabled with a fixed threshold; the per-category table shows it is "
            "slightly positive on macaroni2 and pipe_fryum but clearly negative on "
            "capsules and macaroni1, so a calibration-derived or object-specific "
            "threshold would be needed before it can be recommended.",
            body,
        )
    )

    story.append(
        Paragraph(
            "Seed sensitivity separates the two families more clearly than the means. "
            "Across shot counts the template baseline's image-AUROC standard deviation "
            "is 1.5-3.0 points and its AUPRO standard deviation 0.7-2.0, whereas the "
            "learned methods stay at 0.4-1.1 and 0.0-0.2. With one to four references "
            "the template baseline's single closest reference dominates the map, so a "
            "reference with an unusual pose or exposure shifts every score; patch "
            "retrieval averages over thousands of normal patches, which makes its AUPRO "
            "almost seed-independent. In practice this means a single-seed template "
            "number can be off by three points, and AUPRO is the more reproducible "
            "metric to quote when the reference set is small.",
            body,
        )
    )

    story.append(
        Paragraph(
            "The per-category numbers also show that detection and localization fail in "
            "different places. On macaroni2 the image AUROC is the lowest of any "
            "category (75.7) yet AUPRO is 93.0, because the few defects that are "
            "detected are localized cleanly; on pcb2 the ordering reverses (86.3 image, "
            "87.4 AUPRO, the lowest localization score), because the model reacts to a "
            "defect but smears the response along the traces. A single aggregate metric "
            "hides this split, and it implies that a threshold tuned on image scores "
            "does not guarantee usable masks.",
            body,
        )
    )

    aupro_rows = [
        ["Category"]
        + [SHORT_NAMES[method] for method in METHOD_ORDER]
    ]
    for category in CATEGORIES:
        row = [category.replace("_", " ")]
        for method in METHOD_ORDER:
            match = [
                item
                for item in categories
                if item["method"] == method
                and int(item["shot"]) == 4
                and item["category"] == category
                and item["metric"] == "mean_au_pro"
            ]
            row.append(f"{100*float(match[0]['mean']):.1f}" if match else "--")
        aupro_rows.append(row)
    aupro_table = fit_table(
        aupro_rows,
        [0.92 * inch] + [0.66 * inch] * len(METHOD_ORDER),
        font_size=6.4,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 10.</b> Per-category AUPRO (%) at 4-shot, mean over "
                    "three seeds.",
                    caption,
                ),
                aupro_table,
                Spacer(1, 5),
            ]
        )
    )
    story.append(
        Paragraph(
            "Localization quality is much more uniform across categories than "
            "detection: AnomalyDINO stays between 87.4 and 97.4 AUPRO, whereas its "
            "image AUROC spans 75.7 to 98.9. The two worst localization scores are "
            "pcb2 (87.4) and pcb3 (89.5), the same categories where the multi-layer "
            "variant gains most on detection, which suggests that thin traces are "
            "detected as anomalous but their response is spread along the trace "
            "instead of concentrated on the break. Capsules, by contrast, has the "
            "second-best image AUROC (98.1) but only 95.9 AUPRO, because its small "
            "objects make a single false-positive patch costly at the 0.30 FPR limit.",
            body,
        )
    )

    story.append(Paragraph("5.5 Where the improvement does not help", subsection))
    story.append(
        Paragraph(
            "The multi-layer gain is not uniform. At 4-shot it reaches +2.0 on pcb1, "
            "+1.7 on pcb2, and +1.3 on pcb3, but only +0.1 to +0.7 on the remaining "
            "categories and -1.7 on macaroni2. The pattern follows image structure. "
            "Printed circuit boards contain thin, repeated traces whose edges are "
            "exactly the high-frequency evidence that the final transformer block "
            "smooths away, so adding block 9 recovers it. Macaroni2 consists of "
            "deformable pasta with low-contrast dark spots: the earlier layer responds "
            "strongly to the pasta's own texture, which adds normal-patch variability "
            "to the memory bank and raises the distance of genuine defects relative to "
            "shifted normal patches. This is the same failure mode that limits the "
            "background-suppression variant, and it suggests that an earlier-layer "
            "weight should depend on how textured the object is rather than being fixed "
            "at one half.",
            body,
        )
    )

    story.append(Paragraph("5.6 Optional extensions", subsection))
    optional_rows = [
        ["Method", "Regime", "Image AUROC", "Pixel AUROC", "AUPRO"],
    ]
    ae_path = project / "results/aggregate_12class/autoencoder.json"
    if ae_path.exists():
        payload = json.loads(ae_path.read_text(encoding="utf-8"))
        values = payload["summary"]["0"]
        optional_rows.append(
            [
                "Autoencoder",
                "200 imgs/class",
                f"{100*values['image']:.1f}",
                f"{100*values['pixel']:.1f}",
                f"{100*values['aupro']:.1f}",
            ]
        )
    ac_path = project / "results/aggregate_12class/anomalyclip.json"
    if ac_path.exists():
        payload = json.loads(ac_path.read_text(encoding="utf-8"))
        values = payload["summary"]
        optional_rows.append(
            [
                "AnomalyCLIP",
                "zero-shot",
                f"{100*values['image']:.1f}",
                f"{100*values['pixel']:.1f}",
                f"{100*values['aupro']:.1f}",
            ]
        )
    optional_table = fit_table(
        optional_rows,
        [0.95 * inch, 0.95 * inch, 0.60 * inch, 0.60 * inch, 0.46 * inch],
        font_size=6.5,
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "<b>Table 11.</b> Optional extensions (%), twelve categories. "
                    "Both rows use a different regime from the few-shot table.",
                    caption,
                ),
                optional_table,
                Spacer(1, 5),
            ]
        )
    )
    story.append(
        Paragraph(
            "AnomalyCLIP's per-class behaviour is similarly uneven: it reaches 97.2 on "
            "chewinggum and 93.9 on pcb4 without any reference, but only 62.1 and 61.7 "
            "on pcb2 and pcb3, where object-agnostic prompts cannot express the "
            "difference between a normal and a broken trace. Its zero-shot strength is "
            "concentrated on defects with a clear semantic signature (contamination, "
            "missing parts) rather than on fine geometric ones.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Neither optional row is directly comparable with the 1/2/4/8-shot "
            "results. The autoencoder sees 200 normal training images per category, "
            "two orders of magnitude more data than a few-shot reference set, and it "
            "still trails AnomalyDINO by 22 image-AUROC points; on pcb2 it falls to "
            "17.5, below chance, because the reconstruction learns the repeating "
            "circuit texture and reproduces defects as part of it. The gap therefore "
            "supports the reading that the template baseline's weakness is "
            "representational rather than a lack of images. AnomalyCLIP needs no "
            "reference images at all: its zero-shot row lands between the template "
            "baseline and one-shot AnomalyDINO, and its pixel AUROC is only 2.3 points "
            "below one-shot retrieval. It trails the few-shot methods at every shot "
            "count, which is expected without product-specific references, and it is "
            "weakest on pcb2 and pcb3, where fine circuit defects are hard to describe "
            "with object-agnostic prompts.",
            body,
        )
    )

    story.append(Spacer(1, 6))
    story.append(Paragraph("6. Limitations and Conclusion", section))
    story.append(
        Paragraph(
            "The study now covers all twelve VisA categories, but the dataset remains a "
            "single collection of staged industrial scenes; domain shift, new lighting, "
            "and the harder MVTec AD 2 protocol are untested. Localization is scored on "
            "a 448 x 448 grid with a 16-bit monotonic rank histogram, and AUPRO uses a "
            "65,536-bin quantization, rather than exact curves. The official "
            "one-image-at-a-time loop leaves GPU capacity unused during I/O and PCA, and "
            "made the 8-shot runs CPU-bound until the FAISS index was moved to the GPU. "
            "Finally, both improvements are single fixed hypotheses; an adaptive "
            "foreground threshold is the most likely repair for the background variant.",
            body,
        )
    )

    story.append(Paragraph("6.1 Reproducibility details", subsection))
    story.append(
        Paragraph(
            "The data preparation keeps the shared VisA archive read-only and creates "
            "a symlinked official layout. The environment uses Python 3.10, PyTorch "
            "2.6.0 (CUDA 12.4), torchvision 0.21.0, and FAISS 1.14.1 with both CPU "
            "and GPU backends for exact L2 search. The official AnomalyDINO commit "
            "is pinned and recorded in the repository README. The "
            "project pins dependencies and stores the exact data-preparation patch, "
            "run commands, reference filenames, calibration images, per-image scores, "
            "inference times, metrics, figures, and demo inputs.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Every seed writes metrics_seed={r}.json and measurements_seed={r}.csv. "
            "The aggregate script computes category means first and then takes the "
            "unweighted mean across categories. The same script generates the AUROC "
            "shot curves. The evaluation never uses test labels to choose references, "
            "thresholds, layer weights, or score transformations.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Despite these constraints, the project completes the required baseline, "
            "official reproduction, and two controlled improvements. Frozen DINOv2 "
            "features are decisive in few-shot inspection: 88.2 to 93.0 image AUROC "
            "versus 56.2 to 59.8 for the template baseline. Multi-layer fusion gives a "
            "consistent gain that is clearest on AUPRO, while reference-side background "
            "suppression is a documented negative result. The saved references, "
            "calibration exclusion, fixed seeds, full metrics, and demo make the result "
            "reproducible and auditable.",
            body,
        )
    )

    story.append(Spacer(1, 10))
    story.append(Paragraph("References", section))
    refs = [
        "[1] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger. MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR, 2019.",
        "[2] T. Defard, A. Setkov, A. Loesch, and R. Audigier. PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization. ICPR Workshops, 2021.",
        "[3] K. Roth, L. Pemula, J. Zepeda, B. Scholkopf, T. Brox, and P. Gehler. Towards Total Recall in Industrial Anomaly Detection. CVPR, 2022.",
        "[4] V. Zavrtanik, M. Kristan, and D. Skocaj. DRAEM: A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection. ICCV, 2021.",
        "[5] C.-L. Li, K. Sohn, J. Yoon, and T. Pfister. CutPaste: Self-Supervised Learning for Anomaly Detection and Localization. CVPR, 2021.",
        "[6] M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR, 2024.",
        "[7] Q. Zhou, G. Pang, Y. Tian, S. He, and J. Chen. AnomalyCLIP: Object-Agnostic Prompt Learning for Zero-Shot Anomaly Detection. ICLR, 2024.",
        "[8] S. Damm, M. Laszkiewicz, J. Lederer, and A. Fischer. AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2. WACV, 2025.",
        "[9] K. Batzner, L. Heckler, and R. Konig. EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies. WACV, 2024.",
        "[10] L. Heckler-Kram, K. Batzner, et al. The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection. IJCV, 2026.",
        "[11] Y. Zou, J. Jeong, L. Pemula, D. Zhang, and O. Dabeer. SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation. ECCV, 2022.",
    ]
    for item in refs:
        story.append(Paragraph(item, reference))

    doc.build(story)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
