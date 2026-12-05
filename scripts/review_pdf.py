"""Typeset a generated paper draft. Optional tools: reportlab and PyMuPDF."""

from io import BytesIO
from pathlib import Path
import re
import sys
from xml.sax.saxutils import escape

import fitz
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def render(folder):
    dest = folder / "CONFERENCE_DRAFT.pdf"
    doc = SimpleDocTemplate(
        str(dest),
        pagesize=A4,
        leftMargin=43,
        rightMargin=43,
        topMargin=42,
        bottomMargin=43,
        title="Calibrating a DoS flow cascade across datasets with repeated feature vectors",
        author="Mazhar Shamraiz; Hanzla Nouman",
    )
    body = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=14, spaceAfter=7)
    h = ParagraphStyle(
        "h",
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=17,
        spaceBefore=7,
        spaceAfter=5,
        keepWithNext=True,
    )
    title = ParagraphStyle("title", parent=h, fontSize=22, leading=25, spaceAfter=12)
    small = ParagraphStyle("cell", fontName="Helvetica", fontSize=8, leading=9.5, alignment=TA_LEFT)
    bold = ParagraphStyle("head", parent=small, fontName="Helvetica-Bold", textColor=colors.white)
    flow = []

    def inline(s):
        return re.sub(
            r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" color="#165775">\1</a>', escape(s)
        )

    for block in (folder / "PAPER.md").read_text(encoding="utf-8").strip().split("\n\n"):
        if block.startswith("# "):
            flow.append(Paragraph(inline(block[2:]), title))
        elif block.startswith("## "):
            flow.append(Paragraph(inline(block[3:]), h))
        elif block.startswith("|"):
            rows = [[x.strip() for x in s.strip("|").split("|")] for s in block.splitlines()]
            labels = {
                "domain": "Year",
                "train": "Training",
                "representation": "Features",
                "policy": "Rule",
                "sd": "SD",
                "ae": "AE",
                "pca": "PCA",
                "worst_gate_recall": "Worst gate recall",
                "binary_recall": "Binary recall",
                "worst_subtype_recall": "Worst subtype recall",
                "benign_local": "Benign local",
                "macro_f1": "Macro-F1",
                "payload_bytes_per_flow": "Payload bytes/flow",
                "original5": "5 classes",
                "omit_disputed": "4 classes",
                "per_subtype": "Subtype",
                "gate_before_encoder": "Early gate",
                "pooled_matched": "Pool (matched)",
                "pooled_full": "Pool (full)",
                "valid_replicates": "Valid replicates",
            }
            rows = [
                [labels.get(value, value.replace("_", " ")) for value in row]
                for row in [rows[0], *rows[2:]]
            ]
            markup = []
            for i, row in enumerate(rows):
                markup.append([Paragraph(escape(x), bold if i == 0 else small) for x in row])
            weights = [
                max(5, max(len(word) for row in rows for word in row[c].split()))
                for c in range(len(rows[0]))
            ]
            t = Table(
                markup,
                colWidths=[(doc.width - 12) * v / sum(weights) for v in weights],
                repeatRows=1,
                hAlign="LEFT",
            )
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#285367")),
                        (
                            "ROWBACKGROUNDS",
                            (0, 1),
                            (-1, -1),
                            [colors.white, colors.HexColor("#eef3f4")],
                        ),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            flow.extend([t, Spacer(1, 7)])
        elif block.startswith("!["):
            caption, filename = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", block).groups()
            with fitz.open(folder / filename) as svg:
                pix = svg[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
                width = min(doc.width - 15, 400)
                img = Image(
                    BytesIO(pix.tobytes("png")), width=width, height=width * pix.height / pix.width
                )
            flow.append(KeepTogether([img, Paragraph(inline(caption), small), Spacer(1, 8)]))
        else:
            flow.append(Paragraph(inline(block), body))

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#456373"))
        canvas.drawString(43, 24, "Conference manuscript draft")
        canvas.drawRightString(A4[0] - 43, 24, str(doc.page))

    doc.build(flow, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
