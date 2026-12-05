"""Typeset the paginated supervisor manuscript as an editable Word document."""

from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor


def render(source, dest):
    doc = Document()
    doc.core_properties.title = source.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
    doc.core_properties.author = "Mazhar Shamraiz; Hanzla Nouman"
    doc.core_properties.subject = "Research manuscript"
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = Inches(0.85)
    section.top_margin, section.bottom_margin = Inches(0.72), Inches(0.74)
    section.header_distance = section.footer_distance = Inches(0.32)
    s = doc.styles["Normal"]
    s.font.name, s.font.size = "Cambria", Pt(11.5)
    s.paragraph_format.space_after = Pt(7)
    s.paragraph_format.line_spacing = 1.11
    for style, size in [("Title", 26), ("Heading 1", 19), ("Heading 2", 11)]:
        sty = doc.styles[style]
        sty.font.name, sty.font.size = "Calibri", Pt(size)
        sty.font.color.rgb = RGBColor.from_string("182C38" if style != "Title" else "000000")
        sty.font.bold = True
        sty.paragraph_format.space_before = Pt(8)
        sty.paragraph_format.space_after = Pt(5)
        sty.paragraph_format.keep_with_next = True
        prop = sty.element.get_or_add_pPr()
        for border in prop.findall(qn("w:pBdr")):
            prop.remove(border)
    head = section.header.paragraphs[0]
    rr = head.add_run("FLOW CLASSIFICATION     /     RESEARCH MANUSCRIPT")
    rr.font.name, rr.font.size, rr.font.color.rgb = "Calibri", Pt(8), RGBColor.from_string("495C68")
    foot = section.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    foot.add_run("19 November 2026     /     ").font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    foot._p.append(field)
    pending_break = False
    blocks = source.read_text(encoding="utf-8").strip().split("\n\n")
    if source.stem == "Reviewer_response":
        responses = []
        for block in blocks:
            if block.startswith("|"):
                for i, line in enumerate(block.splitlines()[2:]):
                    item, answer, evidence = [v.strip() for v in line.strip("|").split("|")]
                    if i in (3, 6):
                        responses.append("<!-- page -->")
                    responses.extend(["## " + item, answer, evidence])
            elif block.startswith("## Minor comments"):
                responses.extend(["<!-- page -->", block])
            elif block.startswith("- "):
                responses.extend(s[2:].replace("**", "") for s in block.splitlines())
            else:
                responses.append(block)
        blocks = responses
    for block in blocks:
        if block == "<!-- page -->":
            pending_break = True
        elif block.startswith("#"):
            level = len(block) - len(block.lstrip("#"))
            p = doc.add_paragraph(
                block[level:].strip(), style={1: "Title", 2: "Heading 1", 3: "Heading 2"}[level]
            )
            if pending_break:
                p.paragraph_format.page_break_before = True
                pending_break = False
        elif block.startswith("!["):
            _, filename = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", block).groups()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(
                str(source.with_name(Path(filename).stem + ".png")), width=Inches(6.05)
            )
        elif block.startswith("|"):
            allrows = [
                [s.strip() for s in line.strip("|").split("|")] for line in block.splitlines()
            ]
            rows = [allrows[0], *allrows[2:]]
            cols = len(rows[0])
            widths = [
                max(5, min(24, max(len(word) for row in rows for word in row[j].split()) + 2))
                for j in range(cols)
            ]
            table = doc.add_table(rows=0, cols=cols)
            table.autofit = False
            for j, col in enumerate(table.columns):
                col.width = Inches(6.78 * widths[j] / sum(widths))
            for i, vals in enumerate(rows):
                cells = table.add_row().cells
                pr = table.rows[-1]._tr.get_or_add_trPr()
                pr.append(OxmlElement("w:cantSplit"))
                if i == 0:
                    pr.append(OxmlElement("w:tblHeader"))
                for j, cell in enumerate(cells):
                    cell.width = table.columns[j].width
                    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.line_spacing = 1.0
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    run = p.add_run(vals[j])
                    run.font.name, run.font.size, run.bold = "Calibri", Pt(9.5), i == 0
                    shade = OxmlElement("w:shd")
                    shade.set(
                        qn("w:fill"), "DAE6EC" if i == 0 else ("F2F5F7" if i % 2 else "FFFFFF")
                    )
                    cell._tc.get_or_add_tcPr().append(shade)
        else:
            p = doc.add_paragraph()
            chunks = re.split(r"(https?://\S+)", block)
            for chunk in chunks:
                if chunk.startswith(("http://", "https://")):
                    link = OxmlElement("w:hyperlink")
                    link.set(qn("r:id"), doc.part.relate_to(chunk, RT.HYPERLINK, is_external=True))
                    run = OxmlElement("w:r")
                    prop = OxmlElement("w:rPr")
                    color = OxmlElement("w:color")
                    color.set(qn("w:val"), "24556C")
                    prop.append(color)
                    run.append(prop)
                    text = OxmlElement("w:t")
                    text.text = chunk
                    run.append(text)
                    link.append(run)
                    p._p.append(link)
                else:
                    p.add_run(chunk)
    doc.save(dest)


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
