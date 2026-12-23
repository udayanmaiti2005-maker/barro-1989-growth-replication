from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src_python"
OUT_DOCX = PROJECT_ROOT / "outputs" / "Barro_Replication_Code_Appendix.docx"

SCRIPT_TITLES = {
    "01_build_panel.py": "Phase 1 — Raw Data Ingestion & Panel Construction",
    "02_construct_variables.py": "Phase 2 — Variable Construction & Table 5 Audit",
    "03_replicate_figures.py": "Phase 3 — Replication of Paper Figures (Figs. 1–11)",
    "04_replicate_tables.py": "Phase 4 — Econometric Models (Tables 1–4)",
    "05_validate_and_export.py": "Phase 5 — Validation Scorecard & Comparison Tables",
    "06_presentation_visuals.py": "Phase 6 — Presentation Visualisations",
}


def shade_paragraph(paragraph, fill_hex: str = "F4F6F8") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    pPr.append(shd)


def main() -> None:
    doc = Document()

    # Set compact margins so long Python lines don't wrap prematurely
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)

    # Cover / Title section
    title = doc.add_heading("Barro (1989) Replication — Python Code Appendix", level=0)
    title.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    doc.add_paragraph(
        "Complete Python source code used across all phases of the cross-country "
        "economic growth replication project (NBER Working Paper No. 3120)."
    )

    # Collect all project scripts except this exporter itself
    py_files = sorted(
        p for p in SRC_DIR.glob("*.py") if p.name != Path(__file__).name
    )

    doc.add_heading("Included Scripts", level=2)
    for p in py_files:
        desc = SCRIPT_TITLES.get(p.name, "Project Script")
        doc.add_paragraph(f"{p.name} — {desc}", style="List Bullet")

    # Add each script on a new page
    for p in py_files:
        doc.add_page_break()
        desc = SCRIPT_TITLES.get(p.name, p.stem)
        h = doc.add_heading(f"{p.name}: {desc}", level=1)
        h.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        numbered_code = "\n".join(f"{i:3d} | {line}" for i, line in enumerate(lines, start=1))

        code_para = doc.add_paragraph()
        code_para.paragraph_format.space_before = Pt(4)
        code_para.paragraph_format.space_after = Pt(4)
        code_para.paragraph_format.line_spacing = 1.05
        shade_paragraph(code_para, "F8FAFC")

        run = code_para.add_run(numbered_code)
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved Word code appendix: {OUT_DOCX} ({len(py_files)} scripts)")


if __name__ == "__main__":
    main()