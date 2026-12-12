"""Export docs/TECHNICAL_REPORT.md (with evaluation figures) to docs/TECHNICAL_REPORT.pdf."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MD_PATH = PROJECT_ROOT / "docs" / "TECHNICAL_REPORT.md"
PDF_PATH = PROJECT_ROOT / "docs" / "TECHNICAL_REPORT.pdf"


def _clean_latin1(text: str) -> str:
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u00d7": "x",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2192": "->",
        "\u00a7": "Sec.",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


class ReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 116, 139)
            self.cell(0, 6, "CampusAssist AI -- Technical Report (VIDHYA 2026-2027)", align="R")
            self.ln(7)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def main() -> int:
    raw = MD_PATH.read_text(encoding="utf-8")
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    in_code = False
    for line in raw.splitlines():
        clean = _clean_latin1(line.rstrip())
        # Strip markdown link syntax [label](file:///...) -> label
        clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
        clean = clean.replace("$$", "")

        if clean.startswith("```"):
            in_code = not in_code
            continue

        if in_code:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Courier", "", 8.5)
            pdf.set_text_color(30, 41, 59)
            if clean.strip():
                pdf.multi_cell(pdf.epw, 4.5, clean)
            else:
                pdf.ln(2)
            continue

        if clean.startswith("# "):
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 17)
            pdf.set_text_color(31, 78, 121)
            pdf.multi_cell(pdf.epw, 9, clean[2:])
            pdf.ln(2)
        elif clean.startswith("## "):
            pdf.ln(3)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(31, 78, 121)
            pdf.multi_cell(pdf.epw, 7, clean[3:])
            pdf.ln(1)
        elif clean.startswith("### "):
            pdf.ln(1.5)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_text_color(46, 117, 182)
            pdf.multi_cell(pdf.epw, 6, clean[4:])
        elif clean.strip() == "---":
            pdf.ln(2)
        else:
            plain = clean.replace("**", "").replace("`", "")
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(15, 23, 42)
            if plain.strip():
                pdf.multi_cell(pdf.epw, 5.2, plain)
            else:
                pdf.ln(2.5)

    # Append key figures if available
    figures = [
        PROJECT_ROOT / "results" / "figures" / "model_comparison.png",
        PROJECT_ROOT / "results" / "figures" / "category_accuracy.png",
        PROJECT_ROOT / "results" / "figures" / "latency_comparison.png",
    ]
    existing_figs = [f for f in figures if f.exists()]
    if existing_figs:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(31, 78, 121)
        pdf.cell(0, 8, "Appendix A: Evaluation Figures", ln=True)
        pdf.ln(2)
        for fig in existing_figs:
            pdf.set_font("Helvetica", "I", 9)
            pdf.set_text_color(51, 65, 85)
            pdf.cell(0, 6, fig.name, ln=True)
            pdf.image(str(fig), w=165)
            pdf.ln(4)

    screenshots = sorted((PROJECT_ROOT / "screenshots").glob("*.png"))
    if screenshots:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(31, 78, 121)
        pdf.cell(0, 8, "Appendix B: Live Application Screenshots", ln=True)
        pdf.ln(2)
        for idx, shot in enumerate(screenshots):
            if idx > 0 and idx % 2 == 0:
                pdf.add_page()
            pdf.set_font("Helvetica", "I", 9)
            pdf.set_text_color(51, 65, 85)
            pdf.cell(0, 6, shot.name, ln=True)
            pdf.image(str(shot), w=165)
            pdf.ln(4)

    pdf.output(str(PDF_PATH))
    print(f"Exported PDF technical report: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
