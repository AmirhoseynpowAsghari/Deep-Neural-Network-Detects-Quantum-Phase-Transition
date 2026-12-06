#!/usr/bin/env python
"""Render the Markdown report to PDF (pure Python, no LaTeX needed).

Produces reports/reproduction_report.pdf including the regenerated Figures
1-3. The PDF is a rendering of the *generated* Markdown, so it cannot contain
numbers that are not also in the Markdown artifact.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("Cell", parent=ss["BodyText"], fontSize=6.4,
                          leading=7.6, alignment=TA_LEFT))
    ss.add(ParagraphStyle("H1b", parent=ss["Heading1"], fontSize=17, leading=21,
                          spaceAfter=10))
    ss.add(ParagraphStyle("H2b", parent=ss["Heading2"], fontSize=13, leading=16,
                          spaceBefore=12, spaceAfter=6))
    ss.add(ParagraphStyle("H3b", parent=ss["Heading3"], fontSize=10.5,
                          leading=13, spaceBefore=8, spaceAfter=4))
    return ss


def _inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    return text


def _table(rows, ss):
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    data = [[Paragraph(_inline(c.strip()), ss["Cell"]) for c in r] for r in rows]
    width = 180 * mm
    t = Table(data, colWidths=[width / ncol] * ncol, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef4")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    return t


def build(md_path: Path, out_path: Path, figures=()):
    ss = _styles()
    story = [Paragraph("Computational reproduction of “Deep Neural Network "
                       "Detects Quantum Phase Transition”", ss["H1b"]),
             Paragraph("S. Arai, M. Ohzeki, K. Tanaka — J. Phys. Soc. Jpn. "
                       "<b>87</b>, 033001 (2018); arXiv:1712.00371", ss["Italic"]),
             Spacer(1, 6 * mm)]
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code = False
    code_buf = []
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            if in_code:
                story.append(Preformatted("\n".join(code_buf),
                                          ss["Code"]))
                story.append(Spacer(1, 2 * mm))
                code_buf, in_code = [], False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and \
                set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c for c in lines[i].strip().strip("|").split("|")]
                if not set("".join(cells).strip()) <= set("-: "):
                    rows.append(cells)
                i += 1
            story.append(_table(rows, ss))
            story.append(Spacer(1, 2.5 * mm))
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            style = {1: "H1b", 2: "H2b", 3: "H3b"}.get(level, "H3b")
            story.append(Paragraph(_inline(text), ss[style]))
        elif line.strip().startswith(("* ", "- ")):
            story.append(Paragraph("• " + _inline(line.strip()[2:]),
                                   ss["BodyText"]))
        elif line.strip() == "":
            story.append(Spacer(1, 1.6 * mm))
        elif line.startswith(">"):
            story.append(Paragraph(_inline(line.lstrip("> ")),
                                   ss["BodyText"]))
        else:
            story.append(Paragraph(_inline(line), ss["BodyText"]))
        i += 1

    for fig, caption in figures:
        p = ROOT / fig
        if p.exists():
            story.append(PageBreak())
            story.append(Paragraph(caption, ss["H3b"]))
            from reportlab.lib.utils import ImageReader
            iw, ih = ImageReader(str(p)).getSize()
            w = min(165 * mm, iw)
            story.append(Image(str(p), width=w, height=w * ih / iw))

    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                            leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            title="Reproduction report", author="Arena agent")
    doc.build(story)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    md = ROOT / "reports" / "reproduction_report.md"
    if not md.exists():
        sys.exit("run scripts/build_final_report.py first")
    build(md, ROOT / "reports" / "reproduction_report.pdf", figures=[
        ("figures/figure_01_weight_heatmap.png",
         "Figure 1 (regenerated). Hidden-to-output weight matrix W⁽²⁾ after "
         "50 epochs, transposed to 2000 hidden units × 100 classes."),
        ("figures/figure_02_weight_mean.png",
         "Figure 2 (regenerated). Eq. (16) with standard errors over "
         "independent datasets and the Eq. (19) fit."),
        ("figures/figure_03_weight_variance.png",
         "Figure 3 (regenerated). Eq. (17) with standard errors and the "
         "Eq. (19) fit."),
        ("figures/additional_validation/physical_observables.png",
         "Extension. Physical observables of the generated configurations."),
        ("figures/additional_validation/sensitivity.png",
         "Extension. Weight observables across hyperparameter variants."),
        ("figures/additional_validation/sensitivity_gamma_hats.png",
         "Extension. Estimated Γ̂ for every sensitivity variant."),
        ("figures/additional_validation/equilibrium_comparison.png",
         "Extension. Weight observables versus Monte Carlo chain length."),
        ("figures/additional_validation/morphology_study.png",
         "Diagnostic. Adjacent-class coherence, W_mean and W_var for five "
         "network/input variants on the same dataset: tests of the "
         "input-leakage and initialisation hypotheses."),
        ("figures/additional_validation/paradigm_comparison.png",
         "Alternative learning paradigms: binary phase classifier, continuous "
         "Gamma regression, unsupervised autoencoder probing, and a 2-D CNN."),
        ("figures/additional_validation/algorithm_comparison.png",
         "Comparison of seven learners on the same dataset. Smoothness priors "
         "restore the paper-like coherent weight matrix, high-accuracy variants "
         "do not."),
        ("figures/additional_validation/trotter_convergence.png",
         "Extension. Metropolis ⟨m²⟩ versus Trotter number against exact "
         "diagonalization."),
    ])
