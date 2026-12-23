"""Build Results/manuscript.pdf from Notes/manuscript.md using mistune and PyMuPDF."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import mistune

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT_MD = ROOT / "Notes" / "manuscript.md"
OUT_PDF = ROOT / "Results" / "manuscript.pdf"
PROVENANCE_JSON = ROOT / "Results" / "provenance.json"


def _latex_to_html_math(expr: str) -> str:
    """Convert LaTeX math expressions to clean Unicode/HTML typography."""
    s = expr.strip()
    replacements = [
        (r"\mathbb{E}", "E"),
        (r"\hat{H}_{\text{MLE}}", "<i>H&#770;</i><sub>MLE</sub>"),
        (r"\hat{H}", "<i>H&#770;</i>"),
        (r"\hat{C}", "<i>C&#770;</i>"),
        (r"\hat{p}_i", "<i>p&#770;</i><sub><i>i</i></sub>"),
        (r"\text{MLE}", "MLE"),
        (r"\text{Multinomial}", "Multinomial"),
        (r"\text{legal}", "legal"),
        (r"\text{norm}", "norm"),
        (r"\text{eff}", "eff"),
        (r"\text{obs}", "obs"),
        (r"\text{other}", "other"),
        (r"\text{grouped}", "grouped"),
        (r"\text{split}", "split"),
        (r"\text{FEN}", "FEN"),
        (r"\text{cp}", "cp"),
        (r"\text{eval}", "eval"),
        (r"\text{ply\_bin}", "ply_bin"),
        (r"\text{J K}^{-1}", "J K<sup>&minus;1</sup>"),
        (r"\sum_{i=1}^{K}", "&Sigma;<sub><i>i</i>=1..<i>K</i></sub>"),
        (r"\sum_{n_i > 0}", "&Sigma;<sub><i>n</i><sub><i>i</i></sub>&gt;0</sub>"),
        (r"\sum_i", "&Sigma;<sub><i>i</i></sub>"),
        (r"\sum", "&Sigma;"),
        (r"\lim_{p \to 0^+}", "lim<sub><i>p</i>&rarr;0<sup>+</sup></sub>"),
        (r"\log_2", "log<sub>2</sub>"),
        (r"\ln", "ln"),
        (r"\le", "&le;"),
        (r"\ge", "&ge;"),
        (r"\to", "&rarr;"),
        (r"\in", "&isin;"),
        (r"\sim", "~"),
        (r"\mid", "|"),
        (r"\min", "min"),
        (r"\dots", "..."),
        (r"\Omega", "&Omega;"),
        (r"\gamma", "&gamma;"),
        (r"\beta", "&beta;"),
        (r"\alpha", "&alpha;"),
        (r"\sigma", "&sigma;"),
        (r"\%", "%"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\times", "&times;"),
        (r"\Delta", "&Delta;"),
        (r"\tilde{H}", "<i>H&#771;</i>"),
        (r"\,", " "),
        (r"\left", ""),
        (r"\right", ""),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
    s = re.sub(r"([A-Za-z0-9;&])_\{([^}]+)\}", r"\1<sub>\2</sub>", s)
    s = re.sub(r"([A-Za-z0-9;&])_([A-Za-z0-9])", r"\1<sub>\2</sub>", s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)
    return s


def _strip_math_delimiters(text: str) -> str:
    text = re.sub(
        r"\$\$(.+?)\$\$",
        lambda m: f"<div class='eq'>{_latex_to_html_math(m.group(1))}</div>",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\$([^$\n]+?)\$",
        lambda m: f"<i>{_latex_to_html_math(m.group(1))}</i>",
        text,
    )
    return text


def _build_css() -> str:
    return """
    @page {
        size: letter;
        margin: 0.72in 0.72in 0.76in 0.72in;
    }
    body {
        font-family: Georgia, serif;
        font-size: 10.7pt;
        line-height: 1.50;
        color: #111111;
    }
    h1 {
        font-size: 19pt;
        margin: 0 0 10pt 0;
        color: #000000;
        line-height: 1.25;
        page-break-after: avoid;
    }
    h2 {
        font-size: 13.5pt;
        margin: 16pt 0 7pt 0;
        color: #000000;
        border-bottom: 1px solid #333333;
        padding-bottom: 3pt;
        page-break-after: avoid;
    }
    h3 {
        font-size: 11.5pt;
        margin: 12pt 0 5pt 0;
        color: #111111;
        page-break-after: avoid;
    }
    p {
        margin: 0 0 9pt 0;
        text-align: justify;
    }
    .eq {
        font-family: 'Courier New', monospace;
        font-size: 9.8pt;
        background: transparent;
        border: 1px solid #444444;
        padding: 7pt 10pt;
        margin: 10pt 0 12pt 0;
        text-align: center;
    }
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 12pt 0 14pt 0;
        font-size: 9.2pt;
    }
    th, td {
        border: 1px solid #444444;
        padding: 5pt 7pt;
        text-align: left;
        background: transparent;
    }
    th {
        border-bottom: 2px solid #000000;
        font-weight: bold;
    }
    img {
        max-width: 100%;
        height: auto;
        margin: 8pt 0;
    }
    .caption {
        font-size: 8.5pt;
        color: #333333;
        margin: 2pt 0 10pt 0;
        font-style: italic;
    }
    ul, ol {
        margin: 4pt 0 8pt 18pt;
    }
    li {
        margin-bottom: 3pt;
    }
    """


def main() -> None:
    if not MANUSCRIPT_MD.exists():
        raise FileNotFoundError(f"Missing {MANUSCRIPT_MD}")

    md_text = MANUSCRIPT_MD.read_text(encoding="utf-8")
    md_renderer = mistune.create_markdown(renderer="html", plugins=["table"])
    html_body = md_renderer(md_text)
    html_body = _strip_math_delimiters(html_body)

    # Replace image tags with Story-compatible archive-relative filenames
    fig_dir = (ROOT / "Results" / "figures").resolve()

    def _fix_img(match: re.Match) -> str:
        alt = match.group(1)
        src = match.group(2)
        p = (ROOT / src).resolve() if not Path(src).is_absolute() else Path(src)
        if not p.exists():
            return f"<p><i>[Missing figure: {src}]</i></p>"
        return f"<p style='text-align:center;'><img src='{p.name}' alt='{alt}' style='width:96%;' /></p>"

    html_body = re.sub(r"<img src=\"([^\"]+)\" alt=\"([^\"]*)\"[^>]*>", lambda m: _fix_img(type('M', (), {'group': lambda self, i: m.group(2) if i==1 else m.group(1)})()), html_body)
    html_body = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", lambda m: _fix_img(m), html_body)

    full_html = f"<html><head><meta charset='utf-8'></head><body>{html_body}</body></html>"
    css = _build_css()

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    content_rect = fitz.Rect(52, 54, 560, 736)
    archive = fitz.Archive(str(fig_dir))
    story = fitz.Story(html=full_html, user_css=css, archive=archive)
    writer = fitz.DocumentWriter(str(OUT_PDF))
    def _story_rectfn(rect_num: int, filled: bool):
        mediabox = fitz.Rect(0, 0, 612, 792)
        return mediabox, content_rect, None

    story.write(writer, rectfn=_story_rectfn)
    writer.close()

    # Add subtle page numbers via PyMuPDF
    pdf_doc = fitz.open(str(OUT_PDF))
    total_pages = len(pdf_doc)
    for i, page in enumerate(pdf_doc):
        page.insert_text(
            (510, 772),
            f"Page {i + 1} of {total_pages}",
            fontsize=8.5,
            color=(0.25, 0.25, 0.25),
        )
    tmp_out = OUT_PDF.with_suffix(".tmp.pdf")
    pdf_doc.save(str(tmp_out), garbage=4, deflate=True)
    pdf_doc.close()
    tmp_out.replace(OUT_PDF)
    pdf_size_mb = round(OUT_PDF.stat().st_size / (1024 * 1024), 2)

    provenance = {
        "manuscript_markdown": str(MANUSCRIPT_MD.relative_to(ROOT)),
        "output_pdf": str(OUT_PDF.relative_to(ROOT)),
        "page_count": total_pages,
        "pdf_size_mb": pdf_size_mb,
        "ai_authorship_disclosed": True,
        "stockfish_used": True,
        "stockfish_sources": [
            "Lichess Stockfish Cloud Eval API (multiPv=5, 155 recurring FENs, 79 surviving at N>=100, mean depth 52.1 plies)",
            "Embedded Stockfish [%eval] PGN annotations in independent 2023-01 archive (4,403 games, 249,204 plies)",
        ],
        "unique_data_mb": 160.0,
        "cumulative_downloaded_mb": 420.0,
    }
    PROVENANCE_JSON.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Built {OUT_PDF} ({total_pages} pages, {pdf_size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
