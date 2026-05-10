from dataclasses import dataclass
from pathlib import Path

import pymupdf

# 144 DPI is the ColPali sweet spot (and good enough for thumbnails);
# 72 loses small text, 300 wastes disk.
_RENDER_DPI = 144


@dataclass
class PDFPage:
    index: int
    text: str
    png_bytes: bytes


def extract_pages(pdf_path: str | Path) -> list[PDFPage]:
    doc = pymupdf.open(str(pdf_path))
    pages: list[PDFPage] = []
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            pix = page.get_pixmap(dpi=_RENDER_DPI)
            png = pix.tobytes("png")
            pages.append(PDFPage(index=i, text=text, png_bytes=png))
    finally:
        doc.close()
    return pages
