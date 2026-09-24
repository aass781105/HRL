"""Render the supplied PDF and DOCX references for visual inspection."""

from __future__ import annotations

import os
from pathlib import Path
from zipfile import ZipFile

from PySide6.QtCore import QSize
from PySide6.QtGui import QGuiApplication
from PySide6.QtPdf import QPdfDocument
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "_references"
PAPER = ROOT / "CIIE" / "reference_paper" / (
    "Large-Scale_Dynamic_Scheduling_for_Flexible_Job-Shop_With_Random_Arrivals_"
    "of_New_Jobs_by_Hierarchical_Reinforcement_Learning.pdf"
)
DOCX = ROOT / "CIIE" / "參考" / "CIIE 2025_Full Paper_陳則尉_1103.docx"


def render_pdf(pdf_path: Path, stem: str, pages: list[int] | None = None) -> None:
    doc = QPdfDocument()
    doc.load(str(pdf_path))
    if doc.status() != QPdfDocument.Status.Ready:
        raise RuntimeError(f"Could not load {pdf_path}: {doc.error()}")
    pages = pages or list(range(doc.pageCount()))
    for page_index in pages:
        size = doc.pagePointSize(page_index)
        scale = 2.25
        image = doc.render(
            page_index,
            QSize(round(size.width() * scale), round(size.height() * scale)),
        )
        target = OUT / f"{stem}_page_{page_index + 1}.png"
        if image.isNull() or not image.save(str(target)):
            raise RuntimeError(f"Could not render page {page_index + 1} of {pdf_path}")
        with Image.open(target) as rendered:
            rgba = rendered.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            white.alpha_composite(rgba)
            white.convert("RGB").save(target)
        print(target)


def extract_docx_figures() -> None:
    with ZipFile(DOCX) as archive:
        media = sorted(
            name for name in archive.namelist() if name.startswith("word/media/")
        )
        for name in media:
            target = OUT / Path(name).name
            target.write_bytes(archive.read(name))
            try:
                with Image.open(target) as figure:
                    png = target.with_suffix(".png")
                    figure.load()
                    figure.save(png)
                    print(png)
            except Exception as exc:
                print(f"Extracted {target}; PNG conversion unavailable: {exc}")


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    OUT.mkdir(parents=True, exist_ok=True)
    app = QGuiApplication([])
    render_pdf(PAPER, "hrl_paper", [3, 4, 5])
    extract_docx_figures()
    del app


if __name__ == "__main__":
    main()
