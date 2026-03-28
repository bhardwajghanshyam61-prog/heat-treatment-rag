"""
PDF parser using Docling to extract text, table, and image chunks
with accurate page-level metadata.

Docling is chosen because it:
  - Handles scanned PDFs via embedded OCR
  - Produces structured table objects (not just raw text)
  - Preserves layout reading order
  - Extracts embedded images with bounding-box metadata

Each returned chunk has the shape:
  {
    "filename": str,
    "page": int,
    "chunk_type": "text" | "table" | "image",
    "content": str,            # plain text or markdown table; None for images
    "image_bytes": bytes,      # only present for image chunks before VLM step
  }
"""

from __future__ import annotations

import io
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class PDFParser:
    """
    Wraps Docling's document conversion pipeline.

    Falls back to PyMuPDF for image extraction if Docling's image
    extraction is unavailable in the installed build.
    """

    def __init__(self) -> None:
        self._docling_available = self._check_docling()
        if not self._docling_available:
            logger.warning(
                "Docling not available — falling back to PyMuPDF parser. "
                "Install docling for better table extraction."
            )

    # ── Availability checks ───────────────────────────────────────────────────

    @staticmethod
    def _check_docling() -> bool:
        try:
            import docling  # noqa: F401
            return True
        except ImportError:
            return False

    # ── Public API ────────────────────────────────────────────────────────────

    def parse(self, pdf_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Parse *pdf_bytes* and return a flat list of typed chunks.

        Parameters
        ----------
        pdf_bytes : bytes  Raw PDF content.
        filename  : str    Used to populate chunk metadata.
        """
        if self._docling_available:
            return self._parse_with_docling(pdf_bytes, filename)
        return self._parse_with_pymupdf(pdf_bytes, filename)

    # ── Docling path ──────────────────────────────────────────────────────────

    def _parse_with_docling(self, pdf_bytes: bytes, filename: str) -> List[Dict]:
        from docling.document_converter import DocumentConverter
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.backend.pypdfium2_backend import PyPdfium2DocumentBackend
        import tempfile, os

        # Docling expects a file path; write bytes to a temp file
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        chunks: List[Dict] = []
        try:
            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = True
            pipeline_options.do_table_structure = True
            pipeline_options.images_scale = 2.0
            pipeline_options.generate_page_images = False
            pipeline_options.generate_picture_images = True

            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: pipeline_options,
                }
            )
            result = converter.convert(tmp_path)
            doc = result.document

            # ── Text chunks ──────────────────────────────────────────────────
            for item, level in doc.iterate_items():
                try:
                    from docling.datamodel.document import TextItem, SectionHeaderItem
                    if isinstance(item, (TextItem, SectionHeaderItem)):
                        text = item.text.strip()
                        if len(text) > 30:  # skip trivially short fragments
                            page_no = item.prov[0].page_no if item.prov else 0
                            chunks.append({
                                "filename": filename,
                                "page": page_no,
                                "chunk_type": "text",
                                "content": text,
                            })
                except Exception:
                    pass

            # ── Table chunks ─────────────────────────────────────────────────
            for table in doc.tables:
                md = table.export_to_markdown()
                page_no = table.prov[0].page_no if table.prov else 0
                chunks.append({
                    "filename": filename,
                    "page": page_no,
                    "chunk_type": "table",
                    "content": md,
                })

            # ── Image chunks ─────────────────────────────────────────────────
            for pic in doc.pictures:
                try:
                    img_bytes = pic.image.pil_image
                    if img_bytes is not None:
                        buf = io.BytesIO()
                        img_bytes.save(buf, format="PNG")
                        page_no = pic.prov[0].page_no if pic.prov else 0
                        chunks.append({
                            "filename": filename,
                            "page": page_no,
                            "chunk_type": "image",
                            "content": "",       # filled by VLM later
                            "image_bytes": buf.getvalue(),
                        })
                except Exception as exc:
                    logger.warning("Skipping image due to extraction error: %s", exc)

        finally:
            os.unlink(tmp_path)

        return chunks

    # ── PyMuPDF fallback ──────────────────────────────────────────────────────

    def _parse_with_pymupdf(self, pdf_bytes: bytes, filename: str) -> List[Dict]:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        chunks: List[Dict] = []

        for page_idx, page in enumerate(doc):
            page_no = page_idx + 1

            # ── Text ─────────────────────────────────────────────────────────
            text = page.get_text("text").strip()
            if text:
                # Split into ~500-char paragraphs
                paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
                for para in paragraphs:
                    chunks.append({
                        "filename": filename,
                        "page": page_no,
                        "chunk_type": "text",
                        "content": para,
                    })

            # ── Images ───────────────────────────────────────────────────────
            image_list = page.get_images(full=True)
            for img_info in image_list:
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    img_bytes = base_image["image"]
                    if len(img_bytes) > 5000:  # skip tiny decorative images
                        chunks.append({
                            "filename": filename,
                            "page": page_no,
                            "chunk_type": "image",
                            "content": "",
                            "image_bytes": img_bytes,
                        })
                except Exception as exc:
                    logger.warning("Could not extract image xref=%s: %s", xref, exc)

        doc.close()
        return chunks