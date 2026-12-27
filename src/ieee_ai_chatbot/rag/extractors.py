"""Document text extraction strategies and registry."""

from __future__ import annotations

import importlib
from pathlib import Path

from bs4 import BeautifulSoup
from pptx import Presentation
from pypdf import PdfReader

from ..core.exceptions import UnsupportedDocumentError
from ..core.interfaces import BaseDocumentExtractor

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".ppt", ".pptx", ".docx", ".doc", ".md", ".html"}
)


def extract_page_text(html: str) -> tuple[str, str]:
    """Strip scripts/styles and return ``(visible_text, title)`` from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = (soup.title.string or "").strip() if soup.title else ""
    text = soup.get_text("\n", strip=True)
    return text, title


class PdfExtractor(BaseDocumentExtractor):
    extensions = frozenset({".pdf"})

    def extract(self, path: Path) -> str:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()


class PptxExtractor(BaseDocumentExtractor):
    extensions = frozenset({".ppt", ".pptx"})

    def extract(self, path: Path) -> str:
        presentation = Presentation(str(path))
        blocks: list[str] = []
        for slide in presentation.slides:
            slide_title = ""
            slide_texts: list[str] = []
            for shape in slide.shapes:
                text = getattr(shape, "text", "")
                if not text:
                    continue
                if hasattr(shape, "has_text_frame") and shape == getattr(slide.shapes, "title", None):
                    slide_title = text
                else:
                    slide_texts.append(text)
            if slide_title:
                blocks.append(f"## {slide_title}\n" + "\n".join(slide_texts))
            elif slide_texts:
                blocks.append("\n".join(slide_texts))
        return "\n\n".join(blocks).strip()


class DocxExtractor(BaseDocumentExtractor):
    extensions = frozenset({".docx"})

    def extract(self, path: Path) -> str:
        docx_module = importlib.import_module("docx")
        document = docx_module.Document(str(path))
        blocks = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        return "\n".join(blocks).strip()


class DocExtractor(BaseDocumentExtractor):
    extensions = frozenset({".doc"})

    def extract(self, path: Path) -> str:
        try:
            from unstructured.partition.auto import partition
        except Exception as error:
            raise RuntimeError("DOC parsing requires unstructured document support.") from error
        elements = partition(filename=str(path))
        blocks = [str(element).strip() for element in elements if str(element).strip()]
        return "\n".join(blocks).strip()


class MarkdownExtractor(BaseDocumentExtractor):
    extensions = frozenset({".md"})

    def extract(self, path: Path) -> str:
        return path.read_text(encoding="utf-8").strip()


class HtmlExtractor(BaseDocumentExtractor):
    extensions = frozenset({".html"})

    def extract(self, path: Path) -> str:
        html = path.read_text(encoding="utf-8")
        text, _ = extract_page_text(html)
        return text.strip()


class ExtractorRegistry:
    """Registry mapping file suffixes to ``BaseDocumentExtractor`` strategies."""

    def __init__(self) -> None:
        self._by_ext: dict[str, BaseDocumentExtractor] = {}

    @classmethod
    def default(cls) -> "ExtractorRegistry":
        registry = cls()
        for extractor in (
            PdfExtractor(),
            PptxExtractor(),
            DocxExtractor(),
            DocExtractor(),
            MarkdownExtractor(),
            HtmlExtractor(),
        ):
            registry.register(extractor)
        return registry

    def register(self, extractor: BaseDocumentExtractor) -> None:
        for ext in extractor.extensions:
            self._by_ext[ext.lower()] = extractor

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset(self._by_ext.keys())

    def extract(self, path: Path) -> str:
        suffix = path.suffix.lower()
        extractor = self._by_ext.get(suffix)
        if extractor is None:
            raise UnsupportedDocumentError(f"Unsupported file extension: {path.suffix}")
        return extractor.extract(path)


_DEFAULT_REGISTRY = ExtractorRegistry.default()


def extract_text_from_file(path: Path) -> str:
    return _DEFAULT_REGISTRY.extract(path)
