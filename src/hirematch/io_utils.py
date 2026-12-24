"""Safe text extraction utilities for uploaded or local resume/JD files."""

from __future__ import annotations

from pathlib import Path


def read_document_text(path: Path) -> str:
    """Read plain text from .txt, .md, and (when optional deps exist) .pdf or .docx."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".text", ".rst"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PDF support requires optional package 'pypdf'. "
                "Install it with `pip install pypdf` or upload a .txt/.md file."
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()

    if suffix == ".docx":
        try:
            import docx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "DOCX support requires optional package 'python-docx'. "
                "Install it with `pip install python-docx` or upload a .txt/.md file."
            ) from exc
        document = docx.Document(str(path))
        return "\n".join(p.text for p in document.paragraphs).strip()

    # Fallback attempt as UTF-8 text for extensionless files.
    return path.read_text(encoding="utf-8", errors="replace")


def read_uploaded_bytes(filename: str, content: bytes) -> str:
    """Decode uploaded bytes from the web UI safely."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        import io
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PDF upload requires optional package 'pypdf'. "
                "Please paste text or upload a .txt/.md file."
            ) from exc
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()

    if suffix == ".docx":
        import io
        try:
            import docx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "DOCX upload requires optional package 'python-docx'. "
                "Please paste text or upload a .txt/.md file."
            ) from exc
        document = docx.Document(io.BytesIO(content))
        return "\n".join(p.text for p in document.paragraphs).strip()

    return content.decode("utf-8", errors="replace")
