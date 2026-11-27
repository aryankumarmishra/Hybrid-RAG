import csv
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import PurePath

from docx import Document
from pypdf import PdfReader

EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx", ".csv"}


class InvalidDocument(ValueError):
    """A file cannot be indexed."""


@dataclass(frozen=True, slots=True)
class Passage:
    text: str
    page: int | None = None
    section: str | None = None


def validate_name(name: str) -> str:
    name = unicodedata.normalize("NFKC", name)
    if any(c in name for c in ("/", "\\", "\x00")) or not 1 <= len(name) <= 180:
        raise InvalidDocument("Use a plain filename of at most 180 characters.")
    if any(unicodedata.category(c).startswith("C") for c in name):
        raise InvalidDocument("Filename contains an unsupported character.")
    if PurePath(name).suffix.lower() not in EXTENSIONS:
        raise InvalidDocument("Choose a PDF, TXT, Markdown, DOCX or CSV file.")
    return name


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if c in "\n\t" or not unicodedata.category(c).startswith("C"))
    return re.sub(r"\s+", " ", text).strip()


def markdown(text: str) -> list[Passage]:
    passages: list[Passage] = []
    section, lines = None, []
    for line in text.splitlines():
        heading = re.match(r"^#{1,6}\s+(.+)", line)
        if heading:
            passages.append(Passage(" ".join(lines), section=section))
            section, lines = heading[1].strip(), []
        else:
            lines.append(line)
    passages.append(Passage(" ".join(lines), section=section))
    return passages


def csv_passages(text: str) -> list[Passage]:
    reader = csv.DictReader(io.StringIO(text), strict=True)
    if (
        not reader.fieldnames
        or len(reader.fieldnames) > 100
        or len(set(reader.fieldnames)) != len(reader.fieldnames)
    ):
        raise InvalidDocument("CSV requires distinct column names and no more than 100 columns.")
    passages = []
    for i, row in enumerate(reader, 1):
        if None in row:
            raise InvalidDocument("CSV rows contain more fields than the header.")
        passages.append(Passage(" | ".join(f"{k}: {v}" for k, v in row.items() if v), section=f"Row {i}"))
    return passages


def parse(name: str, raw: bytes, max_chars: int) -> list[Passage]:
    ext = PurePath(validate_name(name)).suffix.lower()
    try:
        if ext == ".pdf":
            if not raw.startswith(b"%PDF-"):
                raise InvalidDocument("File is missing its PDF header.")
            pdf = PdfReader(io.BytesIO(raw), strict=True)
            if pdf.is_encrypted or len(pdf.pages) > 100:
                raise InvalidDocument("Use an unencrypted PDF with at most 100 pages.")
            passages = []
            total = 0
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                total += len(text)
                if total > max_chars:
                    raise InvalidDocument("Extracted text exceeds the configured limit.")
                passages.append(Passage(text, page=i))
        elif ext == ".docx":
            with zipfile.ZipFile(io.BytesIO(raw)) as package:
                members = package.infolist()
                if len(members) > 1000 or sum(member.file_size for member in members) > 24 * 1024 * 1024:
                    raise InvalidDocument("DOCX expanded size exceeds the configured limit.")
                if "word/document.xml" not in package.namelist():
                    raise InvalidDocument("File is missing the DOCX document body.")
            doc = Document(io.BytesIO(raw))
            passages = [Passage(p.text) for p in doc.paragraphs]
            for i, table in enumerate(doc.tables, 1):
                passages.extend(
                    Passage(" | ".join(c.text for c in row.cells), section=f"Table {i}") for row in table.rows
                )
        else:
            text = raw.decode("utf-8-sig")
            if "\x00" in text or len(text) > max_chars:
                raise InvalidDocument("Use a UTF-8 text file within the configured limit.")
            if ext == ".csv":
                passages = csv_passages(text)
            elif ext in {".md", ".markdown"}:
                passages = markdown(text)
            else:
                passages = [Passage(text)]
    except InvalidDocument:
        raise
    except Exception:
        raise InvalidDocument("The document could not be parsed as its declared format.") from None

    cleaned = [Passage(clean(p.text), p.page, clean(p.section) if p.section else None) for p in passages]
    cleaned = [p for p in cleaned if p.text]
    if not cleaned:
        raise InvalidDocument("No searchable text was found. Scanned PDFs require OCR before upload.")
    if sum(len(p.text) for p in cleaned) > max_chars:
        raise InvalidDocument("Extracted text exceeds the configured limit.")
    return cleaned


def chunk(passages: list[Passage], size: int, overlap: int) -> list[Passage]:
    if not 0 <= overlap < size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")
    chunks = []
    for passage in passages:
        words = passage.text.split()
        for start in range(0, len(words), size - overlap):
            chunks.append(Passage(" ".join(words[start : start + size]), passage.page, passage.section))
            if start + size >= len(words):
                break
    return chunks
