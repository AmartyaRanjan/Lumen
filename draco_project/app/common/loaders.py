"""Turn the files in docs/ into plain text. Identical files (by content hash) are ingested once."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LoadedDoc:
    document_id: str  # stable: slug of the file name
    source: str  # file name shown in citations
    text: str
    sha256: str
    duplicates: list[str]  # other files with identical content, skipped


def _pdf(p: Path) -> str:
    import pypdf
    return "\n\n".join(f"[page {i}]\n{(pg.extract_text() or '').strip()}" for i, pg in enumerate(pypdf.PdfReader(str(p)).pages, 1))


def _docx(p: Path) -> str:
    import docx
    d = docx.Document(str(p))
    parts = [para.text for para in d.paragraphs if para.text.strip()]
    for t in d.tables:  # tables carry real content in these reports
        for row in t.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


_READERS = {".pdf": _pdf, ".docx": _docx, ".md": lambda p: p.read_text(errors="replace"), ".txt": lambda p: p.read_text(errors="replace")}


def slug(name: str) -> str:
    stem = Path(name).stem.lower()
    return "".join(c if c.isalnum() else "-" for c in stem).strip("-")


TRANSCRIPTS = Path(__file__).resolve().parents[1] / "data" / "transcripts"


def _read(p: Path) -> str:
    """A hand-checked transcript named <file stem>.md replaces the file's own text (used where extraction loses content)."""
    t = TRANSCRIPTS / f"{p.stem}.md"
    return t.read_text() if t.exists() else _READERS[p.suffix.lower()](p)


def load_dir(folder: Path) -> list[LoadedDoc]:
    seen: dict[str, LoadedDoc] = {}
    for p in sorted(folder.iterdir(), key=lambda x: (len(x.name), x.name)):  # shortest name wins as canonical
        if not p.is_file() or p.suffix.lower() not in _READERS:
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen:
            seen[digest].duplicates.append(p.name)
            continue
        seen[digest] = LoadedDoc(slug(p.name), p.name, _read(p), digest, [])
    return list(seen.values())
