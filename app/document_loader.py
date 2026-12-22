import json
import re
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split_docs(path: str):
    """v1 (baseline tutor): semua .txt/.md di folder, chunk 500/50."""
    p = Path(path)
    files = sorted(list(p.glob("*.txt")) + list(p.glob("*.md"))) if p.is_dir() else [p]

    documents = []
    for f in files:
        docs = TextLoader(str(f), encoding="utf-8").load()
        for d in docs:
            d.metadata["source"] = f.stem
        documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)


BOOK_TITLES = {
    "01_dune": ("Dune", 1965),
    "02_dune_messiah": ("Dune Messiah", 1969),
    "03_children_of_dune": ("Children of Dune", 1976),
    "04_god_emperor_of_dune": ("God Emperor of Dune", 1981),
    "05_heretics_of_dune": ("Heretics of Dune", 1984),
    "06_chapterhouse_dune": ("Chapterhouse: Dune", 1985),
}

PART_RE = re.compile(r"^(Book (?:1|One|Two|Three) [A-Z'][A-Z' ]+?)\s(?=[A-Z][a-z])")
APPENDIX_RE = re.compile(
    r"^(Appendix [IVX]+: (?:The Ecology of Dune|The Religion of Dune|"
    r"Report on Bene Gesserit Motives and Purposes|The Almanak en-Ashraf))"
)
GLOSSARY_START = "Terminology of the Imperium"
GLOSSARY_ENTRY_RE = re.compile(r"^[A-Z][A-Z0-9'\-]+(?:[ ,\-][A-Z0-9'\-()]+)*(?: \([^)]*\))?:")
COVER_JUNK_RE = re.compile(r"BERKLEY|ISBN|\$\d|CANADA\)|Bestselling|Berkley Books", re.I)


def split_sections(lines: list[str], first_section: str = ""):
    """Bagi novel menjadi (bagian, jenis, baris): Book One/Two/Three, Appendix, glosarium."""
    section, kind, buf = first_section, "novel", []
    out = []
    for line in lines:
        part = PART_RE.match(line)
        appendix = APPENDIX_RE.match(line)
        if line.startswith(GLOSSARY_START):
            out.append((section, kind, buf))
            section, kind, buf = "Terminology of the Imperium (glosarium)", "glossary", []
        elif appendix:
            out.append((section, kind, buf))
            section, kind, buf = appendix.group(1).strip(), "appendix", [line]
        elif part and kind == "novel":
            out.append((section, kind, buf))
            section, buf = part.group(1).title(), [line]
        else:
            buf.append(line)
    out.append((section, kind, buf))
    return [s for s in out if s[2]]


def split_glossary(lines: list[str]) -> list[str]:
    entries, cur = [], []
    for line in lines:
        if GLOSSARY_ENTRY_RE.match(line) and cur:
            entries.append(" ".join(cur))
            cur = []
        cur.append(line)
    if cur:
        entries.append(" ".join(cur))
    return entries


def read_novel_lines(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    head = [line for line in lines[:40] if line and not COVER_JUNK_RE.search(line)]
    return head + [line for line in lines[40:] if line]


def load_dune_chunks(path: str = "data/dune", chunk_size: int = 1200, chunk_overlap: int = 200):
    """v2 (UAS): chunk sadar struktur dengan header [Buku > Bagian]; 1 entri glosarium = 1 chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )
    chunks = []
    for f in sorted(Path(path).glob("*.txt")):
        title, year = BOOK_TITLES.get(f.stem, (f.stem, None))
        first = "Book One Dune" if f.stem == "01_dune" else ""
        for section, kind, buf in split_sections(read_novel_lines(f), first):
            meta = {"source": f.stem, "book": title, "year": year, "section": section, "kind": kind}
            if kind == "glossary":
                for entry in split_glossary(buf):
                    term = entry.split(":", 1)[0].strip()
                    chunks.append(Document(f"[{title} > Glosarium: {term}]\n{entry}", metadata={**meta, "term": term}))
                continue
            label = f"{title} > {section}" if section else title
            for piece in splitter.split_text("\n".join(buf)):
                chunks.append(Document(f"[{label}]\n{piece}", metadata=dict(meta)))
    return chunks


def load_wiki_chunks(path: str = "data/processed/wiki.jsonl"):
    p = Path(path)
    if not p.exists():
        return []
    records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Document(r["text"], metadata=r["metadata"]) for r in records]
