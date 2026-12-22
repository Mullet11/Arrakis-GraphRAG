"""
Konversi 6 novel Dune (PDF) menjadi file .txt bersih di data/dune/.

- PDF yang punya lapisan teks diambil langsung dengan pypdfium2.
- PDF hasil scan (Dune Messiah, Children of Dune) di-OCR dengan RapidOCR.
- Pembersihan: buang nomor halaman, header berulang, gabungkan baris yang
  terpotong, perbaiki pemenggalan kata "-\n".

Pakai:
    python scripts/prepare_dune.py "E:\\Semester 5\\Kecerdasan Bisnis\\UAS\\buku"
"""

import re
import sys
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "dune"

BOOKS = {
    "Frank Herbert - Dune 1 - Dune.pdf": "01_dune.txt",
    "Herbert - Dune Messiah.pdf": "02_dune_messiah.txt",
    "Herbert - Children of Dune.pdf": "03_children_of_dune.txt",
    "Frank-Herbert-God-Emperor-of-Dune-1981.pdf": "04_god_emperor_of_dune.txt",
    "frank-herbert-heretics-of-dune-putnam-1984.pdf": "05_heretics_of_dune.txt",
    "Chapterhouse Dune.pdf": "06_chapterhouse_dune.txt",
}

_ocr = None


def ocr_page(page) -> str:
    global _ocr
    if _ocr is None:
        from rapidocr import RapidOCR

        _ocr = RapidOCR()
    img = page.render(scale=200 / 72, grayscale=True).to_pil()
    res = _ocr(img)
    if res is None or res.txts is None:
        return ""
    # urutkan atas->bawah, kiri->kanan
    items = sorted(zip(res.boxes, res.txts), key=lambda b: (round(b[0][0][1] / 15), b[0][0][0]))
    return "\n".join(t for _, t in items)


def page_text(page) -> str:
    tp = page.get_textpage()
    try:
        return tp.get_text_range()
    finally:
        tp.close()


def extract(pdf_path: Path, skip_scanned: bool = False):
    doc = pdfium.PdfDocument(str(pdf_path))
    n = len(doc)
    sample = "".join(page_text(doc[i]) for i in range(min(30, n)))
    scanned = len(sample.strip()) < 500
    if scanned and skip_scanned:
        return [], True
    pages = []
    for i in range(n):
        page = doc[i]
        pages.append(ocr_page(page) if scanned else page_text(page))
        if scanned and (i + 1) % 25 == 0:
            print(f"    OCR {i + 1}/{n} halaman", flush=True)
    return pages, scanned


def clean(pages: list[str]) -> str:
    # baris yang muncul di banyak halaman = header/footer
    first_lines = Counter()
    for p in pages:
        lines = [l.strip() for l in p.splitlines() if l.strip()]
        for l in lines[:2] + lines[-2:]:
            first_lines[l] += 1
    repeated = {l for l, c in first_lines.items() if c >= 5 and len(l) < 60}

    out_lines = []
    for p in pages:
        for line in p.splitlines():
            s = line.strip()
            if not s:
                out_lines.append("")
                continue
            if s in repeated or re.fullmatch(r"[-\s]*\d{1,4}[-\s]*", s):
                continue
            out_lines.append(s)

    text = "\n".join(out_lines)
    text = text.replace("\ufffe", "").replace("\u00ad", "")  # tanda pemenggalan PDF
    text = re.sub(r"^Converted to.*?->MKM<-\s*", "", text)  # cap konversi
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # pemenggalan kata
    text = re.sub(r"(?<![.!?\"'”:])\n(?!\n)", " ", text)    # gabungkan baris terpotong
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def main(src_dir: str, only_text: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pdf_name, txt_name in BOOKS.items():
        src = Path(src_dir) / pdf_name
        dst = OUT_DIR / txt_name
        if dst.exists() and dst.stat().st_size > 10_000:
            print(f"[skip] {txt_name} sudah ada")
            continue
        print(f"[proses] {pdf_name}")
        pages, scanned = extract(src, skip_scanned=only_text)
        if scanned and only_text:
            print("  (scan, dilewati dulu)")
            continue
        text = clean(pages)
        dst.write_text(text, encoding="utf-8")
        print(f"  -> {txt_name}: {len(pages)} halaman, {'OCR' if scanned else 'teks'}, "
              f"{len(text):,} karakter")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else r"E:\Semester 5\Kecerdasan Bisnis\UAS\buku",
         only_text="--only-text" in sys.argv)
