"""Ambil artikel Dune Wiki (Fandom) lewat MediaWiki Action API.

Cara kerja:
 1. Mulai dari judul inti di config/wiki_seeds.txt
 2. Ambil semua tautan dari artikel inti; artikel yang paling sering ditautkan
    ikut diambil (sampai --max-pages)
 3. Isi artikel (wikitext) + kategori diambil 50 judul per request, dengan jeda
 4. Artikel yang kategorinya hanya Expanded Universe / film / game dibuang

    python scripts/fetch_wiki.py --max-pages 400
Hasil: data/raw/wiki/pages.jsonl (lisensi CC BY-SA, simpan atribusi URL)
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://dune.fandom.com/api.php"
HEADERS = {"User-Agent": "ArrakisRAG-student-project/1.0 (educational, low volume)"}
DELAY = 1.0

# kategori yang menandakan non-kanon Frank Herbert (Expanded Universe, adaptasi)
NONCANON = re.compile(
    r"expanded|legends of dune|prelude to dune|heroes of dune|great schools|caladan trilogy|"
    r"hunters of dune|sandworms of dune|paul of dune|winds of dune|sisterhood of dune|"
    r"mentats of dune|navigators of dune|film|movie|game|lynch|villeneuve|miniseries|"
    r"television|encyclopedia|comic|graphic novel|prophecy|board game|dune: part|dune \(2021|"
    r"brian herbert|kevin j\. anderson|house trilogy|schools of dune",
    re.I,
)
CANON = re.compile(r"frank herbert|dune \(novel\)|dune messiah|children of dune|god emperor|"
                   r"heretics of dune|chapterhouse", re.I)


def api(params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    for attempt in range(4):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            time.sleep(DELAY)
            return r.json()
        except Exception as e:
            print(f"  ! {e} -> ulang", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("API gagal 4x berturut-turut")


def batched(xs, n=50):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def get_links(titles):
    counter = Counter()
    for batch in batched(titles):
        params = {"action": "query", "prop": "links", "titles": "|".join(batch),
                  "plnamespace": 0, "pllimit": "max", "redirects": 1}
        while True:
            data = api(params)
            for p in data.get("query", {}).get("pages", []):
                for l in p.get("links", []):
                    counter[l["title"]] += 1
            if "continue" not in data:
                break
            params.update(data["continue"])
    return counter


def get_pages(titles):
    pages = {}
    for batch in batched(titles):
        params = {"action": "query", "prop": "revisions|categories", "titles": "|".join(batch),
                  "rvprop": "content|ids|timestamp", "rvslots": "main", "cllimit": "max",
                  "redirects": 1}
        while True:
            data = api(params)
            q = data.get("query", {})
            for p in q.get("pages", []):
                if p.get("missing"):
                    continue
                entry = pages.setdefault(p["title"], {"title": p["title"], "pageid": p.get("pageid"),
                                                      "categories": [], "wikitext": ""})
                entry["categories"] += [c["title"].replace("Category:", "") for c in p.get("categories", [])]
                if p.get("revisions"):
                    rev = p["revisions"][0]
                    entry["wikitext"] = rev["slots"]["main"]["content"]
                    entry["revid"] = rev.get("revid")
                    entry["timestamp"] = rev.get("timestamp")
            for rd in q.get("redirects", []):
                pages.setdefault("__redirects__", {}).setdefault(rd["to"], []).append(rd["from"])
            if "continue" not in data:
                break
            params.update(data["continue"])
        print(f"  {len(pages)} halaman terkumpul")
    return pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=400)
    args = ap.parse_args()

    seeds = [l.strip() for l in (ROOT / "config" / "wiki_seeds.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    print(f"1) Tautan dari {len(seeds)} artikel inti ...")
    links = get_links(seeds)
    extra = [t for t, _ in links.most_common() if t not in seeds]
    titles = seeds + extra[: max(0, args.max_pages - len(seeds))]
    print(f"   {len(links)} judul tertaut, diambil {len(titles)} judul")

    print("2) Mengambil isi artikel ...")
    pages = get_pages(titles)
    redirects = pages.pop("__redirects__", {})

    out_dir = ROOT / "data" / "raw" / "wiki"
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = dropped = 0
    with (out_dir / "pages.jsonl").open("w", encoding="utf-8") as f:
        for p in pages.values():
            wt = p.get("wikitext", "")
            if not wt or wt.lower().startswith("#redirect") or "{{disambig" in wt.lower():
                continue
            if re.search(r"/|\b(miniseries|video game|film\)|screen adaptations?|television)", p["title"], re.I):
                dropped += 1
                continue
            cats = " | ".join(p["categories"])
            if NONCANON.search(cats) and not CANON.search(cats):
                dropped += 1
                continue
            p["aliases"] = redirects.get(p["title"], [])
            p["url"] = "https://dune.fandom.com/wiki/" + p["title"].replace(" ", "_")
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            kept += 1
    print(f"\nSelesai: {kept} artikel disimpan, {dropped} dibuang (non-kanon) -> {out_dir / 'pages.jsonl'}")


if __name__ == "__main__":
    main()
