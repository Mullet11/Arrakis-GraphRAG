"""Olah artikel Dune Wiki menjadi (a) chunk teks untuk indeks dan (b) graf pengetahuan.

(a) data/processed/wiki.jsonl
    wikitext -> teks bersih per bagian (heading); bagian non-kanon dibuang
    ("In other media", "Behind the scenes", ...); chunk 1200/200 + header
(b) data/graph/dune_kg.graphml  (NetworkX)
    node  = artikel (tokoh, House, planet, organisasi, istilah) + ringkasan singkat
    edge  = relasi dari infobox (mis. father, mother, spouse, homeworld, affiliation)
            + tautan dari paragraf pembuka (relasi "mentions", bobot rendah)

    python scripts/process_wiki.py
"""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import mwparserfromhell as mw
import networkx as nx
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app import config as C

SKIP_SECTIONS = re.compile(
    r"other media|behind the scenes|appearances|references|notes|sources|external links|"
    r"gallery|trivia|see also|expanded|legends|prelude|film|game|adaptation|television|"
    r"in the .*(series|film|game)|dune encyclopedia|navigation|bibliography|quotes",
    re.I,
)
# parameter infobox yang bukan relasi
SKIP_PARAMS = re.compile(r"image|caption|^name$|quote|imagewidth|size|color|colour|"
                         r"^birth$|^death$|^born$|^died$|tenure|^height|^weight|^eyes|^hair|portrayed|"
                         r"actor|voice|debut|^last$|first|appearance|novel|book|population|^job$|^polfac$", re.I)
FAMILY_KEYS = {"family", "romances", "relatives", "spouse", "children", "parents"}
DATE_RE = re.compile(r"^\d[\d,]* ?(AG|BG|A\.G\.|B\.G\.)$")
REF_RE = re.compile(r"<ref[^>]*?/>|<ref.*?</ref>", re.S)


def clean(text: str) -> str:
    code = mw.parse(text)
    for tag in code.filter_tags(matches=lambda n: str(n.tag).lower() in ("ref", "gallery")):
        try:
            code.remove(tag)
        except ValueError:
            pass
    for t in code.filter_templates(recursive=False):
        try:
            code.remove(t)
        except ValueError:
            pass
    plain = code.strip_code(normalize=True, collapse=True)
    plain = re.sub(r"\[\d+\]", "", plain)
    plain = re.sub(r"\n{3,}", "\n\n", plain)
    return plain.strip()


def link_targets(wikicode) -> list[str]:
    out = []
    for l in wikicode.filter_wikilinks():
        t = str(l.title).split("#")[0].strip()
        if t and ":" not in t:
            out.append(t[0].upper() + t[1:])
    return out


def find_infobox(code):
    for t in code.filter_templates(recursive=False):
        name = str(t.name).strip().lower()
        if "infobox" in name or "character" in name or len([p for p in t.params if p.showkey]) >= 4:
            return t
    return None


ADAPT_TITLE_RE = re.compile(r"/|\b(miniseries|video game|film\)|screen adaptations?|television)", re.I)


def main():
    pages = [json.loads(l) for l in Path("data/raw/wiki/pages.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    # buang halaman adaptasi (film/miniseri/game) & subhalaman "X/..." -> bukan kanon novel
    pages = [p for p in pages if not ADAPT_TITLE_RE.search(p["title"])]
    print(f"Halaman wiki dipakai: {len(pages)}")
    titles = {p["title"] for p in pages}
    alias_to_title = {}
    for p in pages:
        for a in p.get("aliases", []):
            alias_to_title[a] = p["title"]

    splitter = RecursiveCharacterTextSplitter(chunk_size=C.CHUNK_SIZE_V2, chunk_overlap=C.CHUNK_OVERLAP_V2,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    G = nx.MultiDiGraph()
    n_chunks = 0
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/graph").mkdir(parents=True, exist_ok=True)

    with open("data/processed/wiki.jsonl", "w", encoding="utf-8") as out:
        for p in pages:
            code = mw.parse(REF_RE.sub("", p["wikitext"]))
            sections = code.get_sections(levels=[2], include_lead=True, include_headings=True)
            lead_text = ""
            for i, sec in enumerate(sections):
                heads = sec.filter_headings()
                heading = str(heads[0].title).strip() if heads else "Ringkasan"
                if SKIP_SECTIONS.search(heading):
                    continue
                body = clean(str(sec))
                if heads:
                    body = body.split("\n", 1)[-1] if body.startswith(heading) else body
                if i == 0:
                    lead_text = body
                if len(body) < 80:
                    continue
                for piece in splitter.split_text(body):
                    rec = {"text": f"[Dune Wiki: {p['title']} > {heading}]\n{piece}",
                           "metadata": {"source": "dune_wiki", "source_type": "wiki", "kind": "wiki",
                                        "title": p["title"], "section": heading, "url": p["url"]}}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_chunks += 1

            # ---- graf ----
            lead_clean = re.sub(r"^\s*For (the )?adapt\w* .*?(disambiguation|miniseries|film)\)?\s*", "", lead_text)
            summary = re.split(r"(?<=[.!?])\s", lead_clean.replace("\n", " "))
            G.add_node(p["title"], summary=" ".join(summary[:2])[:400], url=p["url"],
                       aliases="|".join(p.get("aliases", [])),
                       categories="|".join(p["categories"][:15]))
            box = find_infobox(code)
            if box is not None:
                for prm in box.params:
                    key = str(prm.name).strip().lower().replace("_", " ")
                    if not prm.showkey or SKIP_PARAMS.search(key):
                        continue
                    # alias/gelar dari infobox, untuk pencocokan nama di pertanyaan
                    if key in ("aliases", "alias", "other names", "nickname"):
                        extra = [clean(l).strip("* ").strip() for l in str(prm.value).splitlines()]
                        G.nodes[p["title"]]["aliases"] += "|" + "|".join(a for a in extra if 2 < len(a) < 40)
                        continue  # alias bukan relasi
                    for line in str(prm.value).splitlines() or [str(prm.value)]:
                        targets = link_targets(mw.parse(line))
                        if not targets:
                            continue
                        rel = key
                        if key in FAMILY_KEYS:
                            m = re.search(r"\(([^()]+)\)\s*$", line.strip())
                            rel = m.group(1).strip().lower() if m else key
                            targets = targets[:1]  # baris keluarga: 1 orang per baris
                        for tgt in targets:
                            tgt = alias_to_title.get(tgt, tgt)
                            if tgt != p["title"] and not DATE_RE.match(tgt):
                                G.add_edge(p["title"], tgt, relation=rel, weight=1.0)
            lead_code = sections[0] if sections else code
            for tgt in dict.fromkeys(link_targets(lead_code)):
                tgt = alias_to_title.get(tgt, tgt)
                if tgt in titles and tgt != p["title"] and not G.has_edge(p["title"], tgt):
                    G.add_edge(p["title"], tgt, relation="mentions", weight=0.3)

    # node tanpa artikel (target relasi saja) tetap disimpan dengan atribut kosong
    for n in G.nodes:
        for k in ("summary", "url", "aliases", "categories"):
            G.nodes[n].setdefault(k, "")
    nx.write_graphml(G, "data/graph/dune_kg.graphml")
    rel = [d["relation"] for _, _, d in G.edges(data=True)]
    print(f"Chunk wiki: {n_chunks} -> data/processed/wiki.jsonl")
    print(f"Graf: {G.number_of_nodes()} node, {G.number_of_edges()} edge -> data/graph/dune_kg.graphml")
    print("Relasi terbanyak:", Counter(rel).most_common(15))


if __name__ == "__main__":
    main()
