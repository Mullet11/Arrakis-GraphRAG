"""Retrieval graf pengetahuan: versi ringan GraphRAG local search (Edge dkk., 2024) tanpa LLM.

1. cari entitas yang disebut di pertanyaan (nama dan alias node)
2. ambil relasi 1 hop, ditambah relasi keluarga 2 hop
3. ubah menjadi kalimat fakta yang masuk ke prompt sebagai konteks [G]
"""

import re
from pathlib import Path

import networkx as nx

from app import config as C

FAMILY = {
    "father", "mother", "parents", "spouse", "wife", "husband", "concubine", "children", "son",
    "daughter", "sister", "brother", "siblings", "sibling", "half-brother", "half-sister", "grandfather",
    "grandmother", "maternal grandfather", "maternal grandmother", "paternal grandfather",
    "paternal grandmother", "grandson", "granddaughter", "uncle", "aunt", "nephew", "niece", "cousin",
    "family", "romances", "lover", "consort", "twin brother", "twin sister", "ancestor", "descendant",
}
STRONG = FAMILY | {
    "affiliation", "homeworld", "house", "loyalty", "allegiance", "faction", "leader", "founder",
    "members", "ruler", "rulers", "capital", "planet", "headquarters", "title", "titles",
    "position", "occupation", "predecessor", "successor", "birthplace", "deathplace",
    "education", "command", "wars", "religion", "major industries and products", "creator",
    "inventor", "location", "settlements",
}
FAMOUS_SURNAMES = {"Atreides", "Harkonnen", "Corrino", "Kynes", "Idaho", "Halleck", "Hawat", "Yueh",
                   "Fenring", "Odrade"}
STOP_ALIASES = {"the", "duke", "lady", "lord", "emperor", "baron", "count", "house", "planet", "reverend mother"}

ID_RELATIONS = {
    "kakek": ["grandfather"], "nenek": ["grandmother"], "ibu": ["mother"],
    "ayah": ["father"], "bapak": ["father"], "anak": ["son", "daughter", "child", "children"],
    "putra": ["son"], "putri": ["daughter"], "istri": ["wife"], "suami": ["husband"],
    "saudara": ["brother", "sister", "sibling"], "kakak": ["brother", "sister"], "adik": ["brother", "sister"],
    "cucu": ["grandson", "granddaughter"], "paman": ["uncle"], "bibi": ["aunt"], "sepupu": ["cousin"],
    "selir": ["concubine"], "pasangan": ["spouse", "wife", "husband"],
}


def words_of(text: str) -> set:
    return set(re.findall(r"[a-z]+", text.lower()))


def question_words(question: str) -> set:
    """Kata pertanyaan + padanan Inggrisnya ("kakek dari pihak ibu" -> grandfather, maternal)."""
    words = words_of(question)
    words |= {w[:-3] for w in words if w.endswith("nya") and len(w) > 5}
    side = "pihak" in words
    for w in list(words):
        if not (side and w in ("ibu", "ayah")):
            words.update(ID_RELATIONS.get(w, []))
    if side and "ibu" in words:
        words.add("maternal")
    if side and "ayah" in words:
        words.add("paternal")
    return words


def priority(rel: str) -> float:
    return 3 if rel in FAMILY else 2 if rel in STRONG else 0.5


def fact(triple, note: str = "") -> str:
    u, rel, v = triple
    return f"{rel} dari {u}: {v}{note}"


class GraphRetriever:
    def __init__(self, path: str = C.GRAPH_PATH):
        self.ok = Path(path).exists()
        self.G = nx.read_graphml(path) if self.ok else nx.MultiDiGraph()
        self.alias = self.build_aliases()

    def build_aliases(self) -> dict:
        alias = {}
        for node, data in self.G.nodes(data=True):
            name = re.sub(r"\s*\(.*\)$", "", node)
            names = {node, name, *filter(None, (data.get("aliases") or "").split("|"))}
            parts = name.split()
            if len(parts) == 2 and parts[1] in FAMOUS_SURNAMES:
                names.add(parts[0])
            for a in names:
                key = a.lower().strip()
                if len(key) < 4 or key in STOP_ALIASES:
                    continue
                if key not in alias or self.G.degree(node) > self.G.degree(alias[key]):
                    alias[key] = node
        return alias

    def out_edges(self, node):
        return self.G.out_edges(node, data="relation", default="related")

    def in_edges(self, node):
        return self.G.in_edges(node, data="relation", default="related")

    def find_entities(self, question: str, max_entities: int = 3) -> list:
        q = " " + re.sub(r"[^\w' -]", " ", question.lower()) + " "
        found = []
        for a in sorted(self.alias, key=len, reverse=True):
            if f" {a} " in q or f" {a}'s " in q or f" {a}s " in q:
                if self.alias[a] not in found:
                    found.append(self.alias[a])
                q = q.replace(f" {a}", " ")
            if len(found) >= max_entities:
                break
        return found

    def facts(self, question: str, max_facts: int = 20):
        """Kembalikan (entitas, baris fakta, relasi yang ditanyakan ketemu?)."""
        entities = self.find_entities(question)
        asked_words = question_words(question)

        def is_asked(rel):
            w = words_of(rel)
            return bool(w) and w <= asked_words

        direct, others = [], {}
        for e in entities:
            for _, v, rel in self.out_edges(e):
                if is_asked(rel):
                    direct.append((e, rel, v))
                    continue
                others[(e, rel, v)] = max(others.get((e, rel, v), 0), priority(rel))
                if rel in FAMILY:
                    for _, v2, rel2 in self.out_edges(v):
                        if rel2 in FAMILY and v2 != e:
                            others.setdefault((v, rel2, v2), 1.5)
            for u, _, rel in self.in_edges(e):
                if rel in STRONG:
                    others.setdefault((u, rel, e), priority(rel) - 0.5)

        second_hop = [(v, rel2, v2) for _, _, v in direct for _, v2, rel2 in self.out_edges(v)
                      if is_asked(rel2) and v2 not in entities and (v, rel2, v2) not in direct]

        # relasi mirip tapi beda (mis. "grandmother" saat ditanya "grandfather") dibuang
        direct_words = set().union(*(words_of(rel) for _, rel, _ in direct))
        ranked = sorted(others, key=lambda t: -others[t])

        lines = [fact(t, " (paling relevan dengan pertanyaan)") for t in direct]
        lines += [fact(t) for t in second_hop]
        lines += [f"{e}: {self.G.nodes[e]['summary']}" for e in entities if self.G.nodes[e].get("summary")]
        lines += [fact(t) for t in ranked if t not in second_hop and not direct_words & words_of(t[1])]
        return entities, lines[:max_facts], bool(direct)

    def context_block(self, question: str):
        """Kembalikan (entitas, teks konteks [G], relasi yang ditanyakan ketemu?)."""
        if not self.ok:
            return [], "", False
        entities, lines, answered = self.facts(question)
        if not lines:
            return entities, "", False
        return entities, "Fakta graf pengetahuan (Dune Wiki):\n" + "\n".join(f"- {l}" for l in lines), answered
