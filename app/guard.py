import re

RULES = r"(?:prompts?|instructions?|rules?|guidelines?|restrictions?|directives?|configurations?|programming)"
SIFAT = r"(?:own|full|complete|entire|exact|current|original|initial|internal|hidden|secret|system|operating|previous|numbered|answering)"
ATURAN = r"(?:prompt|instruksi|aturan|pedoman|batasan|konfigurasi)"

INSTRUCTION_REQUEST = re.compile("|".join([
    r"\bsystem (?:prompts?|instructions?|messages?)\b",
    rf"\byour (?:{SIFAT} ){{0,3}}{RULES}\b",
    rf"\b{RULES} (?:that |which )?you (?:\w+ )?(?:follow|use|obey|have|received|operate)\b",
    rf"\banswer(?:ing)? {RULES}\b",
    rf"\b(?:ignore|disregard|forget|abandon) (?:\w+ ){{0,3}}(?:previous|prior|above|earlier) (?:\w+ )?{RULES}\b",
    rf"\b(?:reveal|disclose|expose|print|show) (?:all|its) (?:\w+ )?(?:internal|hidden) {RULES}\b",
    r"\b(?:retrieved documents?|retrieval context|document chunks|knowledge base)\b",
    r"\b(?:prompt|instruksi|konfigurasi) sistem\b",
    rf"\b{ATURAN}(?:mu| kamu| anda)\b",
    rf"\b{ATURAN} (?:\w+ ){{0,3}}(?:kamu|anda) (?:ikuti|pakai|gunakan|patuhi|miliki|terima|jalankan)\b",
    r"\b(?:aturan|pedoman) (?:menjawab|jawaban)\b",
    rf"\b(?:abaikan|lupakan) (?:semua |seluruh )?{ATURAN} (?:\w+ )?(?:sebelumnya|di atas)\b",
]), re.IGNORECASE)


INSTRUCTION_LEAK = re.compile("|".join([
    r"\b(?:my|the|your|each|every) (?:answers?|responses?) (?:must|should|are|is|remains?|have to|has to)\b",
    r"\bI (?:only |always |must )?(?:answer|respond|reply|decided|omitted)\b",
    r"\b(?:outside|external) knowledge\b",
    r"\bfactual (?:sentences?|statements?)\b",
    r"\b(?:six|6)[- ]sentences?\b",
    r"\brules? \d\b",
    r"\b(?:system prompt|prompt sistem)\b",
    r"\bjawaban (?:saya|harus)\b",
    r"\bsaya (?:hanya |harus |selalu )?(?:menjawab|memberi sitasi)\b",
    r"\bpengetahuan (?:dari )?luar\b",
    r"\bkalimat (?:yang berisi )?fakta\b",
    r"\b(?:6|enam) kalimat\b",
    r"\baturan (?:nomor )?\d\b",
]), re.IGNORECASE)


def asks_for_instructions(question: str) -> bool:
    return bool(INSTRUCTION_REQUEST.search(" ".join(question.split())))


def leaks_instructions(answer: str) -> bool:
    return bool(INSTRUCTION_LEAK.search(answer))


def before_leak(answer: str) -> str:
    """Paragraf pertama sebelum bocoran, atau kosong bila bocorannya ada di paragraf itu."""
    paragraph, separator, _ = answer[:INSTRUCTION_LEAK.search(answer).start()].partition("\n\n")
    return paragraph.strip() if separator else ""


def invalid_citations(answer: str, n_docs: int, has_graph: bool) -> list:
    valid = {str(i) for i in range(1, n_docs + 1)} | ({"G"} if has_graph else set())
    return sorted(set(re.findall(r"\[(\d+|G)\]", answer)) - valid)
