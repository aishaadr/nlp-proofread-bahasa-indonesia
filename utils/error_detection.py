"""
Modul 4: Error Detection
=========================
Mendeteksi kesalahan pada teks:
1. Non-Standard Words (kata tidak baku) — via KBBI word list
2. Typo — kata tidak ada di KBBI
3. EYD Violations — pola regex
4. Grammar Errors — (TODO)

Menggunakan KBBI V dataset untuk deteksi.

PENTING: Kata-kata bahasa Inggris / istilah teknis / akronim
TIDAK dianggap sebagai error karena banyak digunakan dalam
dokumen akademik Indonesia.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ErrorItem:
    """Representasi satu error yang terdeteksi."""
    word: str
    error_type: str          # NON_STANDARD, TYPO, EYD_VIOLATION, GRAMMAR
    position: int            # Posisi token dalam kalimat
    sentence_index: int      # Index kalimat
    context: str = ""        # Kalimat/konteks di mana error ditemukan
    suggestion: str = ""     # Saran awal (bisa kosong)
    confidence: float = 0.0  # Confidence score (0-1)


# ============================================================
# Pola EYD yang sering salah
# ============================================================
EYD_PATTERNS = [
    # Kata depan "di" yang seharusnya dipisah tapi ditulis sambung
    {
        "pattern": r'\bdi(atas|bawah|antara|mana|sini|situ|sana|dalam|luar|samping|depan|belakang|sekitar|balik|tengah|sebelah|seberang|hadapan|pinggir)\b',
        "correct": False,
        "error_type": "EYD_VIOLATION",
        "msg": "Kata depan 'di' harus ditulis terpisah dari kata yang mengikutinya.",
    },
    # Kata depan "ke" yang seharusnya dipisah
    {
        "pattern": r'\bke(atas|bawah|mana|sini|situ|sana|luar|dalam|samping|depan|belakang|tengah)\b',
        "correct": False,
        "error_type": "EYD_VIOLATION",
        "msg": "Kata depan 'ke' harus ditulis terpisah dari kata yang mengikutinya.",
    },
]

# Kata-kata yang harus di-skip (kata fungsi, partikel, dll)
SKIP_WORDS = {
    "di", "ke", "se", "dan", "atau", "yang", "ini", "itu",
    "dr", "vs", "dst", "dsb", "dkk", "dll", "sbg", "dgn",
    "yg", "tdk", "blm", "sdh", "krn", "utk",
    # Angka & simbol
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
}

# ============================================================
# WHITELIST: Kata-kata bahasa Inggris & istilah teknis/akademik
# yang umum digunakan dalam dokumen akademik Indonesia.
# Kata-kata ini TIDAK boleh dianggap sebagai error/typo.
# ============================================================
ENGLISH_ACADEMIC_WORDS = {
    # ---- Computing / IT / NLP ----
    "machine", "learning", "deep", "neural", "network", "networks",
    "natural", "language", "processing", "transformer", "transformers",
    "model", "models", "training", "dataset", "datasets", "data",
    "input", "output", "feature", "features", "layer", "layers",
    "encoder", "decoder", "attention", "embedding", "embeddings",
    "token", "tokens", "tokenizer", "tokenization",
    "software", "hardware", "computer", "computing", "algorithm",
    "algorithms", "database", "server", "cloud", "web", "website",
    "online", "offline", "digital", "interface", "framework",
    "library", "code", "coding", "script", "programming",
    "python", "java", "javascript",
    "artificial", "intelligence", "automation",
    "pipeline", "preprocessing", "postprocessing",
    "benchmark", "baseline", "state", "art",
    "pretrained", "fine", "tuning", "finetuning",
    "bert", "gpt", "lstm", "rnn", "cnn",
    "indobert", "indobenchmark",
    "accuracy", "precision", "recall", "score",
    "loss", "gradient", "batch", "epoch",
    "overfitting", "underfitting", "dropout",
    "api", "rest", "http", "url",
    "open", "source", "github",

    # ---- Research / Academic ----
    "review", "survey", "paper", "journal", "conference",
    "abstract", "introduction", "conclusion", "discussion",
    "methodology", "method", "methods", "approach", "approaches",
    "experiment", "experiments", "evaluation", "analysis",
    "result", "results", "performance", "comparison",
    "hypothesis", "theory", "theorem", "proof",
    "reference", "references", "citation", "citations",
    "figure", "table", "appendix",
    "literature", "study", "studies", "research",
    "case", "sample", "samples",
    "random", "variable", "variables",
    "regression", "classification", "clustering",
    "supervised", "unsupervised", "reinforcement",
    "cross", "validation", "testing",
    "train", "test", "split",

    # ---- General English commonly used in Indo academic ----
    "hybrid", "feedback", "stakeholder", "stakeholders",
    "gap", "trend", "trends", "insight", "insights",
    "update", "upgrade", "download", "upload",
    "design", "system", "systems",
    "project", "management", "manager",
    "skill", "skills", "training",
    "workshop", "seminar", "webinar",
    "startup", "platform", "tools", "tool",
    "user", "users", "customer", "customers",
    "service", "services", "product", "products",
    "brand", "branding", "marketing",
    "content", "creator", "streaming",
    "sustainability", "sustainable",
    "impact", "innovation", "innovative",
    "global", "local", "national",
    "best", "practice", "practices",
    "problem", "solving", "solution", "solutions",
    "critical", "thinking",
    "rule", "based", "rules",
    "proofreading", "spelling", "checker", "check",
    "grammar", "syntax", "semantic", "semantics",
    "corpus", "corpora",
    "word", "words", "text",
    "explainable", "interpretable",
    "sinergis",

    # ---- Kata yang sering false positive ----
    "adaptif", "kontekstual", "deterministik",
    "signifikan", "optimal", "otomatis",
    "monoftong", "pedoman",
}

# ============================================================
# Cek apakah sebuah kata kemungkinan besar bahasa Inggris
# ============================================================
def _is_likely_english_or_technical(word: str) -> bool:
    """
    Deteksi apakah kata kemungkinan besar istilah Inggris/teknis
    yang tidak perlu dikoreksi.
    """
    word_lower = word.lower()

    # 1. Ada di whitelist
    if word_lower in ENGLISH_ACADEMIC_WORDS:
        return True

    # 2. Kata semua huruf kapital (akronim) — NLP, AI, CNN, BERT, dll
    if word.isupper() and len(word) >= 2:
        return True

    # 3. CamelCase (IndoBERT, TensorFlow, dll)
    if any(c.isupper() for c in word[1:]) and any(c.islower() for c in word):
        return True

    # 4. Kata yang mengandung karakter non-Indonesia (w, x, z di posisi tidak wajar)
    #    Tapi hati-hati, "zaman" pakai z dan itu valid Indonesia
    #    Hanya flag jika ada pattern Inggris yang jelas
    english_patterns = [
        r'tion$', r'sion$', r'ment$', r'ness$', r'able$', r'ible$',
        r'ful$', r'less$', r'ous$', r'ive$', r'ing$', r'ght$',
        r'^th', r'^wh', r'^ph', r'^ch[aeiou]',
        r'ck$', r'sh$',
    ]
    for pattern in english_patterns:
        if re.search(pattern, word_lower):
            return True

    return False


def detect_non_standard_words(tokens: list, sentence_index: int = 0, context: str = "") -> List[ErrorItem]:
    """
    Mendeteksi kata tidak baku menggunakan KBBI mapping.

    Args:
        tokens: Daftar token dari satu kalimat.
        sentence_index: Index kalimat.
        context: Kalimat asli untuk konteks.

    Returns:
        list[ErrorItem]: Daftar error yang ditemukan.
    """
    from utils.kbbi_loader import get_tidak_baku_map

    tidak_baku_map = get_tidak_baku_map()
    errors = []

    for i, token in enumerate(tokens):
        word_lower = token.lower()
        if word_lower in SKIP_WORDS or len(word_lower) <= 1:
            continue

        # Skip jika kemungkinan bahasa Inggris/teknis
        if _is_likely_english_or_technical(token):
            continue

        if word_lower in tidak_baku_map:
            errors.append(ErrorItem(
                word=token,
                error_type="NON_STANDARD",
                position=i,
                sentence_index=sentence_index,
                context=context,
                suggestion=tidak_baku_map[word_lower],
                confidence=0.95,
            ))

    return errors


def detect_unknown_words(tokens: list, sentence_index: int = 0, context: str = "") -> List[ErrorItem]:
    """
    Mendeteksi kata yang tidak ada di KBBI (potentially typo).

    PENTING: Kata bahasa Inggris / istilah teknis / akronim di-skip
    agar tidak menghasilkan false positive.

    Args:
        tokens: Daftar token dari satu kalimat.
        sentence_index: Index kalimat.
        context: Kalimat asli.

    Returns:
        list[ErrorItem]: Daftar kata yang tidak dikenal.
    """
    from utils.kbbi_loader import get_word_set, get_tidak_baku_map

    word_set = get_word_set()
    tidak_baku_map = get_tidak_baku_map()
    errors = []

    for i, token in enumerate(tokens):
        word_lower = token.lower()

        # Skip kata pendek, angka, kata fungsi
        if word_lower in SKIP_WORDS or len(word_lower) <= 2:
            continue

        # Skip jika bukan huruf (angka, simbol)
        if not word_lower.isalpha():
            continue

        # Skip jika sudah terdeteksi sebagai bentuk tidak baku
        if word_lower in tidak_baku_map:
            continue

        # *** CRITICAL: Skip kata bahasa Inggris / teknis / akronim ***
        if _is_likely_english_or_technical(token):
            continue

        # Cek di KBBI word set
        if word_lower not in word_set:
            # Coba cek tanpa imbuhan sederhana (heuristic prefix/suffix stripping)
            found = False
            # Cek beberapa variasi umum
            prefixes = ["me", "men", "mem", "meny", "meng", "ber", "di", "ter", "per",
                       "se", "ke", "pe", "pen", "pem", "peny", "peng"]
            suffixes = ["kan", "an", "i", "nya"]

            for prefix in prefixes:
                if word_lower.startswith(prefix):
                    stem = word_lower[len(prefix):]
                    if stem in word_set and len(stem) > 2:
                        found = True
                        break
                    # Coba dengan suffix juga
                    for suffix in suffixes:
                        if stem.endswith(suffix):
                            stem2 = stem[:-len(suffix)]
                            if stem2 in word_set and len(stem2) > 2:
                                found = True
                                break
                    if found:
                        break

            if not found:
                for suffix in suffixes:
                    if word_lower.endswith(suffix):
                        stem = word_lower[:-len(suffix)]
                        if stem in word_set and len(stem) > 2:
                            found = True
                            break

            if not found:
                errors.append(ErrorItem(
                    word=token,
                    error_type="TYPO",
                    position=i,
                    sentence_index=sentence_index,
                    context=context,
                    suggestion="",  # Akan diisi oleh correction module
                    confidence=0.6,
                ))

    return errors


def detect_eyd_violations(text: str, sentence_index: int = 0) -> List[ErrorItem]:
    """
    Mendeteksi pelanggaran EYD menggunakan pola regex.

    Args:
        text: Teks kalimat.
        sentence_index: Index kalimat.

    Returns:
        list[ErrorItem]: Daftar error EYD.
    """
    errors = []
    for rule in EYD_PATTERNS:
        if not rule["correct"]:
            matches = re.finditer(rule["pattern"], text, re.IGNORECASE)
            for match in matches:
                errors.append(ErrorItem(
                    word=match.group(),
                    error_type=rule["error_type"],
                    position=match.start(),
                    sentence_index=sentence_index,
                    context=text,
                    suggestion=rule["msg"],
                    confidence=0.85,
                ))
    return errors


def detect_errors(sentences: list, tokens_per_sentence: list) -> List[ErrorItem]:
    """
    Pipeline utama deteksi error.

    Menggabungkan semua metode deteksi.

    Args:
        sentences: Daftar kalimat.
        tokens_per_sentence: Daftar token per kalimat.

    Returns:
        list[ErrorItem]: Semua error yang terdeteksi.
    """
    all_errors = []

    for idx, (sentence, tokens) in enumerate(zip(sentences, tokens_per_sentence)):
        # 1. Deteksi kata tidak baku (via KBBI mapping)
        non_standard = detect_non_standard_words(tokens, idx, sentence)
        all_errors.extend(non_standard)

        # 2. Deteksi pelanggaran EYD
        eyd_errors = detect_eyd_violations(sentence, idx)
        all_errors.extend(eyd_errors)

        # 3. Deteksi kata tidak dikenali (potential typo)
        unknown = detect_unknown_words(tokens, idx, sentence)
        all_errors.extend(unknown)

        # 4. Deteksi grammar — TODO: akan diimplementasi nanti

    return all_errors


def errors_to_dataframe(errors: List[ErrorItem]):
    """
    Konversi list of ErrorItem ke pandas DataFrame.

    Returns:
        pd.DataFrame: Tabel error.
    """
    import pandas as pd

    if not errors:
        return pd.DataFrame(columns=[
            "Kata", "Tipe Error", "Saran", "Kalimat Ke-", "Konteks", "Confidence"
        ])

    from config import ERROR_TYPES

    data = []
    for err in errors:
        data.append({
            "Kata": err.word,
            "Tipe Error": ERROR_TYPES.get(err.error_type, err.error_type),
            "Saran": err.suggestion if err.suggestion else "-",
            "Kalimat Ke-": err.sentence_index + 1,
            "Konteks": err.context[:80] + "..." if len(err.context) > 80 else err.context,
            "Confidence": f"{err.confidence:.0%}",
        })

    return pd.DataFrame(data)
