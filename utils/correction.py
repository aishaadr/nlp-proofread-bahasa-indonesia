"""
Modul 5: Correction Module
===========================
Metode koreksi yang diimplementasi:
1. Lexical Normalization -- mapping bentuk tidak baku -> baku dari KBBI
2. Levenshtein Distance -- cari kata terdekat di KBBI word list
3. Rule-based (EYD) -- pisah kata depan di/ke yang ditulis sambung
4. EYD V rules -- kata serapan, singkatan, pola penulisan
"""

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class CorrectionItem:
    """Representasi satu koreksi."""
    original_word: str
    corrected_word: str
    correction_method: str     # LEVENSHTEIN, LEXICAL_NORM, RULE_BASED, EYD_RULES
    confidence: float          # 0-1
    sentence_index: int
    position: int
    applied: bool = False      # Apakah koreksi sudah diterapkan


# ============================================================
# Status Module
# ============================================================

MODULE_STATUS = {
    "levenshtein": "Diimplementasi",
    "lexical_normalization": "Diimplementasi",
    "rule_based": "Diimplementasi",
    "eyd_rules": "Diimplementasi",
}


def get_module_status() -> dict:
    """Mengembalikan status implementasi setiap metode koreksi."""
    return MODULE_STATUS.copy()


# ============================================================
# 1. Lexical Normalization (via KBBI tidak baku mapping)
# ============================================================

def lexical_normalization(word: str, sentence_index: int = 0, position: int = 0) -> Optional[CorrectionItem]:
    """
    Lexical Normalization -- lookup bentuk baku dari KBBI.

    Args:
        word: Kata yang akan dinormalisasi.
        sentence_index: Index kalimat.
        position: Posisi token.

    Returns:
        CorrectionItem atau None.
    """
    from utils.kbbi_loader import get_baku_form

    baku = get_baku_form(word)
    if baku and baku != word.lower():
        return CorrectionItem(
            original_word=word,
            corrected_word=baku,
            correction_method="LEXICAL_NORM",
            confidence=0.95,
            sentence_index=sentence_index,
            position=position,
        )
    return None


# ============================================================
# 2. Levenshtein Distance (diperkuat)
# ============================================================

def _levenshtein_distance(s1: str, s2: str) -> int:
    """Menghitung Levenshtein distance antara dua string."""
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row

    return prev_row[-1]


def _get_candidate_words(word: str, word_set: set, max_distance: int = 2) -> list:
    """
    Mendapatkan kandidat kata yang mirip dari word set.
    Filter berdasarkan panjang kata untuk efisiensi.

    PERBAIKAN:
    - Perluas jangkauan panjang agar kata berafiks (merupakan, keseluruhan) bisa masuk
    - Tidak ada hard limit yang memotong kandidat valid
    """
    word_len = len(word)

    # Perluas range panjang: kata berafiks bisa beda panjang hingga max_distance+1
    len_tolerance = max_distance + 1

    # Tahap 1: Filter kata dengan panjang mirip dan huruf awal sama
    candidates = [
        w for w in word_set
        if abs(len(w) - word_len) <= len_tolerance and w[0] == word[0]
    ]

    # Jika terlalu banyak (>2000), filter lebih ketat tapi tetap inklusif
    if len(candidates) > 2000:
        # Prioritaskan yang 2 huruf awal sama ATAU huruf akhir sama
        filtered = [
            w for w in candidates
            if w[:2] == word[:2] or (len(w) > 0 and w[-1] == word[-1])
        ]
        if len(filtered) > 50:  # Pastikan masih cukup kandidat
            candidates = filtered

    return candidates


def _count_common_chars(s1: str, s2: str) -> int:
    """Menghitung jumlah karakter yang sama pada posisi yang sama."""
    return sum(1 for a, b in zip(s1, s2) if a == b)


def levenshtein_correction(word: str, sentence_index: int = 0, position: int = 0,
                           max_distance: int = 2) -> Optional[CorrectionItem]:
    """
    Levenshtein Distance -- cari kata terdekat di KBBI.

    PERBAIKAN:
    - Kumpulkan SEMUA kandidat dengan distance terkecil
    - Jika ada tie (distance sama), pilih berdasarkan:
      1. Panjang kata paling mirip dengan kata asli
      2. Jumlah karakter yang cocok di posisi yang sama
      3. Kata yang lebih panjang (insertion lebih mungkin daripada deletion)

    Args:
        word: Kata yang akan dikoreksi.
        sentence_index: Index kalimat.
        position: Posisi token.
        max_distance: Jarak maksimum yang diterima (default: 2).

    Returns:
        CorrectionItem atau None.
    """
    from utils.kbbi_loader import get_word_set

    word_lower = word.lower()
    word_set = get_word_set()

    # Jika kata sudah ada -> tidak perlu koreksi
    if word_lower in word_set:
        return None

    # Untuk kata pendek, batasi max distance agar lebih ketat
    effective_max_dist = max_distance
    if len(word_lower) <= 4:
        effective_max_dist = 1
    elif len(word_lower) <= 6:
        effective_max_dist = min(max_distance, 2)

    # Dapatkan kandidat
    candidates = _get_candidate_words(word_lower, word_set, effective_max_dist)

    if not candidates:
        return None

    # Hitung distance untuk setiap kandidat dan kumpulkan yang terbaik
    scored_candidates = []

    for candidate in candidates:
        dist = _levenshtein_distance(word_lower, candidate)
        if dist <= effective_max_dist:
            scored_candidates.append((candidate, dist))

    if not scored_candidates:
        return None

    # Sort berdasarkan:
    # 1. Distance (ascending) — prioritas utama
    # 2. Panjang kata terdekat dengan asli (ascending diff)
    # 3. Jumlah karakter cocok di posisi yang sama (descending)
    # 4. Kata lebih panjang diprioritaskan (typo biasanya = huruf hilang)
    scored_candidates.sort(key=lambda x: (
        x[1],                                          # distance (lower is better)
        abs(len(x[0]) - (len(word_lower) + 1)),       # prefer word 1 char longer (insertion)
        -_count_common_chars(word_lower, x[0]),        # more common chars = better
    ))

    best_candidate, best_distance = scored_candidates[0]

    # Confidence berdasarkan distance dan panjang kata
    # Semakin panjang kata + distance kecil = semakin yakin
    base_confidence = max(0.5, 1.0 - (best_distance * 0.2))
    # Bonus confidence jika hanya 1 char berbeda dan kata panjang
    if best_distance == 1 and len(word_lower) >= 5:
        base_confidence = min(1.0, base_confidence + 0.1)

    return CorrectionItem(
        original_word=word,
        corrected_word=best_candidate,
        correction_method="LEVENSHTEIN",
        confidence=base_confidence,
        sentence_index=sentence_index,
        position=position,
    )

    return None


# ============================================================
# 3. Rule-based Correction (EYD penulisan kata depan)
# ============================================================

# Kata kunci yang harus dipisah setelah "di" atau "ke"
DI_PISAH_WORDS = {
    "atas", "bawah", "antara", "mana", "sini", "situ", "sana",
    "dalam", "luar", "samping", "depan", "belakang", "sekitar",
    "balik", "tengah", "sebelah", "seberang", "hadapan", "pinggir",
}

KE_PISAH_WORDS = {
    "atas", "bawah", "mana", "sini", "situ", "sana",
    "luar", "dalam", "samping", "depan", "belakang", "tengah",
}


def rule_based_correction(word: str, context: str = "",
                         sentence_index: int = 0, position: int = 0) -> Optional[CorrectionItem]:
    """
    Rule-based -- koreksi penulisan kata depan di/ke.

    Args:
        word: Kata yang akan dikoreksi.
        context: Konteks kalimat.
        sentence_index: Index kalimat.
        position: Posisi token.

    Returns:
        CorrectionItem atau None.
    """
    word_lower = word.lower()

    # Cek "di" + kata keterangan tempat (harus dipisah)
    if word_lower.startswith("di") and len(word_lower) > 2:
        rest = word_lower[2:]
        if rest in DI_PISAH_WORDS:
            return CorrectionItem(
                original_word=word,
                corrected_word=f"di {rest}",
                correction_method="RULE_BASED",
                confidence=0.90,
                sentence_index=sentence_index,
                position=position,
            )

    # Cek "ke" + kata keterangan tempat (harus dipisah)
    if word_lower.startswith("ke") and len(word_lower) > 2:
        rest = word_lower[2:]
        if rest in KE_PISAH_WORDS:
            return CorrectionItem(
                original_word=word,
                corrected_word=f"ke {rest}",
                correction_method="RULE_BASED",
                confidence=0.90,
                sentence_index=sentence_index,
                position=position,
            )

    return None


# ============================================================
# 4. EYD V Rules
# ============================================================

# Mapping kata serapan yang sering salah tulis (EYD V)
KATA_SERAPAN_MAP = {
    "system": "sistem",
    "analize": "analisis",
    "analyse": "analisis",
    "analyze": "analisis",
    "analysis": "analisis",
    "methodologi": "metodologi",
    "methode": "metode",
    "praktek": "praktik",
    "aktifitas": "aktivitas",
    "aktip": "aktif",
    "efektip": "efektif",
    "produktip": "produktif",
    "kreatip": "kreatif",
    "sportip": "sportif",
    "positip": "positif",
    "negatip": "negatif",
    "pasip": "pasif",
    "agresip": "agresif",
    "progressif": "progresif",
    "kwalitas": "kualitas",
    "kwantitas": "kuantitas",
    "kwalifikasi": "kualifikasi",
    "kwadran": "kuadran",
    "tehnik": "teknik",
    "tekhnologi": "teknologi",
    "tekhnik": "teknik",
    "nasehat": "nasihat",
    "nomer": "nomor",
    "ijin": "izin",
    "resiko": "risiko",
    "merubah": "mengubah",
    "dirubah": "diubah",
    "apotik": "apotek",
    "atlit": "atlet",
    "himbau": "imbau",
    "menghimbau": "mengimbau",
    "karir": "karier",
    "kongkrit": "konkret",
    "konkrit": "konkret",
    "kreatifitas": "kreativitas",
    "legalisir": "legalisasi",
    "mensukseskan": "menyukseskan",
    "mentaati": "menaati",
    "mentargetkan": "menargetkan",
    "mensertifikasi": "menyertifikasi",
    "nampak": "tampak",
    "sekedar": "sekadar",
    "silahkan": "silakan",
    "trampil": "terampil",
    "jadual": "jadwal",
    "analisa": "analisis",
    "sistim": "sistem",
    "metoda": "metode",
    "propinsi": "provinsi",
    "tehnologi": "teknologi",
    "jaman": "zaman",
}

# Pola singkatan informal yang harus dinormalisasi dalam dokumen akademik
SINGKATAN_MAP = {
    "yg": "yang",
    "dgn": "dengan",
    "tdk": "tidak",
    "blm": "belum",
    "sdh": "sudah",
    "krn": "karena",
    "utk": "untuk",
    "sbg": "sebagai",
    "thd": "terhadap",
    "tsb": "tersebut",
    "ttg": "tentang",
    "stlh": "setelah",
    "sblm": "sebelum",
    "shg": "sehingga",
    "dlm": "dalam",
    "spy": "supaya",
    "jg": "juga",
    "tp": "tapi",
    "hrs": "harus",
    "dg": "dengan",
}


def eyd_correction(word: str, context: str = "",
                  sentence_index: int = 0, position: int = 0) -> Optional[CorrectionItem]:
    """
    EYD V Rules -- koreksi penulisan berdasarkan aturan EYD edisi V.

    Mencakup:
    - Kata serapan yang salah tulis
    - Singkatan informal dalam dokumen akademik
    - Pola penulisan -ip -> -if (aktip -> aktif)
    - Pola "kw" -> "ku" (kwalitas -> kualitas)

    Args:
        word: Kata yang akan dikoreksi.
        context: Konteks kalimat.
        sentence_index: Index kalimat.
        position: Posisi token.

    Returns:
        CorrectionItem atau None.
    """
    word_lower = word.lower()

    # 1. Cek kata serapan
    if word_lower in KATA_SERAPAN_MAP:
        return CorrectionItem(
            original_word=word,
            corrected_word=KATA_SERAPAN_MAP[word_lower],
            correction_method="EYD_RULES",
            confidence=0.90,
            sentence_index=sentence_index,
            position=position,
        )

    # 2. Cek singkatan
    if word_lower in SINGKATAN_MAP:
        return CorrectionItem(
            original_word=word,
            corrected_word=SINGKATAN_MAP[word_lower],
            correction_method="EYD_RULES",
            confidence=0.95,
            sentence_index=sentence_index,
            position=position,
        )

    # 3. Pola umum: akhiran -ip yang seharusnya -if
    if word_lower.endswith("ip") and len(word_lower) > 3:
        potential = word_lower[:-2] + "if"
        from utils.kbbi_loader import is_valid_word
        if is_valid_word(potential):
            return CorrectionItem(
                original_word=word,
                corrected_word=potential,
                correction_method="EYD_RULES",
                confidence=0.85,
                sentence_index=sentence_index,
                position=position,
            )

    # 4. Pola: "kw" yang seharusnya "ku"
    if "kw" in word_lower:
        potential = word_lower.replace("kw", "ku")
        from utils.kbbi_loader import is_valid_word
        if is_valid_word(potential):
            return CorrectionItem(
                original_word=word,
                corrected_word=potential,
                correction_method="EYD_RULES",
                confidence=0.85,
                sentence_index=sentence_index,
                position=position,
            )

    return None


# ============================================================
# Main Correction Pipeline
# ============================================================

def correct_errors(errors: list, sentences: list, tokens_per_sentence: list) -> List[CorrectionItem]:
    """
    Pipeline koreksi utama.

    Menggunakan semua metode yang sudah diimplementasi:
    1. Lexical normalization (untuk kata tidak baku)
    2. Rule-based (untuk kata depan di/ke)
    3. EYD V rules (untuk kata serapan, singkatan)
    4. Levenshtein distance (untuk typo)

    Args:
        errors: Daftar ErrorItem dari error_detection.
        sentences: Daftar kalimat asli.
        tokens_per_sentence: Token per kalimat.

    Returns:
        list[CorrectionItem]: Daftar koreksi.
    """
    corrections = []
    corrected_words = set()  # Hindari duplikat koreksi untuk kata yang sama

    for error in errors:
        # Skip jika kata sudah pernah dikoreksi
        word_key = f"{error.word.lower()}_{error.sentence_index}"
        if word_key in corrected_words:
            continue

        result = None

        if error.error_type == "NON_STANDARD":
            # Coba lexical normalization dulu
            result = lexical_normalization(
                error.word, error.sentence_index, error.position
            )

        elif error.error_type == "EYD_VIOLATION":
            # Coba rule-based correction
            result = rule_based_correction(
                error.word, error.context, error.sentence_index, error.position
            )

        elif error.error_type == "TYPO":
            # Coba Levenshtein distance
            result = levenshtein_correction(
                error.word, error.sentence_index, error.position
            )

        # Jika belum ada hasil, coba EYD rules
        if result is None:
            result = eyd_correction(
                error.word, error.context, error.sentence_index, error.position
            )

        # Jika belum ada hasil, coba metode lain sebagai fallback
        if result is None and error.error_type in ("NON_STANDARD", "TYPO"):
            # Coba rule-based sebagai fallback
            result = rule_based_correction(
                error.word, error.context, error.sentence_index, error.position
            )

        if result is None and error.error_type == "TYPO":
            # Coba lexical normalization sebagai fallback
            result = lexical_normalization(
                error.word, error.sentence_index, error.position
            )

        if result:
            corrections.append(result)
            corrected_words.add(word_key)

    return corrections


def corrections_to_dataframe(corrections: List[CorrectionItem]):
    """Konversi list CorrectionItem ke pandas DataFrame."""
    import pandas as pd
    from config import CORRECTION_METHODS

    if not corrections:
        return pd.DataFrame(columns=[
            "Kata Asli", "Koreksi", "Metode", "Confidence", "Kalimat Ke-"
        ])

    data = []
    for c in corrections:
        data.append({
            "Kata Asli": c.original_word,
            "Koreksi": c.corrected_word,
            "Metode": CORRECTION_METHODS.get(c.correction_method, c.correction_method),
            "Confidence": f"{c.confidence:.0%}",
            "Kalimat Ke-": c.sentence_index + 1,
        })

    return pd.DataFrame(data)
