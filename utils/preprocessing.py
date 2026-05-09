"""
Modul 3: Preprocessing
======================
Sentence Splitting, Tokenization, Text Cleaning, Basic Normalization.
"""

import re
import string


def split_sentences(text: str) -> list:
    """
    Memisahkan teks menjadi kalimat-kalimat.

    Menggunakan regex untuk mendeteksi akhir kalimat (.!?)
    dengan penanganan singkatan umum bahasa Indonesia.

    Args:
        text: Teks input.

    Returns:
        list: Daftar kalimat.
    """
    # Proteksi singkatan umum agar titiknya tidak dianggap akhir kalimat
    abbreviations = ["Dr.", "Prof.", "Ir.", "Mr.", "Mrs.", "Ms.", "dll.", "dsb.",
                     "dkk.", "hlm.", "vol.", "no.", "etc.", "yg.", "dgn.", "Sdr.",
                     "Sdri.", "S.T.", "S.E.", "M.T.", "M.Sc.", "Ph.D."]

    # Ganti singkatan dengan placeholder
    protected = text
    placeholders = {}
    for i, abbr in enumerate(abbreviations):
        placeholder = f"__ABBR{i}__"
        placeholders[placeholder] = abbr
        protected = protected.replace(abbr, placeholder)

    # Split berdasarkan titik, tanda seru, tanda tanya diikuti spasi
    parts = re.split(r'(?<=[.!?])\s+', protected)

    # Kembalikan singkatan dari placeholder
    sentences = []
    for part in parts:
        restored = part
        for placeholder, abbr in placeholders.items():
            restored = restored.replace(placeholder, abbr)
        restored = restored.strip()
        if restored:
            sentences.append(restored)

    return sentences


def tokenize(text: str) -> list:
    """
    Memecah teks menjadi token (kata-kata individual).

    Args:
        text: Teks atau kalimat input.

    Returns:
        list: Daftar token.
    """
    # Hapus tanda baca yang menempel di kata, tapi pertahankan kata
    tokens = re.findall(r'\b\w+\b', text, re.UNICODE)
    return tokens


def clean_text(text: str) -> str:
    """
    Membersihkan teks dari karakter yang tidak diinginkan.

    - Menghapus karakter kontrol (selain newline, tab)
    - Menghapus spasi ganda
    - Menghapus whitespace di awal/akhir baris

    Args:
        text: Teks input.

    Returns:
        str: Teks yang sudah dibersihkan.
    """
    # Hapus karakter kontrol kecuali newline dan tab
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # Hapus spasi berlebih (lebih dari 2 spasi jadi 1)
    text = re.sub(r'[ \t]+', ' ', text)

    # Hapus spasi di awal/akhir setiap baris
    lines = text.split('\n')
    lines = [line.strip() for line in lines]
    text = '\n'.join(lines)

    # Hapus baris kosong berlebih
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def normalize_basic(text: str) -> str:
    """
    Normalisasi dasar teks.

    - Convert ke lowercase (opsional — tergantung kebutuhan)
    - Normalisasi tanda kutip
    - Normalisasi dash/hyphen

    Args:
        text: Teks input.

    Returns:
        str: Teks yang sudah dinormalisasi.
    """
    # Normalisasi tanda kutip (smart quotes → straight quotes)
    text = text.replace('\u201c', '"').replace('\u201d', '"')  # " "
    text = text.replace('\u2018', "'").replace('\u2019', "'")  # ' '

    # Normalisasi dash
    text = text.replace('\u2013', '-').replace('\u2014', '-')  # en-dash, em-dash

    # Normalisasi ellipsis
    text = text.replace('\u2026', '...')

    return text


def preprocess_text(text: str) -> dict:
    """
    Pipeline preprocessing lengkap.

    Args:
        text: Raw text dari ekstraksi.

    Returns:
        dict: {
            'cleaned_text': str,
            'normalized_text': str,
            'sentences': list[str],
            'tokens': list[list[str]],  # tokens per kalimat
            'all_tokens': list[str],     # semua token flat
        }
    """
    # Step 1: Clean
    cleaned = clean_text(text)

    # Step 2: Normalize
    normalized = normalize_basic(cleaned)

    # Step 3: Split sentences
    sentences = split_sentences(normalized)

    # Step 4: Tokenize per kalimat
    tokens_per_sentence = [tokenize(sent) for sent in sentences]

    # Flat list semua token
    all_tokens = [token for sent_tokens in tokens_per_sentence for token in sent_tokens]

    return {
        "cleaned_text": cleaned,
        "normalized_text": normalized,
        "sentences": sentences,
        "tokens": tokens_per_sentence,
        "all_tokens": all_tokens,
    }
